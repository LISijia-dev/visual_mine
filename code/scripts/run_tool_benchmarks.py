#!/usr/bin/env python3
"""Run AdaReasoner benchmark datasets with a direct model-driven tool loop.

This intentionally bypasses AdaReasoner's learned/planning algorithm. It keeps
the benchmark loading/scoring path, lets the evaluated model emit tool calls in
the repository's XML-like protocol, executes local tools, and scores the final
answer.
"""

from __future__ import annotations

import argparse
import ast
import base64
import copy
import io
import json
import os
import re
import sys
import time
import traceback
from collections import defaultdict
from pathlib import Path
from typing import Any

import requests
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from run_no_tool_benchmarks import (  # noqa: E402
    DEFAULT_BASE_URL,
    DEFAULT_MODEL,
    TASK_SPECS,
    load_items,
    score_item,
)
from tool_server.tool_workers.offline_workers import (  # noqa: E402
    get_available_tools,
    get_tool_generate_fn,
    get_tool_instruction,
)
from tool_server.tool_workers.tool_manager.base_manager import ToolManager  # noqa: E402
from tool_server.utils.prompts import tool_desc_dict  # noqa: E402
from tool_server.utils.utils import base64_to_pil, pil_to_base64  # noqa: E402


DEFAULT_TOOLS = [
    "Point",
    "Draw2DPath",
    "AStarWithPixelCoordinate",
    "DetectBlackArea",
    "InsertImage",
    "OCR",
    "Crop",
    "summarize_the_task",
]

SUMMARY_TOOL_NAME = "summarize_the_task"
MODEL_IMAGE_MAX_SIDE = int(os.environ.get("BENCHMARK_MODEL_IMAGE_MAX_SIDE", "320"))
MODEL_IMAGE_JPEG_QUALITY = int(os.environ.get("BENCHMARK_MODEL_IMAGE_JPEG_QUALITY", "40"))

SUMMARY_TOOL_INSTRUCTION = """
Tool Name: summarize_the_task
Description: Summarize the current visual state of the benchmark item. Use this
tool when it would help you keep track of what has already been visually
grounded, which tools have already been used, the current task state, useful
observations, and what decision should be made next. This tool is for agent
memory/state only and does not inspect or edit images. Prefer compact visual
evidence over long natural-language reasoning.
Parameters JSON schema:
{
  "reasoning_so_far": "brief summary of your non-redundant reasoning so far",
  "completed_steps": ["steps already completed"],
  "current_state": "where the current task stands now",
  "visual_evidence": {
    "coordinates": ["start=(x,y), goal=(x,y), obstacle=(x,y), etc."],
    "bboxes": ["object/text/candidate bbox as [x_min,y_min,x_max,y_max]"],
    "crop_ids": ["img_2 = crop of target region, etc."],
    "ocr_text": ["verbatim OCR text snippets and their regions"],
    "astar_outputs": ["AStar path/result or path failure reason"],
    "candidate_differences": ["local edge/texture/color/spatial differences"]
  },
  "key_observations": ["important observations from the image or tools"],
  "uncertainties": ["what visual evidence is still missing"],
  "next_decision": "what you should decide or do next"
}
Returns: a compact visual-state summary that you can use in the following turn.
"""

SUMMARY_CHECKPOINT_INSTRUCTION = """
Tool Name: summarize_the_task
Description: Store a very short memory checkpoint. This tool is memory/state
only and does not inspect images. Use it to keep verified visual/tool evidence,
not to repeat long reasoning.
Parameters JSON schema:
{
  "facts": ["1-3 short verified facts only"],
  "tool_evidence": ["tool result, crop id, OCR text, coordinate, bbox, or path"],
  "open_risks": ["missing or uncertain visual evidence"],
  "next_step": "next tool or final decision"
}
Rules: keep every string short; omit unsupported guesses; do not include prose
rationales.
Returns: a compact checkpoint for the next turn.
"""


OPEN_THINK_DESC = "less-than sign + word think + greater-than sign"
CLOSE_THINK_DESC = "less-than sign + slash + word think + greater-than sign"


TOOL_LOOP_PROMPT = """You are evaluating visual reasoning benchmarks with tools.

Act as an autonomous visual reasoning agent. Work through the problem yourself,
decide which tools are useful, and revise your plan after each observation.

For each assistant turn, write your own reasoning process first. Put that
reasoning inside the literal tag formed by {open_think_desc} and the literal
closing tag formed by {close_think_desc}. Then either call one tool or give the
final answer.

If you call a tool, output exactly one <tool_call>...</tool_call> block after
your reasoning. The content inside <tool_call> MUST be a valid JSON object. Do
not write pseudo-code like OCR(img_1).

When you are done, output one response block containing only your actual answer
after your reasoning.
Do not copy a canned rationale; generate the reasoning from the current question,
image, and tool observations.

If you have not yet called summarize_the_task in this conversation, call
summarize_the_task before your final answer. You may choose the best moment to do
that, but do it at least once so your next decision can use a compact state
summary.

Tool-call format:
<tool_call>
{{"name": "ToolName", "parameters": {{"image": "img_1"}}}}
</tool_call>

Images are referenced as img_1, img_2, ... in the order shown. If a tool returns
an edited image, it becomes the next image id. Use absolute pixel coordinates.
Put the final answer inside \\boxed{{}} when possible.

Available tools:
{tool_list}

You should decide when to summarize the current state and information of the
task with the summarize_the_task tool and call summarize_the_task at least once
in the conversation to help you make decisions. summarize_the_task is a memory
tool only: it does not count as a benchmark tool call and cannot inspect images.
"""

COMPACT_TOOL_LOOP_PROMPT = """Visual reasoning agent with tools.
Use your own reasoning in <think>...</think>, then exactly one <tool_call> JSON
block or one response block containing only your actual answer. Use image ids img_1, img_2, ...
Call summarize_the_task at least once before the final answer; it is memory only
and does not count as a benchmark tool call. Final answers should use \\boxed{{}}
when possible.

Available tools:
{tool_list}
"""


def render_tool_loop_prompt(tool_list: str) -> str:
    template = COMPACT_TOOL_LOOP_PROMPT if os.environ.get("BENCHMARK_COMPACT_INITIAL_PROMPT") == "1" else TOOL_LOOP_PROMPT
    return template.format(
        open_think_desc=OPEN_THINK_DESC,
        close_think_desc=CLOSE_THINK_DESC,
        tool_list=tool_list,
    )


def image_to_data_url(image: Image.Image) -> str:
    if image.mode not in ("RGB", "L"):
        image = image.convert("RGB")
    max_side = max(16, MODEL_IMAGE_MAX_SIDE)
    if max(image.size) > max_side:
        image = image.copy()
        image.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    image.save(buf, format="JPEG", quality=MODEL_IMAGE_JPEG_QUALITY, optimize=True)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("utf-8")


def compact_tool_result(result: dict[str, Any]) -> dict[str, Any]:
    compact = {}
    for key, value in result.items():
        if key == "edited_image":
            compact[key] = "<image omitted>"
        else:
            compact[key] = value
    return compact


def parse_tag(text: str, tag: str) -> str | None:
    if not isinstance(text, str):
        text = str(text)
    match = re.search(rf"<{tag}>\s*(.*?)\s*</{tag}>", text or "", flags=re.I | re.S)
    return match.group(1).strip() if match else None


def parse_reasoning(text: str) -> str | None:
    return parse_tag(text, "think")


def extract_reasoning(text: str) -> tuple[str | None, str]:
    tagged = parse_reasoning(text)
    if tagged:
        return tagged, "model_generated_tag"
    if not isinstance(text, str):
        text = str(text)
    prefix = re.split(r"<tool_call>|<response>", text, maxsplit=1, flags=re.I | re.S)[0].strip()
    if prefix:
        return prefix, "raw_model_prose"
    return None, "missing"


def normalize_tool_call_data(data: Any) -> dict[str, Any] | None:
    if not isinstance(data, dict):
        return None
    data = dict(data)
    if "name" not in data and "tool_name" in data:
        data["name"] = data.get("tool_name")
    if "name" not in data and "tool" in data:
        data["name"] = data.get("tool")
    if "parameters" not in data and "name" in data:
        data["parameters"] = {k: v for k, v in data.items() if k not in {"name", "tool", "tool_name"}}
    params = data.get("parameters")
    if not isinstance(params, dict):
        params = {}
    if "image" not in params and "image_id" in params:
        params["image"] = params.get("image_id")
    if "coordinates" not in params and "bbox" in params:
        params["coordinates"] = params.get("bbox")
    data["parameters"] = params
    if not data.get("name"):
        return None
    return data


def parse_json_tool_candidate(raw: str) -> dict[str, Any] | None:
    raw = raw.strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```(?:json)?", "", raw, flags=re.I).strip()
        raw = re.sub(r"```$", "", raw).strip()
    match = re.search(r"\{.*\}", raw, flags=re.S)
    if match:
        raw = match.group(0)
    try:
        return normalize_tool_call_data(json.loads(raw))
    except json.JSONDecodeError:
        return None


def parse_function_tool_candidate(text: str) -> dict[str, Any] | None:
    if not isinstance(text, str):
        return None
    match = re.search(
        r"\b(Point|OCR|Crop|AStarWithPixelCoordinate|DetectBlackArea|Draw2DPath|InsertImage|summarize_the_task)\s*\((.*?)\)",
        text,
        flags=re.I | re.S,
    )
    if not match:
        bare = re.search(r"\b(summarize_the_task)\b", text, flags=re.I)
        if bare:
            return {"name": SUMMARY_TOOL_NAME, "parameters": {}}
        return None
    name = match.group(1)
    if name.lower() == SUMMARY_TOOL_NAME.lower():
        return {"name": SUMMARY_TOOL_NAME, "parameters": {}}
    arg_blob = (match.group(2) or "").strip()
    params: dict[str, Any] = {}
    image_match = re.search(r"\b(?:image|image_id)\s*=\s*[\"']?(img_\d+)[\"']?", arg_blob, flags=re.I)
    if image_match:
        params["image"] = image_match.group(1)
    bare_image = re.search(r"\b(img_\d+)\b", arg_blob, flags=re.I)
    image_id = params.get("image") or (bare_image.group(1) if bare_image else None)
    if image_id:
        params["image"] = image_id
    bbox_match = re.search(r"\b(?:bbox|coordinates)\s*=\s*(\[[^\]]+\])", arg_blob, flags=re.I | re.S)
    if bbox_match:
        params["coordinates"] = bbox_match.group(1).strip()
    point_match = re.search(r"\bpoint\s*=\s*(\[[^\]]+\])", arg_blob, flags=re.I | re.S)
    if point_match:
        params["point"] = point_match.group(1).strip()
    xyxy = {
        key: re.search(rf"\b{key}\s*=\s*(-?\d+(?:\.\d+)?)", arg_blob, flags=re.I)
        for key in ("x_min", "y_min", "x_max", "y_max")
    }
    if all(xyxy.values()) and "coordinates" not in params:
        params["coordinates"] = [float(xyxy[key].group(1)) for key in ("x_min", "y_min", "x_max", "y_max")]
    xy = {
        key: re.search(rf"\b{key}\s*=\s*(-?\d+(?:\.\d+)?)", arg_blob, flags=re.I)
        for key in ("x", "y")
    }
    if all(xy.values()) and "point" not in params:
        params["point"] = [float(xy["x"].group(1)), float(xy["y"].group(1))]
    arg_text = re.sub(r"\b(?:image|image_id)\s*=\s*[\"']?img_\d+[\"']?", "", arg_blob, flags=re.I).strip(" ,")
    if arg_text:
        if name.lower() == "crop":
            params.setdefault("coordinates", arg_text)
        elif name.lower() == "point":
            params.setdefault("description", arg_text)
        else:
            params.setdefault("argument", arg_text)
    return {"name": name, "parameters": params}


def parse_tool_call(text: str) -> dict[str, Any] | None:
    raw = parse_tag(text, "tool_call")
    if raw is None and isinstance(text, str):
        match = re.search(r"<tool_call>\s*(.*?)(?:</tool_call>|<tool_call>|$)", text, flags=re.I | re.S)
        if match:
            raw = match.group(1).strip()
    if raw is None and isinstance(text, str):
        candidate = parse_function_tool_candidate(text)
        if candidate:
            return candidate
    if raw is None and isinstance(text, str):
        code_match = re.search(r"<tool_code>\s*([A-Za-z_][A-Za-z0-9_]*)\s*</tool_code>\s*```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.I | re.S)
        if code_match:
            name = code_match.group(1)
            raw = code_match.group(2).strip()
            try:
                params = json.loads(raw)
            except json.JSONDecodeError:
                params = {}
            if isinstance(params, dict):
                if "image" not in params and "image_id" in params:
                    params["image"] = params.get("image_id")
                if "coordinates" not in params and "bbox" in params:
                    params["coordinates"] = params.get("bbox")
                return {"name": name, "parameters": params}
    if raw is None and isinstance(text, str):
        for fence_match in re.finditer(r"```(?:json)?\s*(.*?)\s*```", text, flags=re.I | re.S):
            candidate = parse_json_tool_candidate(fence_match.group(1))
            if candidate and str(candidate.get("name", "")) in DEFAULT_TOOLS:
                return candidate
    if not raw:
        return None
    candidate = parse_json_tool_candidate(raw)
    if candidate:
        return candidate
    return parse_function_tool_candidate(raw)


def extract_action_block(text: str) -> str:
    if not isinstance(text, str):
        text = str(text)
    for tag in ("tool_call", "response"):
        match = re.search(rf"<{tag}>\s*(.*?)\s*</{tag}>", text or "", flags=re.I | re.S)
        if match:
            return f"<{tag}>\n{match.group(1).strip()}\n</{tag}>"
    return ""


def estimate_text_tokens(text: str | None) -> int:
    if not text:
        return 0
    return max(1, len(text) // 4)


VISUAL_EVIDENCE_KEYS = ("coordinates", "bboxes", "crop_ids", "ocr_text", "astar_outputs", "candidate_differences")
VISUAL_EVIDENCE_TERMS = (
    "coordinate",
    "coordinates",
    "bbox",
    "bounding box",
    "pixel_bbox",
    "x_min",
    "y_min",
    "x_max",
    "y_max",
    "crop",
    "cropped",
    "img_",
    "ocr",
    "text",
    "astar",
    "a*",
    "path",
    "start",
    "goal",
    "obstacle",
    "hole",
    "candidate",
    "edge",
    "texture",
    "color",
    "position",
    "left",
    "right",
    "above",
    "below",
)


def short_text(value: Any, max_chars: int = 260) -> str:
    if value is None:
        return ""
    text = value if isinstance(value, str) else json.dumps(json_safe(value), ensure_ascii=False)
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) > max_chars:
        return text[: max_chars - 3] + "..."
    return text


def json_safe(value: Any) -> Any:
    if isinstance(value, Image.Image):
        return f"<PIL.Image {value.width}x{value.height}>"
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, list):
        return [json_safe(v) for v in value]
    if isinstance(value, tuple):
        return [json_safe(v) for v in value]
    try:
        json.dumps(value)
        return value
    except Exception:
        return repr(value)


def add_limited(target: list[str], value: Any, limit: int = 8, max_chars: int = 260) -> None:
    text = short_text(value, max_chars=max_chars)
    if text and text not in target and len(target) < limit:
        target.append(text)


def empty_visual_evidence() -> dict[str, list[str]]:
    return {key: [] for key in VISUAL_EVIDENCE_KEYS}


def merge_visual_evidence(*evidences: dict[str, Any]) -> dict[str, list[str]]:
    merged = empty_visual_evidence()
    for evidence in evidences:
        if not isinstance(evidence, dict):
            continue
        for key in VISUAL_EVIDENCE_KEYS:
            values = evidence.get(key, [])
            if not isinstance(values, list):
                values = [values]
            for value in values:
                add_limited(merged[key], value)
    return merged


def extract_visual_evidence_from_text(text: str | None) -> dict[str, list[str]]:
    evidence = empty_visual_evidence()
    if not text:
        return evidence
    compact = short_text(text, max_chars=2000)
    for match in re.finditer(r"img_\d+", compact, flags=re.I):
        add_limited(evidence["crop_ids"], match.group(0))
    for match in re.finditer(r"\[\s*-?\d+(?:\.\d+)?\s*,\s*-?\d+(?:\.\d+)?\s*,\s*-?\d+(?:\.\d+)?\s*,\s*-?\d+(?:\.\d+)?\s*\]", compact):
        add_limited(evidence["bboxes"], match.group(0))
    for match in re.finditer(r"\(\s*-?\d+(?:\.\d+)?\s*,\s*-?\d+(?:\.\d+)?\s*\)", compact):
        add_limited(evidence["coordinates"], match.group(0))
    lowered = compact.lower()
    if "ocr" in lowered or "text" in lowered or "raw_text" in lowered:
        add_limited(evidence["ocr_text"], compact)
    if "astar" in lowered or "a*" in lowered or "path" in lowered:
        add_limited(evidence["astar_outputs"], compact)
    if any(term in lowered for term in ("candidate", "edge", "texture", "color", "match", "missing part", "option")):
        add_limited(evidence["candidate_differences"], compact)
    return evidence


def extract_visual_evidence_from_tool(name: str, params: dict[str, Any], result: dict[str, Any], new_image_id: str | None = None) -> dict[str, list[str]]:
    evidence = empty_visual_evidence()
    if not isinstance(params, dict):
        params = {}
    if not isinstance(result, dict):
        result = {"result": result}
    name_l = name.lower()
    combined = short_text({"tool": name, "parameters": json_safe(params), "result": json_safe(compact_tool_result(result))}, max_chars=1200)
    if name == "Crop":
        add_limited(evidence["bboxes"], params.get("coordinates", params.get("bbox")))
        if new_image_id:
            add_limited(evidence["crop_ids"], f"{new_image_id}: crop of {params.get('image', 'image')} at {params.get('coordinates', params.get('bbox'))}")
    elif name == "OCR":
        raw_text = result.get("raw_text") or result.get("text") or result.get("message")
        add_limited(evidence["ocr_text"], raw_text or combined)
        detections = result.get("detections")
        if isinstance(detections, list):
            for det in detections[:8]:
                if isinstance(det, dict):
                    add_limited(evidence["ocr_text"], det.get("label") or det.get("text"))
                    add_limited(evidence["bboxes"], det.get("pixel_bbox"))
    elif name == "AStarWithPixelCoordinate" or "astar" in name_l:
        add_limited(evidence["astar_outputs"], result.get("message") or combined)
    elif name == "Point":
        add_limited(evidence["coordinates"], result.get("message") or combined)
    elif name in {"Draw2DPath", "DetectBlackArea", "InsertImage"}:
        add_limited(evidence["coordinates"], result.get("message") or combined)
    for key, values in extract_visual_evidence_from_text(combined).items():
        for value in values:
            add_limited(evidence[key], value)
    return evidence


def reasoning_has_visual_evidence(text: str | None) -> bool:
    if not text:
        return False
    lowered = text.lower()
    if any(term in lowered for term in VISUAL_EVIDENCE_TERMS):
        return True
    if re.search(r"img_\d+|\[\s*-?\d+[, ]+-?\d+[, ]+-?\d+[, ]+-?\d+\s*\]|\(\s*-?\d+[, ]+-?\d+\s*\)", text, flags=re.I):
        return True
    return False


def looks_redundant_reasoning(text: str | None) -> bool:
    if not text:
        return False
    clean = re.sub(r"\s+", " ", text).strip()
    lowered = clean.lower()
    filler_hits = sum(
        phrase in lowered
        for phrase in (
            "i need to",
            "i should",
            "i will",
            "let me",
            "now i",
            "we need to",
            "the question asks",
            "i can answer",
            "final answer",
        )
    )
    has_specific_numbers = bool(re.search(r"\d", clean))
    return filler_hits >= 2 and not has_specific_numbers and not reasoning_has_visual_evidence(clean)


def reasoning_has_decision_signal(text: str | None) -> bool:
    if not text:
        return False
    lowered = re.sub(r"\s+", " ", text).strip().lower()
    if not lowered:
        return False
    decision_markers = (
        "candidate",
        "choice",
        "choose",
        "select",
        "closest",
        "compare",
        "difference",
        "uncertain",
        "uncertainty",
        "\\boxed",
    )
    if any(marker in lowered for marker in decision_markers):
        return True
    if re.search(r"\b[abcd]\b", lowered) and re.search(r"\b(option|choice|answer|select|candidate)\b", lowered):
        return True
    return False


def lacks_tool_grounded_visual_evidence(text: str | None) -> bool:
    """True for reasoning that should not survive an evidence-only context pass."""
    if not text:
        return False
    clean = re.sub(r"\s+", " ", text).strip()
    if not clean:
        return False
    lowered = clean.lower()
    explicit_evidence_markers = (
        "structured visual evidence:",
        "retained tool observations:",
        "verified visual evidence:",
    )
    if any(marker in lowered for marker in explicit_evidence_markers):
        return False
    if reasoning_has_decision_signal(clean):
        return False
    if len(clean) > 120 and any(
        marker in lowered
        for marker in (
            "i need to",
            "i will",
            "i'll use",
            "let me",
            "now i",
            "observation from tool call",
            "i have already",
            "i've already",
            "the question asks",
        )
    ):
        return True
    return looks_redundant_reasoning(clean)


def extract_visual_anchor_text(text: str | None, max_anchors: int = 2, max_chars: int = 360, strict: bool = False) -> str:
    """Keep only short visual anchors while discarding unsupported chain-of-thought prose."""
    if not text or max_anchors <= 0:
        return ""
    clean = re.sub(r"\s+", " ", str(text)).strip()
    if not clean:
        return ""
    pieces = [
        piece.strip(" -•\t")
        for piece in re.split(r"(?<=[.!?。！？])\s+|[;\n]+", clean)
        if piece.strip(" -•\t")
    ]
    anchors: list[str] = []
    for piece in pieces:
        lowered = piece.lower()
        if len(piece) > 220:
            continue
        if not reasoning_has_visual_evidence(piece) and not reasoning_has_decision_signal(piece):
            continue
        if any(
            marker in lowered
            for marker in (
                "i need to",
                "i should",
                "i will",
                "i'll",
                "let me",
                "now i",
                "the question asks",
                "final answer",
            )
        ):
            continue
        if strict:
            if any(
                marker in lowered
                for marker in (
                    "tool",
                    "ocr",
                    "point",
                    "crop",
                    "astar",
                    "a*",
                    "failed",
                    "did not detect",
                    "no readable",
                    "not relevant",
                    "can move",
                    "moving off",
                    "falling into",
                    "use the",
                )
            ):
                continue
            if not any(
                marker in lowered
                for marker in (
                    "left",
                    "right",
                    "top",
                    "bottom",
                    "above",
                    "below",
                    "center",
                    "near",
                    "beside",
                    "color",
                    "red",
                    "blue",
                    "green",
                    "yellow",
                    "black",
                    "white",
                    "edge",
                    "texture",
                    "background",
                    "object",
                    "person",
                    "face",
                    "building",
                    "road",
                    "text",
                    "candidate",
                    "option",
                )
            ):
                continue
        anchors.append(piece)
        if len(anchors) >= max_anchors:
            break
    if not anchors:
        return ""
    anchor_text = "Retained short visual anchors:\n" + "\n".join(f"- {anchor}" for anchor in anchors)
    return short_text(anchor_text, max_chars=max_chars)


def extract_structured_visual_evidence_text(text: str | None, max_lines: int = 4, max_chars: int = 600) -> str:
    """Extract concrete visual/tool evidence while dropping planning prose."""
    if not text or max_lines <= 0:
        return ""
    clean = re.sub(r"\s+", " ", str(text)).strip()
    if not clean:
        return ""
    evidence_markers = (
        "coordinate",
        "bbox",
        "bounding box",
        "pixel",
        "crop",
        "ocr",
        "text",
        "path",
        "astar",
        "color",
        "colour",
        "red",
        "blue",
        "green",
        "yellow",
        "black",
        "white",
        "purple",
        "orange",
        "brown",
        "gray",
        "grey",
        "left",
        "right",
        "top",
        "bottom",
        "above",
        "below",
        "center",
        "candidate",
        "option",
        "edge",
        "texture",
        "area",
        "count",
        "number",
    )
    noise_markers = (
        "i need to",
        "i should",
        "i will",
        "i'll",
        "let me",
        "now i",
        "next step",
        "the question asks",
        "use the tool",
        "call the",
        "final answer",
    )
    pieces = [
        piece.strip(" -•\t")
        for piece in re.split(r"(?<=[.!?。！？])\s+|[;\n]+", clean)
        if piece.strip(" -•\t")
    ]
    lines: list[str] = []
    for piece in pieces:
        lowered = piece.lower()
        if len(piece) > 260:
            continue
        if any(marker in lowered for marker in noise_markers):
            continue
        has_marker = any(marker in lowered for marker in evidence_markers)
        has_number = bool(re.search(r"\b\d+(?:\.\d+)?\b|\[[^\]]*\d+[^\]]*\]|\([^\)]*\d+[^\)]*\)", piece))
        if has_marker or has_number:
            lines.append(piece)
            if len(lines) >= max_lines:
                break
    if not lines:
        return ""
    return short_text("Structured visual evidence kept:\n" + "\n".join(f"- {line}" for line in lines), max_chars=max_chars)


def question_has_explicit_options(text: str | None) -> bool:
    if not text:
        return False
    return bool(re.search(r"(^|\n|\s)[A-Da-d][\).:：]\s+\S", text) or re.search(r"\boptions?\b", text, flags=re.I))


def final_answer_needs_evidence_revision(answer: str | None, question: str | None) -> bool:
    if not answer:
        return True
    clean = re.sub(r"\s+", " ", str(answer)).strip()
    lowered = clean.lower()
    refusal_markers = (
        "unable to determine",
        "cannot determine",
        "can't determine",
        "not enough information",
        "no actionable information",
        "none of the options",
        "no option",
        "not visible",
        "no visible",
        "unknown",
    )
    if any(marker in lowered for marker in refusal_markers):
        return True
    if question_has_explicit_options(question) and not re.search(r"(?:^|[^A-Za-z])[A-D](?:$|[^A-Za-z])", clean):
        return True
    return False


def reasoning_prose_without_action(reasoning: str | None, action_block: str | None = None) -> str:
    if not reasoning:
        return ""
    text = str(reasoning)
    if action_block:
        text = text.replace(str(action_block), " ")
    text = re.sub(r"<tool_call>.*?(?:</tool_call>|$)", " ", text, flags=re.I | re.S)
    text = re.sub(r"<response>.*?(?:</response>|$)", " ", text, flags=re.I | re.S)
    text = re.sub(
        r"```(?:json)?\s*\{.*?(?:\"name\"|\"tool\"|\"tool_name\").*?\}\s*```",
        " ",
        text,
        flags=re.I | re.S,
    )
    text = re.sub(
        r"\b(?:Point|OCR|Crop|AStarWithPixelCoordinate|DetectBlackArea|Draw2DPath|InsertImage|summarize_the_task)\s*\([^)]*\)",
        " ",
        text,
        flags=re.I,
    )
    return re.sub(r"\s+", " ", text).strip()


def question_focus_terms(text: str | None) -> set[str]:
    """Small heuristic target vocabulary for checking whether a tool hit the queried object."""
    if not text:
        return set()
    lowered = text.lower()
    stop = {
        "what",
        "which",
        "where",
        "when",
        "does",
        "this",
        "that",
        "there",
        "image",
        "picture",
        "photo",
        "shown",
        "visible",
        "answer",
        "option",
        "choose",
        "following",
        "above",
        "below",
        "left",
        "right",
        "color",
        "colour",
        "number",
        "letter",
    }
    terms = {w for w in re.findall(r"[a-z][a-z0-9_-]{3,}", lowered) if w not in stop}
    visual_targets = {
        "mailbox",
        "entrance",
        "sign",
        "door",
        "woman",
        "man",
        "person",
        "car",
        "bus",
        "train",
        "chair",
        "table",
        "logo",
        "text",
        "maze",
        "player",
        "goal",
        "hole",
        "piece",
        "jigsaw",
        "object",
    }
    return terms | {target for target in visual_targets if target in lowered}


def question_target_terms(text: str | None) -> set[str]:
    """Object-level terms that visual evidence should hit for fine-grained VQA."""
    if not text:
        return set()
    lowered = text.lower()
    prompt = re.split(r"\n\s*\([a-d]\)|answer with|choices?:", lowered, maxsplit=1)[0]
    stop = {
        "what",
        "which",
        "where",
        "when",
        "kind",
        "type",
        "color",
        "colour",
        "image",
        "picture",
        "photo",
        "shown",
        "visible",
        "there",
        "this",
        "that",
        "with",
        "from",
        "given",
        "choice",
        "option",
        "letter",
        "answer",
        "directly",
        "purple",
        "white",
        "black",
        "green",
        "yellow",
        "blue",
        "brown",
        "orange",
        "red",
        "gray",
        "grey",
    }
    terms = {w for w in re.findall(r"[a-z][a-z0-9_-]{3,}", prompt) if w not in stop}
    if any(marker in lowered for marker in ("maze", "jigsaw", "path", "start", "goal", "hole", "candidate", "piece")):
        return set()
    return terms


def target_hit_gate_enabled(question: str | None, target_terms: set[str]) -> bool:
    if os.environ.get("BENCHMARK_TARGET_HIT_GATE") != "1":
        return False
    if not target_terms:
        return False
    lowered = (question or "").lower()
    fine_grained_markers = (
        "color of",
        "colour of",
        "kind of",
        "type of",
        "what animal",
        "which animal",
        "what is the",
        "which is the",
    )
    return any(marker in lowered for marker in fine_grained_markers)


def target_hit_gate_issue(
    name: str,
    params: dict[str, Any],
    result: dict[str, Any],
    target_terms: set[str],
) -> str | None:
    """Reject weak tool evidence that does not mention the queried target object."""
    if not target_terms or name not in {"Point", "OCR", "Crop"}:
        return None
    target_terms = {term for term in target_terms if len(term) >= 4}
    if not target_terms:
        return None
    params_text = json.dumps(json_safe(params), ensure_ascii=False).lower()
    result_text = json.dumps(json_safe(compact_tool_result(result)), ensure_ascii=False).lower()
    combined = params_text + " " + result_text
    if any(term in combined for term in target_terms):
        return None
    if name == "Crop" and str(result.get("status", "")).lower() == "success":
        return None
    return (
        f"{name} evidence did not mention the target term(s) "
        f"{', '.join(sorted(target_terms)[:6])}; re-check the queried object instead of relying on generic visual evidence."
    )


def tool_observation_issue(name: str, params: dict[str, Any], result: dict[str, Any], focus_terms: set[str]) -> str | None:
    """Detect observations that should not be trusted as final visual evidence."""
    if not name:
        return None
    compact = json.dumps(json_safe(compact_tool_result(result)), ensure_ascii=False).lower()
    status = str(result.get("status", "")).lower()
    if status in {"failed", "error"} or int(result.get("error_code", 0) or 0) != 0:
        return f"{name} failed or returned an error."
    if name == "OCR":
        raw_text = str(result.get("raw_text", "") or "").strip()
        detections = result.get("detections")
        if not raw_text and not detections:
            return "OCR returned no readable text."
    if name == "Point":
        message = str(result.get("message", "") or "").lower()
        if focus_terms and message:
            overlap = {term for term in focus_terms if term in message}
            generic_person_terms = {"person", "woman", "man", "face"}
            target_without_person = focus_terms - generic_person_terms
            if not overlap and target_without_person:
                return f"Point appears to identify '{message[:120]}' instead of the requested target."
            if target_without_person and any(term in message for term in generic_person_terms) and not (target_without_person & set(re.findall(r"[a-z][a-z0-9_-]{3,}", message))):
                return f"Point appears to identify '{message[:120]}' instead of the requested target."
    mismatch_markers = (
        "wrong",
        "incorrect",
        "not the target",
        "instead of",
        "no parseable",
        "no readable",
        "detected 0",
    )
    if any(marker in compact for marker in mismatch_markers):
        return f"{name} observation is weak or mismatched: {short_text(compact, max_chars=180)}"
    return None


def canonical_tool_signature(name: str, params: dict[str, Any]) -> str:
    try:
        payload = json.dumps(json_safe(params), ensure_ascii=False, sort_keys=True)
    except Exception:
        payload = repr(params)
    return f"{name}:{payload}"


def forced_recheck_tool_for_issue(issue: str | None, previous_tool: str | None = None) -> str | None:
    if not issue:
        return None
    lowered = issue.lower()
    if "point appears to identify" in lowered or "ocr returned no readable text" in lowered:
        return "Crop"
    return None


def needs_compact_answer_cleanup(text: str | None) -> bool:
    if not text:
        return True
    clean = re.sub(r"\s+", " ", str(text)).strip()
    lowered = clean.lower()
    if "<response>" in lowered or "</response>" in lowered:
        return True
    if any(marker in lowered for marker in ("the answer is", "therefore", "because", "ocr", "tool", "shown", "displayed", "i think", "we can see")):
        return True
    words = clean.split()
    if len(words) > 8:
        return True
    comma_parts = [x.strip().lower() for x in clean.split(",") if x.strip()]
    if len(comma_parts) > 12:
        unique_window = len(set(comma_parts[:12]))
        if unique_window <= 6:
            return True
    return False


def sanitize_final_answer(text: str | None) -> str:
    """Conservative final-answer cleanup that avoids asking the model to regenerate."""
    if text is None:
        return ""
    clean = str(text).strip()
    nested = parse_tag(clean, "response")
    if nested is not None:
        clean = nested.strip()
    boxed = re.search(r"\\boxed\{([^{}]{1,200})\}", clean)
    if boxed:
        return "\\boxed{" + boxed.group(1).strip() + "}"
    simple_response = re.search(r"<response>\s*([^<>]{1,200})\s*</response>", clean, flags=re.I | re.S)
    if simple_response:
        clean = simple_response.group(1).strip()
    marker_match = re.search(r"(?:final answer|answer)\s*[:：]\s*([^.\n\r]{1,200})", clean, flags=re.I)
    if marker_match:
        clean = marker_match.group(1).strip()
    clean = re.sub(r"^Therefore,?\s*", "", clean, flags=re.I).strip()
    if "\n" in clean:
        lines = [line.strip() for line in clean.splitlines() if line.strip()]
        short_lines = [line for line in lines if len(line.split()) <= 8 and len(line) <= 200]
        if short_lines:
            clean = short_lines[-1]
    return clean.strip()


def completion_echo_logprobs(
    base_url: str,
    model: str,
    prompt: str,
    top_logprobs: int,
    timeout: int,
) -> dict[str, Any]:
    response = requests.post(
        f"{base_url.rstrip('/')}/completions",
        json={
            "model": model,
            "prompt": prompt,
            "max_tokens": 1,
            "temperature": 0.0,
            "logprobs": top_logprobs,
            "echo": True,
        },
        timeout=timeout,
    )
    response.raise_for_status()
    data = response.json()
    choice = data["choices"][0]
    logprobs = choice.get("logprobs") or {}
    return {
        "prompt_tokens": int((data.get("usage") or {}).get("prompt_tokens", 0)),
        "tokens": logprobs.get("tokens") or [],
        "token_logprobs": logprobs.get("token_logprobs") or [],
        "top_logprobs": logprobs.get("top_logprobs") or [],
    }


def response_logprob_positions(
    base_url: str,
    model: str,
    prompt: str,
    response_text: str,
    top_logprobs: int,
    timeout: int,
) -> dict[str, Any]:
    prefix = completion_echo_logprobs(base_url, model, prompt, top_logprobs, timeout)
    full = completion_echo_logprobs(base_url, model, prompt + response_text, top_logprobs, timeout)
    start = int(prefix.get("prompt_tokens", 0))
    return {
        "tokens": full["tokens"][start:],
        "token_logprobs": full["token_logprobs"][start:],
        "top_logprobs": full["top_logprobs"][start:],
    }


def reverse_kl_from_top_logprobs(top_s: dict[str, float] | None, top_t: dict[str, float] | None, floor: float = -30.0) -> float:
    if not isinstance(top_s, dict) or not top_s:
        return 0.0
    top_t = top_t if isinstance(top_t, dict) else {}
    value = 0.0
    for token, lp_s_raw in top_s.items():
        try:
            lp_s = float(lp_s_raw)
        except Exception:
            continue
        lp_t = float(top_t.get(token, floor))
        value += min(1.0, max(0.0, pow(2.718281828459045, lp_s))) * (lp_s - lp_t)
    return max(0.0, value)


def token_segment_indices(tokens: list[str], segment_texts: list[str], separator: str) -> list[int]:
    boundaries: list[tuple[int, int]] = []
    cursor = 0
    for index, text in enumerate(segment_texts):
        if index:
            cursor += len(separator)
        start = cursor
        cursor += len(text)
        boundaries.append((start, cursor))

    indices: list[int] = []
    char_pos = 0
    current_segment = 0
    for token in tokens:
        token_len = max(1, len(str(token)))
        mid = char_pos + token_len // 2
        while current_segment + 1 < len(boundaries) and mid >= boundaries[current_segment][1]:
            current_segment += 1
        start, end = boundaries[current_segment]
        indices.append(current_segment if start <= mid < end else -1)
        char_pos += token_len
    return indices


def log_summarization_kl(
    base_url: str,
    model: str,
    system_prompt: str,
    summary_text: str,
    segments: list[dict[str, Any]],
    top_logprobs: int,
    timeout: int,
    prune_threshold: float,
    min_high_tokens: int,
    max_response_chars: int,
) -> dict[str, Any]:
    candidates = [segment for segment in segments if not segment.get("pruned") and str(segment.get("reasoning") or "").strip()]
    if not candidates:
        return {"status": "no_candidates", "prune_indices": [], "segments": []}

    separator = "\n\n"
    segment_texts = [str(segment["reasoning"]) for segment in candidates]
    response_text = separator.join(segment_texts)
    truncated = False
    if max_response_chars > 0 and len(response_text) > max_response_chars:
        truncated = True
        kept: list[dict[str, Any]] = []
        kept_texts: list[str] = []
        total = 0
        for segment, text in zip(candidates, segment_texts):
            extra = len(text) + (len(separator) if kept else 0)
            if kept and total + extra > max_response_chars:
                break
            if not kept and len(text) > max_response_chars:
                text = text[-max_response_chars:]
                segment = dict(segment)
                segment["reasoning"] = text
                extra = len(text)
            kept.append(segment)
            kept_texts.append(text)
            total += extra
        candidates = kept
        segment_texts = kept_texts
        response_text = separator.join(segment_texts)

    student_prompt = system_prompt + "\n\n"
    teacher_prompt = system_prompt + "\n\nSummary of prior task state:\n" + summary_text.strip() + "\n\n"
    s_pos = response_logprob_positions(base_url, model, student_prompt, response_text, top_logprobs, timeout)
    t_pos = response_logprob_positions(base_url, model, teacher_prompt, response_text, top_logprobs, timeout)
    length = min(len(s_pos["tokens"]), len(t_pos["tokens"]), len(s_pos["top_logprobs"]), len(t_pos["top_logprobs"]))
    if length <= 0:
        return {"status": "empty_logprobs", "prune_indices": [], "segments": [], "truncated": truncated}

    raw_kl = [
        reverse_kl_from_top_logprobs(s_pos["top_logprobs"][i], t_pos["top_logprobs"][i])
        for i in range(length)
    ]
    rkl_min = min(raw_kl)
    rkl_max = max(raw_kl)
    if rkl_max > rkl_min:
        norm_kl = [(value - rkl_min) / (rkl_max - rkl_min) for value in raw_kl]
    else:
        norm_kl = [0.0 for _ in raw_kl]

    segment_ids = token_segment_indices([str(x) for x in s_pos["tokens"][:length]], segment_texts, separator)
    per_segment: list[dict[str, Any]] = []
    prune_indices: list[int] = []
    for candidate_index, segment in enumerate(candidates):
        values = [value for value, seg_id in zip(norm_kl, segment_ids) if seg_id == candidate_index]
        n_high = sum(1 for value in values if value > prune_threshold)
        keep = n_high >= min_high_tokens
        if not keep:
            prune_indices.append(int(segment["step_index"]))
        per_segment.append(
            {
                "step_index": int(segment["step_index"]),
                "turn_round": segment.get("turn_round"),
                "token_count": len(values),
                "n_high": n_high,
                "mean_norm_rkl": sum(values) / len(values) if values else 0.0,
                "max_norm_rkl": max(values) if values else 0.0,
                "keep": keep,
                "reasoning_chars": len(str(segment.get("reasoning") or "")),
            }
        )
    return {
        "status": "ok",
        "prune_indices": prune_indices,
        "segments": per_segment,
        "raw_token_count": length,
        "raw_rkl_min": rkl_min,
        "raw_rkl_max": rkl_max,
        "truncated": truncated,
    }


def summary_tool_call_instruction(prefix: str, summary_mode: str = "generic") -> str:
    strict_evidence = os.environ.get("BENCHMARK_SUMMARY_STRICT_EVIDENCE") == "1"
    if os.environ.get("BENCHMARK_SUMMARY_CHECKPOINT") == "1":
        parameters = {
            "facts": ["verified visual/tool fact"],
            "tool_evidence": ["tool result, crop id, OCR text, coordinate/bbox, or path"],
            "open_risks": ["missing or uncertain evidence"],
            "next_step": "next tool or final decision",
        }
        return (
            prefix
            + "\nOutput one compact summarize_the_task checkpoint. Keep strings short. "
            + "Only include verified visual/tool evidence; omit unsupported guesses and long reasoning. "
            + "Do not output any other tool name and do not output <response>.\n"
            + "<tool_call>\n"
            + json.dumps({"name": SUMMARY_TOOL_NAME, "parameters": parameters}, ensure_ascii=False)
            + "\n</tool_call>"
        )
    if summary_mode == "visual_state":
        parameters = {
            "reasoning_so_far": "empty or <=12 words; do not restate guesses",
            "completed_steps": ["tool/action already completed"],
            "current_state": "current answer state and what is still unresolved",
            "visual_evidence": {
                "coordinates": ["start/goal/object/obstacle coordinates such as start=(x,y)"],
                "bboxes": ["object/text/candidate bboxes such as [x_min,y_min,x_max,y_max]"],
                "crop_ids": ["img_2 = crop of target/candidate region"],
                "ocr_text": ["verbatim OCR text and region if known"],
                "astar_outputs": ["AStar path/result or failure reason"],
                "candidate_differences": ["local edge/texture/color/spatial differences among options"],
            },
            "key_observations": ["important visual/tool observation"],
            "uncertainties": ["missing visual evidence to verify"],
            "next_decision": "next tool call or final decision",
        }
    else:
        parameters = {
            "reasoning_so_far": "what you have inferred so far",
            "completed_steps": ["step already completed"],
            "current_state": "where the task stands now",
            "key_observations": ["important observation"],
            "next_decision": "what to do next",
        }
    return (
        prefix
        + "\nOutput exactly this structure, replacing the field values with your own current state. "
        + (
            "Preserve concrete visual evidence: coordinates, bboxes, crop ids, OCR text, AStar outputs, and candidate local differences. "
            if summary_mode == "visual_state"
            else ""
        )
        + (
            "Do not put long prose in reasoning_so_far; leave it empty unless a short verified fact is necessary. "
            "Use visual_evidence/key_observations for verified tool/image evidence only; omit unsupported guesses. "
            if strict_evidence and summary_mode == "visual_state"
            else ""
        )
        + "Do not output any other tool name and do not output <response>.\n"
        + "<tool_call>\n"
        + json.dumps(
            {
                "name": SUMMARY_TOOL_NAME,
                "parameters": parameters,
            },
            ensure_ascii=False,
        )
        + "\n</tool_call>"
    )


def resolve_placeholders(value: Any, images: list[Image.Image]) -> Any:
    if isinstance(value, str):
        match = re.fullmatch(r"img_(\d+)", value.strip(), flags=re.I)
        if match:
            index = int(match.group(1)) - 1
            if 0 <= index < len(images):
                return images[index]
        return value
    if isinstance(value, list):
        return [resolve_placeholders(v, images) for v in value]
    if isinstance(value, dict):
        return {k: resolve_placeholders(v, images) for k, v in value.items()}
    return value


def normalize_for_online(value: Any) -> Any:
    if isinstance(value, Image.Image):
        return pil_to_base64(value.convert("RGB"))
    if isinstance(value, list):
        return [normalize_for_online(v) for v in value]
    if isinstance(value, dict):
        return {k: normalize_for_online(v) for k, v in value.items()}
    return value


def crop_image_tool(params: dict[str, Any]) -> dict[str, Any]:
    image = params.get("image")
    coordinates = params.get("coordinates", params.get("bbox"))
    if not isinstance(image, Image.Image):
        return {"status": "failed", "message": "Crop expected image parameter.", "error_code": 1, "tool_response_from": "Crop"}
    width, height = image.size
    if coordinates is None:
        coordinates = [0, 0, width, height]
    try:
        if isinstance(coordinates, str):
            try:
                coords = ast.literal_eval(coordinates)
            except Exception:
                nums = re.findall(r"-?\d+(?:\.\d+)?", coordinates)
                coords = [float(x) for x in nums[:4]] if len(nums) >= 4 else coordinates
        else:
            coords = coordinates
        if not isinstance(coords, (list, tuple)) or len(coords) != 4:
            raise ValueError("coordinates must be [x_min, y_min, x_max, y_max]")
        x_min, y_min, x_max, y_max = [int(float(x)) for x in coords]
        if x_min < 0 or y_min < 0 or x_max <= x_min or y_max <= y_min or x_max > width or y_max > height:
            raise ValueError(f"coordinates out of bounds for image size {width}x{height}")
        cropped = image.convert("RGB").crop((x_min, y_min, x_max, y_max))
        if cropped.width < 32 or cropped.height < 32:
            padded = Image.new("RGB", (max(32, cropped.width), max(32, cropped.height)), (255, 255, 255))
            padded.paste(cropped, ((padded.width - cropped.width) // 2, (padded.height - cropped.height) // 2))
            cropped = padded
        return {
            "status": "success",
            "edited_image": pil_to_base64(cropped),
            "message": "Image cropped successfully using absolute coordinates.",
            "image_dimensions_pixels": {"width": cropped.width, "height": cropped.height},
            "error_code": 0,
            "tool_response_from": "Crop",
        }
    except Exception as exc:
        return {"status": "failed", "message": f"Crop failed: {exc}", "error_code": 1, "tool_response_from": "Crop"}


def grid_crops(image: Image.Image, splits: int = 2) -> list[tuple[str, Image.Image, list[int]]]:
    splits = max(1, min(4, splits))
    width, height = image.size
    x_edges = [round(width * i / splits) for i in range(splits + 1)]
    y_edges = [round(height * i / splits) for i in range(splits + 1)]
    row_names = ["top", "middle", "bottom", "row4"]
    col_names = ["left", "center", "right", "col4"]
    crops: list[tuple[str, Image.Image, list[int]]] = []
    rgb = image.convert("RGB")
    for row in range(splits):
        for col in range(splits):
            coords = [x_edges[col], y_edges[row], x_edges[col + 1], y_edges[row + 1]]
            label = f"{row_names[row]}-{col_names[col]}"
            x_min, y_min, x_max, y_max = coords
            if x_max > x_min and y_max > y_min:
                crops.append((label, rgb.crop((x_min, y_min, x_max, y_max)), coords))
    return crops


def summarize_the_task_tool(params: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(params, dict):
        params = {}

    def as_text(value: Any) -> str:
        if value is None:
            return ""
        if isinstance(value, str):
            return value.strip()
        return json.dumps(value, ensure_ascii=False)

    def as_list(value: Any) -> list[str]:
        if value is None:
            return []
        if isinstance(value, list):
            return [as_text(x) for x in value if as_text(x)]
        text = as_text(value)
        return [text] if text else []

    checkpoint_mode = os.environ.get("BENCHMARK_SUMMARY_CHECKPOINT") == "1"
    strict_evidence = os.environ.get("BENCHMARK_SUMMARY_STRICT_EVIDENCE") == "1"
    facts = as_list(params.get("facts"))
    tool_evidence = as_list(params.get("tool_evidence"))
    open_risks = as_list(params.get("open_risks"))
    completed_steps = as_list(params.get("completed_steps"))
    key_observations = as_list(params.get("key_observations"))
    uncertainties = as_list(params.get("uncertainties"))
    visual_evidence = merge_visual_evidence(params.get("visual_evidence", {}), extract_visual_evidence_from_text(json.dumps(json_safe(params), ensure_ascii=False)))
    reasoning_so_far = as_text(params.get("reasoning_so_far"))
    if strict_evidence:
        reasoning_so_far = short_text(reasoning_so_far, max_chars=120)
    summary = {
        "facts": facts,
        "tool_evidence": tool_evidence,
        "open_risks": open_risks,
        "reasoning_so_far": reasoning_so_far,
        "completed_steps": completed_steps,
        "current_state": as_text(params.get("current_state")),
        "visual_evidence": visual_evidence,
        "key_observations": key_observations,
        "uncertainties": uncertainties,
        "next_decision": as_text(params.get("next_decision") or params.get("next_step")),
    }
    compact_lines = []
    summary_items = (
        [(key, summary[key]) for key in ("facts", "tool_evidence", "open_risks", "next_decision")]
        if checkpoint_mode
        else list(summary.items())
    )
    for key, value in summary_items:
        if key == "visual_evidence" and isinstance(value, dict):
            for evidence_key in VISUAL_EVIDENCE_KEYS:
                evidence_values = value.get(evidence_key, [])
                if evidence_values:
                    compact_lines.append(f"{evidence_key}: " + "; ".join(evidence_values[:3] if checkpoint_mode else evidence_values[:6]))
        elif isinstance(value, list):
            if value:
                compact_lines.append(f"{key}: " + "; ".join(short_text(x, max_chars=160) for x in (value[:3] if checkpoint_mode else value[:6])))
        elif value:
            compact_lines.append(f"{key}: {short_text(value, max_chars=200) if checkpoint_mode else value}")
    return {
        "status": "success",
        "summary": summary,
        "message": "\n".join(compact_lines) if compact_lines else "No useful task state was provided to summarize.",
        "error_code": 0,
        "tool_response_from": SUMMARY_TOOL_NAME,
        "backend": "local_python",
        "counts_as_benchmark_tool_call": False,
    }


class ToolRuntime:
    def __init__(
        self,
        tools: list[str],
        controller_addr: str | None = None,
        allow_model_tool_fallback: bool = False,
        model_tool_base_url: str = DEFAULT_BASE_URL,
        model_tool_model: str = DEFAULT_MODEL,
        model_tool_timeout: int = 300,
    ):
        self.tools = tools
        self.allow_model_tool_fallback = allow_model_tool_fallback
        self.model_tool_base_url = model_tool_base_url
        self.model_tool_model = model_tool_model
        self.model_tool_timeout = model_tool_timeout
        self.local_offline_tools = [tool for tool in tools if tool in set(get_available_tools())]
        self.local_extra_tools = [tool for tool in tools if tool in {"Crop", SUMMARY_TOOL_NAME}]
        self.tool_manager = ToolManager(controller_addr, tools=tools)
        self.online_tools = list(self.tool_manager.available_online_tools)
        self.model_fallback_tools = []
        if self.allow_model_tool_fallback:
            self.model_fallback_tools = [tool for tool in tools if tool in {"Point", "OCR"} and tool not in self.online_tools]
        self.available_tools = sorted(
            set(self.local_offline_tools + self.local_extra_tools + self.online_tools + self.model_fallback_tools),
            key=tools.index,
        )
        self.missing_tools = [tool for tool in tools if tool not in self.available_tools]
        self.tool_backends = {}
        for tool in tools:
            if tool in self.online_tools:
                self.tool_backends[tool] = "online_controller"
            elif tool in self.local_offline_tools:
                self.tool_backends[tool] = "offline_worker"
            elif tool in self.local_extra_tools:
                self.tool_backends[tool] = "local_python"
            elif tool in self.model_fallback_tools:
                self.tool_backends[tool] = "model_fallback"
            else:
                self.tool_backends[tool] = "missing"

    def instructions(self) -> str:
        if os.environ.get("BENCHMARK_COMPACT_TOOL_INSTRUCTIONS") == "1":
            return "\n".join(
                (SUMMARY_CHECKPOINT_INSTRUCTION if os.environ.get("BENCHMARK_SUMMARY_CHECKPOINT") == "1" else SUMMARY_TOOL_INSTRUCTION)
                if tool == SUMMARY_TOOL_NAME and os.environ.get("BENCHMARK_SUMMARY_MODE") == "visual_state"
                else f"- {tool}: call with JSON parameters using image ids like img_1 when an image is needed."
                for tool in self.tools
            )
        chunks = []
        for tool in self.tools:
            instruction = None
            if tool in self.local_offline_tools:
                instruction = get_tool_instruction(tool)
            elif tool in self.online_tools:
                instruction = self.tool_manager.get_online_tool_instruction(tool)
            if not instruction and tool in tool_desc_dict:
                instruction = tool_desc_dict[tool]
            if instruction:
                chunks.append(instruction if isinstance(instruction, str) else json.dumps(instruction, ensure_ascii=False))
            elif tool == SUMMARY_TOOL_NAME:
                chunks.append(SUMMARY_TOOL_INSTRUCTION)
        return "\n".join(chunks)

    def call_tool(self, tool_name: str, params: dict[str, Any], images: list[Image.Image]) -> tuple[dict[str, Any], Image.Image | None]:
        if tool_name not in self.tools:
            return {
                "status": "failed",
                "message": f"Tool {tool_name} is not in the configured full benchmark tool set.",
                "error_code": 404,
                "tool_response_from": tool_name,
            }, None
        resolved = resolve_placeholders(copy.deepcopy(params), images)
        if tool_name in self.local_offline_tools:
            fn = get_tool_generate_fn(tool_name)
            result = fn(resolved, tool_manager=self)
        elif tool_name == "Crop":
            result = crop_image_tool(resolved)
        elif tool_name == SUMMARY_TOOL_NAME:
            result = summarize_the_task_tool(resolved)
        elif tool_name in self.online_tools:
            result = self.tool_manager.call_tool(tool_name, normalize_for_online(resolved))
        elif tool_name == "Point" and tool_name in self.model_fallback_tools:
            result = self.model_point_tool(resolved)
        elif tool_name == "OCR" and tool_name in self.model_fallback_tools:
            result = self.model_ocr_tool(resolved)
        else:
            result = {
                "status": "failed",
                "message": f"Tool {tool_name} is missing. Configure/start the AdaReasoner online tool controller for the complete tool set.",
                "error_code": 404,
                "tool_response_from": tool_name,
            }
        edited = None
        if isinstance(result, dict) and result.get("edited_image"):
            try:
                edited = base64_to_pil(result["edited_image"]).convert("RGB")
            except Exception as exc:
                result = dict(result)
                result["edited_image_decode_error"] = repr(exc)
        return result, edited

    def _call_model_tool(self, prompt: str, image: Image.Image, max_tokens: int = 512) -> str:
        messages = [{"role": "user", "content": content_with_images(prompt, [image])}]
        return call_chat(
            self.model_tool_base_url,
            self.model_tool_model,
            messages,
            max_tokens=max_tokens,
            temperature=0.0,
            timeout=self.model_tool_timeout,
        )

    @staticmethod
    def _json_from_text(text: str) -> Any:
        match = re.search(r"\{.*\}", text or "", flags=re.S)
        if not match:
            return None
        try:
            return json.loads(match.group(0))
        except Exception:
            return None

    def model_point_tool(self, params: dict[str, Any]) -> dict[str, Any]:
        image = params.get("image")
        description = str(params.get("description", "")).strip()
        if not isinstance(image, Image.Image):
            return {"status": "failed", "message": "Point expected image parameter.", "error_code": 1, "tool_response_from": "Point"}
        width, height = image.size
        prompt = (
            "You are the Point tool. Identify one representative pixel point in the image matching the description.\n"
            f"Image size: width={width}, height={height}. Description: {description!r}.\n"
            'Return JSON only in this schema: {"points": [[x, y]], "message": "short explanation"}. '
            "Use absolute integer pixel coordinates."
        )
        try:
            text = self._call_model_tool(prompt, image)
            data = self._json_from_text(text) or {}
            points = data.get("points", [])
            clean_points = []
            for point in points:
                if isinstance(point, (list, tuple)) and len(point) >= 2:
                    x = max(0, min(width - 1, int(float(point[0]))))
                    y = max(0, min(height - 1, int(float(point[1]))))
                    clean_points.append([x, y])
            if not clean_points:
                return {
                    "status": "failed",
                    "message": f"Point model fallback returned no parseable point. Raw output: {text[:500]}",
                    "error_code": 1,
                    "tool_response_from": "Point",
                    "backend": "model_fallback",
                }
            return {
                "status": "success",
                "points": clean_points,
                "message": data.get("message", f"Located {len(clean_points)} point(s)."),
                "error_code": 0,
                "tool_response_from": "Point",
                "backend": "model_fallback",
            }
        except Exception as exc:
            return {"status": "failed", "message": f"Point model fallback failed: {exc}", "error_code": 1, "tool_response_from": "Point", "backend": "model_fallback"}

    def model_ocr_tool(self, params: dict[str, Any]) -> dict[str, Any]:
        image = params.get("image")
        if not isinstance(image, Image.Image):
            return {"status": "failed", "message": "OCR expected image parameter.", "error_code": 1, "tool_response_from": "OCR"}
        width, height = image.size
        prompt = (
            "You are the OCR tool. Read all visible text in the image and localize it when possible.\n"
            f"Image size: width={width}, height={height}.\n"
            'Return JSON only in this schema: {"detections": [{"label": "text", "confidence": 1.0, '
            '"pixel_bbox": {"x_min": 0, "y_min": 0, "x_max": 0, "y_max": 0}}], "raw_text": "all text"}.\n'
            "Use absolute integer pixel coordinates. If localization is uncertain, use the whole image bbox."
        )
        try:
            text = self._call_model_tool(prompt, image, max_tokens=1024)
            data = self._json_from_text(text) or {}
            detections = data.get("detections", [])
            if not isinstance(detections, list):
                detections = []
            clean = []
            for det in detections:
                if not isinstance(det, dict):
                    continue
                label = str(det.get("label", "")).strip()
                bbox = det.get("pixel_bbox", {}) if isinstance(det.get("pixel_bbox"), dict) else {}
                if not label:
                    continue
                x_min = max(0, min(width - 1, int(float(bbox.get("x_min", 0)))))
                y_min = max(0, min(height - 1, int(float(bbox.get("y_min", 0)))))
                x_max = max(x_min + 1, min(width, int(float(bbox.get("x_max", width)))))
                y_max = max(y_min + 1, min(height, int(float(bbox.get("y_max", height)))))
                clean.append({"label": label, "confidence": float(det.get("confidence", 1.0)), "pixel_bbox": {"x_min": x_min, "y_min": y_min, "x_max": x_max, "y_max": y_max}})
            raw_text = str(data.get("raw_text", "")).strip()
            if not clean and raw_text:
                clean = [{"label": raw_text, "confidence": 1.0, "pixel_bbox": {"x_min": 0, "y_min": 0, "x_max": width, "y_max": height}}]
            return {
                "status": "success",
                "detections": clean,
                "raw_text": raw_text,
                "message": f"Detected {len(clean)} text region(s).",
                "error_code": 0,
                "tool_response_from": "OCR",
                "backend": "model_fallback",
            }
        except Exception as exc:
            return {"status": "failed", "message": f"OCR model fallback failed: {exc}", "error_code": 1, "tool_response_from": "OCR", "backend": "model_fallback"}


def content_with_images(text: str, images: list[Image.Image]) -> list[dict[str, Any]]:
    content: list[dict[str, Any]] = [{"type": "text", "text": text}]
    for image in images:
        content.append({"type": "image_url", "image_url": {"url": image_to_data_url(image)}})
    return content


def call_chat(
    base_url: str,
    model: str,
    messages: list[dict[str, Any]],
    max_tokens: int,
    temperature: float,
    timeout: int,
) -> str:
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stop": ["</tool_call>", "</response>"],
    }
    response = requests.post(
        f"{base_url.rstrip('/')}/chat/completions",
        json=payload,
        headers={"Authorization": "Bearer EMPTY"},
        timeout=timeout,
    )
    if response.status_code == 400 and max_tokens > 1:
        last_error = response.text[:1000]
        for fallback_max_tokens in (16384, 8192, 4096, 2048, 1024, 512, 256, 128, 64, 1):
            if fallback_max_tokens >= max_tokens:
                continue
            payload["max_tokens"] = fallback_max_tokens
            retry = requests.post(
                f"{base_url.rstrip('/')}/chat/completions",
                json=payload,
                headers={"Authorization": "Bearer EMPTY"},
                timeout=timeout,
            )
            if retry.status_code < 400:
                response = retry
                break
            last_error = retry.text[:1000]
        else:
            response._content = (response.text + f"\nFallback max_tokens attempts also failed. Last error: {last_error}").encode("utf-8")
    response.raise_for_status()
    data = response.json()
    choice = data["choices"][0]
    content = choice["message"].get("content") or ""
    matched_stop = choice.get("matched_stop")
    if isinstance(content, list):
        parts = []
        for part in content:
            if isinstance(part, dict):
                parts.append(str(part.get("text", part)))
            else:
                parts.append(str(part))
        content_text = "\n".join(parts)
    else:
        content_text = str(content)
    if matched_stop and isinstance(matched_stop, str) and not content_text.rstrip().endswith(matched_stop):
        content_text += matched_stop
    return content_text


def run_item_with_tools(
    item: dict[str, Any],
    runtime: ToolRuntime,
    base_url: str,
    model: str,
    max_rounds: int,
    min_tool_calls: int,
    max_tokens: int,
    temperature: float,
    timeout: int,
    require_visible_reasoning: bool = True,
    max_format_retries: int = 4,
    enable_summary_kl_pruning: bool = False,
    summary_kl_top_logprobs: int = 20,
    summary_kl_prune_threshold: float = 0.2,
    summary_kl_prune_min_tokens: int = 2,
    summary_kl_max_response_chars: int = 12000,
    summary_mode: str = "generic",
    enable_visual_state_pruning: bool = False,
    enable_evidence_only_pruning: bool = False,
    enable_evidence_recheck: bool = False,
    evidence_recheck_on_issue_only: bool = False,
    summary_before_final_only: bool = False,
    task_name: str = "",
) -> dict[str, Any]:
    images = [img.copy().convert("RGB") for img in item["images"]]
    image_names = ", ".join(f"img_{i + 1}" for i in range(len(images)))
    generic_visual_instruction = (
        "\nBefore summarizing or answering, gather at least one concrete visual evidence item with a benchmark tool. "
        "Choose the tool from the evidence need, not from the benchmark name: use OCR for visible text, Crop for local details, "
        "Point for visual grounding, and AStarWithPixelCoordinate for paths when coordinates are known. "
        "The final answer should be compact: only the option, path, number, phrase, or short string needed for scoring."
    )
    question = (
        f"Question:\n{item['text']}\n\n"
        f"Current images: {image_names}.\n"
        "Solve the benchmark item as an agent. Think through the task yourself, use relevant tools when helpful, "
        "and then give the final answer."
        + generic_visual_instruction
    )
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": render_tool_loop_prompt(runtime.instructions())},
        {"role": "user", "content": content_with_images(question, images)},
    ]
    turns: list[dict[str, Any]] = []
    tool_calls = 0
    summary_tool_calls = 0
    format_retries = 0
    format_failures = 0
    final_text = ""
    last_model_text = ""
    summary_required = SUMMARY_TOOL_NAME in runtime.tools
    assistant_steps: list[dict[str, Any]] = []
    prune_events: list[dict[str, Any]] = []
    pruned_step_indices: set[int] = set()
    reasoning_chars_before_prune = 0
    reasoning_chars_pruned = 0
    system_prompt_text = str(messages[0]["content"])
    accumulated_visual_evidence = empty_visual_evidence()
    called_benchmark_tool_names: list[str] = []
    compact_cleanup_attempts = 0
    focus_terms = question_focus_terms(str(item.get("text") or ""))
    target_terms = question_target_terms(str(item.get("text") or ""))
    use_target_hit_gate = target_hit_gate_enabled(str(item.get("text") or ""), target_terms)
    post_summary_benchmark_tool_calls = 0
    evidence_recheck_issues: list[dict[str, Any]] = []
    unresolved_evidence_issue: str | None = None
    unresolved_evidence_tool: str | None = None
    forced_recheck_tool: str | None = None
    blocked_repeated_tool_calls = 0
    seen_tool_signatures: set[str] = set()
    auto_post_summary_local_crops = 0

    def missing_required_visual_tool() -> str | None:
        called = set(called_benchmark_tool_names)
        if not ({"Point", "OCR", "Crop", "AStarWithPixelCoordinate", "DetectBlackArea"} & called):
            return "EVIDENCE"
        return None

    def required_tool_observation(tool_name: str) -> str:
        if tool_name == "EVIDENCE":
            return (
                "Observation: before summary or final answer, gather one concrete visual evidence item using a benchmark tool. "
                "Choose the tool based on what the question requires: OCR for visible text, Crop for local details, Point for grounding, "
                "or AStarWithPixelCoordinate for paths after coordinates are known. Output one valid <tool_call> JSON object now."
            )
        if tool_name == "OCR":
            return (
                "Observation: before summary or final answer, call OCR on the relevant image to capture verbatim text and regions. "
                "Use one valid <tool_call> JSON object now, for example {\"name\":\"OCR\",\"parameters\":{\"image\":\"img_1\"}}."
            )
        if tool_name == "Point":
            return (
                "Observation: before summary or final answer, call a visual grounding benchmark tool such as Point on the relevant image. "
                "Use one valid <tool_call> JSON object now, for example {\"name\":\"Point\",\"parameters\":{\"image\":\"img_1\",\"description\":\"locate the key visual evidence\"}}."
            )
        if tool_name == "Crop":
            return (
                "Observation: before summary or final answer on this fine-grained visual task, crop the local region that contains the key object/detail. "
                "Use one valid <tool_call> JSON object now, for example {\"name\":\"Crop\",\"parameters\":{\"image\":\"img_1\",\"coordinates\":[0,0,256,256]}}. "
                "Choose tighter coordinates if you can infer the relevant region."
            )
        return f"Observation: call {tool_name} before summary or final answer."

    def evidence_recheck_observation(issue: str | None = None, required_tool: str | None = None) -> str:
        target_hint = ", ".join(sorted(focus_terms)[:8]) or "the key object/detail asked about in the question"
        issue_text = f" The previous visual evidence is not reliable: {issue}" if issue else ""
        if required_tool:
            tool_hint = f"You must call {required_tool} now, with new/tighter parameters targeting the requested visual evidence."
        else:
            tool_hint = "Use Point, Crop, or OCR with a description/region explicitly targeting the requested object/detail. If the previous tool hit the wrong object or returned no text, do not repeat the same tool with the same parameters; switch to a tighter Crop or a different target description."
        return (
            "Observation: before the final answer, re-check the visual evidence after the summary. "
            + issue_text
            + f" Target terms: {target_hint}. "
            + tool_hint
            + " Do not answer from unsupported prose; call one valid benchmark tool now."
        )

    def post_summary_required_tool() -> str | None:
        if os.environ.get("BENCHMARK_FORCE_POST_SUMMARY_CROP") == "1" and post_summary_benchmark_tool_calls == 0:
            return "Crop"
        return None

    def estimated_message_chars() -> int:
        total = 0
        for message in messages:
            content = message.get("content")
            if isinstance(content, str):
                total += len(content)
            else:
                total += len(json.dumps(json_safe(content), ensure_ascii=False))
        return total

    def maybe_selective_pressure_prune() -> None:
        if os.environ.get("BENCHMARK_SELECTIVE_PRESSURE_FALLBACK") != "1":
            return
        char_threshold = int(os.environ.get("BENCHMARK_SELECTIVE_PRESSURE_CHARS", "90000"))
        repeated_threshold = int(os.environ.get("BENCHMARK_SELECTIVE_PRESSURE_REPEATS", "3"))
        reason = None
        if estimated_message_chars() > char_threshold:
            reason = "context_pressure"
        elif blocked_repeated_tool_calls >= repeated_threshold:
            reason = "repeated_weak_tool_loop"
        if not reason:
            return
        pressure_indices: list[int] = []
        for step in assistant_steps:
            step_index = int(step["step_index"])
            if step.get("pruned") or not step.get("reasoning"):
                continue
            pressure_indices.append(step_index)
        pruned_indices = [
            step_index
            for step_index in pressure_indices
            if prune_step_reasoning(
                step_index,
                "selective_pressure_pruned",
                allow_empty_action=True,
                keep_structured_evidence=True,
            )
        ]
        if pruned_indices:
            prune_events.append(
                {
                    "status": "selective_pressure_fallback",
                    "reason": reason,
                    "prune_indices": pruned_indices,
                    "estimated_message_chars": estimated_message_chars(),
                    "blocked_repeated_tool_calls": blocked_repeated_tool_calls,
                }
            )

    def add_assistant_step(message_index: int, turn_round: Any, model_text: str, reasoning: str | None) -> None:
        nonlocal reasoning_chars_before_prune
        step = {
            "step_index": len(assistant_steps),
            "message_index": message_index,
            "turn_round": turn_round,
            "model_text": model_text,
            "reasoning": reasoning or "",
            "action_block": extract_action_block(model_text),
            "pruned": False,
        }
        reasoning_chars_before_prune += len(step["reasoning"])
        assistant_steps.append(step)

    def prune_step_reasoning(
        step_index: int,
        marker_key: str | None = None,
        allow_empty_action: bool = False,
        keep_visual_anchors: bool = False,
        keep_structured_evidence: bool = False,
    ) -> bool:
        nonlocal reasoning_chars_pruned
        if step_index in pruned_step_indices:
            return False
        step = assistant_steps[step_index]
        action_block = str(step.get("action_block") or "").strip()
        prune_text = reasoning_prose_without_action(str(step.get("reasoning") or ""), action_block)
        anchor_text = (
            extract_visual_anchor_text(
                prune_text,
                strict=os.environ.get("BENCHMARK_KEEP_VISUAL_ANCHORS_STRICT") == "1",
            )
            if keep_visual_anchors
            else ""
        )
        evidence_text = extract_structured_visual_evidence_text(prune_text) if keep_structured_evidence else ""
        if not action_block and not anchor_text and not evidence_text and not allow_empty_action:
            return False
        replacement_parts = [part for part in (evidence_text, anchor_text, action_block) if part]
        replacement = "\n\n".join(replacement_parts) or "[unsupported assistant reasoning pruned; use retained tool observations and visual evidence]"
        message_index = int(step["message_index"])
        messages[message_index]["content"] = replacement
        step["pruned"] = True
        pruned_step_indices.add(step_index)
        retained_text_len = len(anchor_text) + len(evidence_text)
        reasoning_chars_pruned += max(0, len(str(step.get("reasoning") or "")) - retained_text_len)
        for turn in turns:
            if turn.get("_assistant_step_index") == step_index:
                turn["reasoning_pruned_from_context"] = True
                turn["pruned_context_content"] = replacement
                if anchor_text:
                    turn["retained_visual_anchor_text"] = anchor_text
                if evidence_text:
                    turn["retained_structured_visual_evidence_text"] = evidence_text
                if marker_key:
                    turn[marker_key] = True
                break
        return True

    def maybe_prune_after_summary(summary_result: dict[str, Any], current_step_index: int | None) -> None:
        if enable_evidence_only_pruning:
            prune_all_prose = os.environ.get("BENCHMARK_PRUNE_ALL_PROSE") == "1"
            keep_visual_anchors = os.environ.get("BENCHMARK_KEEP_VISUAL_ANCHORS") == "1"
            evidence_only_indices: list[int] = []
            for step in assistant_steps:
                step_index = int(step["step_index"])
                if step.get("pruned") or not step.get("reasoning"):
                    continue
                if current_step_index is not None and step_index > current_step_index:
                    continue
                if (not prune_all_prose) and current_step_index is not None and current_step_index - step_index <= 1:
                    continue
                prune_text = reasoning_prose_without_action(str(step.get("reasoning") or ""), str(step.get("action_block") or ""))
                if prune_all_prose or lacks_tool_grounded_visual_evidence(prune_text):
                    evidence_only_indices.append(step_index)
            pruned_indices = [
                step_index
                for step_index in evidence_only_indices
                if prune_step_reasoning(
                    step_index,
                    "evidence_only_pruned",
                    allow_empty_action=True,
                    keep_visual_anchors=keep_visual_anchors,
                )
            ]
            if pruned_indices:
                prune_events.append(
                    {
                        "status": "evidence_only_rule",
                        "current_step_index": current_step_index,
                        "prune_indices": pruned_indices,
                        "rule": (
                            "after summary, remove assistant prose but retain short visual anchors; preserve action blocks/tool calls"
                            if prune_all_prose and keep_visual_anchors
                            else "after summary, remove all assistant prose reasoning; preserve action blocks/tool calls"
                            if prune_all_prose
                            else "after summary, remove assistant reasoning without tool-grounded visual evidence; preserve action blocks/tool calls"
                        ),
                    }
                )
        if enable_visual_state_pruning:
            visual_prune_indices: list[int] = []
            for step in assistant_steps:
                step_index = int(step["step_index"])
                if step.get("pruned") or not step.get("reasoning"):
                    continue
                if current_step_index is not None and step_index > current_step_index:
                    continue
                if current_step_index is not None and current_step_index - step_index <= 1:
                    continue
                prune_text = reasoning_prose_without_action(str(step.get("reasoning") or ""), str(step.get("action_block") or ""))
                if looks_redundant_reasoning(prune_text):
                    visual_prune_indices.append(step_index)
            pruned_indices = [
                step_index
                for step_index in visual_prune_indices
                if prune_step_reasoning(step_index, "visual_state_pruned")
            ]
            if pruned_indices:
                prune_events.append(
                    {
                        "status": "visual_state_rule",
                        "current_step_index": current_step_index,
                        "prune_indices": pruned_indices,
                        "rule": "prune redundant non-visual natural-language reasoning only; preserve action blocks/tool calls",
                    }
                )
        if not enable_summary_kl_pruning:
            return
        summary_text = str(summary_result.get("message") or json.dumps(summary_result.get("summary", {}), ensure_ascii=False)).strip()
        candidates = [
            step
            for step in assistant_steps
            if not step.get("pruned")
            and step.get("reasoning")
            and (current_step_index is None or int(step["step_index"]) <= current_step_index)
        ]
        if not summary_text or not candidates:
            return
        try:
            kl_result = log_summarization_kl(
                base_url=base_url,
                model=model,
                system_prompt=system_prompt_text,
                summary_text=summary_text,
                segments=candidates,
                top_logprobs=summary_kl_top_logprobs,
                timeout=timeout,
                prune_threshold=summary_kl_prune_threshold,
                min_high_tokens=summary_kl_prune_min_tokens,
                max_response_chars=summary_kl_max_response_chars,
            )
        except Exception as exc:
            prune_events.append({"status": "error", "error": repr(exc), "current_step_index": current_step_index})
            return
        keep_kl_structured_evidence = os.environ.get("BENCHMARK_KL_PRUNE_V3_STRUCTURED") == "1"
        for step_index in kl_result.get("prune_indices", []):
            prune_step_reasoning(
                step_index,
                "summary_kl_pruned",
                allow_empty_action=True,
                keep_structured_evidence=keep_kl_structured_evidence,
            )
        prune_events.append(
            {
                "status": kl_result.get("status"),
                "current_step_index": current_step_index,
                "summary_chars": len(summary_text),
                "prune_indices": kl_result.get("prune_indices", []),
                "segments": kl_result.get("segments", []),
                "raw_token_count": kl_result.get("raw_token_count", 0),
                "raw_rkl_min": kl_result.get("raw_rkl_min"),
                "raw_rkl_max": kl_result.get("raw_rkl_max"),
                "truncated": kl_result.get("truncated", False),
                "params": {
                    "top_logprobs": summary_kl_top_logprobs,
                    "prune_threshold": summary_kl_prune_threshold,
                    "min_high_tokens": summary_kl_prune_min_tokens,
                    "max_response_chars": summary_kl_max_response_chars,
                    "structured_evidence_v3": keep_kl_structured_evidence,
                },
            }
        )

    for round_idx in range(1, max_rounds + 1):
        maybe_selective_pressure_prune()
        model_text = call_chat(base_url, model, messages, max_tokens, temperature, timeout)
        last_model_text = model_text
        messages.append({"role": "assistant", "content": model_text})
        assistant_message_index = len(messages) - 1
        reasoning, reasoning_source = extract_reasoning(model_text)
        add_assistant_step(assistant_message_index, round_idx, model_text, reasoning)
        current_step_index = len(assistant_steps) - 1
        response_text = parse_tag(model_text, "response")
        tool_call = parse_tool_call(model_text)
        if require_visible_reasoning and reasoning_source != "model_generated_tag":
            format_retries += 1

        required_tool = missing_required_visual_tool()
        if response_text is not None and tool_call is None and (tool_calls < min_tool_calls or required_tool):
            observation = (
                "Observation: no benchmark tool has been called yet. Continue as the same agent. You must call at least one "
                "useful benchmark tool before any summary or final answer. Choose Point, OCR, Crop, AStarWithPixelCoordinate, "
                f"or another relevant tool for the current task. Current images: {', '.join(f'img_{i + 1}' for i in range(len(images)))}."
                if not required_tool
                else required_tool_observation(required_tool)
            )
            messages.append({"role": "user", "content": observation})
            turns.append({"round": round_idx, "_assistant_step_index": current_step_index, "model": model_text, "reasoning": reasoning, "reasoning_source": reasoning_source, "observation": observation})
            continue

        if response_text is not None and tool_call is None and summary_required and summary_tool_calls == 0:
            observation = summary_tool_call_instruction(
                "Observation: before the final response, call summarize_the_task once to summarize your current reasoning, "
                "completed steps, current task state, key observations, and next decision. This summary tool does not count "
                "as a benchmark tool call.",
                summary_mode=summary_mode,
            )
            messages.append({"role": "user", "content": observation})
            turns.append({"round": round_idx, "_assistant_step_index": current_step_index, "model": model_text, "reasoning": reasoning, "reasoning_source": reasoning_source, "observation": observation})
            continue

        if (
            response_text is not None
            and tool_call is None
            and enable_evidence_recheck
            and enable_evidence_only_pruning
            and summary_tool_calls > 0
            and (
                unresolved_evidence_issue
                or forced_recheck_tool
                or ((not evidence_recheck_on_issue_only) and post_summary_benchmark_tool_calls == 0)
            )
            and round_idx < max_rounds
        ):
            required_post_summary_tool = post_summary_required_tool()
            observation = evidence_recheck_observation(
                unresolved_evidence_issue,
                required_post_summary_tool or forced_recheck_tool,
            )
            messages.append({"role": "user", "content": observation})
            turns.append(
                {
                    "round": round_idx,
                    "_assistant_step_index": current_step_index,
                    "model": model_text,
                    "reasoning": reasoning,
                    "reasoning_source": reasoning_source,
                    "observation": observation,
                    "format_error": "evidence_recheck_required_before_final",
                    "unresolved_evidence_issue": unresolved_evidence_issue,
                    "forced_recheck_tool": required_post_summary_tool or forced_recheck_tool,
                }
            )
            continue

        if response_text is not None and tool_call is None and (tool_calls >= min_tool_calls or round_idx == max_rounds):
            if (
                summary_tool_calls > 0
                and compact_cleanup_attempts < 2
                and final_answer_needs_evidence_revision(response_text, item.get("text"))
                and round_idx < max_rounds
            ):
                compact_cleanup_attempts += 1
                observation = (
                    "Observation: the proposed final answer is not sufficiently supported by retained visual/tool evidence. "
                    "Revise using only the current image, retained tool observations, and structured visual-state summary. "
                    "If the question lists answer choices, output the single closest supported option letter. "
                    "If it asks for text or a number, copy the exact short text/number supported by OCR or visual evidence. "
                    "Do not answer unknown/none/unable unless the task explicitly permits that as an answer. "
                    "Return one compact <response>...</response> block."
                )
                messages.append({"role": "user", "content": observation})
                turns.append(
                    {
                        "round": round_idx,
                        "_assistant_step_index": current_step_index,
                        "model": model_text,
                        "reasoning": reasoning,
                        "reasoning_source": reasoning_source,
                        "observation": observation,
                        "format_error": "final_answer_evidence_revision_required",
                    }
                )
                continue
            if (
                summary_tool_calls > 0
                and compact_cleanup_attempts < 2
                and needs_compact_answer_cleanup(response_text)
                and round_idx < max_rounds
            ):
                compact_cleanup_attempts += 1
                observation = (
                    "Observation: compact the final answer for scoring. Output one response block containing only the answer token/string, "
                    "option, coordinate/path, number, or short phrase required by the task. Do not include explanation, tool names, unsupported prose, "
                    "nested response tags, or a full sentence."
                )
                messages.append({"role": "user", "content": observation})
                turns.append(
                    {
                        "round": round_idx,
                        "_assistant_step_index": current_step_index,
                        "model": model_text,
                        "reasoning": reasoning,
                        "reasoning_source": reasoning_source,
                        "observation": observation,
                        "format_error": "compact_answer_cleanup_required",
                    }
                )
                continue
            final_text = response_text
            turns.append({"round": round_idx, "_assistant_step_index": current_step_index, "model": model_text, "reasoning": reasoning, "reasoning_source": reasoning_source, "final": response_text})
            break

        if tool_call is None:
            format_retries += 1
            observation = (
                "Observation: I could not parse a tool call or final response from your last message. Continue naturally as the agent, "
                "using one valid JSON object inside <tool_call>...</tool_call> if you need a tool, or <response>...</response> if you are done."
            )
            messages.append({"role": "user", "content": observation})
            turns.append({"round": round_idx, "_assistant_step_index": current_step_index, "model": model_text, "reasoning": reasoning, "reasoning_source": reasoning_source, "format_error": "missing_action", "observation": observation})
            continue

        name = str(tool_call.get("name", ""))
        params = tool_call.get("parameters", {})
        if not isinstance(params, dict):
            params = {}
        tool_signature = canonical_tool_signature(name, params)
        if name == SUMMARY_TOOL_NAME and summary_mode == "visual_state":
            params = dict(params)
            params["visual_evidence"] = merge_visual_evidence(accumulated_visual_evidence, params.get("visual_evidence", {}))
            key_observations = params.get("key_observations", [])
            if not isinstance(key_observations, list):
                key_observations = [short_text(key_observations)]
            key_observations.append("Preserved structured visual evidence from prior tool observations.")
            params["key_observations"] = key_observations
        required_tool = missing_required_visual_tool()
        if name == SUMMARY_TOOL_NAME and (tool_calls < min_tool_calls or required_tool):
            observation = (
                "Observation: summarize_the_task is memory only and should be called after at least one benchmark tool. "
                "First call one useful benchmark tool to gather visual evidence, then summarize the visual state."
                if not required_tool
                else required_tool_observation(required_tool)
            )
            messages.append({"role": "user", "content": observation})
            turns.append(
                {
                    "round": round_idx,
                    "_assistant_step_index": current_step_index,
                    "model": model_text,
                    "reasoning": reasoning,
                    "reasoning_source": reasoning_source,
                    "tool_call": {"name": name, "parameters": tool_call.get("parameters", {})},
                    "format_error": "summary_before_benchmark_tool",
                    "observation": observation,
                    "counts_as_benchmark_tool_call": False,
                }
            )
            continue
        if (not summary_before_final_only) and summary_required and summary_tool_calls == 0 and tool_calls >= 1 and name != SUMMARY_TOOL_NAME:
            observation = summary_tool_call_instruction(
                "Observation: summarize_the_task must be called now before any further benchmark tool calls or final answer. "
                "Do not repeat the previous benchmark tool call yet.",
                summary_mode=summary_mode,
            )
            messages.append({"role": "user", "content": observation})
            turns.append(
                {
                    "round": round_idx,
                    "_assistant_step_index": current_step_index,
                    "model": model_text,
                    "reasoning": reasoning,
                    "reasoning_source": reasoning_source,
                    "tool_call": {"name": name, "parameters": tool_call.get("parameters", {})},
                    "format_error": "summary_required_before_more_tools",
                    "observation": observation,
                    "counts_as_benchmark_tool_call": False,
                }
            )
            continue
        if (
            enable_evidence_recheck
            and enable_evidence_only_pruning
            and summary_tool_calls > 0
            and (forced_recheck_tool or post_summary_required_tool())
            and name != (post_summary_required_tool() or forced_recheck_tool)
            and name != SUMMARY_TOOL_NAME
        ):
            blocked_repeated_tool_calls += 1
            required_recheck_tool = post_summary_required_tool() or forced_recheck_tool
            observation = evidence_recheck_observation(
                f"{unresolved_evidence_issue or 'A structured visual re-check is still required.'} The requested re-check tool was {required_recheck_tool}, but the model tried {name}.",
                required_recheck_tool,
            )
            messages.append({"role": "user", "content": observation})
            turns.append(
                {
                    "round": round_idx,
                    "_assistant_step_index": current_step_index,
                    "model": model_text,
                    "reasoning": reasoning,
                    "reasoning_source": reasoning_source,
                    "tool_call": {"name": name, "parameters": tool_call.get("parameters", {})},
                    "format_error": "forced_evidence_recheck_tool_required",
                    "observation": observation,
                    "forced_recheck_tool": required_recheck_tool,
                    "counts_as_benchmark_tool_call": False,
                }
            )
            continue
        if (
            enable_evidence_recheck
            and enable_evidence_only_pruning
            and summary_tool_calls > 0
            and unresolved_evidence_issue
            and name != SUMMARY_TOOL_NAME
            and tool_signature in seen_tool_signatures
        ):
            blocked_repeated_tool_calls += 1
            required_tool = forced_recheck_tool or forced_recheck_tool_for_issue(unresolved_evidence_issue, unresolved_evidence_tool)
            observation = evidence_recheck_observation(
                f"{unresolved_evidence_issue} Do not repeat the same failed tool call parameters.",
                required_tool,
            )
            messages.append({"role": "user", "content": observation})
            turns.append(
                {
                    "round": round_idx,
                    "_assistant_step_index": current_step_index,
                    "model": model_text,
                    "reasoning": reasoning,
                    "reasoning_source": reasoning_source,
                    "tool_call": {"name": name, "parameters": tool_call.get("parameters", {})},
                    "format_error": "repeated_weak_evidence_tool_call",
                    "observation": observation,
                    "forced_recheck_tool": required_tool,
                    "counts_as_benchmark_tool_call": False,
                }
            )
            forced_recheck_tool = required_tool
            continue
        result, edited = runtime.call_tool(name, params, images)
        is_summary_tool = name == SUMMARY_TOOL_NAME
        if is_summary_tool:
            summary_tool_calls += 1
        else:
            tool_calls += 1
            called_benchmark_tool_names.append(name)
        new_images: list[Image.Image] = []
        if edited is not None:
            images.append(edited)
            new_images.append(edited)
        new_image_id = f"img_{len(images)}" if edited is not None else None
        compact = compact_tool_result(result if isinstance(result, dict) else {"result": result})
        if new_image_id:
            compact["new_image_id"] = new_image_id
        if is_summary_tool:
            maybe_prune_after_summary(compact, current_step_index)
            if os.environ.get("BENCHMARK_AUTO_POST_SUMMARY_QUADRANT_CROPS") == "1" and auto_post_summary_local_crops == 0 and images:
                grid_splits = int(os.environ.get("BENCHMARK_AUTO_POST_SUMMARY_GRID_CROPS", "2"))
                crop_records: list[dict[str, Any]] = []
                for label, crop, coords in grid_crops(images[0], grid_splits):
                    images.append(crop)
                    new_images.append(crop)
                    image_id = f"img_{len(images)}"
                    crop_records.append({"image_id": image_id, "region": label, "coordinates": coords})
                    accumulated_visual_evidence["crop_ids"].append(f"{image_id} = automatic {label} local crop {coords} from img_1")
                auto_post_summary_local_crops += len(crop_records)
                if crop_records:
                    compact["automatic_post_summary_local_crops"] = crop_records
                    post_summary_benchmark_tool_calls += 1
        else:
            seen_tool_signatures.add(tool_signature)
            if summary_tool_calls > 0:
                post_summary_benchmark_tool_calls += 1
            result_dict = result if isinstance(result, dict) else {"result": result}
            issue = tool_observation_issue(name, params, result_dict, focus_terms)
            if use_target_hit_gate and not issue:
                issue = target_hit_gate_issue(name, params, result_dict, target_terms)
            if enable_evidence_recheck and issue:
                unresolved_evidence_issue = issue
                unresolved_evidence_tool = name
                forced_recheck_tool = forced_recheck_tool_for_issue(issue, name)
                evidence_recheck_issues.append(
                    {
                        "round": round_idx,
                        "tool": name,
                        "parameters": json_safe(params),
                        "issue": issue,
                        "forced_recheck_tool": forced_recheck_tool,
                        "target_hit_gate": use_target_hit_gate,
                        "target_terms": sorted(target_terms),
                    }
                )
            elif enable_evidence_recheck and summary_tool_calls > 0:
                unresolved_evidence_issue = None
                unresolved_evidence_tool = None
                forced_recheck_tool = None
            accumulated_visual_evidence = merge_visual_evidence(
                accumulated_visual_evidence,
                extract_visual_evidence_from_tool(name, params, result if isinstance(result, dict) else {"result": result}, new_image_id),
            )

        observation = (
            "Observation from tool call:\n"
            + json.dumps(compact, ensure_ascii=False)
            + "\n"
            + f"Current images: {', '.join(f'img_{i + 1}' for i in range(len(images)))}.\n"
            + (
                "Continue as the same agent. Use this summary to decide the next useful benchmark tool call or final response."
                if is_summary_tool
                else "Continue as the same agent. Use this observation in your own reasoning, then either call another useful tool or give the final response."
            )
        )
        if summary_required and summary_tool_calls == 0 and not is_summary_tool:
            observation += (
                " You have not called summarize_the_task yet; decide when it would help, and call it at least once before the final response."
            )
        messages.append({"role": "user", "content": content_with_images(observation, new_images) if new_images else observation})
        turns.append(
            {
                "round": round_idx,
                "_assistant_step_index": current_step_index,
                "model": model_text,
                "reasoning": reasoning,
                "reasoning_source": reasoning_source,
                "tool_call": {"name": name, "parameters": tool_call.get("parameters", {})},
                "tool_result": compact,
                "counts_as_benchmark_tool_call": not is_summary_tool,
            }
        )
    else:
        final_text = parse_tag(last_model_text, "response") or last_model_text

    if not final_text:
        final_text = parse_tag(last_model_text, "response") or last_model_text

    if summary_required and summary_tool_calls == 0 and tool_calls == 0:
        evidence_instruction = required_tool_observation("EVIDENCE")
        for evidence_attempt in range(1, max_format_retries + 3):
            messages.append({"role": "user", "content": evidence_instruction})
            model_text = call_chat(base_url, model, messages, max_tokens, temperature, timeout)
            messages.append({"role": "assistant", "content": model_text})
            assistant_message_index = len(messages) - 1
            reasoning, reasoning_source = extract_reasoning(model_text)
            add_assistant_step(assistant_message_index, f"evidence_{evidence_attempt}", model_text, reasoning)
            current_step_index = len(assistant_steps) - 1
            tool_call = parse_tool_call(model_text)
            if not tool_call or str(tool_call.get("name", "")) == SUMMARY_TOOL_NAME:
                format_retries += 1
                turns.append(
                    {
                        "round": f"evidence_{evidence_attempt}",
                        "_assistant_step_index": current_step_index,
                        "model": model_text,
                        "reasoning": reasoning,
                        "reasoning_source": reasoning_source,
                        "format_error": "evidence_tool_recovery_failed",
                        "observation": evidence_instruction,
                    }
                )
                evidence_instruction = (
                    "Observation: a benchmark visual evidence tool is still required before summary or final answer. "
                    "Do not summarize and do not answer. Output exactly one benchmark tool call now, such as Point, OCR, Crop, "
                    "AStarWithPixelCoordinate, DetectBlackArea, Draw2DPath, or InsertImage."
                )
                continue
            name = str(tool_call.get("name", ""))
            params = tool_call.get("parameters", {})
            if not isinstance(params, dict):
                params = {}
            result, edited = runtime.call_tool(name, params, images)
            tool_calls += 1
            called_benchmark_tool_names.append(name)
            new_images: list[Image.Image] = []
            if edited is not None:
                images.append(edited)
                new_images.append(edited)
            new_image_id = f"img_{len(images)}" if edited is not None else None
            compact = compact_tool_result(result if isinstance(result, dict) else {"result": result})
            if new_image_id:
                compact["new_image_id"] = new_image_id
            accumulated_visual_evidence = merge_visual_evidence(
                accumulated_visual_evidence,
                extract_visual_evidence_from_tool(name, params, result if isinstance(result, dict) else {"result": result}, new_image_id),
            )
            observation = (
                "Observation from tool call:\n"
                + json.dumps(compact, ensure_ascii=False)
                + "\n"
                + f"Current images: {', '.join(f'img_{i + 1}' for i in range(len(images)))}.\n"
                + "Continue as the same agent. Use this visual evidence, then call summarize_the_task before the final response."
            )
            messages.append({"role": "user", "content": content_with_images(observation, new_images) if new_images else observation})
            turns.append(
                {
                    "round": f"evidence_{evidence_attempt}",
                    "_assistant_step_index": current_step_index,
                    "model": model_text,
                    "reasoning": reasoning,
                    "reasoning_source": reasoning_source,
                    "tool_call": {"name": name, "parameters": tool_call.get("parameters", {})},
                    "tool_result": compact,
                    "counts_as_benchmark_tool_call": True,
                    "recovered_visual_evidence_tool": True,
                }
            )
            break
        if tool_calls == 0:
            format_failures += 1
            turns.append(
                {
                    "round": "evidence_recovery",
                    "model": "",
                    "reasoning": None,
                    "reasoning_source": "missing",
                    "format_error": "no_visual_evidence_tool_after_retries",
                    "final": final_text,
                }
            )

    if summary_required and summary_tool_calls == 0 and tool_calls > 0:
        summary_instruction = summary_tool_call_instruction(
            "Before any final answer, call summarize_the_task now. This is required even if earlier tool-call formatting failed.",
            summary_mode=summary_mode,
        )
        max_summary_attempts = max(max_format_retries + 3, 6)
        for summary_attempt in range(1, max_summary_attempts + 1):
            messages.append({"role": "user", "content": summary_instruction})
            try:
                model_text = call_chat(base_url, model, messages, max_tokens, temperature, timeout)
            except requests.HTTPError as exc:
                body = exc.response.text if exc.response is not None else ""
                if "context length" not in body and "Requested token count exceeds" not in body:
                    raise
                format_failures += 1
                recovered_summary = "\n\n".join(
                    str(step.get("reasoning") or "").strip()
                    for step in assistant_steps
                    if str(step.get("reasoning") or "").strip()
                ) or last_model_text or "Context was too long for an additional model-generated summary call."
                params = {
                    "reasoning_so_far": recovered_summary[-2000:],
                    "completed_steps": ["Recovered summary locally because the model summary prompt exceeded the 32k context window."],
                    "current_state": "The conversation history became too long for another summary-generation turn; preserve tool/action history and prune covered reasoning.",
                    "visual_evidence": accumulated_visual_evidence if summary_mode == "visual_state" else {},
                    "key_observations": [recovered_summary[-500:]],
                    "uncertainties": ["Recovered locally; verify final answer against preserved tool observations."],
                    "next_decision": "Proceed to the final answer using retained tool calls, tool observations, and the compact summary.",
                }
                result, _ = runtime.call_tool(SUMMARY_TOOL_NAME, params, images)
                summary_tool_calls += 1
                compact = compact_tool_result(result if isinstance(result, dict) else {"result": result})
                compact["recovered_from_context_overflow"] = True
                maybe_prune_after_summary(compact, None)
                turns.append(
                    {
                        "round": f"summary_{summary_attempt}",
                        "model": "",
                        "reasoning": recovered_summary[-2000:],
                        "reasoning_source": "context_overflow_recovery",
                        "format_error": "summary_context_overflow",
                        "tool_call": {"name": SUMMARY_TOOL_NAME, "parameters": params},
                        "tool_result": compact,
                        "counts_as_benchmark_tool_call": False,
                        "recovered_from_context_overflow": True,
                    }
                )
                final_text = ""
                break
            messages.append({"role": "assistant", "content": model_text})
            assistant_message_index = len(messages) - 1
            reasoning, reasoning_source = extract_reasoning(model_text)
            add_assistant_step(assistant_message_index, f"summary_{summary_attempt}", model_text, reasoning)
            current_step_index = len(assistant_steps) - 1
            tool_call = parse_tool_call(model_text)
            if tool_call and str(tool_call.get("name", "")) == SUMMARY_TOOL_NAME:
                params = tool_call.get("parameters", {})
                if not isinstance(params, dict):
                    params = {}
                if summary_mode == "visual_state":
                    params = dict(params)
                    params["visual_evidence"] = merge_visual_evidence(accumulated_visual_evidence, params.get("visual_evidence", {}))
                result, _ = runtime.call_tool(SUMMARY_TOOL_NAME, params, images)
                summary_tool_calls += 1
                compact = compact_tool_result(result if isinstance(result, dict) else {"result": result})
                maybe_prune_after_summary(compact, current_step_index)
                observation = (
                    "Observation from tool call:\n"
                    + json.dumps(compact, ensure_ascii=False)
                    + "\n"
                    + f"Current images: {', '.join(f'img_{i + 1}' for i in range(len(images)))}.\n"
                    + "Use this summary to give the final response."
                )
                messages.append({"role": "user", "content": observation})
                turns.append(
                    {
                        "round": f"summary_{summary_attempt}",
                        "_assistant_step_index": current_step_index,
                        "model": model_text,
                        "reasoning": reasoning,
                        "reasoning_source": reasoning_source,
                        "tool_call": {"name": SUMMARY_TOOL_NAME, "parameters": params},
                        "tool_result": compact,
                        "counts_as_benchmark_tool_call": False,
                    }
                )
                final_text = ""
                break
            format_retries += 1
            if summary_attempt >= max_summary_attempts:
                format_failures += 1
                recovered_summary = reasoning or model_text or "Model did not produce a parseable summarize_the_task tool call."
                params = {
                    "reasoning_so_far": recovered_summary,
                    "completed_steps": ["Model summary tool-call formatting failed after repeated requests."],
                    "current_state": "Recovered a task summary from the model's own prose so the conversation has a summary state.",
                    "visual_evidence": accumulated_visual_evidence if summary_mode == "visual_state" else {},
                    "key_observations": [recovered_summary[:500]],
                    "uncertainties": ["Recovered from model prose; visual evidence may be incomplete."],
                    "next_decision": "Proceed to final answer using the available reasoning and observations.",
                }
                result, _ = runtime.call_tool(SUMMARY_TOOL_NAME, params, images)
                summary_tool_calls += 1
                compact = compact_tool_result(result if isinstance(result, dict) else {"result": result})
                compact["recovered_from_model_prose"] = True
                maybe_prune_after_summary(compact, current_step_index)
                turns.append(
                    {
                        "round": f"summary_{summary_attempt}",
                        "_assistant_step_index": current_step_index,
                        "model": model_text,
                        "reasoning": reasoning,
                        "reasoning_source": reasoning_source,
                        "format_error": "summary_format_after_retries",
                        "tool_call": {"name": SUMMARY_TOOL_NAME, "parameters": params},
                        "tool_result": compact,
                        "counts_as_benchmark_tool_call": False,
                        "recovered_from_model_prose": True,
                    }
                )
                final_text = ""
                break
            summary_instruction = summary_tool_call_instruction(
                "Observation: that was not a valid summarize_the_task call. You must emit one valid summarize_the_task tool call now.",
                summary_mode=summary_mode,
            )

    if tool_calls > 0 and ("<tool_call>" in final_text or parse_tag(final_text, "response") is None):
        final_instruction = (
            "No more tool calls are allowed. "
            + (
                "Base the answer only on the current image, retained tool observations, and structured visual evidence; "
                "ignore unsupported prior prose that was not grounded in a tool observation. "
                if enable_evidence_only_pruning
                else "Based on your own reasoning and the observations above, "
            )
            + "give the final answer now. Put only the compact answer token/string, option, coordinate/path, number, or short phrase inside "
            "<response>...</response>. Do not output <tool_call> and do not include explanation."
        )
        for final_attempt in range(1, max_format_retries + 2):
            messages.append({"role": "user", "content": final_instruction})
            try:
                model_text = call_chat(base_url, model, messages, max_tokens, temperature, timeout)
            except requests.HTTPError as exc:
                body = exc.response.text if exc.response is not None else ""
                if "context length" not in body and "Requested token count exceeds" not in body:
                    raise
                format_failures += 1
                final_text = parse_tag(last_model_text, "response") or last_model_text
                turns.append(
                    {
                        "round": f"final_{final_attempt}",
                        "model": "",
                        "reasoning": None,
                        "reasoning_source": "context_overflow_recovery",
                        "format_error": "final_context_overflow",
                        "final": final_text,
                        "recovered_from_context_overflow": True,
                    }
                )
                break
            messages.append({"role": "assistant", "content": model_text})
            assistant_message_index = len(messages) - 1
            reasoning, reasoning_source = extract_reasoning(model_text)
            add_assistant_step(assistant_message_index, f"final_{final_attempt}", model_text, reasoning)
            current_step_index = len(assistant_steps) - 1
            response_text = parse_tag(model_text, "response")
            final_text = response_text or model_text
            if reasoning and response_text is not None and "<tool_call>" not in model_text:
                turns.append(
                    {
                        "round": f"final_{final_attempt}",
                        "_assistant_step_index": current_step_index,
                        "model": model_text,
                        "reasoning": reasoning,
                        "reasoning_source": reasoning_source,
                        "final": final_text,
                    }
                )
                break
            format_retries += 1
            if final_attempt > max_format_retries:
                format_failures += 1
                turns.append(
                    {
                        "round": f"final_{final_attempt}",
                        "_assistant_step_index": current_step_index,
                        "model": model_text,
                        "reasoning": reasoning,
                        "reasoning_source": reasoning_source,
                        "format_error": "final_format_after_retries",
                        "final": final_text,
                    }
                )
                break
            final_instruction = (
                "Observation: that was not a valid final response. Continue as the same agent and give the final answer only: "
                + (
                    "use only the current image, retained tool observations, and structured visual evidence; "
                    "ignore unsupported prior prose. "
                    if enable_evidence_only_pruning
                    else ""
                )
                + "one response block containing only the compact actual answer. Do not output <tool_call>, explanation, or nested response tags."
            )

    return {
        "prediction": sanitize_final_answer(final_text),
        "raw_prediction": final_text,
        "turns": turns,
        "tool_calls": tool_calls,
        "summary_tool_calls": summary_tool_calls,
        "image_count": len(images),
        "format_retries": format_retries,
        "format_failures": format_failures,
        "summary_kl_pruning_enabled": enable_summary_kl_pruning,
        "summary_kl_prune_events": prune_events,
        "summary_kl_pruned_steps": sorted(pruned_step_indices),
        "summary_kl_pruned_reasoning_chars": reasoning_chars_pruned,
        "summary_kl_pruned_reasoning_tokens_est": estimate_text_tokens("x" * reasoning_chars_pruned) if reasoning_chars_pruned else 0,
        "reasoning_chars_before_prune": reasoning_chars_before_prune,
        "reasoning_tokens_before_prune_est": estimate_text_tokens("x" * reasoning_chars_before_prune) if reasoning_chars_before_prune else 0,
        "summary_mode": summary_mode,
        "summary_before_final_only": summary_before_final_only,
        "visual_state_pruning_enabled": enable_visual_state_pruning,
        "evidence_only_pruning_enabled": enable_evidence_only_pruning,
        "evidence_recheck_enabled": enable_evidence_recheck,
        "evidence_recheck_on_issue_only": evidence_recheck_on_issue_only,
        "post_summary_benchmark_tool_calls": post_summary_benchmark_tool_calls,
        "evidence_recheck_issues": evidence_recheck_issues,
        "unresolved_evidence_issue": unresolved_evidence_issue,
        "forced_recheck_tool": forced_recheck_tool,
        "blocked_repeated_tool_calls": blocked_repeated_tool_calls,
        "auto_post_summary_local_crops": auto_post_summary_local_crops,
        "target_hit_gate_enabled": use_target_hit_gate,
        "target_terms": sorted(target_terms),
        "visual_evidence": accumulated_visual_evidence,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", default="vspo,vsp,jigsaw_coco,jigsaw_blink,web_guichat,webquest,vstar,hrbench")
    parser.add_argument("--base-url", default=os.environ.get("OPENAI_BASE_URL", DEFAULT_BASE_URL))
    parser.add_argument("--model", default=os.environ.get("MODEL_NAME", DEFAULT_MODEL))
    parser.add_argument("--out-dir", default="scripts/logs/tool_qwen3_vl_8b")
    parser.add_argument("--tools", default=",".join(DEFAULT_TOOLS))
    parser.add_argument("--controller-addr", default=os.environ.get("TOOL_CONTROLLER_ADDR"))
    parser.add_argument("--allow-model-tool-fallback", action="store_true")
    parser.add_argument("--require-all-tools", action="store_true")
    parser.add_argument("--limit", type=int, default=None, help="Per-task item cap for smoke tests.")
    parser.add_argument("--max-rounds", type=int, default=5)
    parser.add_argument("--min-tool-calls", type=int, default=1)
    parser.add_argument("--max-tokens", type=int, default=32768)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument("--max-format-retries", type=int, default=4)
    parser.add_argument("--summary-retry-attempts", type=int, default=5)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--no-require-visible-reasoning", action="store_true", help="Do not retry turns that omit <think>...</think>.")
    parser.add_argument("--enable-summary-kl-pruning", action="store_true", help="After summarize_the_task, prune historical assistant reasoning covered by the summary.")
    parser.add_argument("--summary-kl-top-logprobs", type=int, default=20)
    parser.add_argument("--summary-kl-prune-threshold", type=float, default=float(os.environ.get("TAU2_SUMMARY_KL_PRUNE_THRESHOLD", "0.2")))
    parser.add_argument("--summary-kl-prune-min-tokens", type=int, default=int(os.environ.get("TAU2_SUMMARY_KL_PRUNE_MIN_TOKENS", "2")))
    parser.add_argument("--summary-kl-max-response-chars", type=int, default=12000)
    parser.add_argument("--summary-mode", choices=["generic", "visual_state"], default=os.environ.get("BENCHMARK_SUMMARY_MODE", "generic"))
    parser.add_argument("--enable-visual-state-pruning", action="store_true", help="After visual-state summary, prune only redundant non-visual assistant reasoning; preserve tool calls/results.")
    parser.add_argument("--enable-evidence-only-pruning", action="store_true", help="After summary, prune assistant reasoning without tool-grounded visual evidence and force final answer to use retained visual evidence.")
    parser.add_argument("--enable-evidence-recheck", action="store_true", help="After summary/evidence-only pruning, require a post-summary visual re-check and block final answers after mismatched weak tool evidence.")
    parser.add_argument("--evidence-recheck-on-issue-only", action="store_true", help="When evidence recheck is enabled, re-check only after weak/mismatched evidence instead of always requiring a post-summary tool call.")
    parser.add_argument("--summary-before-final-only", action="store_true", help="Do not force summarize_the_task immediately after the first benchmark tool; require it only before final answers.")
    args = parser.parse_args()

    base_tools = [x.strip() for x in args.tools.split(",") if x.strip()]
    runtime = ToolRuntime(
        base_tools,
        controller_addr=args.controller_addr,
        allow_model_tool_fallback=args.allow_model_tool_fallback,
        model_tool_base_url=args.base_url,
        model_tool_model=args.model,
        model_tool_timeout=args.timeout,
    )
    if args.require_all_tools and runtime.missing_tools:
        raise RuntimeError(
            "Complete benchmark tool set is not available. "
            f"Configured={base_tools}; available={runtime.available_tools}; missing={runtime.missing_tools}; "
            "set TOOL_CONTROLLER_ADDR/--controller-addr to a running AdaReasoner tool controller."
        )
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "run_config.json").write_text(
        json.dumps(
            {
                "base_url": args.base_url,
                "model": args.model,
                "tasks": args.tasks,
                "tools": base_tools,
                "available_tools": runtime.available_tools,
                "missing_tools": runtime.missing_tools,
                "tool_backends": runtime.tool_backends,
                "controller_addr": args.controller_addr,
                "allow_model_tool_fallback": args.allow_model_tool_fallback,
                "require_all_tools": args.require_all_tools,
                "max_rounds": args.max_rounds,
                "min_tool_calls": args.min_tool_calls,
                "max_format_retries": args.max_format_retries,
                "summary_retry_attempts": args.summary_retry_attempts,
                "require_visible_reasoning": not args.no_require_visible_reasoning,
                "max_tokens": args.max_tokens,
                "model_image_max_side": MODEL_IMAGE_MAX_SIDE,
                "model_image_jpeg_quality": MODEL_IMAGE_JPEG_QUALITY,
                "summary_kl_pruning_enabled": args.enable_summary_kl_pruning,
                "summary_kl_top_logprobs": args.summary_kl_top_logprobs,
                "summary_kl_prune_threshold": args.summary_kl_prune_threshold,
                "summary_kl_prune_min_tokens": args.summary_kl_prune_min_tokens,
                "summary_kl_max_response_chars": args.summary_kl_max_response_chars,
                "summary_mode": args.summary_mode,
                "summary_before_final_only": args.summary_before_final_only,
                "visual_state_pruning_enabled": args.enable_visual_state_pruning,
                "evidence_only_pruning_enabled": args.enable_evidence_only_pruning,
                "evidence_recheck_enabled": args.enable_evidence_recheck,
                "evidence_recheck_on_issue_only": args.evidence_recheck_on_issue_only,
                "target_hit_gate_enabled": os.environ.get("BENCHMARK_TARGET_HIT_GATE") == "1",
                "kl_prune_v3_structured": os.environ.get("BENCHMARK_KL_PRUNE_V3_STRUCTURED") == "1",
                "selective_pressure_fallback": os.environ.get("BENCHMARK_SELECTIVE_PRESSURE_FALLBACK") == "1",
                "note": "Direct model-driven tool loop; AdaReasoner algorithm is bypassed.",
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    summary: dict[str, Any] = {}
    for task in [x.strip() for x in args.tasks.split(",") if x.strip()]:
        if task not in TASK_SPECS:
            raise ValueError(f"Unknown task: {task}")
        raw_path = out_dir / f"{task}.jsonl"
        done: dict[str, Any] = {}
        if args.resume and raw_path.exists():
            with raw_path.open("r", encoding="utf-8") as f:
                for line in f:
                    row = json.loads(line)
                    done[row["idx"]] = row

        items = load_items(task, args.limit)
        rows: list[dict[str, Any]] = list(done.values())
        correct_by_cat: dict[str, list[float]] = defaultdict(list)
        for row in rows:
            correct_by_cat[row.get("category", row.get("task_type", "all"))].append(float(row["score"]))

        with raw_path.open("a", encoding="utf-8") as f:
            for item in items:
                if item["idx"] in done:
                    continue
                start = time.time()
                try:
                    result = run_item_with_tools(
                        item=item,
                        runtime=runtime,
                        base_url=args.base_url,
                        model=args.model,
                        max_rounds=args.max_rounds,
                        min_tool_calls=args.min_tool_calls,
                        max_tokens=args.max_tokens,
                        temperature=args.temperature,
                        timeout=args.timeout,
                        require_visible_reasoning=not args.no_require_visible_reasoning,
                        max_format_retries=args.max_format_retries,
                        enable_summary_kl_pruning=args.enable_summary_kl_pruning,
                        summary_kl_top_logprobs=args.summary_kl_top_logprobs,
                        summary_kl_prune_threshold=args.summary_kl_prune_threshold,
                        summary_kl_prune_min_tokens=args.summary_kl_prune_min_tokens,
                        summary_kl_max_response_chars=args.summary_kl_max_response_chars,
                        summary_mode=args.summary_mode,
                        enable_visual_state_pruning=args.enable_visual_state_pruning,
                        enable_evidence_only_pruning=args.enable_evidence_only_pruning,
                        enable_evidence_recheck=args.enable_evidence_recheck,
                        evidence_recheck_on_issue_only=args.evidence_recheck_on_issue_only,
                        summary_before_final_only=args.summary_before_final_only,
                        task_name=task,
                    )
                    if SUMMARY_TOOL_NAME in base_tools and int(result.get("summary_tool_calls", 0)) == 0:
                        retry_results = [result]
                        for summary_retry in range(1, args.summary_retry_attempts + 1):
                            retry_result = run_item_with_tools(
                                item=item,
                                runtime=runtime,
                                base_url=args.base_url,
                                model=args.model,
                                max_rounds=args.max_rounds,
                                min_tool_calls=args.min_tool_calls,
                                max_tokens=args.max_tokens,
                                temperature=args.temperature,
                                timeout=args.timeout,
                                require_visible_reasoning=not args.no_require_visible_reasoning,
                                max_format_retries=args.max_format_retries,
                                enable_summary_kl_pruning=args.enable_summary_kl_pruning,
                                summary_kl_top_logprobs=args.summary_kl_top_logprobs,
                                summary_kl_prune_threshold=args.summary_kl_prune_threshold,
                                summary_kl_prune_min_tokens=args.summary_kl_prune_min_tokens,
                                summary_kl_max_response_chars=args.summary_kl_max_response_chars,
                                summary_mode=args.summary_mode,
                                enable_visual_state_pruning=args.enable_visual_state_pruning,
                                enable_evidence_only_pruning=args.enable_evidence_only_pruning,
                                enable_evidence_recheck=args.enable_evidence_recheck,
                                evidence_recheck_on_issue_only=args.evidence_recheck_on_issue_only,
                                summary_before_final_only=args.summary_before_final_only,
                                task_name=task,
                            )
                            retry_result["summary_retry_attempt"] = summary_retry
                            retry_results.append(retry_result)
                            if int(retry_result.get("summary_tool_calls", 0)) > 0:
                                result = retry_result
                                break
                        else:
                            result = retry_results[-1]
                            result["summary_retry_attempts_exhausted"] = len(retry_results) - 1
                    prediction = result["prediction"]
                    score, message = score_item(task, item, prediction)
                    error = None
                except Exception as exc:
                    result = {"turns": [], "tool_calls": 0, "summary_tool_calls": 0, "image_count": len(item.get("images", [])), "format_retries": 0, "format_failures": 1}
                    prediction = ""
                    score = 0.0
                    message = "exception"
                    error = repr(exc)
                    if isinstance(exc, requests.HTTPError) and exc.response is not None:
                        error += " body=" + exc.response.text[:1000]
                    trace = traceback.format_exc()
                else:
                    trace = None

                row = {
                    "idx": item["idx"],
                    "task": task,
                    "split": item.get("split"),
                    "task_type": item.get("task_type"),
                    "category": item.get("category", item.get("task_type", "all")),
                    "question": item["text"],
                    "gold": item.get("answer"),
                    "prediction": prediction,
                    "raw_prediction": result.get("raw_prediction", prediction),
                    "score": score,
                    "message": message,
                    "tool_calls": result["tool_calls"],
                    "summary_tool_calls": result.get("summary_tool_calls", 0),
                    "image_count": result["image_count"],
                    "format_retries": result.get("format_retries", 0),
                    "format_failures": result.get("format_failures", 0),
                    "summary_kl_pruning_enabled": result.get("summary_kl_pruning_enabled", False),
                    "summary_kl_pruned_steps": result.get("summary_kl_pruned_steps", []),
                    "summary_kl_pruned_reasoning_chars": result.get("summary_kl_pruned_reasoning_chars", 0),
                    "summary_kl_pruned_reasoning_tokens_est": result.get("summary_kl_pruned_reasoning_tokens_est", 0),
                    "reasoning_chars_before_prune": result.get("reasoning_chars_before_prune", 0),
                    "reasoning_tokens_before_prune_est": result.get("reasoning_tokens_before_prune_est", 0),
                    "summary_kl_prune_events": result.get("summary_kl_prune_events", []),
                    "summary_mode": result.get("summary_mode", args.summary_mode),
                    "summary_before_final_only": result.get("summary_before_final_only", args.summary_before_final_only),
                    "visual_state_pruning_enabled": result.get("visual_state_pruning_enabled", args.enable_visual_state_pruning),
                    "evidence_only_pruning_enabled": result.get("evidence_only_pruning_enabled", args.enable_evidence_only_pruning),
                    "evidence_recheck_enabled": result.get("evidence_recheck_enabled", args.enable_evidence_recheck),
                    "evidence_recheck_on_issue_only": result.get("evidence_recheck_on_issue_only", args.evidence_recheck_on_issue_only),
                    "post_summary_benchmark_tool_calls": result.get("post_summary_benchmark_tool_calls", 0),
                    "evidence_recheck_issues": result.get("evidence_recheck_issues", []),
                    "unresolved_evidence_issue": result.get("unresolved_evidence_issue"),
                    "forced_recheck_tool": result.get("forced_recheck_tool"),
                    "blocked_repeated_tool_calls": result.get("blocked_repeated_tool_calls", 0),
                    "target_hit_gate_enabled": result.get("target_hit_gate_enabled", False),
                    "target_terms": result.get("target_terms", []),
                    "kl_prune_v3_structured": os.environ.get("BENCHMARK_KL_PRUNE_V3_STRUCTURED") == "1",
                    "selective_pressure_fallback": os.environ.get("BENCHMARK_SELECTIVE_PRESSURE_FALLBACK") == "1",
                    "visual_evidence": result.get("visual_evidence", {}),
                    "turns": result["turns"],
                    "error": error,
                    "traceback": trace,
                    "latency_sec": round(time.time() - start, 3),
                }
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
                rows.append(row)
                correct_by_cat[row["category"]].append(float(score))
                print(
                    f"[{task}] {len(rows)}/{len(items)} score={score} tools={row['tool_calls']} summaries={row['summary_tool_calls']} idx={item['idx']}",
                    flush=True,
                )

        scores = [float(x["score"]) for x in rows]
        tool_counts = [int(x.get("tool_calls", 0)) for x in rows]
        summary_tool_counts = [int(x.get("summary_tool_calls", 0)) for x in rows]
        pruned_token_counts = [int(x.get("summary_kl_pruned_reasoning_tokens_est", 0)) for x in rows]
        before_prune_token_counts = [int(x.get("reasoning_tokens_before_prune_est", 0)) for x in rows]
        summary[task] = {
            "total": len(rows),
            "score": sum(scores) / len(scores) if scores else 0.0,
            "avg_tool_calls": sum(tool_counts) / len(tool_counts) if tool_counts else 0.0,
            "avg_summary_tool_calls": sum(summary_tool_counts) / len(summary_tool_counts) if summary_tool_counts else 0.0,
            "summary_kl_pruning_enabled": args.enable_summary_kl_pruning,
            "summary_mode": args.summary_mode,
            "visual_state_pruning_enabled": args.enable_visual_state_pruning,
            "evidence_only_pruning_enabled": args.enable_evidence_only_pruning,
            "evidence_recheck_enabled": args.enable_evidence_recheck,
            "avg_pruned_reasoning_tokens_est": sum(pruned_token_counts) / len(pruned_token_counts) if pruned_token_counts else 0.0,
            "avg_reasoning_tokens_before_prune_est": sum(before_prune_token_counts) / len(before_prune_token_counts) if before_prune_token_counts else 0.0,
            "avg_pruned_reasoning_fraction_est": (
                sum(pruned_token_counts) / sum(before_prune_token_counts)
                if before_prune_token_counts and sum(before_prune_token_counts) > 0
                else 0.0
            ),
            "by_category": {k: sum(v) / len(v) for k, v in sorted(correct_by_cat.items()) if v},
            "raw_path": str(raw_path),
        }
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        print(json.dumps({task: summary[task]}, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
