#!/usr/bin/env python3
"""Compare summary-tool runs with and without KL reasoning pruning."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {
            "n": 0,
            "score": 0.0,
            "avg_tool_calls": 0.0,
            "avg_summary_tool_calls": 0.0,
            "avg_pruned_reasoning_tokens_est": 0.0,
            "avg_reasoning_tokens_before_prune_est": 0.0,
            "avg_pruned_reasoning_fraction_est": 0.0,
            "no_summary_rows": 0,
            "errors": {},
            "recovered_summary_rows": 0,
        }
    scores = [float(row.get("score", 0.0)) for row in rows]
    tools = [int(row.get("tool_calls", 0)) for row in rows]
    summaries = [int(row.get("summary_tool_calls", 0)) for row in rows]
    pruned = [int(row.get("summary_kl_pruned_reasoning_tokens_est", 0)) for row in rows]
    before = [int(row.get("reasoning_tokens_before_prune_est", 0)) for row in rows]
    errors = Counter(str(row.get("error")) for row in rows if row.get("error"))
    recovered = 0
    for row in rows:
        for turn in row.get("turns", []):
            if turn.get("recovered_from_model_prose") or (turn.get("tool_result") or {}).get("recovered_from_model_prose"):
                recovered += 1
                break
    return {
        "n": len(rows),
        "score": sum(scores) / len(scores),
        "avg_tool_calls": sum(tools) / len(tools),
        "avg_summary_tool_calls": sum(summaries) / len(summaries),
        "avg_pruned_reasoning_tokens_est": sum(pruned) / len(pruned),
        "avg_reasoning_tokens_before_prune_est": sum(before) / len(before),
        "avg_pruned_reasoning_fraction_est": sum(pruned) / sum(before) if sum(before) > 0 else 0.0,
        "no_summary_rows": sum(1 for value in summaries if value == 0),
        "errors": dict(errors),
        "recovered_summary_rows": recovered,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline-dir", required=True)
    parser.add_argument("--prune-dir", required=True)
    parser.add_argument("--tasks", default="vspo,vsp,jigsaw_coco,jigsaw_blink,web_guichat,webquest,vstar,hrbench")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    baseline_dir = Path(args.baseline_dir)
    prune_dir = Path(args.prune_dir)
    report: dict[str, Any] = {
        "baseline_dir": str(baseline_dir),
        "prune_dir": str(prune_dir),
        "tasks": {},
        "interpretation_notes": [
            "KL pruning only removes historical assistant reasoning text from context; tool calls and tool observations are retained.",
            "A positive score delta together with a high pruned-token fraction is consistent with the hypothesis that removing redundant text frees context/attention for visual and tool evidence.",
            "This comparison alone does not prove the attention mechanism cause; check per-task deltas, image-heavy tasks, and matched outputs before making a causal claim.",
        ],
    }

    for task in [x.strip() for x in args.tasks.split(",") if x.strip()]:
        base_rows = read_jsonl(baseline_dir / f"{task}.jsonl")
        prune_rows = read_jsonl(prune_dir / f"{task}.jsonl")
        base_summary = summarize(base_rows)
        prune_summary = summarize(prune_rows)
        report["tasks"][task] = {
            "baseline": base_summary,
            "pruned": prune_summary,
            "delta": {
                "score": prune_summary["score"] - base_summary["score"],
                "avg_tool_calls": prune_summary["avg_tool_calls"] - base_summary["avg_tool_calls"],
                "avg_summary_tool_calls": prune_summary["avg_summary_tool_calls"] - base_summary["avg_summary_tool_calls"],
                "avg_pruned_reasoning_tokens_est": prune_summary["avg_pruned_reasoning_tokens_est"],
                "avg_pruned_reasoning_fraction_est": prune_summary["avg_pruned_reasoning_fraction_est"],
            },
        }

    text = json.dumps(report, ensure_ascii=False, indent=2)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
