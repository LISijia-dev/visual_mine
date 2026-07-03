#!/usr/bin/env bash
set -euo pipefail

cd /mnt/cephfs/home/sijia.li/environment/mtest/AdaReasoner

PY=/mnt/cephfs/home/sijia.li/environment/mtest/.venv/bin/python
BASE_URL=${OPENAI_BASE_URL:-http://10.100.18.45:8003/v1}
MODEL=${MODEL_NAME:-qwen3-vl-8b}
TASKS=${BENCHMARK_TASKS:-vspo,vsp,jigsaw_coco,jigsaw_blink,web_guichat,webquest,vstar,hrbench}
LOG_ROOT=scripts/logs/fair_token_image_ablation_20260629
NORMAL_SIDE=${NORMAL_IMAGE_MAX_SIDE:-256}
NORMAL_QUALITY=${NORMAL_IMAGE_JPEG_QUALITY:-35}
LOW_SIDE=${LOW_IMAGE_MAX_SIDE:-16}
LOW_QUALITY=${LOW_IMAGE_JPEG_QUALITY:-1}
GEN_MAX_TOKENS=${BENCHMARK_GENERATION_MAX_TOKENS:-2048}

mkdir -p "${LOG_ROOT}"

common_args=(
  scripts/run_tool_benchmarks.py
  --tasks "${TASKS}"
  --base-url "${BASE_URL}"
  --model "${MODEL}"
  --allow-model-tool-fallback
  --require-all-tools
  --max-rounds 8
  --min-tool-calls 1
  --max-tokens "${GEN_MAX_TOKENS}"
  --timeout 300
  --summary-retry-attempts 2
  --no-require-visible-reasoning
  --resume
)

run_case() {
  local name="$1"
  local image_side="$2"
  local image_quality="$3"
  local prune_threshold="${4:-}"
  local out_dir="${LOG_ROOT}/${name}"
  mkdir -p "${out_dir}"
  {
    echo "===== $(date -u +%Y-%m-%dT%H:%M:%SZ) START ${name} ====="
    echo "base_url=${BASE_URL} model=${MODEL} tasks=${TASKS}"
    echo "image_side=${image_side} image_quality=${image_quality} prune_threshold=${prune_threshold:-none}"
  } | tee -a "${out_dir}/queue.log"

  if [[ -n "${prune_threshold}" ]]; then
    BENCHMARK_MODEL_IMAGE_MAX_SIDE="${image_side}" \
    BENCHMARK_MODEL_IMAGE_JPEG_QUALITY="${image_quality}" \
      "${PY}" "${common_args[@]}" \
        --out-dir "${out_dir}" \
        --enable-summary-kl-pruning \
        --summary-kl-top-logprobs 5 \
        --summary-kl-prune-threshold "${prune_threshold}" \
        --summary-kl-prune-min-tokens 2 2>&1 | tee -a "${out_dir}/run.out"
  else
    BENCHMARK_MODEL_IMAGE_MAX_SIDE="${image_side}" \
    BENCHMARK_MODEL_IMAGE_JPEG_QUALITY="${image_quality}" \
      "${PY}" "${common_args[@]}" \
        --out-dir "${out_dir}" 2>&1 | tee -a "${out_dir}/run.out"
  fi
  local status=${PIPESTATUS[0]}
  echo "===== $(date -u +%Y-%m-%dT%H:%M:%SZ) END ${name} status=${status} =====" | tee -a "${out_dir}/queue.log"
  return "${status}"
}

echo "Queue started at $(date -u +%Y-%m-%dT%H:%M:%SZ)" | tee -a "${LOG_ROOT}/queue.log"
echo "All cases use compact prompt/tool instructions to avoid 32k overflow while keeping image serialization fixed within each condition." | tee -a "${LOG_ROOT}/queue.log"
export BENCHMARK_COMPACT_INITIAL_PROMPT=1
export BENCHMARK_COMPACT_TOOL_INSTRUCTIONS=1

run_case "summary_only_normal_image" "${NORMAL_SIDE}" "${NORMAL_QUALITY}"
run_case "kl_prune_t0p05_normal_image" "${NORMAL_SIDE}" "${NORMAL_QUALITY}" "0.05"
run_case "kl_prune_t0p10_normal_image" "${NORMAL_SIDE}" "${NORMAL_QUALITY}" "0.10"
run_case "kl_prune_t0p20_normal_image" "${NORMAL_SIDE}" "${NORMAL_QUALITY}" "0.20"
run_case "kl_prune_t0p40_normal_image" "${NORMAL_SIDE}" "${NORMAL_QUALITY}" "0.40"
run_case "summary_only_low_image_no_prune" "${LOW_SIDE}" "${LOW_QUALITY}"

echo "Queue finished at $(date -u +%Y-%m-%dT%H:%M:%SZ)" | tee -a "${LOG_ROOT}/queue.log"
