# visual_mine

VisualToolBench / AdaReasoner experiment snapshot.

This repository contains:

- `code/`: AdaReasoner code snapshot used for the VisualToolBench tool-calling and summary/pruning experiments.
- `trajectories/aligned_80_best/`: best aligned 80-sample aggressive prose prune trajectory used in the recent comparisons.
- `trajectories/full_benchmarks/`: completed full benchmark trajectory directories with `summary.json`, `run_config.json`, and per-task `*.jsonl` trajectory files.
- `trajectories/in_progress/`: currently running or partial trajectories. These are not final benchmark results.

## Completed Full Benchmark Trajectories

| Directory | Rows | Notes |
|---|---:|---|
| `tool_qwen3_vl_8b_fullset` | 6415 | Full 8-task tool benchmark run. |
| `tool_qwen3_vl_agent_reasoning_fullset` | 6415 | Full 8-task reasoning/tool benchmark run. |
| `tool_qwen3_vl_agent_reasoning_fullset_connection_refused_20260625T195745Z` | 6415 | Full 8-task run with connection-refused condition preserved in trajectory naming. |
| `tool_qwen3_vl_agent_reasoning_summary_kl_prune_fullset` | 6415 | Full 8-task summary/KL-prune trajectory run. |
| `tool_qwen3_vl_agent_reasoning_summary_tool_fullset` | 2009 | Completed summary-tool fullset directory present in local logs; contains `vspo` rows. |

## In Progress

`trajectories/in_progress/evidence_prune_all_prose_full4_20260703T103112Z` is the current aggressive-prose-prune run over `vsp,jigsaw_blink,vstar,hrbench` without `--limit`. It was still running when this snapshot was prepared and should not be treated as a completed benchmark.

## Key Runner

The main runner under active iteration is:

`code/scripts/run_tool_benchmarks.py`

Important experiment switches include:

- `BENCHMARK_PRUNE_ALL_PROSE=1`
- `BENCHMARK_SUMMARY_MODE=visual_state`
- `BENCHMARK_KL_PRUNE_V3_STRUCTURED=1`
- `BENCHMARK_SELECTIVE_PRESSURE_FALLBACK=1`
- `BENCHMARK_TARGET_HIT_GATE=1`

The best small aligned 80-sample result found during the iteration was the aggressive prose prune run:

`trajectories/aligned_80_best/evidence_prune_all_prose_uniform_limit20_20260703T041411Z`

The completed full benchmark trajectories are under `trajectories/full_benchmarks`.
