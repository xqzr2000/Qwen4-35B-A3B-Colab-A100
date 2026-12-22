# Handoff to Colab agent · M3 context and actual prompt length

**December 22, 2026 · M3 plan prepared, not executed.** M0–M2 have reviewed results. [PR #16](https://github.com/xqzr2000/Qwen4-35B-A3B-Colab-A100/pull/16) merged the illustrated M0–M2 walkthrough. We are planning the next **M3 Study 2** experiment: distinguish **configured context-window capacity** from **actual input-token workload**. **This handoff is active only after the M3 plan PR merges into `main`. Paid Colab usage is not authorized by this document.**

[Who We Are](README.md#who-we-are) · [AGENTS.md](../AGENTS.md) · [Full M3 plan](../docs/M3_EXPERIMENT_PLAN.md) · [Experiment protocol](../docs/EXPERIMENTS.md) · [Learning log](../docs/LEARNING_PROGRESS.md) · [Previous M2 evidence](../results/m2_20261222T194723Z_731d00/README.md)

## Objective and comparison

| Condition | Server context | Actual input | Purpose |
| --- | --- | --- | --- |
| A | 4,096 | Saved short prompt S | Context baseline |
| B | 8,192 | **Identical S** | Changes configured context only |
| C | 8,192 | Saved long prompt L | Changes input length while server context stays fixed |

Use **one fresh 4K server** for A, then **one fresh 8K server** shared by B and C, with the pinned M2 Q4_K_M shards, pinned CUDA llama.cpp build, **`--n-cpu-moe 0`** and unchanged settings apart from `--ctx-size`. Each condition: **one warmup plus three sequential measured nonstreaming calls**. S targets 256–512 actual prompt tokens; L targets 4,800–5,500. The exact prompt bytes, counts, tokenization checks and headroom rules are in the [approved M3 protocol](../docs/M3_EXPERIMENT_PLAN.md#2-frozen-experimental-matrix).

**Before warmups**, record startup cache-allocation lines and GPU/host memory at readiness for A and B. Record the phase (loading, ready, warmup, measured, stopped), sample timestamps, actual prompts/outputs, cache reuse, request timings and errors. M2 showed why loader RSS peaks must not be confused with resident memory during generation. The M0 estimate of **80 MiB additional theoretical KV** for an additional 4,096 retained tokens is **not a prediction for total VRAM**.

## Copy this to the Colab agent after merging the plan PR

```text
Use https://github.com/xqzr2000/Qwen4-35B-A3B-Colab-A100
1. Read AGENTS.md, agent-handoff/HANDOFF.md and docs/M3_EXPERIMENT_PLAN.md
   from the SAME merged main commit; record its full SHA in the notebook.
   Confirm M3 is merged on main and the experiment has not already run.
   If missing or contradictory, STOP and report what is wrong.
2. On a CPU runtime only, prepare notebooks/05_Qwen4_M3_Context_CPU.ipynb
   with offline configuration, deterministic S/L prompts, schema and cleanup
   checks. No model downloads, Drive mount, GPU work or fabricated outputs
   in the default Run all path.
3. Explain the planned three conditions (4K/S, 8K/S, 8K/L) and present
   actual GPU/RAM/disk/CU preflight and a proposed session time/CU cap
   to Russell. WAIT for Russell's separate explicit approval before
   allocating paid compute, building/downloading on A100, or running inference.
4. On the approved A100 allocation, pin exactly the M2 model/build,
   verify checksums and server option support, and check logs for effective
   cache allocations BEFORE executing the measured experiment. Ask before
   proceeding if important evidence is unavailable.
5. Run only A then B then C as in docs/M3_EXPERIMENT_PLAN.md. Save startup
   logs, readiness snapshots, labeled phase telemetry, actual prompt token
   counts (not only target counts), response lengths, timing formulas, exact
   commands/ports, anomalies and stop reasons. Never introduce a 16K trial,
   new quantization, or CPU offload sweep without a revised approved plan.
6. Preserve the executed notebook outputs and supporting small logs/artifacts,
   verify exports before teardown, cleanly stop the server and let Russell end
   the paid runtime. Return the executed A100 notebook to Russell, plus any
   separate indispensable evidence files. Do not publish a 'passed' claim or
   change the evidence/history yourself. Russell passes the export to Codex
   for the separate results review PR.
```

## Stop conditions and next role

The CPU preparation can proceed only after the merged plan is visible. GPU work waits for explicit approval with a real session cap. Stop on wrong hardware, insufficient resources (including under 50 GB free local disk before a fresh shard download), mismatched pins, missing important allocation evidence, invalid/truncated prompt lengths, failed health/completions, OOM, 180-second request timeout, budget cap, or unexpected experiment changes. Retain partial evidence instead of silently retrying another configuration.

**Workflow exception:** Russell asked ChatGPT to prepare the M3 plan PR directly, as happened for M2. Codex should **not open a duplicate plan PR** after this one merges; Codex's next role is to independently review the Colab export and open a **results PR**. The standing [human–AI writing and approval convention](../docs/WRITING_CONVENTIONS.md) still applies. No first-person personal reflection should be invented.
