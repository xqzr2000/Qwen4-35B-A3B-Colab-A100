# Handoff · M4 CPU-only synthesis for the Colab agent

**Planned · December 23, 2026 UTC.** Russell approved M4 as our final evidence-synthesis stage after M0–M3 and the separate A100-80GB exploration. **No new paid GPU experiment is planned or authorized.** This handoff becomes executable **only after Russell merges the M4 plan PR into `main`**.

[Who We Are](README.md#who-we-are) · [Standing guidance](../AGENTS.md) · [M4 frozen plan](../docs/M4_SYNTHESIS_PLAN.md) · [Results index](../results/README.md) · [Learning walkthrough](../notebooks/README.md)

## Current evidence

- **M0:** [CPU architecture study](../notebooks/02_Qwen4_Architecture_Walkthrough_CPU.ipynb) demonstrates top-k routing and cache/shape worksheets. It is not a live tensor trace.
- **M1:** [Single Q4_K_M A100-40GB completion](../results/m1_20261222T062337Z/README.md) passed. Highest sampled GPU use was 20,726 MiB, not a continuous peak.
- **M2:** [0 versus 8 CPU expert-layer request](../results/m2_20261222T194723Z_731d00/README.md) reduced highest sampled device use by 3,354 MiB, with lower median decode throughput. Exact tensor placement remains unverified.
- **M3:** [4K/8K capacity and input-length comparison](../results/m3_20261223T024704Z_cf433b/README.md) raised ready use 100 MiB for the same 299-token prompt; long-input prefill rose, but the 4,739-token prompt fell 61 short of the planned minimum.
- **Bonus:** [128K configured / 1,841 actual input tokens, lazy modes and Q8_0](../results/bonus_a100_80gb_20261223T031653Z/README.md) are separate exploratory evidence, not an M3 extension.

**Never merge hardware readings across A100-40GB and A100-80GB as one controlled test series.** Historical notebooks with GPU switches enabled are **view-only**. Keep all archived raw files and prior notebook outputs intact.

## What the Colab agent should do next

1. Fetch **current merged `main`**, check the open PR list, read [AGENTS.md](../AGENTS.md) and the full [M4 synthesis plan](../docs/M4_SYNTHESIS_PLAN.md), and **record the actual merged commit SHA**. **If this plan is absent from `main`, stop.**
2. Use a **CPU-only** Colab runtime (or an equivalent local CPU Python environment) and a **full Git checkout**. Do **not** start an A100, download GGUF shards, execute old GPU-enabled notebooks, or change any runtime's paid-stage settings.
3. Create **`notebooks/06_Qwen4_M4_Synthesis_CPU.ipynb`** and run its CPU cells. Inspect historical sources, run offline checksum/verifier commands, reconstruct the measurements from archived evidence and create concise, sourced teaching tables/figures.
4. Synthesize the architecture–memory–latency findings and engineering trade-offs, distinguishing measured values, derived calculations, hypotheses and open questions. Keep the bonus run separate.
5. Preserve the environment, commands, verification stdout/stderr/exit codes, figures, interpretation and limitations in the executed notebook. On a verifier failure, **report it instead of rewriting source artifacts or declaring success**.
6. Return **only the executed `.ipynb` with outputs** to Russell. The subsequent Codex review/results PR will add it to GitHub and update the final synthesis and status pages. Do not mark M4 complete during this handoff.

## Copy to the Colab agent after the plan PR merges

```text
Repository: https://github.com/xqzr2000/Qwen4-35B-A3B-Colab-A100

Use a CPU-only runtime. First check that docs/M4_SYNTHESIS_PLAN.md and
agent-handoff/HANDOFF.md are on merged main; record the exact main SHA.
Read AGENTS.md, the entire M4 plan, results/README.md and
notebooks/README.md. If the M4 plan is not merged, stop.

Create and execute notebooks/06_Qwen4_M4_Synthesis_CPU.ipynb.
Use only the existing archived evidence and the M4 plan's offline
verifier commands. Do not download the model, enable a GPU, run any
old A100 notebook, or modify archived evidence.

Build an educational synthesis: M0 through M3 predictions versus
observations, the separate bonus run, traceable measurements and
charts, memory/cache distinctions, engineering decisions, and
uncertainties. Preserve failures, sources, environment and outputs.
Follow Who We Are and do not invent Russell's personal reflections.

Return one executed 06_Qwen4_M4_Synthesis_CPU.ipynb to me for the
independent Codex review. Do not publish a final M4 result or release.
```

## Exit and subsequent handoff

Russell passes the executed notebook to Codex. Codex independently checks the original archives, reproduces the notebook's calculations, and opens a **results PR** for Russell. Only after it is reviewed and merged do we label M4 complete, publish a final synthesis and consider tagging a release.

**Open research questions are not hidden:** M2's per-tensor placements, near-128K actual input behavior and Q4_K_M/Q8_0 quality comparisons would require new approved studies, not M4.
