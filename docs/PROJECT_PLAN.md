# Architecture-focused project plan (v4 · completed M0–M4 baseline)

**Updated December 23, 2026** · M0 complete on CPU; [M1 passed on A100](../results/m1_20261222T062337Z/README.md); [M2 completed its configuration comparison](../results/m2_20261222T194723Z_731d00/README.md) with exact placement unverified. [M3 completed with a prompt-length deviation](../results/m3_20261223T024704Z_cf433b/README.md). [M4 CPU synthesis](M4_SYNTHESIS.md) has been executed, independently reviewed and accepted. The architecture-focused study is complete.


> **Phase 2 addendum (December 29, 2026):** This document preserves the **M0–M4 / v1.0.0** scope and historical CPU-only closure rules. It is not the authorization record for later GPU runs. Three Phase 2 notebooks were subsequently supplied: [M5/M6 CPU](../notebooks/07_Qwen4_M5_M6_CPU_Analysis.ipynb), [M7 A100](../notebooks/08_Qwen4_M7_A100_Arms1_2.ipynb), and [M7 L4](../notebooks/09_Qwen4_M7_L4_Arms3_4_v2.ipynb). Their reviewed measurements, protocol mismatch disclosures and preserved limitations are in [M5–M7 report](../results/phase2_m5_m7/README.md). The draft Phase 2 plan was not merged as a prior gate; no additional M7b or new paid run is authorized.

.

[Who We Are](../agent-handoff/README.md#who-we-are)

## Decision summary

- **Primary goal:** understand MoE and Qwen4 architecture, not compete for maximum token throughput.
- **Hardware:** whichever A100 Colab allocates; detect and log actual resources.
- **Benchmark scope:** focused, using one Q4_K_M quantization and a few controlled serving conditions.
- **Integration:** do not connect to a Data Science agent or another application.
- **Spend:** M4 is **CPU-only**, using archived evidence and no model downloads. Any new paid experiment requires a separate, explicit decision and plan.

## Why this is distinct from CS336 Track 3

Track 3 pretrained and post-trained a dense 1.38B model, published SFT and DPO weights, and demonstrated downloaded weights, integrity checks and interactive inference on Colab T4: [Track3_Chat.ipynb](https://github.com/xqzr2000/Stanford-CS336-Llama-Adaptation/blob/main/notebooks/Track3_Chat.ipynb). That completes much of the basic host-and-chat experience from our earlier L4 proposal. It does not answer how large sparse-expert models operate or how Qwen4's hybrid attention and PLE architecture alter inference memory. This plan directs effort to that unresolved learning rather than replaying Track 3.

## Learning objectives

**L1 — MoE routing:** explain how 256 expert candidates, top-8 routed selection, a shared expert, and token-dependent sparse computation interact. Distinguish active core-model parameters from the full stored model and the PLE/MTP accounting.

**L2 — Hybrid attention:** compare Track 3’s alternating sliding-window and full attention with Qwen4's ten repeated blocks of three Gated DeltaNet layers and one Qwen Sparse Attention layer. Describe state vs. sparse retrieval rather than claiming to benchmark an isolated attention kernel.

**L3 — PLE and residual streams:** understand layer-2 n-gram lookups, lazy disk reads, OS cache effects, and the four gated residual streams.

**L4 — Inference memory:** distinguish on-disk GGUF size, process RSS, page-cache behavior, GPU allocations, KV/state caches and runtime overhead. Explain why active parameters are not a VRAM estimate.

**L5 — Reproducible experiments:** form predictions, control variables, log exact hardware/model/build revisions, report failed trials, and separate measurements from architecture explanations.

## Scope

**In:** completed CPU toy router, one Q4_K_M controlled GGUF study, A100 serving and comparisons; the separate archived A100-80GB exploratory bonus (not merged into M3's controls); and **M4 CPU-only synthesis**, offline verification, reader-facing explanations and a final evidence review.

**Out:** new training/fine-tuning, more GPU tests in M4, additional quantization sweeps or model downloads, broad quality benchmarks, production deployment, public tunnels, agent integration and vision evaluation. The historical bonus Q8_0 check does not change that scope.

## Preliminary completed milestone — first hosted chat

On December 20 Russell tested Qwen4 through **Ollama + Gradio** on Colab A100-40GB and confirmed successful interactive responses. This is a separate, simpler application-hosting step, not evidence that `llama.cpp` setup, GGUF memory placement or MoE/context experiments have passed their gates. See [the first hosting milestone](FIRST_HOSTING_MILESTONE.md), [the archived notebook](../notebooks/00_Qwen4_Ollama_Gradio_Original.ipynb), and [the cleaned untested edition](../notebooks/01_Qwen4_Ollama_Gradio_Reproducible.ipynb).

## Milestone gates

| Milestone | Work | Gate / durable artifact |
| --- | --- | --- |
| **M0 · Architecture map (complete)** | Compare Track 3 and Qwen4 using pinned sources and a toy router | [Executed CPU walkthrough](../notebooks/02_Qwen4_Architecture_Walkthrough_CPU.ipynb) with five figures, worksheets and residual checks |
| **M1 · A100 setup (passed)** | Pinned `llama.cpp` and Q4_K_M, one slot, 4,096 context | [Successful health check, generation, resource snapshots and clean exit](../results/m1_20261222T062337Z/README.md) |
| **M2 · Placement** | [First eight layers requested on CPU](M2_EXPERIMENT_PLAN.md) versus a fresh GPU-first baseline at 4K | [One warmup and three measured calls per profile](../results/m2_20261222T194723Z_731d00/README.md). Comparison complete. Exact placement unverified. |
| **M3 · Context** | [Three-condition design](M3_EXPERIMENT_PLAN.md) with two context sizes | [Completed](../results/m3_20261223T024704Z_cf433b/README.md). C reached 4,739 tokens, 61 below target. Request sampling covered boundaries. |
| **M4 · CPU synthesis** | [Frozen plan](M4_SYNTHESIS_PLAN.md) · [Synthesis](M4_SYNTHESIS.md) | [Executed notebook](../notebooks/06_Qwen4_M4_Synthesis_CPU.ipynb) and [review](../results/m4_review/README.md) accepted after PR #23. |

## Historical A100 runtime policy (for future approved studies, not M4)

Print GPU model, VRAM, compute capability, driver/runtime, CPU RAM, available ephemeral storage and versions. Use a pre-download free-space check with an allowance for checkpoint and temporary cache copies. Colab does not guarantee a particular VM or continuous runtime; do not hardcode 40/80 GB, high-memory availability, or CU/hour.

Use 127.0.0.1 only. Start the server as a tracked subprocess. Confirm ready state with both /health and an actual small completion, capture stderr and return codes, then terminate cleanly after experiments. Do not claim public availability or production reliability.

The [M1 report](../results/m1_20261222T062337Z/README.md) records the tested model and build. Check any additional flags against the pinned binary before proposing another run. The old L4 commands remain historical.

## Decision criteria and spending stop rules

**Completed M4 rule:** do not allocate A100, enable a paid stage, download GGUF or rerun model inference. Work from existing repository-local artifacts on CPU. Verify archived files in a clean checkout; a fresh CPU verification is not a fresh GPU replication. The [M4 plan](M4_SYNTHESIS_PLAN.md) controls the next handoff and publication gates.


- Prepare and test each new notebook on CPU before reserving an A100. The historical [M2 plan](M2_EXPERIMENT_PLAN.md) records the controls for that run; the [M3 plan](M3_EXPERIMENT_PLAN.md) freezes two fresh context configurations and three request conditions.
- For each GPU session, identify the question it will answer and what measurements are sufficient.
- Inspect compute-unit consumption in Colab; record spend or CU/hour, but set no arbitrary fixed budget.
- Stop if disk/RAM/VRAM preflight fails rather than wasting GPU time on repeated downloads.
- If a measurement cannot isolate the mechanism being claimed, narrow the claim rather than adding dozens of benchmarks.

## Current and planned files

    README.md
    AGENTS.md
    agent-handoff/
      README.md                            # contributors and collaboration
      HANDOFF.md                           # current work and next step
    introduction_to_deploying_qwen4_35b_a3b.md
    why-and-what.md
    docs/
      FIRST_HOSTING_MILESTONE.md        # completed hosting milestone
      PROJECT_PLAN.md
      ARCHITECTURE_STUDY.md
      EXPERIMENTS.md
      LEARNING_PROGRESS.md
      M2_EXPERIMENT_PLAN.md               # completed and evidence-linked
      M3_EXPERIMENT_PLAN.md               # M3 protocol and link to review
      M4_SYNTHESIS.md                     # findings and limitations
      M4_SYNTHESIS_PLAN.md                # active CPU-only plan and acceptance gates
    notebooks/
      00_Qwen4_Ollama_Gradio_Original.ipynb       # first run, archived
      01_Qwen4_Ollama_Gradio_Reproducible.ipynb   # cleaned, not rerun
      02_Qwen4_Architecture_Walkthrough_CPU.ipynb  # M0, executed on CPU
      03_Qwen4_Inference_CPU.ipynb                # M1, CPU default
      03_Qwen4_Inference_A100.ipynb               # M1, original A100 run
      04_Qwen4_M2_Expert_Placement_CPU.ipynb   # M2, executed offline checks
      04_Qwen4_M2_Expert_Placement_A100.ipynb  # M2, view saved outputs only
      05_Qwen4_M3_Context_CPU.ipynb       # offline checks executed
      05_Qwen4_M3_Context_A100.ipynb      # view saved outputs only
      06_Qwen4_M4_Colab_Original.ipynb   # unchanged Colab export, view only
      06_Qwen4_M4_Synthesis_CPU.ipynb     # reviewed CPU execution
    scripts/
      inspect_hardware.py                   # planned
      run_experiments.py                   # planned
    results/m4_review/                    # CPU review and corrections
    results/m1_20261222T062337Z/          # M1 report and supporting files
    results/m2_20261222T194723Z_731d00/  # M2 comparison and original artifacts
    results/m3_20261223T024704Z_cf433b/  # M3 evidence and offline verification
    results/bonus_a100_80gb_20261223T031653Z/  # separate exploration and offline verifier

The two historical `scripts/` examples remain unimplemented and are **not** M4 dependencies. The [illustrated guide](../notebooks/README.md) covers M0–M4 and the separate bonus exploration.

## Five questions that define success

1. Why is sparse MoE compute not the same as sparse model storage?
2. What do Gated DeltaNet and Qwen Sparse Attention change relative to Track 3’s attention pattern?
3. How does the PLE table alter disk, page cache, host RAM and GPU-memory accounting?
4. How do partial CPU expert offloading and context length change measured behavior on the allocated A100?
5. Which initial beliefs were confirmed, contradicted, or left unresolved by the actual data?

## References

[Qwen4 model card](https://huggingface.co/Qwen/Qwen4-35B-A3B) · [Hugging Face Qwen4 architecture overview](https://huggingface.co/blog/qwen4) · [GGUF](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF) · [llama.cpp](https://github.com/ggml-org/llama.cpp) · [CS336 Track 3](https://github.com/xqzr2000/Stanford-CS336-Llama-Adaptation)
