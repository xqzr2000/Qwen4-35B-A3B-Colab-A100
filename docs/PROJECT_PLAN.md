# A100 Architecture-Focused Project Plan (v3)

**Date:** December 20, 2026  
**Repository:** xqzr2000/Qwen4-35B-A3B-Colab-A100  
**Status:** one successful Ollama/Gradio hosting session on A100 (confirmed by Russell); the controlled architecture studies and measurement milestones below remain proposed.
## Who We Are

We are Russell and the AI agents he works with. **Russell directs the learning and makes project decisions**: he sets the goals, asks and evaluates questions, chooses the experiments, and reviews the results. **AI agents assist with research, technical explanations, planning, coding, troubleshooting, and much of the writing.**

Our work develops through discussion and revision. We use **“we”** for shared planning, investigation, and project work, without implying that every contributor performed every action. When the distinction matters, we identify who ran an experiment, verified a result, made a decision, or drafted a particular artifact. We name individual AI agents when their contribution is relevant.

Personal experiences and reflections belong to Russell: we use **“I”** only for words he has provided or reviewed and adopted as his own. AI-drafted documentation and experimental claims should be transparent and supported by actual work, not presented as firsthand AI experience.



## Decision summary

- **Primary goal:** understand MoE and Qwen4 architecture, not compete for maximum token throughput.
- **Hardware:** whichever A100 Colab allocates; detect and log actual resources.
- **Benchmark scope:** focused, using one Q4_K_M quantization and a few controlled serving conditions.
- **Integration:** do not connect to a Data Science agent or another application.
- **Spend:** flexible, driven by specific unanswered questions; prepare on CPU before entering paid runtime.

## Why this is distinct from CS336 Track 3

Track 3 pretrained and post-trained a dense 1.38B model, published SFT and DPO weights, and demonstrated downloaded weights, integrity checks and interactive inference on Colab T4: [Track3_Chat.ipynb](https://github.com/xqzr2000/Stanford-CS336-Llama-Adaptation/blob/main/notebooks/Track3_Chat.ipynb). That completes much of the basic host-and-chat experience from our earlier L4 proposal. It does not answer how large sparse-expert models operate or how Qwen4's hybrid attention and PLE architecture alter inference memory. This plan directs effort to that unresolved learning rather than replaying Track 3.

## Learning objectives

**L1 — MoE routing:** explain how 256 expert candidates, top-8 routed selection, a shared expert, and token-dependent sparse computation interact. Distinguish active core-model parameters from the full stored model and the PLE/MTP accounting.

**L2 — Hybrid attention:** compare CS336 dense full attention with Qwen4's ten repeated blocks of three Gated DeltaNet layers and one Qwen Sparse Attention layer. Describe state vs. sparse retrieval rather than claiming to benchmark an isolated attention kernel.

**L3 — PLE and residual streams:** understand layer-2 n-gram lookups, lazy disk reads, OS cache effects, and the four gated residual streams.

**L4 — Inference memory:** distinguish on-disk GGUF size, process RSS, page-cache behavior, GPU allocations, KV/state caches and runtime overhead. Explain why active parameters are not a VRAM estimate.

**L5 — Reproducible experiments:** form predictions, control variables, log exact hardware/model/build revisions, report failed trials, and separate measurements from architecture explanations.

## Scope

**In:** CPU toy router and architecture reading; one Q4_K_M GGUF; single local llama.cpp server; baseline and one CPU-expert-offload profile; 4K/8K/16K context exercise; short notes and plots. Optional MTP only if core done.

**Out:** training/fine-tuning, alternate quantization sweeps, broad model-quality benchmarks, production deployment, load-balancing engineering, public tunnels, agent integration and vision evaluation.

## Preliminary completed milestone — first hosted chat

On December 20 Russell tested Qwen4 through **Ollama + Gradio** on Colab A100-40GB and confirmed successful interactive responses. This is a separate, simpler application-hosting step, not evidence that `llama.cpp` setup, GGUF memory placement or MoE/context experiments have passed their gates. See [the first hosting milestone](FIRST_HOSTING_MILESTONE.md), [the archived notebook](../notebooks/00_Qwen4_Ollama_Gradio_Original.ipynb), and [the cleaned untested edition](../notebooks/01_Qwen4_Ollama_Gradio_Reproducible.ipynb).

## Proposed milestone gates

| Milestone | Work | Gate / durable artifact |
| --- | --- | --- |
| **M0: Architecture map** | Read official card / model config and relevant source; compare Track 3; build small CPU top-k router | A no-paid-GPU notebook plus explanation of MoE, GDN, QSA, PLE and residual streams |
| **M1: Hardware + model bring-up via pinned `llama.cpp` (not yet done)** | Detect Colab allocation; install supported CUDA llama.cpp build; fetch one revision-pinned GGUF; run server on localhost | Confirm health endpoint **and a live generation**; retain logs + memory accounting |
| **M2: Placement** | Fixed 4K, same prompt and sampling; baseline vs one partial CPU MoE expert offload choice | Repeatable memory and speed table, including any OOM, I/O or unsupported-flag failure |
| **M3: Context** | Fixed weights/offload setting; exercise 4K, 8K and, if viable, 16K context with near-limit prompts | Chart of memory, prompt processing and decoding; explain limitations of causal conclusions |
| **M4: Synthesis** | Compare predictions and observations; document tradeoffs; verify fresh runtime | Honest README results, learning log and reproducible instructions; tag a release only when verified |

## A100 runtime policy

Print GPU model, VRAM, compute capability, driver/runtime, CPU RAM, available ephemeral storage and versions. Use a pre-download free-space check with an allowance for checkpoint and temporary cache copies. Colab does not guarantee a particular VM or continuous runtime; do not hardcode 40/80 GB, high-memory availability, or CU/hour.

Use 127.0.0.1 only. Start the server as a tracked subprocess. Confirm ready state with both /health and an actual small completion, capture stderr and return codes, then terminate cleanly after experiments. Do not claim public availability or production reliability.

Pin the known-good llama.cpp commit and Hugging Face snapshot revision **during M1**. The implementation should confirm current flag spelling and support using that build's help text; the commands in old L4 plans are not approved scripts for this new plan.

## Decision criteria and spending stop rules

- Run M0 without a GPU and prepare scripts/prompts before reserving A100.
- For each GPU session, identify the question it will answer and what measurements are sufficient.
- Inspect compute-unit consumption in Colab; record spend or CU/hour, but set no arbitrary fixed budget.
- Stop if disk/RAM/VRAM preflight fails rather than wasting GPU time on repeated downloads.
- If a measurement cannot isolate the mechanism being claimed, narrow the claim rather than adding dozens of benchmarks.

## Proposed file structure once implementation begins

    README.md
    introduction_to_deploying_qwen4_35b_a3b.md
    why-and-what.md
    docs/
      FIRST_HOSTING_MILESTONE.md        # completed hosting milestone
      PROJECT_PLAN.md
      ARCHITECTURE_STUDY.md
      EXPERIMENTS.md
      LEARNING_PROGRESS.md
    notebooks/
      00_Qwen4_Ollama_Gradio_Original.ipynb       # first run, archived
      01_Qwen4_Ollama_Gradio_Reproducible.ipynb   # cleaned, not rerun
      00_Architecture_Walkthrough.ipynb           # planned, CPU
      01_Qwen4_A100_Inference.ipynb                # planned, GPU
    scripts/
      inspect_hardware.py                   # planned
      run_experiments.py                   # planned
    results/                               # created only for real results

The two Ollama notebooks and hosting report now exist; the separate architecture notebooks and research scripts above remain proposed. Avoid presenting the cleaned notebook as independently verified or the archived first-run evidence as a controlled measurement.

## Five questions that define success

1. Why is sparse MoE compute not the same as sparse model storage?
2. What do Gated DeltaNet and Qwen Sparse Attention change relative to CS336 dense attention?
3. How does the PLE table alter disk, page cache, host RAM and GPU-memory accounting?
4. How do partial CPU expert offloading and context length change measured behavior on the allocated A100?
5. Which initial beliefs were confirmed, contradicted, or left unresolved by the actual data?

## References

[Qwen4 model card](https://huggingface.co/Qwen/Qwen4-35B-A3B) · [Hugging Face Qwen4 architecture overview](https://huggingface.co/blog/qwen4) · [GGUF](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF) · [llama.cpp](https://github.com/ggml-org/llama.cpp) · [CS336 Track 3](https://github.com/xqzr2000/Stanford-CS336-Llama-Adaptation)
