# Introduction: Qwen4-35B-A3B on Google Colab A100

> Current learning guide, revised December 22, 2026. Replaces the earlier L4 deployment introduction. See [README](README.md), [project plan](docs/PROJECT_PLAN.md), and the original [L4 plans](docs/archive/qwen4_35b_a3b_on_colab_l4_deployment_github_plan_v2.md).
## Who We Are

We are Russell and the AI agents he works with. **Russell directs the learning and makes project decisions**: he sets the goals, asks and evaluates questions, chooses the experiments, and reviews the results. **AI agents assist with research, technical explanations, planning, coding, troubleshooting, and much of the writing.**

Our work develops through discussion and revision. We use **“we”** for shared planning, investigation, and project work, without implying that every contributor performed every action. When the distinction matters, we identify who ran an experiment, verified a result, made a decision, or drafted a particular artifact. We name individual AI agents when their contribution is relevant.

Personal experiences and reflections belong to Russell: we use **“I”** only for words he has provided or reviewed and adopted as his own. AI-drafted documentation and experimental claims should be transparent and supported by actual work, not presented as firsthand AI experience.



## Why we are doing this

This project is a follow-up to [Stanford CS336 Llama Adaptation](https://github.com/xqzr2000/Stanford-CS336-Llama-Adaptation), especially [Track 3 Chat](https://github.com/xqzr2000/Stanford-CS336-Llama-Adaptation/blob/main/notebooks/Track3_Chat.ipynb). Track 3 already trained a 1.38B-parameter Llama-style model, applied SFT and DPO, released models to Hugging Face, and demonstrated loading and local generation in Colab. Repeating a download-and-chat notebook with Qwen 4 would not add much learning.

The new question is how a modern sparse MoE model is organized and how its architectural choices appear in an inference system. An A100 is a laboratory rather than the target of a hardware-fitting contest.

## Model and files

| Source | Purpose |
| --- | --- |
| [Official Qwen model](https://huggingface.co/Qwen/Qwen4-35B-A3B) | Architecture, model card, tokenizer/processor, upstream weights |
| [ggml-org GGUF](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF) | A single Q4_K_M quantization for Colab experiments |
| [llama.cpp](https://github.com/ggml-org/llama.cpp) | CUDA inference, local HTTP service, memory/offload controls |
| [Hugging Face architecture walkthrough](https://huggingface.co/blog/qwen4) | Explanation of hybrid attention, MoE, PLE and residual streams |

As of December 20, 2026, the GGUF listing describes Q4_K_M as about **32.9 GB on disk**. This number is **not** the model's GPU VRAM requirement. The GGUF contains mixed quantization and a very large PLE table which the reference llama.cpp configuration can access lazily from disk. We will record actual weights, runtime caches, CPU RSS, file-cache behavior, and VRAM separately. Do not hardcode earlier estimates.

## What is architecturally new?

- **Sparse MoE:** 256 routed experts are available in each relevant block; a token selects eight routed experts plus a shared expert. Active compute and stored parameter count are different quantities.
- **Hybrid attention:** 40 decoder layers are organized into ten groups of three Gated DeltaNet layers followed by one Qwen Sparse Attention layer. Track 3 alternates three sliding-window layers with one full-context layer.
- **PLE:** A roughly 20.5B-parameter per-layer n-gram embedding table, accessed sparsely in the second decoder layer. Its storage and caching behavior is an explicit inference study.
- **Gated residuals:** Four streams with learned mixing and update gates, beyond the single residual stream used in the CS336 baseline.
- **Optional MTP and vision:** Important parts of the model family, but not prerequisites for the three core learning experiments.

The official model card uses approximately 35B main model parameters, approximately 3B active in the core model (Hugging Face reports approximately 3.8B active without fully explaining the difference), plus roughly 20.5B PLE parameters and an optional roughly 2B MTP head. Record the counting convention instead of claiming a single universal parameter total.

## Colab A100 versus L4

Colab GPU type, VRAM, system RAM, disk space, and compute-unit rate vary. The notebook must detect the actual allocation; it must not assume 40 GB, 80 GB, high RAM, a fixed disk quota, or a fixed CU/hour rate. If an A100 is unavailable, stop before downloading large files; do not silently substitute an L4 or H100.

An A100 may allow most compute-intensive tensors to stay on GPU and shifts the project away from multi-tier recovery. We will still examine **one** selected CPU MoE offload setting to see how placement changes memory and speed. A model-loading success alone is not the learning objective.

## Operational boundaries

- All inference is private to the Colab VM on 127.0.0.1; this is **not** an always-on service.
- Use the official GGUF Q4_K_M only; do not sweep quantizations or train weights.
- Pin a working llama.cpp revision and GGUF revision **after the first successful compatibility test**. Exact flags require confirmation against that build's help output.
- Log the executed command, hardware, context, memory, latency, and failures.
- Keep architectural claims grounded in upstream sources or code; distinguish observed behavior from inference or speculation.

## Reading order

1. [README](README.md) — rationale, project status, and learning outcomes.
2. [Architecture study](docs/ARCHITECTURE_STUDY.md) — completed [CPU walkthrough](notebooks/02_Qwen4_Architecture_Walkthrough_CPU.ipynb) comparing Qwen4 with Track 3.
3. [Experiment protocol](docs/EXPERIMENTS.md) — predictions, measured quantities, and stop/go gates.
4. [Project plan](docs/PROJECT_PLAN.md) — milestones and completion criteria.

Sources reviewed December 20, 2026: [Qwen model card](https://huggingface.co/Qwen/Qwen4-35B-A3B), [Hugging Face explanation](https://huggingface.co/blog/qwen4), [GGUF readme](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF), [Colab FAQ](https://research.google.com/colaboratory/faq.html).
