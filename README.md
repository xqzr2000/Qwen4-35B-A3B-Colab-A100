# Qwen4-35B-A3B on Colab A100

**Understanding a modern Mixture-of-Experts LLM through architecture study and focused inference experiments.**

**Status: first Ollama + Gradio self-hosted conversation completed on A100 (Russell-confirmed); controlled architecture experiments still planned** · Updated December 20, 2026
## Who We Are

We are Russell and the AI agents he works with. **Russell directs the learning and makes project decisions**: he sets the goals, asks and evaluates questions, chooses the experiments, and reviews the results. **AI agents assist with research, technical explanations, planning, coding, troubleshooting, and much of the writing.**

Our work develops through discussion and revision. We use **“we”** for shared planning, investigation, and project work, without implying that every contributor performed every action. When the distinction matters, we identify who ran an experiment, verified a result, made a decision, or drafted a particular artifact. We name individual AI agents when their contribution is relevant.

Personal experiences and reflections belong to Russell: we use **“I”** only for words he has provided or reviewed and adopted as his own. AI-drafted documentation and experimental claims should be transparent and supported by actual work, not presented as firsthand AI experience.



## First hands-on milestone — December 20, 2026

Russell ran [our original Colab notebook](notebooks/00_Qwen4_Ollama_Gradio_Original.ipynb) on an **NVIDIA A100-SXM4-40GB** with **Ollama**, the model tag `qwen4:35b-a3b`, a localhost **OpenAI-compatible chat API**, and a **Gradio streaming chat interface**. The notebook preserves the environment check and Gradio launch/closure outputs. Russell subsequently confirmed that the model answered questions successfully and supplied two example conversations: one about London weather and one about Charles Dickens. He described the responses as **fast and smooth**.

This is our **first qualitative self-hosting milestone**, not a speed benchmark or a completed MoE study. The weather example lacked live data because the application has **no weather tool or tool-calling integration**; we did not establish whether the underlying model supports tool calling. We have **no measured tokens/s, peak VRAM, CPU-offload figures or context-length comparison** from this attempt.

We preserved the original notebook and added a [reproducible edition](notebooks/01_Qwen4_Ollama_Gradio_Reproducible.ipynb) with safer localhost/share defaults, setup checks and a completion smoke test. **The revised notebook has not been rerun yet.** See the [first hosting milestone report, including Russell's two conversation transcripts](docs/FIRST_HOSTING_MILESTONE.md).

## Why this project exists

In [Track 3 of our Stanford CS336 Llama Adaptation project](https://github.com/xqzr2000/Stanford-CS336-Llama-Adaptation), we trained a **1.38B-parameter** model from scratch to a GPT-2 XL-level CORE milestone, then applied **supervised fine-tuning (SFT)** and **direct preference optimization (DPO)**, released both chat-model weights on Hugging Face, and demonstrated them on a Colab T4 in [Track3_Chat.ipynb](https://github.com/xqzr2000/Stanford-CS336-Llama-Adaptation/blob/main/notebooks/Track3_Chat.ipynb).

Our initial plan for this repository, written December 6, was to fit Qwen4-35B-A3B on a **24 GB L4** by quantizing weights, lazily loading the n-gram table, and offloading MoE experts to CPU. But Track 3 now covers much of the basic download/load/chat workflow that the L4 notebook would have repeated. It did **not** teach MoE execution, hybrid attention, or CPU/GPU memory placement, so there is still something important to learn—but the learning objective needs to change.

After our discussion, Russell renamed the repository for **Colab A100**, and we changed the question from **'Can we make a big model fit on a small GPU?'** to:

> **How does Qwen4's sparse MoE and hybrid attention architecture work, and what can we learn by running it on one A100?**

The GPU is the laboratory, not the achievement. We want to understand the architectural decisions well enough to explain them against a dense Llama baseline, make specific predictions, and test those predictions with a handful of measurements. [Full rationale](why-and-what.md).

## What makes Qwen4 worth studying

| Design | Question for this project |
| --- | --- |
| **Sparse Mixture-of-Experts** | Why do all experts need storage when only eight routed experts plus one shared expert work on each token? |
| **Hybrid attention** | What changes when three Gated DeltaNet layers alternate with one sparse attention layer, instead of conventional full attention? |
| **Per-Layer N-gram Embeddings (PLE)** | How can a ~20.5B-parameter lookup table be used without keeping the whole table in GPU VRAM? |
| **Four gated residual streams** | How does information mixing differ from the residual path in our CS336 Llama model? |
| **Quantized inference** | Where are weights and runtime caches located, and what happens when selected expert weights move to CPU? |

The official [Qwen4 model card](https://huggingface.co/Qwen/Qwen4-35B-A3B) and [Hugging Face architecture explanation](https://huggingface.co/blog/qwen4) describe 40 decoder layers (10 repeats of 3 Gated DeltaNet + 1 Qwen Sparse Attention), 256 routed experts, top-8 routing plus a shared expert, four gated residual streams, and the PLE table. Parameter figures depend on which components are counted: roughly 35B core-model parameters plus the PLE and optional MTP components.

## Three focused architecture studies (still planned)

The Ollama/Gradio hosting milestone is deliberately separate from these proposed controlled experiments. We have **not** completed the CPU architecture walkthrough or the `llama.cpp` offload/context tests below.


| Study | Platform | Evidence we plan to produce |
| --- | --- | --- |
| **1. Architecture walkthrough** | CPU only | Dense vs. MoE comparison, toy top-k router, source-guided explanation of hybrid attention/PLE |
| **2. Memory placement** | Colab A100 | Q4_K_M baseline vs. one partial MoE CPU-offload setting; file size, RAM, VRAM, load and decode observations |
| **3. Context behavior** | Colab A100 | Repeated 4K/8K/16K context tests; cache/memory and prompt-processing measurements |

An optional fourth study may examine **MTP speculative decoding**, but only after the core studies. We are **not** training Qwen, creating an agent backend, building a production service, or conducting a large optimization sweep.

## Hardware and method — planned architecture experiments

**Note:** The first successful hosting run used **Ollama**, not `llama.cpp`. The hardware/method below remains our protocol for future controlled studies.


- **GPU:** whichever A100 configuration Colab actually allocates; detect VRAM, host RAM, disk, and current CU/hour rather than assuming capacity.
- **One model quantization:** [ggml-org Q4_K_M GGUF](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF), listed at approximately **32.9 GB on disk** as of December 20, 2026. Disk bytes do not equal live GPU VRAM; the large PLE table can be read lazily.
- **Inference engine:** a tested and pinned CUDA-enabled [llama.cpp](https://github.com/ggml-org/llama.cpp) build with Qwen4 support, hosting a local OpenAI-compatible API on 127.0.0.1.
- **Experimental discipline:** predict first, collect one warmup plus measured repeats, record flags and environment, then explain what the results do and do not prove.

## Repository reading guide

| File | Purpose |
| --- | --- |
| [Why and what](why-and-what.md) | The personal and technical reason for changing the plan after Track 3 |
| [Introduction](introduction_to_deploying_qwen4_35b_a3b.md) | Sources, model components, Colab constraints and deployment boundaries |
| [Detailed A100 project plan](docs/PROJECT_PLAN.md) | Objectives, scope, milestones, exit criteria and proposed file structure |
| [Architecture study](docs/ARCHITECTURE_STUDY.md) | Questions and source-reading plan, with an explicit CS336 comparison |
| [Experiment protocol](docs/EXPERIMENTS.md) | Hypotheses, controlled variables, measurements and failure-handling |
| [Learning progress](docs/LEARNING_PROGRESS.md) | Dated decision and first-hosting notes; controlled results still outstanding |
| [First A100 hosting milestone](docs/FIRST_HOSTING_MILESTONE.md) | Actual hardware evidence, user-reported successful chat, two transcripts, limitations and next steps |
| [Colab notebooks and working chat demo](notebooks/README.md) | Notebook guide, first self-hosted A100 progress, and Russell's London weather / Charles Dickens conversations |
| [Original Ollama + Gradio Colab](notebooks/00_Qwen4_Ollama_Gradio_Original.ipynb) | Unmodified seven-cell first-run record, including observed output and shutdown |
| [Reproducible Ollama + Gradio Colab](notebooks/01_Qwen4_Ollama_Gradio_Reproducible.ipynb) | Cleaned notebook with safer sharing defaults and a live completion check; **not yet rerun** |
| [Archived L4 plan v1](docs/archive/qwen4_35b_a3b_on_colab_l4_deployment_github_plan.md) / [v2](docs/archive/qwen4_35b_a3b_on_colab_l4_deployment_github_plan_v2.md) | Superseded December 6 plans, retained in `docs/archive/` as project history |

**Evidence available:** an archived executed Colab notebook and two user-supplied successful chat transcripts. **Not yet present:** controlled architecture measurements, benchmark figures, pinned `llama.cpp` A100 results, or verified runs of the cleaned notebook. We will only add those after executing the specific studies.

## Definition of done for the architecture research

The first self-hosted chat is complete, but the following **research deliverables remain open**:


1. Explain top-k MoE routing and active-vs-stored parameters by comparing Qwen4 with our CS336 Llama.
2. Explain Qwen4's Gated DeltaNet, sparse attention, four residual streams, and PLE with traceable sources.
3. Run Q4_K_M on a detected A100, verify a real local inference request, and account separately for disk, RAM, VRAM and caches.
4. Record one controlled offloading comparison and one context-length comparison, including failures or negative results.
5. Publish reproducible observations and limitations, not assumed throughput or exaggerated production claims.

## Sources and credits

- [Qwen4-35B-A3B official model card](https://huggingface.co/Qwen/Qwen4-35B-A3B) and [Hugging Face release / architecture explanation](https://huggingface.co/blog/qwen4).
- [ggml-org Qwen4 GGUF](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF) and [llama.cpp](https://github.com/ggml-org/llama.cpp).
- [Google Colab FAQ](https://research.google.com/colaboratory/faq.html) for variable hardware and resource limits.
- [Our CS336 Track 3 repository](https://github.com/xqzr2000/Stanford-CS336-Llama-Adaptation) and [T4 chat notebook](https://github.com/xqzr2000/Stanford-CS336-Llama-Adaptation/blob/main/notebooks/Track3_Chat.ipynb).

Independent educational study; no affiliation with or endorsement from Qwen, Hugging Face, Stanford, or Google.
