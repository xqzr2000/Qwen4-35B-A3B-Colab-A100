# Why this project changed: from fitting a model to understanding it

> Current rationale, December 20, 2026. Supersedes the original L4-oriented version of this document. The two earlier L4 planning documents remain in this repository as historical context.
## Who We Are

We are Russell and the AI agents he works with. **Russell directs the learning and makes project decisions**: he sets the goals, asks and evaluates questions, chooses the experiments, and reviews the results. **AI agents assist with research, technical explanations, planning, coding, troubleshooting, and much of the writing.**

Our work develops through discussion and revision. We use **“we”** for shared planning, investigation, and project work, without implying that every contributor performed every action. When the distinction matters, we identify who ran an experiment, verified a result, made a decision, or drafted a particular artifact. We name individual AI agents when their contribution is relevant.

Personal experiences and reflections belong to Russell: we use **“I”** only for words he has provided or reviewed and adopted as his own. AI-drafted documentation and experimental claims should be transparent and supported by actual work, not presented as firsthand AI experience.



## Original idea (December 6, 2026)

The initial project targeted Qwen4-35B-A3B on one Colab L4 GPU with approximately 24 GB nominal VRAM. A sophisticated memory problem was the attraction: use GGUF quantization, lazy PLE access, partial CPU expert offloading, fallback launch profiles, and benchmarks to run a model larger than the GPU's available VRAM.

That was a reasonable learning proposal when the focus was **self-hosting under tight hardware constraints**. It was not yet an executed result.

## What changed on December 20

The [CS336 Track 3](https://github.com/xqzr2000/Stanford-CS336-Llama-Adaptation) project is now complete. The model was pretrained from random weights to a GPT-2 XL-level CORE milestone, then SFT- and DPO-post-trained; the released weights can be downloaded and used through the [Track 3 Colab T4 chat notebook](https://github.com/xqzr2000/Stanford-CS336-Llama-Adaptation/blob/main/notebooks/Track3_Chat.ipynb). That notebook already verifies exported artifacts, loads both models on Colab, samples answers, and tests multi-turn chat.

This covers much of the **original L4 project's basic hosting/interaction workflow**: obtaining weights, loading them onto available GPU hardware, and generating responses from a released model. It does **not** cover GPU/CPU MoE placement, production-style model serving, or Qwen's hybrid architecture. Those are still distinct subjects; we should not overclaim overlap.

We also decided to target whichever A100 Colab makes available rather than the 24 GB L4. With more VRAM, making Q4_K_M fit becomes a less distinctive core challenge. The model architecture itself becomes the better learning target.

## Current research question

**How does a modern hybrid-attention sparse MoE language model work, and how do its memory and inference behaviors differ from the dense Llama model we built in CS336?**

Qwen4 is useful for this because its decoder combines 256-expert top-8 MoE routing, three Gated DeltaNet layers per sparse-attention layer, a large n-gram embedding table (PLE), and gated multi-stream residual connections. We can study these concepts from the official configuration and code, then use A100 experiments to observe practical effects.

## What has happened since the plan revision

Russell has now run a **first self-hosted chat** with Ollama and Gradio on Colab A100-40GB. He confirmed two successful conversations and characterized the speed as fast and smooth. We preserved his [first notebook](notebooks/00_Qwen4_Ollama_Gradio_Original.ipynb), added an [untested reproducible edition](notebooks/01_Qwen4_Ollama_Gradio_Reproducible.ipynb), and documented the examples in [our hosting report](docs/FIRST_HOSTING_MILESTONE.md). This establishes the initial interface/serving workflow, **not** MoE routing, memory-placement or hybrid-attention findings.

## How the studies fit together

1. **Completed on CPU.** We built a toy top-k MoE router and compared Qwen4 with the dense feed-forward layers in CS336 Track 3.
2. One reproducible Q4_K_M A100 inference server, with a small memory-placement experiment.
3. One controlled context-length experiment to understand hybrid attention's memory and latency implications.
4. A short learning log tying hypotheses, observed measurements, limitations, and revised understanding together.

## Deliberate omissions

No fine-tuning, no agent integration, no multiquant benchmark sweep, no broad correctness leaderboard, no production deployment, no promise of an always-on service. Vision and MTP are background topics; an MTP demonstration is optional only if the three core studies are complete.

## The portfolio story

Track 3 documents how we **built, trained, post-trained, evaluated, and released** a dense language model. This repository is our next learning step: we will **read, reason about, and experimentally investigate** the design of a much larger modern MoE model. It is a continuation of the learning journey, not another downloaded-model demo.

**Progress.** We documented the first A100 Ollama/Gradio chat and completed the [M0 CPU walkthrough](notebooks/02_Qwen4_Architecture_Walkthrough_CPU.ipynb). Controlled `llama.cpp` placement and context tests remain open.

Next: [README](README.md) | [Detailed plan](docs/PROJECT_PLAN.md) | [Experiments](docs/EXPERIMENTS.md)
