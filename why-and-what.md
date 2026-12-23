# Why this project changed: from fitting a model to understanding it

> Rationale updated after M4 acceptance, December 23, 2026. Supersedes the original L4-oriented version of this document. The two earlier L4 planning documents remain in this repository as historical context.

[Who We Are](agent-handoff/README.md#who-we-are)

## Original idea (December 6, 2026)

I began with the question of whether I could run Qwen4-35B-A3B on a single Colab L4 GPU with approximately 24 GB nominal VRAM. The attraction was the memory problem: a model larger than the available VRAM forces us to think about quantization, storage, and CPU/GPU placement.

Together, we drafted a plan to use GGUF quantization, lazy PLE access, partial CPU expert offloading, fallback launch profiles, and benchmarks. This was a learning proposal about **self-hosting under tight hardware constraints**, not yet an executed result.

## What changed on December 20

In our [CS336 Track 3](https://github.com/xqzr2000/Stanford-CS336-Llama-Adaptation) work, we trained a 1.38B-parameter model from scratch to a GPT-2 XL-level CORE milestone, then applied SFT and DPO. We released both chat-model weights and demonstrated them through a [Colab T4 chat notebook](https://github.com/xqzr2000/Stanford-CS336-Llama-Adaptation/blob/main/notebooks/Track3_Chat.ipynb).

That experience covered much of what I originally wanted from the L4 project: downloading weights, loading a model on a GPU, and interacting with it. It did **not** cover GPU/CPU MoE placement, production-style model serving, or Qwen4's hybrid architecture. Those remained distinct questions worth studying.

After discussing the tradeoffs with ChatGPT, I chose to target whichever A100 Colab allocates instead of the 24 GB L4. With more VRAM, simply making Q4_K_M fit was a less distinctive challenge. I wanted to understand the model architecture; together, we changed the experiments to serve that learning goal.

## Research question

**How does a modern hybrid-attention sparse MoE language model work, and how do its memory and inference behaviors differ from the dense Llama model we built in CS336?**

Qwen4 is useful for this because its decoder combines 256-expert top-8 MoE routing, three Gated DeltaNet layers per sparse-attention layer, a large n-gram embedding table (PLE), and gated multi-stream residual connections. We can study these concepts from the official configuration and code, then use A100 experiments to observe practical effects.

## What has happened since the plan revision

I started with a **self-hosted chat** using Ollama and Gradio on Colab A100-40GB. I asked about London's weather and Charles Dickens's works. The model replied to both questions, and the conversation felt fast and smooth to me. We preserved the [original notebook](notebooks/00_Qwen4_Ollama_Gradio_Original.ipynb), added a [reproducible edition that has not yet been retested](notebooks/01_Qwen4_Ollama_Gradio_Reproducible.ipynb), and documented the transcripts in our [hosting report](docs/FIRST_HOSTING_MILESTONE.md). That milestone demonstrated the interface and serving workflow; it did **not** establish MoE routing, memory placement, or hybrid-attention behavior.

Next, we completed an M0 CPU architecture walkthrough, the M1 A100 inference smoke test, the M2 CPU expert placement-request comparison, and the M3 context-capacity experiment. The M4 CPU synthesis and independent review brought the architecture-focused study to a documented, accepted conclusion. The evidence still has boundaries: exact M2 tensor placement was not established, and the M3 long prompt missed its planned length minimum by 61 tokens.

## How the studies fit together

1. **M0 · Architecture on CPU.** We built a toy top-k MoE router and compared Qwen4's expert and cache behavior with the dense feed-forward model from CS336 Track 3. [CPU walkthrough](notebooks/02_Qwen4_Architecture_Walkthrough_CPU.ipynb).
2. **M1–M2 · Inference and placement on A100.** We established a reproducible Q4_K_M serving baseline and compared requested CPU expert placement with GPU-first settings, recording a memory/throughput tradeoff without claiming exact tensor residency. [M1 evidence](results/m1_20261222T062337Z/README.md) · [M2 evidence](results/m2_20261222T194723Z_731d00/README.md).
3. **M3 · Context capacity versus prompt work.** We compared 4K and 8K settings with the same short input and recorded a separate longer-prompt observation, including its deviation from plan. [M3 evidence](results/m3_20261223T024704Z_cf433b/README.md).
4. **M4 · Synthesis and review.** We reconstructed the archived results on CPU, checked the underlying evidence, corrected accounting and interpretation errors, and separated established findings from open questions. [M4 synthesis](docs/M4_SYNTHESIS.md) · [Independent review](results/m4_review/README.md).

## Deliberate omissions

No fine-tuning, no agent integration, no multiquant benchmark sweep, no broad correctness leaderboard, no production deployment, no promise of an always-on service. Vision and MTP are background topics; an MTP demonstration is optional only if the three core studies are complete.

## The portfolio story

Track 3 documents how we **built, trained, post-trained, evaluated, and released** a dense language model. I began this Qwen4 study because I wanted to learn how a much larger sparse MoE model works, not simply repeat a downloaded-model demonstration. Working with AI collaborators, we read the architecture, made predictions, ran controlled tests, and checked the evidence before accepting conclusions.

This is my learning journey and our collaborative engineering record. I chose the questions to investigate and approved the experiments. ChatGPT helped with research and planning, the Colab agent (powered by Gemini) helped me carry out the Colab work, and Codex independently reviewed the evidence and prepared repository changes. After v1.0.0, Claude reviewed and rewrote the walkthrough and analyzed where the model's 33 GB go. Our [Who We Are convention](agent-handoff/README.md#who-we-are) distinguishes shared work from individual contributions.

**Status.** M0–M4 are complete and accepted as an architecture-focused study, with the recorded limitations intact. We did not verify exact M2 tensor placement, stress-test context retrieval near the advertised limit, or establish quantization quality. Those would require separate future studies rather than retroactive claims about the completed work.

Further reading: [README](README.md) | [Detailed plan](docs/PROJECT_PLAN.md) | [Experiments](docs/EXPERIMENTS.md)
