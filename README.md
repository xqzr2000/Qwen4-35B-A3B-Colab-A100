# Qwen4-35B-A3B on Colab A100

After training a 1.38B-parameter Transformer in [CS336 Track 3](https://github.com/xqzr2000/Stanford-CS336-Llama-Adaptation), I wanted to understand what changes when each token selects its own experts and different layers handle context in different ways.

Working with ChatGPT, the Colab agent (powered by Gemini), and Codex, we turned that curiosity into a structured investigation of Qwen4's architecture. After v1.0.0, Claude reviewed and rewrote the walkthrough. [See who did what](agent-handoff/README.md#who-we-are). We planned experiments, tested predictions on Colab A100s, independently reviewed the results, and preserved both our findings and their limitations. My goal was to learn how this model works; our shared work made that learning process reproducible and useful to others.

## Want to learn this project in detail? Start here

**[Read the walkthrough: How Qwen4 works, and what we measured](notebooks/README.md)**

It is the one page to read. It explains mixture of experts, hybrid attention, the phrase table and residual streams from the basics, sets each one beside the 1.38B model we trained, and then tests the ideas against real A100 logs. You don't need a GPU or a download.

| If you want | Go to |
| --- | --- |
| The findings in five minutes | [The short version](notebooks/README.md#the-short-version) |
| To understand the architecture | [Parts 1–5: the ideas](notebooks/README.md#the-ideas) |
| To see how we tested it | [Parts 6–10: the evidence](notebooks/README.md#the-evidence) |
| To run something yourself, on a CPU | [Notebook 02: routing](notebooks/02_Qwen4_Architecture_Walkthrough_CPU.ipynb) · [Notebook 06: the measurements](notebooks/06_Qwen4_M4_Synthesis_CPU.ipynb) |
| To audit the raw records | [Results index](results/README.md) · [M4 synthesis](docs/M4_SYNTHESIS.md) |

The rest of this page is the project record: why it exists, what each milestone did, and how we work.

## What we found

| Question | What we observed |
| --- | --- |
| [Where do the 33 GB go?](results/memory_breakdown/README.md) | Experts are 55% of the file and all sat on the GPU. The phrase-lookup table (PLE) is 35% and stayed on the CPU side. *Added after v1.0.0.* |
| [Can CPU experts save GPU memory?](results/m2_20261222T194723Z_731d00/README.md) | Requesting eight layers saved 3,354 MiB of sampled GPU memory. Median decode fell from 106.74 to 72.27 tokens/s. Exact placement remains open. |
| [Does doubling capacity slow a short prompt?](results/m3_20261223T024704Z_cf433b/README.md) | At 299 tokens, 4K → 8K added 100 MiB at readiness. Median prefill changed by 0.947 ms. |
| [Does Q8 take twice the memory of Q4?](docs/M4_SYNTHESIS.md#4--why-didnt-q8-double-the-footprint) | In the separate 4K bonus comparison, Q8_0 used 1.49× the disk space and 1.73× the highest sampled GPU memory of Q4_K_M. |

### New after v1.0.0 · Phase 2 on A100 and L4

We extended the architecture study into an inference-systems experiment: [M5–M7 reviewed evidence](results/phase2_m5_m7/README.md) and [educational walkthrough](notebooks/README.md#phase-2--what-we-learned-from-cpu-and-gpu-placement).

With a pinned Q4_K_M model and the same 74-token prompt, we compared all-GPU versus eight CPU expert layers on an **A100-40GB and an L4**. M7's verbose logs now show the 24 selected expert tensors moved to the host path; the `CUDA0` model buffer fell by exactly **3,456 MiB** and sampled device VRAM by **3,354 MiB (A100)** or **3,352 MiB (L4)**. L4 all-GPU serving also succeeded. The costs were measurable: A100 decode changed from **108.84 → 74.46 tok/s**, and L4 from **56.95 → 45.33 tok/s**; prompt prefill suffered proportionally more.

This **post-release work** does not alter the frozen M0–M4 evidence or retroactively verify the historical M2 tensor map. The three new executed notebooks and the integrity-checked evidence review are proposed in a separate PR. Further paid tests, including optional M7b, remain unapproved.

**M4 accepted · December 23, 2026.** After the CPU synthesis and [independent review](results/m4_review/README.md) passed offline checks, we closed the architecture-focused study following merged [PR #23](https://github.com/xqzr2000/Qwen4-35B-A3B-Colab-A100/pull/23). [v1.0.0 release notes](docs/releases/v1.0.0.md) document the scope and limitations. No A100 or model download is needed to follow the evidence.

[Who We Are](agent-handoff/README.md#who-we-are) · [Prompts for each agent](#prompts-for-each-agent) · [Current handoff](agent-handoff/HANDOFF.md)

## First hands-on milestone — December 20, 2026

I ran [our original Colab notebook](notebooks/00_Qwen4_Ollama_Gradio_Original.ipynb) on an **NVIDIA A100-SXM4-40GB** with **Ollama**, the model tag `qwen4:35b-a3b`, a localhost **OpenAI-compatible chat API**, and a **Gradio streaming chat interface**. I asked the model about London's weather and Charles Dickens's works. It responded to both, and the replies felt **fast and smooth** to me. The notebook preserves the environment check and Gradio launch/closure outputs; our hosting report preserves the two conversations separately.

This is our **first qualitative self-hosting milestone**, not a speed benchmark or a completed MoE study. The weather example lacked live data because the application has **no weather tool or tool-calling integration**; we did not establish whether the underlying model supports tool calling. We have **no measured tokens/s, peak VRAM, CPU-offload figures or context-length comparison** from this attempt.

We preserved the original notebook and added a [reproducible edition](notebooks/01_Qwen4_Ollama_Gradio_Reproducible.ipynb) with safer localhost/share defaults, setup checks and a completion smoke test. **Notebook 01 still needs an A100 retest.** See the [first hosting milestone report, including my two conversation transcripts](docs/FIRST_HOSTING_MILESTONE.md).

## Why this project exists

In [Track 3 of my Stanford CS336 Llama Adaptation project](https://github.com/xqzr2000/Stanford-CS336-Llama-Adaptation), we trained a **1.38B-parameter** model from scratch to a GPT-2 XL-level CORE milestone, then applied **supervised fine-tuning (SFT)** and **direct preference optimization (DPO)**, released both chat-model weights on Hugging Face, and demonstrated them on a Colab T4 in [Track3_Chat.ipynb](https://github.com/xqzr2000/Stanford-CS336-Llama-Adaptation/blob/main/notebooks/Track3_Chat.ipynb).

My original learning question, recorded in our December 6 plan, was whether Qwen4-35B-A3B could fit on a **24 GB L4**. We proposed quantizing weights, lazily loading the n-gram table, and offloading MoE experts to CPU. But Track 3 already covered much of the basic download/load/chat workflow that the L4 notebook would have repeated. It did **not** cover MoE execution, hybrid attention, or CPU/GPU memory placement. Those were the subjects I still wanted to understand, so we changed the learning objective.

After discussing the tradeoffs with ChatGPT, I renamed the repository for **Colab A100**, and we changed the question from **'Can we make a big model fit on a small GPU?'** to:

> **How does Qwen4's sparse MoE and hybrid attention architecture work, and what can we learn by running it on one A100?**

The GPU is the laboratory, not the achievement. My goal was to understand the architectural decisions, using the dense Llama model from Track 3 as a starting point. Together, we translated that goal into explanations, specific predictions, and a small set of measurements. [Full rationale](why-and-what.md).

## What makes Qwen4 worth studying

| Design | Question for this project |
| --- | --- |
| **Sparse Mixture-of-Experts** | Why do all experts need storage when only eight routed experts plus one shared expert work on each token? |
| **Hybrid attention** | What changes when three Gated DeltaNet layers alternate with one sparse attention layer, compared with Track 3’s sliding-window and full attention pattern? |
| **Per-Layer N-gram Embeddings (PLE)** | How can a ~20.5B-parameter lookup table be used without keeping the whole table in GPU VRAM? |
| **Four gated residual streams** | How does information mixing differ from the residual path in our CS336 Llama model? |
| **Quantized inference** | Where are weights and runtime caches located, and what happens when selected expert weights move to CPU? |

The official [Qwen4 model card](https://huggingface.co/Qwen/Qwen4-35B-A3B) and [Hugging Face architecture explanation](https://huggingface.co/blog/qwen4) describe 40 decoder layers (10 repeats of 3 Gated DeltaNet + 1 Qwen Sparse Attention), 256 routed experts, top-8 routing plus a shared expert, four gated residual streams, and the PLE table. Parameter figures depend on which components are counted: roughly 35B core-model parameters plus the PLE and optional MTP components.

## What the CPU walkthrough showed

In the [executed notebook](notebooks/02_Qwen4_Architecture_Walkthrough_CPU.ipynb), five mock tokens each selected two experts. Together they used six of the eight available experts. Each token used **2,048 of 8,192 expert weights**. The other weights stayed available for later tokens.

The Qwen4 worksheet applies the same distinction to the published model dimensions. Across 40 layers, eight selected experts and one shared expert per layer account for **1.13B active expert weights out of 32.34B stored**. These figures cover expert matrices only. The M1 run below gives us device-wide readings for one configuration.

I ran the original on Colab CPU with help from the Colab agent, powered by Gemini. Codex checked the sources and reran the revised notebook on CPU. See the [run notes](docs/LEARNING_PROGRESS.md) and [architecture comparison](docs/ARCHITECTURE_STUDY.md).

## M1 · What happened on the A100

With help from the Colab agent, powered by Gemini, I loaded the three Q4_K_M shards on local SSD. The server could not bind port 8080, so they used `127.0.0.1:8081`. The health check returned HTTP 200 after 9.01 seconds. A separate chat request returned a two-sentence answer in 1.32 seconds. The server exited cleanly.

The GGUF occupied **30.64 GiB on disk**. Device VRAM use went from 6 MiB before launch to **20,696 MiB after readiness**, then 20,726 MiB after the answer and 6 MiB after shutdown. The samples show why file size alone cannot predict GPU usage. They cannot tell us which experts or pages were resident, or how high memory use rose between samples. A [later analysis](results/memory_breakdown/README.md) of the M3 logs explains the gap: the PLE table stayed off the GPU.

[Read the prompt, answer, telemetry and evidence review](results/m1_20261222T062337Z/README.md). The accepted M1 evidence includes both the original notebook and its supporting run files. The response was a smoke test.

## M2 · What changed with CPU expert placement?

We ran a fresh baseline with `--n-cpu-moe 0` and compared it with `--n-cpu-moe 8` on the same A100. Each server handled one warmup and three measured requests. The only change to the command was the requested number of layers with CPU expert weights.

| Measurement | GPU-first | Eight layers requested on CPU |
| --- | ---: | ---: |
| Highest sampled device VRAM | 20,726 MiB | 17,372 MiB |
| Highest server RSS during measured requests | 1,996 MiB | 4,429 MiB |
| Median decode using notebook token counts | 106.74 tok/s | 72.27 tok/s |

The largest server RSS readings came during loading. During generation, the server used more resident host memory with the CPU request. Only the second log records a CPU override, and neither lists final tensor assignments. [See the memory chart, both answers and the evidence review](results/m2_20261222T194723Z_731d00/README.md).

## M3 · Does reserving more context slow down a short request?

We sent the same 299-token input at 4K and 8K. The larger window reserved another 80 MiB for the main cache and 20 MiB for keys alone. Median prefill went from 218.5 to 219.4 ms. On that same 8K server, a longer prompt took 1,436.8 ms. Its 4,739 tokens fell 61 below our planned minimum. [Inspect the logs and timing calculations](results/m3_20261223T024704Z_cf433b/README.md).

## Study progress

| Milestone | Status | Evidence |
| --- | --- | --- |
| M0 · Architecture (Study 0) | Complete on CPU | Toy routing, expert and cache calculations, four-stream shape checks |
| M1 · A100 setup | Passed | [Pinned build, Q4_K_M shards, health check and completion](results/m1_20261222T062337Z/README.md) |
| M2 · Placement (Study 1) | Complete for the requested settings. Exact placement unverified. | [A100 results and limitations](results/m2_20261222T194723Z_731d00/README.md) · [Plan](docs/M2_EXPERIMENT_PLAN.md) |
| M3 · Context (Study 2) | Complete with a prompt-length deviation | [4K/8K capacity and prompt work](results/m3_20261223T024704Z_cf433b/README.md) · [Plan](docs/M3_EXPERIMENT_PLAN.md) |
| M4 · Synthesis | Complete and accepted; offline CPU review verified | [Synthesis](docs/M4_SYNTHESIS.md) · [Review and corrections](results/m4_review/README.md) · [Frozen plan](docs/M4_SYNTHESIS_PLAN.md) |

[Study 3](docs/EXPERIMENTS.md) on MTP speculative decoding remains optional and outside M4.

## Prompts for each agent

I choose the research question with ChatGPT, work through the notebook with the Colab agent (powered by Gemini), and review separate plan and results pull requests. **The plan PR must merge before Colab starts; the results PR follows an executed notebook and independent evidence review.** Our default convention uses Codex for both PRs, but at my request ChatGPT prepared the [M2 plan](docs/M2_EXPERIMENT_PLAN.md) and [M3 plan](docs/M3_EXPERIMENT_PLAN.md) directly. We adopted this evidence-first workflow after [M0](agent-handoff/README.md#who-did-what-in-m0), when a source review caught a diagram error that the notebook tests missed.

These prompts describe the process for future studies. For the current review, see the [handoff](agent-handoff/HANDOFF.md).

### 1. ChatGPT · Plan in Hosting-Qwen

```text
Read AGENTS.md, agent-handoff/HANDOFF.md and docs/LEARNING_PROGRESS.md on main at
https://github.com/xqzr2000/Qwen4-35B-A3B-Colab-A100
Discuss the evidence and open questions with me. Help me choose one next test.
After we agree, draft the HANDOFF.md update for Codex. Include the question,
prediction, notebook, steps, controls, stop conditions and evidence to save.
Suggest changes to AGENTS.md only if our working agreements have changed.
```

### 2. Codex · Open the plan PR

I bring the agreed ChatGPT draft to Codex.

```text
Use https://github.com/xqzr2000/Qwen4-35B-A3B-Colab-A100
Read AGENTS.md and agent-handoff/HANDOFF.md. Check main and open PRs.
Check my draft against docs/PROJECT_PLAN.md and docs/EXPERIMENTS.md.
Flag any conflicts. Update HANDOFF.md in place and mark the experiment as planned.
Include any agreed changes to AGENTS.md. Open a plan PR for my review.
Leave it unmerged and do not start a run.
```

### 3. Colab agent, powered by Gemini · Prepare and run the notebook

I merge the plan PR before starting this step. The executed notebook is the only file I bring back to Codex.

```text
Read AGENTS.md and agent-handoff/HANDOFF.md from the same merged main commit at
https://github.com/xqzr2000/Qwen4-35B-A3B-Colab-A100
Check that the agreed plan is on main. If it is missing, stop and tell me.
Prepare the notebook on CPU first.
Wait for my go-ahead before using paid compute. Follow the plan and stop conditions.
Record the plan commit, who ran it, date, hardware, versions, settings, commands,
outputs, measurements with units, deviations and errors inside the notebook.
Keep partial results if the run fails. Remove secrets and private links.
Return only the executed .ipynb with its outputs saved.
```

### 4. Codex · Analyze the run and open the results PR

I attach the executed notebook to a new or continuing Codex chat.

```text
Use https://github.com/xqzr2000/Qwen4-35B-A3B-Colab-A100
Read AGENTS.md and agent-handoff/HANDOFF.md. Compare the attached notebook
with the plan at the recorded commit and check for later changes on main.
Explain what the outputs establish, what failed and what is still uncertain.
Flag missing evidence and distinguish your own checks from the Colab run.
Update the notebook record, learning log, handoff and relevant status pages.
Open a separate results PR for my review and leave it unmerged.
```

## Historical GPU experiment method (not required for M4)

For an **independently approved future GPU study**, use the [M1 build and model revisions](results/m1_20261222T062337Z/README.md) as a starting point. The earlier Ollama chat and the single M1 request serve different purposes. M2 used its own repeated baseline. **M4 does not execute any of these GPU steps**.

- **GPU:** whichever A100 configuration Colab actually allocates; detect VRAM, host RAM, disk, and current CU/hour rather than assuming capacity.
- **Controlled studies use one quantization:** [ggml-org Q4_K_M GGUF](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF), listed at approximately **32.9 GB on disk** as of December 20, 2026. Disk bytes do not equal live GPU VRAM; the large PLE table can be read lazily.
- **Inference engine:** a tested and pinned CUDA-enabled [llama.cpp](https://github.com/ggml-org/llama.cpp) build with Qwen4 support, hosting a local OpenAI-compatible API on 127.0.0.1.
- **Experimental discipline:** predict first, collect one warmup plus measured repeats, record flags and environment, then explain what the results do and do not prove. The completed [M2 plan](docs/M2_EXPERIMENT_PLAN.md) controls the historical placement experiment; the [M3 plan](docs/M3_EXPERIMENT_PLAN.md) specified the 4K/S, 8K/S, 8K/L measurements, readiness-phase cache evidence, and budget/stop gates.

## Repository reading guide

| File | Purpose |
| --- | --- |
| [Why and what](why-and-what.md) | The personal and technical reason for changing the plan after Track 3 |
| [Introduction](introduction_to_deploying_qwen4_35b_a3b.md) | Sources, model components, Colab constraints and deployment boundaries |
| [Detailed A100 project plan](docs/PROJECT_PLAN.md) | Objectives, scope, milestones, exit criteria and proposed file structure |
| [Architecture study](docs/ARCHITECTURE_STUDY.md) | Track 3 comparison and M0 results |
| [Experiment protocol](docs/EXPERIMENTS.md) | Hypotheses, controlled variables, measurements and failure-handling |
| [M2 experiment plan](docs/M2_EXPERIMENT_PLAN.md) | Controls, evidence requirements and stop conditions for the [recorded comparison](results/m2_20261222T194723Z_731d00/README.md) |
| [M3 experiment plan](docs/M3_EXPERIMENT_PLAN.md) | Original controls and predictions for the [measured comparison](results/m3_20261223T024704Z_cf433b/README.md) |
| [M4 CPU-only synthesis plan](docs/M4_SYNTHESIS_PLAN.md) | Frozen inputs, offline checks, notebook 06 specification and evidence-review gates |
| [Current handoff](agent-handoff/HANDOFF.md) | Evidence, outstanding questions and acceptance decision |
| [Learning progress](docs/LEARNING_PROGRESS.md) | Hosting history, M0–M4 evidence and limitations |
| [First A100 hosting milestone](docs/FIRST_HOSTING_MILESTONE.md) | Actual hardware evidence, user-reported successful chat, two transcripts, limitations and next steps |
| [Illustrated walkthrough](notebooks/README.md) | **Start here to learn the project.** The architecture from the basics, compared with Track 3, then the measurements and notebook guide |
| [Engineering notes](docs/ENGINEERING_NOTES.md) | Storage, serving, shutdown and debugging choices, and what to check before repeating a GPU run |
| [Memory breakdown](results/memory_breakdown/README.md) | Post-release analysis of where the 33 GB go, with a script that rebuilds it |
| [Original Ollama + Gradio Colab](notebooks/00_Qwen4_Ollama_Gradio_Original.ipynb) | Unmodified seven-cell first-run record, including observed output and shutdown |
| [Reproducible Ollama + Gradio Colab](notebooks/01_Qwen4_Ollama_Gradio_Reproducible.ipynb) | Cleaned notebook with safer sharing defaults and a live completion check; **not yet rerun** |
| [CPU architecture walkthrough](notebooks/02_Qwen4_Architecture_Walkthrough_CPU.ipynb) | Executed M0 notebook with five figures and worked examples |
| [03 · Qwen4 inference (CPU)](notebooks/03_Qwen4_Inference_CPU.ipynb) | CPU checks by default, with an opt-in repeat of the M1 setup |
| [03 · Qwen4 inference (A100)](notebooks/03_Qwen4_Inference_A100.ipynb) | View the saved Colab outputs only. GPU work is enabled. |
| [04 · CPU preparation](notebooks/04_Qwen4_M2_Expert_Placement_CPU.ipynb) and [A100 export](notebooks/04_Qwen4_M2_Expert_Placement_A100.ipynb) | Executed M2 records. View saved A100 outputs only. GPU work is enabled. |
| [05 · CPU checks](notebooks/05_Qwen4_M3_Context_CPU.ipynb) and [A100 export](notebooks/05_Qwen4_M3_Context_A100.ipynb) | M3 context study. View saved A100 outputs only. GPU work is enabled. |
| [A100-80GB bonus report](results/bonus_a100_80gb_20261223T031653Z/README.md) | Exploratory 16K–128K settings, PLE lazy modes and Q8_0, separate from M3 |
| [06 · M4 CPU synthesis](notebooks/06_Qwen4_M4_Synthesis_CPU.ipynb) | Executed offline review, corrected counts and figures. [Original export and changes](results/m4_review/README.md). |
| [Experiment results](results/README.md) | Evidence index with key measurements, limitations and links to original run folders |
| [M1 run record](results/m1_20261222T062337Z/README.md) | Original export, full response, resource snapshots and discrepancies |
| [Archived L4 plan v1](docs/archive/qwen4_35b_a3b_on_colab_l4_deployment_github_plan.md) / [v2](docs/archive/qwen4_35b_a3b_on_colab_l4_deployment_github_plan_v2.md) | Superseded December 6 plans, retained in `docs/archive/` as project history |

## M4 · What we can reproduce without an A100

The [reviewed notebook](notebooks/06_Qwen4_M4_Synthesis_CPU.ipynb) reconstructs the reported comparisons from saved inputs and verifies 119 file digests. It keeps the A100-40GB studies, A100-80GB context experiment and [bonus exploration](results/bonus_a100_80gb_20261223T031653Z/README.md) separate. The largest bonus prompt was 1,841 tokens even at 128K capacity. Testing retrieval near the limit, tracing tensor placement and scoring quantization quality would each need a new plan.

## What this learning journey leaves behind

I started this project to understand a model architecture, not merely to demonstrate that a large model could run. Our notebooks, measurements, reviews, and corrections show how we investigated the questions—not just the final answers. The distinction between stored and active expert weights, the observed memory/throughput tradeoff, and the difference between context capacity and actual prompt work are now documented with their limits. Readers can follow the [illustrated walkthrough](notebooks/README.md) and [M4 synthesis](docs/M4_SYNTHESIS.md) without reproducing the paid A100 runs.

## Sources and credits

I chose what I wanted to learn and made the decisions about experiments, GPU use, and which results to accept. The technical work was collaborative: ChatGPT helped with research, planning, interpretation, and writing; the **Colab agent, powered by Gemini**, worked with me on Colab and produced the original CPU synthesis; and Codex independently checked the evidence, corrected and reran the revised CPU analysis, and prepared results for review. After v1.0.0, **Claude** reviewed and rewrote the walkthrough, edited this page to match, and did the memory breakdown. Claude did not plan, run or review the M0–M4 experiments. We credit those contributions rather than presenting the work as mine alone. [Who worked on each part](agent-handoff/README.md#who-worked-on-each-part)

- [Qwen4-35B-A3B official model card](https://huggingface.co/Qwen/Qwen4-35B-A3B) and [Hugging Face release / architecture explanation](https://huggingface.co/blog/qwen4).
- [ggml-org Qwen4 GGUF](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF) and [llama.cpp](https://github.com/ggml-org/llama.cpp).
- [Google Colab FAQ](https://research.google.com/colaboratory/faq.html) for variable hardware and resource limits.
- [Our CS336 Track 3 repository](https://github.com/xqzr2000/Stanford-CS336-Llama-Adaptation) and [T4 chat notebook](https://github.com/xqzr2000/Stanford-CS336-Llama-Adaptation/blob/main/notebooks/Track3_Chat.ipynb).

Independent educational study; no affiliation with or endorsement from Qwen, Hugging Face, Stanford, or Google.
