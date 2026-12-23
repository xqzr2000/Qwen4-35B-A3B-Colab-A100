# Qwen4-35B-A3B on Colab A100

**Understanding a modern Mixture-of-Experts LLM through architecture study and focused inference experiments.**

**Current stage — M4 evidence synthesis (planned, CPU only).** Russell approved a final learning/engineering synthesis using existing M0–M3 and bonus evidence. The next Colab task is a **CPU-only notebook**, not a new paid inference run. Read the [M4 plan](docs/M4_SYNTHESIS_PLAN.md) and [copyable Colab handoff](agent-handoff/HANDOFF.md). **Merge the M4 plan PR before asking the Colab agent to start.**

**December 23, 2026 · [M3 results](results/m3_20261223T024704Z_cf433b/README.md).** Doubling context capacity added 100 MiB at readiness on a Colab A100-80GB. With the same short prompt, median prefill changed by less than 1 ms. [See the illustrated comparison](notebooks/README.md#m3--capacity-and-prompt-work).

**December 22, 2026 · [M2 results](results/m2_20261222T194723Z_731d00/README.md).** On one Colab A100, requesting CPU expert weights for eight layers reduced the highest sampled GPU memory by 3,354 MiB. Median decode fell from 106.74 to 72.27 tokens/s. **Exact placement remains unverified.**

[Who We Are](agent-handoff/README.md#who-we-are) · [Prompts for each agent](#prompts-for-each-agent) · [Current handoff](agent-handoff/HANDOFF.md)

**Separate A100-80GB exploration · December 23, 2026.** Russell requested extra tests after receiving a high-RAM allocation. The Colab agent tried 16K–128K windows, lazy reads and Q8_0. The largest actual input was 1,841 tokens. [See the observations and their limits](results/bonus_a100_80gb_20261223T031653Z/README.md).

## First hands-on milestone — December 20, 2026

Russell ran [our original Colab notebook](notebooks/00_Qwen4_Ollama_Gradio_Original.ipynb) on an **NVIDIA A100-SXM4-40GB** with **Ollama**, the model tag `qwen4:35b-a3b`, a localhost **OpenAI-compatible chat API**, and a **Gradio streaming chat interface**. The notebook preserves the environment check and Gradio launch/closure outputs. Russell subsequently confirmed that the model answered questions successfully and supplied two example conversations: one about London weather and one about Charles Dickens. He described the responses as **fast and smooth**.

This is our **first qualitative self-hosting milestone**, not a speed benchmark or a completed MoE study. The weather example lacked live data because the application has **no weather tool or tool-calling integration**; we did not establish whether the underlying model supports tool calling. We have **no measured tokens/s, peak VRAM, CPU-offload figures or context-length comparison** from this attempt.

We preserved the original notebook and added a [reproducible edition](notebooks/01_Qwen4_Ollama_Gradio_Reproducible.ipynb) with safer localhost/share defaults, setup checks and a completion smoke test. **Notebook 01 still needs an A100 retest.** See the [first hosting milestone report, including Russell's two conversation transcripts](docs/FIRST_HOSTING_MILESTONE.md).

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
| **Hybrid attention** | What changes when three Gated DeltaNet layers alternate with one sparse attention layer, compared with Track 3’s sliding-window and full attention pattern? |
| **Per-Layer N-gram Embeddings (PLE)** | How can a ~20.5B-parameter lookup table be used without keeping the whole table in GPU VRAM? |
| **Four gated residual streams** | How does information mixing differ from the residual path in our CS336 Llama model? |
| **Quantized inference** | Where are weights and runtime caches located, and what happens when selected expert weights move to CPU? |

The official [Qwen4 model card](https://huggingface.co/Qwen/Qwen4-35B-A3B) and [Hugging Face architecture explanation](https://huggingface.co/blog/qwen4) describe 40 decoder layers (10 repeats of 3 Gated DeltaNet + 1 Qwen Sparse Attention), 256 routed experts, top-8 routing plus a shared expert, four gated residual streams, and the PLE table. Parameter figures depend on which components are counted: roughly 35B core-model parameters plus the PLE and optional MTP components.

## What the CPU walkthrough showed

In the [executed notebook](notebooks/02_Qwen4_Architecture_Walkthrough_CPU.ipynb), five mock tokens each selected two experts. Together they used six of the eight available experts. Each token used **2,048 of 8,192 expert weights**. The other weights stayed available for later tokens.

The Qwen4 worksheet applies the same distinction to the published model dimensions. Across 40 layers, eight selected experts and one shared expert per layer account for **1.13B active expert weights out of 32.34B stored**. These figures cover expert matrices only. The M1 run below gives us device-wide readings for one configuration.

Russell ran the original on Colab CPU with help from the Colab agent. Codex checked the sources and reran the revised notebook on CPU. See the [run notes](docs/LEARNING_PROGRESS.md) and [architecture comparison](docs/ARCHITECTURE_STUDY.md).

## M1 · What happened on the A100

Russell and the Colab agent loaded the three Q4_K_M shards on local SSD. The server could not bind port 8080, so they used `127.0.0.1:8081`. The health check returned HTTP 200 after 9.01 seconds. A separate chat request returned a two-sentence answer in 1.32 seconds. The server exited cleanly.

The GGUF occupied **30.64 GiB on disk**. Device VRAM use went from 6 MiB before launch to **20,696 MiB after readiness**, then 20,726 MiB after the answer and 6 MiB after shutdown. The samples show why file size alone cannot predict GPU usage. They cannot tell us which experts or pages were resident, or how high memory use rose between samples.

[Read the prompt, answer, telemetry and evidence review](results/m1_20261222T062337Z/README.md). Russell accepted the original notebook and accompanying run files together. The response was a smoke test.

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
| M4 · Synthesis | **Plan drafted; execution pending** | [CPU-only synthesis protocol and acceptance gates](docs/M4_SYNTHESIS_PLAN.md) · [Colab handoff](agent-handoff/HANDOFF.md). No GPU run authorized. |

[Study 3](docs/EXPERIMENTS.md) on MTP speculative decoding remains optional and **outside M4**. The [current handoff](agent-handoff/HANDOFF.md) is ready for Russell to pass to the Colab agent **after this plan PR merges**.

## Prompts for each agent

Russell chooses the research question with ChatGPT, works through the notebook with the Colab agent and reviews separate plan and results pull requests. **The plan PR must merge before Colab starts; the results PR follows an executed notebook and independent evidence review.** Our default convention uses Codex for both PRs, but at Russell's request ChatGPT prepared the [M2 plan](docs/M2_EXPERIMENT_PLAN.md) and [M3 plan](docs/M3_EXPERIMENT_PLAN.md) directly. We adopted this evidence-first workflow after [M0](agent-handoff/README.md#who-did-what-in-m0), when a source review caught a diagram error that the notebook tests missed.

Use these general prompts for future GPU experiments alongside [AGENTS.md](AGENTS.md). **For the current M4 task, use the specific CPU-only [Colab handoff](agent-handoff/HANDOFF.md#copy-to-the-colab-agent-after-the-plan-pr-merges) and the [frozen synthesis plan](docs/M4_SYNTHESIS_PLAN.md) instead.**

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

Russell brings the agreed ChatGPT draft to Codex.

```text
Use https://github.com/xqzr2000/Qwen4-35B-A3B-Colab-A100
Read AGENTS.md and agent-handoff/HANDOFF.md. Check main and open PRs.
Check my draft against docs/PROJECT_PLAN.md and docs/EXPERIMENTS.md.
Flag any conflicts. Update HANDOFF.md in place and mark the experiment as planned.
Include any agreed changes to AGENTS.md. Open a plan PR for my review.
Leave it unmerged and do not start a run.
```

### 3. Colab agent · Prepare and run the notebook

Russell merges the plan PR before starting this step. The notebook is the only file he brings back to Codex.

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

Russell attaches the executed notebook to a new or continuing Codex chat.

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
| [Current Colab-agent handoff](agent-handoff/HANDOFF.md) | Copyable agent prompt and required merge/GPU-approval gates |
| [Learning progress](docs/LEARNING_PROGRESS.md) | Hosting history, M0–M3 evidence and limitations |
| [First A100 hosting milestone](docs/FIRST_HOSTING_MILESTONE.md) | Actual hardware evidence, user-reported successful chat, two transcripts, limitations and next steps |
| [Illustrated Colab learning walkthrough](notebooks/README.md) | Chronological M0–M3 journey, illustrated measurements, saved outputs and two original chat examples |
| [Original Ollama + Gradio Colab](notebooks/00_Qwen4_Ollama_Gradio_Original.ipynb) | Unmodified seven-cell first-run record, including observed output and shutdown |
| [Reproducible Ollama + Gradio Colab](notebooks/01_Qwen4_Ollama_Gradio_Reproducible.ipynb) | Cleaned notebook with safer sharing defaults and a live completion check; **not yet rerun** |
| [CPU architecture walkthrough](notebooks/02_Qwen4_Architecture_Walkthrough_CPU.ipynb) | Executed M0 notebook with five figures and worked examples |
| [03 · Qwen4 inference (CPU)](notebooks/03_Qwen4_Inference_CPU.ipynb) | CPU checks by default, with an opt-in repeat of the M1 setup |
| [03 · Qwen4 inference (A100)](notebooks/03_Qwen4_Inference_A100.ipynb) | View the saved Colab outputs only. GPU work is enabled. |
| [04 · CPU preparation](notebooks/04_Qwen4_M2_Expert_Placement_CPU.ipynb) and [A100 export](notebooks/04_Qwen4_M2_Expert_Placement_A100.ipynb) | Executed M2 records. View saved A100 outputs only. GPU work is enabled. |
| [05 · CPU checks](notebooks/05_Qwen4_M3_Context_CPU.ipynb) and [A100 export](notebooks/05_Qwen4_M3_Context_A100.ipynb) | M3 context study. View saved A100 outputs only. GPU work is enabled. |
| [A100-80GB bonus report](results/bonus_a100_80gb_20261223T031653Z/README.md) | Exploratory 16K–128K settings, PLE lazy modes and Q8_0, separate from M3 |
| [Experiment results](results/README.md) | Evidence index with key measurements, limitations and links to original run folders |
| [M1 run record](results/m1_20261222T062337Z/README.md) | Original export, full response, resource snapshots and discrepancies |
| [Archived L4 plan v1](docs/archive/qwen4_35b_a3b_on_colab_l4_deployment_github_plan.md) / [v2](docs/archive/qwen4_35b_a3b_on_colab_l4_deployment_github_plan_v2.md) | Superseded December 6 plans, retained in `docs/archive/` as project history |

## M4 · Turning measurements into a defensible conclusion

We have enough evidence to write the final synthesis **without renting another GPU**. Russell and the Colab agent will create the **planned** `notebooks/06_Qwen4_M4_Synthesis_CPU.ipynb`, verify the stored M1–M3 and bonus evidence on CPU, reconstruct selected comparisons from saved data, and explain what we learned. Codex will independently review the executed notebook in a **separate results PR**. Only then will we mark M4 complete or consider a release tag.

**Next action:** Russell merges the [M4 plan PR](docs/M4_SYNTHESIS_PLAN.md), then copies the [M4-specific prompt](agent-handoff/HANDOFF.md#copy-to-the-colab-agent-after-the-plan-pr-merges) to the Colab agent. The agent returns one executed CPU-only notebook with saved output. An unmerged plan is not authorization to begin.

**Future research is optional:** exact per-tensor expert placement, genuinely near-limit context inputs, and representative quantization-quality evaluation remain open. None is required to publish an honest final synthesis.

## Sources and credits

- [Qwen4-35B-A3B official model card](https://huggingface.co/Qwen/Qwen4-35B-A3B) and [Hugging Face release / architecture explanation](https://huggingface.co/blog/qwen4).
- [ggml-org Qwen4 GGUF](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF) and [llama.cpp](https://github.com/ggml-org/llama.cpp).
- [Google Colab FAQ](https://research.google.com/colaboratory/faq.html) for variable hardware and resource limits.
- [Our CS336 Track 3 repository](https://github.com/xqzr2000/Stanford-CS336-Llama-Adaptation) and [T4 chat notebook](https://github.com/xqzr2000/Stanford-CS336-Llama-Adaptation/blob/main/notebooks/Track3_Chat.ipynb).

Independent educational study; no affiliation with or endorsement from Qwen, Hugging Face, Stanford, or Google.
