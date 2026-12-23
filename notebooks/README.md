# Qwen4 on Colab — A Learning and Engineering Walkthrough

**Why does a model that uses only a few experts at a time still need a 33 GB download?** Our starting point was a model we trained ourselves in [CS336 Track 3](https://github.com/xqzr2000/Stanford-CS336-Llama-Adaptation). This time we wanted to understand sparse expert routing and hybrid attention in a much larger model.

Russell initially wanted a Colab notebook readers could run alongside us. The Qwen4 weights are large, and even a paid session may not offer the A100 we used. We made this page the walkthrough. Read the diagrams, predict what should change, then compare your answer with an actual log. You can follow the whole story here without renting a GPU.

**Two places to try the ideas on CPU** · [Route a toy token in notebook 02](02_Qwen4_Architecture_Walkthrough_CPU.ipynb) · [Rebuild the measurements in notebook 06](06_Qwen4_M4_Synthesis_CPU.ipynb)

[Short synthesis](../docs/M4_SYNTHESIS.md) · [Who We Are](../agent-handoff/README.md#who-we-are) · [Project motivation](../why-and-what.md) · [Architecture study](../docs/ARCHITECTURE_STUDY.md) · [Results index](../results/README.md)

## Choose your reading path

This guide can be read **without a GPU**. Concepts and architectural sketches are separated from measured observations. The original chat transcripts and run artifacts remain available so readers can audit what happened.

| If you want to… | Start here |
| --- | --- |
| Understand the whole story in a few minutes | [Journey and milestone table](#our-journey-so-far), then [M2 in one table](#m2--the-memory-and-speed-trade-off) |
| See a real working self-hosted chat | [First Ollama + Gradio demo](#first-working-demo--december-20-2026) and [the original transcripts](#work-progress-demo-two-real-conversations) |
| Understand how sparse MoE actually works | [Routing](#mental-model-1-sparse-compute-does-not-mean-sparse-storage), [M2 placement-policy animation](#what-changed-between-a-and-b) |
| Understand why file size, RAM and VRAM differ | [Memory basics](#mental-model-2-model-size-is-not-gpu-memory), [memory accounting](#why-loading-and-generation-show-different-memory-numbers) |
| Understand performance measurements | [Prefill versus decode](#prompt-processing-is-not-token-decoding), [measured M2 comparison](#m2--the-memory-and-speed-trade-off) |
| Reproduce a lesson without paid compute | [CPU architecture exercise](#run-the-architecture-walkthrough), [notebook guide](#notebook-guide) |
| Review how we work and what we could not verify | [Research lessons](#the-research-lesson--the-limits-are-part-of-the-result), [collaboration and evidence](#how-we-collaborate-and-preserve-evidence) |
| Compare a larger window with a longer prompt | [M3 worked examples](#m3--capacity-and-prompt-work) · [M3 protocol](../docs/M3_EXPERIMENT_PLAN.md) |
| Understand 128K settings, lazy reads and quantization | [Bonus A100-80GB mini-lessons](#separate-exploration-on-the-80-gb-a100) · [Evidence](../results/bonus_a100_80gb_20261223T031653Z/README.md) |
| Learn to audit the evidence without a GPU | [M4 CPU-only synthesis](#m4--audit-and-synthesize-without-an-a100) · [Reproduction instructions](../results/m4_review/README.md#repeat-the-review) |

**About animated SVGs:** They explain concepts, not recorded model execution or telemetry. Some GitHub display paths show a static frame. Every diagram has a readable static layout, text description and adjacent prose. The M2 memory chart and M3 measured-allocation figure are separately labeled as **measured data**.

## Our journey so far

The original problem was **fitting a large model on an L4 with 24 GB of VRAM**. After our CS336 Track 3 project had already demonstrated the core *download weights → load model → chat* path for a model we trained, simply repeating that path was not a strong enough learning goal. We shifted from "Can it fit?" to "How does a modern sparse MoE model compute, store weights and use memory?"

| When | What we actually did | What changed in our understanding |
| --- | --- | --- |
| **December 6 — proposal** | Planned a constrained L4 hosting exercise involving quantization, offloading and model serving. | An interesting memory-fit challenge, but **not an executed L4 result**. [Old proposals are archived](../docs/archive/). |
| **December 20 — revised goal** | Chose an A100 architecture-focused study, grounded in the completed [CS336 Track 3](https://github.com/xqzr2000/Stanford-CS336-Llama-Adaptation) work. | Hosting should serve questions about **MoE routing, hybrid attention, PLE, caches and expert placement**. |
| **December 20 — first chat** | Russell ran **Ollama + Gradio** on A100-40GB and supplied two successful conversation transcripts. | The end-to-end interface worked and felt responsive; this was **qualitative**, not a speed benchmark. [Evidence](../docs/FIRST_HOSTING_MILESTONE.md). |
| **December 22 — M0** | Russell and the Colab agent, powered by Gemini, ran a CPU toy router; Codex checked and reran a corrected version. | Top-k routing changes work *per token*, but the entire expert set must remain accessible. [Notebook 02](02_Qwen4_Architecture_Walkthrough_CPU.ipynb). |
| **December 22 — M1** | Ran pinned CUDA `llama.cpp`, a Q4_K_M GGUF and a single successful local API completion on A100-40GB. | We now have a **working, instrumented starting configuration**, not yet a repeated placement/speed comparison. [Run report](../results/m1_20261222T062337Z/README.md). |
| **December 22 — M2** | Compared two settings on one A100. | [Lower sampled VRAM and slower decode](../results/m2_20261222T194723Z_731d00/README.md) with eight layers requested on CPU. Exact placement remains unverified. |
| **December 23 — M3** | Measured 4K and 8K with the same 299 tokens, then 4,739 tokens at 8K. | [Results](../results/m3_20261223T024704Z_cf433b/README.md) with the missed prompt target disclosed. |
| **December 23 — separate bonus exploration** | Used an A100-80GB to try 16K–128K configurations, lazy modes and Q8_0. | [New questions, not a controlled M3 extension](../results/bonus_a100_80gb_20261223T031653Z/README.md): only 1,841 actual input tokens at most; two model-quality prompts. |
| **December 23 — M4** | Rebuilt the comparisons on CPU and checked 119 digests. | [Review](../results/m4_review/README.md) caught a token-count error and a cache interpretation error. Russell accepted the completed M4 study after PR #23 merged. |

### What a reader needs (and what they do not)

| Path | Practical requirements | What it can establish |
| --- | --- | --- |
| **Read only** | A browser; the saved notebooks, reports and raw logs | Understand and audit *our* results without recreating them |
| **M0 CPU walkthrough** | Colab CPU or local Python with PyTorch, NumPy, pandas and Matplotlib | Toy routing, tensor-shape checks and model-size/cache worksheets |
| **Notebook 03 CPU checks** | CPU runtime, no GGUF or A100 needed for the default test path | Validate configuration and simulated response handling; **not real Qwen4 inference** |
| **[M4 CPU review](06_Qwen4_M4_Synthesis_CPU.ipynb)** | Full Git checkout and [local Python environment](../results/m4_review/README.md#repeat-the-review) | Check the evidence and reproduce the tables and charts |
| **Repeat M1 on GPU** | Available A100-class runtime like our recorded A100-SXM4-40GB; ample CPU RAM, roughly 33 GB for model shards **plus working room**, compatible CUDA build, GPU quota and paid compute | Recreate the live server and one completion **only if hardware, build, model revisions and conditions match** |

Our M1 preflight reported **40,960 MiB GPU capacity, 83.47 GiB host RAM, 252.94 GB free VM disk** and a **9.59 CU/hour** Colab rate (as confirmed by Russell). These are *one allocation's observations*, not prerequisites promised by Colab or a record of total spend. Always inspect your own allocation and free space before downloading or allocating a paid GPU.

## First working demo — December 20, 2026

This was a **self-hosted inference demonstration**, not a training run or a measurement of the model's MoE architecture.

```text
Colab A100-40GB
  ↓
Ollama + Qwen4-35B-A3B (qwen4:35b-a3b)
  ↓
Local OpenAI-compatible API (127.0.0.1:11434/v1)
  ↓
Gradio streaming ChatInterface
  ↓
Russell's interactive conversation
```

- **Hardware recorded in original notebook:** NVIDIA A100-SXM4-40GB; approximately 83 GiB total system RAM and 199 GB available disk at the preflight check.
- **What we observed:** the notebook captures environment/setup output and a successful Gradio launch, followed by tunnel shutdown; Russell confirmed he successfully chatted with the model.
- **Responsiveness:** Russell described it as **“great, fast and smooth.”** We did **not** log measured latency or tokens/second.
- **How the conversations were preserved:** Gradio messages were **not automatically embedded in the notebook**. The two examples below are transcribed from what Russell separately shared after the session. They are not reconstructed benchmark outputs.
- **Scope:** the application does not register tools or request live weather data. This does not establish whether the underlying Qwen4 model can perform tool calling in a suitable harness.
- **Sharing:** the original experiment used a temporary Gradio sharing URL, which was shut down. The revised notebook disables public sharing by default.

## M0 — Learn the architecture before interpreting the benchmark

We began with a CPU-only model of how routing and stored weights differ. It is educational by design: the shapes and arithmetic make sense without pretending to trace live Qwen4 tensors.

## Mental model 1: sparse compute does not mean sparse storage

### Does “dense” mean the same thing as TensorFlow Dense?

Russell first learned the term through TensorFlow 2. There are two questions hiding in that one word.

1. **How are features connected?** A [Keras Dense layer](https://www.tensorflow.org/api_docs/python/tf/keras/layers/Dense) maps a vector through a matrix, with optional bias and activation. With three inputs and two outputs there are six matrix weights. An MoE expert can contain several such projections.
2. **Who gets the same computation?** Within each [Track 3 block](https://github.com/xqzr2000/Stanford-CS336-Llama-Adaptation/blob/69186a4f95a440869909fa10032595bb7fcada05/track3/model.py), every token uses the same feed-forward network. That is why we call our 1.38B model dense. In sparse MoE, a router chooses a subset of expert networks for each token.

**Try a prediction.** Suppose we kept only the two experts used by “The”. Would the next token, “cat”, have everything it needed?

![Animated toy MoE routing. The input switches from The to cat and the selected pair of experts changes.](assets/moe-routing.svg)

[View editable SVG source](assets/moe-routing.svg) · [M0 notebook](02_Qwen4_Architecture_Walkthrough_CPU.ipynb)

**Read the diagram carefully:** It depicts our **M0 toy example, top-2 of 8**, with one input activating E1/E6 and another E5/E7. **Qwen4 itself has 256 routed candidates, selects eight per token, and also has a shared expert**; the graphic is not a traced Qwen4 execution. Our exercise used random vectors, not the real pretrained weights. The [architecture study](../docs/ARCHITECTURE_STUDY.md) explains the larger model's expert count and matrix dimensions.

Three separate questions carry into M2.

- **Stored weights:** all experts that future inputs might request must be *accessible* somewhere (GPU, host memory or lazily from mapped storage).
- **Active computation:** only the routed subset runs for a given token, alongside shared and non-expert computations.
- **Placement:** where the runtime keeps or reads those weights is a separate engineering choice from *which experts are selected*.

### What about hybrid attention?

The router picks a feed-forward path. A different mechanism carries information between positions. Track 3 repeats three 512-token sliding windows and a full causal attention layer. Qwen4 repeats three Gated DeltaNet layers that update recurrent state and a Qwen Sparse Attention layer that selects groups of past positions. A model can combine dense feed-forward blocks with windowed attention, as Track 3 did. Look for the difference between state that stays fixed and history that grows in [M3](#m3--capacity-and-prompt-work).

Qwen4 also has a large **PLE n-gram embedding table** and **four gated residual streams**. M0 introduced them with source-backed diagrams, shape checks and simple memory estimates—not by pretending we reverse-engineered the loaded model from one inference response.

## Mental model 2: model size is not GPU memory

Our M1 Q4_K_M checkpoint occupies **32,897,838,496 bytes = 32.90 GB (decimal) = 30.64 GiB (binary)** on disk. **Q4_K_M** is a quantized model format, packaged as **GGUF** shards for the inference engine. Quantization reduces weight storage compared with higher-precision formats; it is not a guarantee that total runtime memory equals the file size.

Think in separate layers of accounting:

| Quantity | What it tells us | What it does **not** tell us |
| --- | --- | --- |
| **GGUF bytes on disk** | How much persistent VM storage the three quantized shards require | Which tensors currently occupy GPU VRAM |
| **GPU VRAM used** | Allocations on the device, including weights, caches and runtime overhead | A clean measurement of expert tensors alone |
| **Process RSS** | Process-resident host memory pages | Total file mapping size, or exclusively weight bytes |
| **OS page cache / mapped pages** | A possible source of fast reuse for lazily accessed data, including PLE | Which specific Qwen4 table caused the observed I/O without deeper instrumentation |
| **KV and recurrent state** | Generation state that changes with sequence/configuration | A full accounting of allocations, scratch buffers and server policies |

The M0 worksheet estimates, *under stated assumptions*, **60 MiB of recurrent state plus 20 KiB per retained token** for one sequence. This is a theoretical component estimate, **not** the amount of VRAM we measured in M1. The later context study will compare prediction with actual logs. See [the calculations](../docs/ARCHITECTURE_STUDY.md#how-does-the-cache-grow).

## Run the architecture walkthrough

Open [notebook 02](02_Qwen4_Architecture_Walkthrough_CPU.ipynb) in Colab, choose **Runtime → Change runtime type → None** for the hardware accelerator, then **Runtime → Run all**. The notebook uses PyTorch, NumPy, pandas and Matplotlib. It needs no credentials, model files or GPU.

With the saved seed, `The` selects E1 and E6, while `cat` selects E5 and E7. Across all five inputs, the selection counts add up to ten. The router uses random vectors. The [architecture notes](../docs/ARCHITECTURE_STUDY.md) explain how its behavior relates to Qwen4.

## M1 — Get one reproducible A100 completion

Before comparing policies we needed a pinned model, a known server build, recorded setup and one successful request. This was our baseline *method*, not an M2 speed baseline.

## What M1 measured (and what it did not)

| Observation on the single December 22 run | Recorded value | Interpretation |
| --- | ---: | --- |
| Local readiness first detected | **9.01 s** after server startup | A real /health pass, not a repeated startup average |
| Chat request | **HTTP 200, 1.32 s** | One completed local request |
| Generated answer | **81 tokens** | Intelligible answer to a two-sentence MoE question, not a model-quality benchmark |
| GPU usage at readiness | **20,696 MiB** | Device-wide snapshot, not isolated model-weight occupancy |
| Highest sampled GPU usage | **20,726 MiB** (~20.24 GiB) | Highest of eight snapshots; **not** continuous peak VRAM |
| Server RSS after completion | **1,622.67 MiB** | One host-process snapshot, not total host memory attributable to all model pages |
| Exit | **Code 0** | Tracked server shut down cleanly |

Here is the question we can now ask that was inaccessible in M0: **why can a 30.64 GiB on-disk model work with a sampled ~20.24 GiB of device memory?** We know the inference stack supports mapped/lazy placement, but **M1 did not identify the exact tensors resident on each device**. An initial result is evidence to investigate, not permission to invent a neat memory breakdown.

The model's own response said all expert weights must be "loaded" into memory. That overstates the requirement: they must be **accessible**, not necessarily simultaneously resident in GPU VRAM. We retain the original answer and correct its interpretation in the [M1 report](../results/m1_20261222T062337Z/README.md#what-the-model-said).

## M2 — The memory and speed trade-off

**Our question:** If we ask the same `llama.cpp` server to put MoE expert weights for its first eight decoder layers on the CPU instead of making no such request, how do sampled device memory, process-resident host memory, and generation speed change?

Our **prediction, written before the experiment**, was lower GPU use and potentially slower decoding with more host-side work. This was not a test of which experts the router *selects for each token*. The router's sparse computation and the **placement policy for its weight tensors** are separate questions.

### One changed setting, not two different deployments

We used one Colab A100-SXM4-40GB allocation, the **same pinned** GGUF weights and CUDA `llama.cpp` build, and identical request settings. The servers ran in sequence, with a fresh launch for each profile. Each served one application warmup and three measured requests.

| Control | A · GPU-first request | B · CPU expert-layer request |
| --- | --- | --- |
| Only changed server flag | `--n-cpu-moe 0` | `--n-cpu-moe 8` |
| Context capacity, concurrency | 4,096 tokens; one slot | Same |
| Prompt and generation settings | Same 74-token prompt; temperature 0, seed 42; up to 256 output tokens | Same |
| Sampling and evidence | Server logs, responses, request times, 0.5-second-interval memory telemetry | Same |

This is a **controlled configuration comparison**, not a controlled proof of final per-tensor device residency. The [frozen plan](../docs/M2_EXPERIMENT_PLAN.md), [manifest](../results/m2_20261222T194723Z_731d00/run_manifest.json) and [review](../results/m2_20261222T194723Z_731d00/README.md) show the precise commands and remaining uncertainty.

### What changed between A and B?

![Animated conceptual comparison of two server placement requests. Profile A requests no CPU expert-layer overrides. Profile B requests CPU expert weights for decoder blocks zero through seven. Final tensor locations were not captured.](assets/expert-placement.svg)

[Read the editable placement illustration](assets/expert-placement.svg)

An MoE router chooses **experts to compute for each token**; the server separately decides **where weight tensors are kept or accessed**. The parameter `--n-cpu-moe 8` asks `llama.cpp` to override expert-weight placement for the **first eight of 40 decoder layers**. It does **not** mean “eight experts per token,” nor does it establish that all other layers were necessarily resident on the GPU.

The pinned source maps the B setting to expert-weight patterns in blocks 0–7. B's startup log confirms a CPU override was encountered with `mmap` enabled. Neither standard-verbosity server log records **final per-tensor buffers**. Thus the animation shows our *requests*, not a measured memory map. [Review the placement evidence](../results/m2_20261222T194723Z_731d00/README.md#what-the-logs-establish-about-placement).

### Our measured result

| Measurement (warmup excluded from medians) | A: 0 CPU layers | B: 8 CPU layers | Interpretation |
| --- | ---: | ---: | --- |
| Highest **sampled device VRAM** | 20,726 MiB | 17,372 MiB | B was **3,354 MiB lower** |
| Median **prompt processing** | 474.83 tok/s | 129.15 tok/s | B was **72.8% slower** |
| Median **decode** (notebook formula) | 106.74 tok/s | 72.27 tok/s | B was **32.3% slower** |
| Median **request wall time** | 2.567 s | 3.694 s | B took longer; answers differed in length |
| Highest **server RSS during measured requests** | 1,996.10 MiB | 4,429.40 MiB | B was **2,433.30 MiB higher** |

These are the readings from **one sequential A-then-B experiment**, not multi-run confidence intervals. “Highest sampled” is not a guaranteed physical peak; the half-second polling could miss brief spikes. The figures are reproducible from the saved [telemetry](../results/m2_20261222T194723Z_731d00/telemetry/telemetry.csv), [transcripts](../results/m2_20261222T194723Z_731d00/transcripts/m2_transcripts.jsonl), and [offline verifier](../results/m2_20261222T194723Z_731d00/verify.py).

### Prompt processing is not token decoding

![Animated conceptual timeline: several input tokens are processed during prefill, then new output tokens are generated sequentially in decode. This is not a recording of the M2 server.](assets/prefill-decode.svg)

[Read the editable prefill/decode illustration](assets/prefill-decode.svg)

- **Prefill / prompt processing:** the model ingests the input tokens and builds the state needed to continue. Prompt tok/s describes work on **input** tokens.
- **Decode / generation:** the model predicts a new token, updates its state and repeats. Decode tok/s describes how rapidly it produces **output** tokens.
- **Total request latency:** includes both phases and overhead; it is not interchangeable with either throughput. Our non-streaming request timing did **not** measure time to first token.

In M2, the notebook divides **all generated tokens** by recorded generation seconds. The server's reported generation rate counts **one fewer decode step**, since the first token comes from the final prompt batch. That is why the notebook reports 106.74 / 72.27 tok/s while the server reports median 106.33 / 71.95 steps/s. We should always state the denominator before comparing rates. [Timing methodology](../results/m2_20261222T194723Z_731d00/README.md#why-the-answers-had-different-lengths).

Both profiles received the same prompt, yet A generated **256 tokens and ended at the length limit**, while B produced **223 tokens and stopped normally**. B took longer despite fewer output tokens. We can compare *recorded per-token rates*, but unequal generated content limits a clean end-to-end latency claim. We did not collect logits or traces explaining the different text.

### Why loading and generation show different memory numbers

![Animated conceptual accounting of model file size, OS mappings and cache, process RSS, and GPU VRAM. The categories overlap in ways that prohibit naively adding them.](assets/memory-accounting.svg)

[Read the editable memory illustration](assets/memory-accounting.svg)

The **30.64 GiB GGUF on local disk** is not a promise of 30.64 GiB in device memory. `llama.cpp` can use mapped files and lazy loading. Different measurements answer different questions:

| Metric | What it measures | Caution |
| --- | --- | --- |
| GGUF file size | Model shard bytes stored on the VM disk | Not allocated GPU VRAM |
| Device VRAM | GPU-wide allocated/used memory at a sampled time | Includes caches and runtime overhead; not per-expert placement |
| Server RSS (`VmRSS`) | Resident physical pages mapped into the server process | Can include file-backed pages; not “CPU expert weights” alone |
| OS cache / host available memory | Broader VM page residency and available capacity | Overlaps with file-backed mappings; don't add blindly to RSS |
| KV and recurrent state | Model state associated with context processing | Only part of total allocations; depends on engine policy |

**This is the striking M2 result:** both profiles showed their **largest server RSS samples while loading** (A: 20,806.33 MiB; B: 17,350.26 MiB). But **during measured requests**, the ordering reversed: B's server RSS stayed over 4,300 MiB while A's stayed under 2,000 MiB. A headline “peak host memory” number alone would have hidden the runtime behavior we wanted to understand.

**Measured M2 server RSS over time (not an animation):**

![M2 sampled server RSS across loading, readiness, warmup and measured requests. Both profiles peaked while loading, but B had greater RSS during measured requests.](../results/m2_20261222T194723Z_731d00/rss.svg)

[Open the chart and methods](../results/m2_20261222T194723Z_731d00/README.md#why-the-two-memory-readings-tell-different-stories)

One possible contributor is the loader unmapping portions of mapped files after load, but we did **not** collect per-mapping evidence to attribute the drop. RSS does not isolate tensor ownership, and changes to OS page cache can also influence results. The server, VM and GPU have different accounting scopes. Memory measurements must be compared at the **same experiment phase**, with the instrument and units named.

### The research lesson — the limits are part of the result

**What we established:** both requests completed on one A100; requesting eight CPU expert layers coincided with **less sampled device VRAM, more measured-request server RSS, and slower prompt/decode throughput**. Our original direction-of-effect prediction was supported for these settings.

**What we did not establish:** the final home of each tensor, exactly where expert arithmetic executed, the cause of every slowdown, a true continuous GPU peak, a statistically general throughput difference, or model-quality equivalence. A ran before B on a warm machine with substantial OS cache, so order effects remain possible.

We carried that lesson into M3 by saving the cache allocations before application warmup.

For an engineering portfolio, the transferable practice is as important as the number: **state a hypothesis, change one variable, record provenance, audit the raw evidence, and say where the evidence stops.** [Full results](../results/m2_20261222T194723Z_731d00/README.md) · [learning log](../docs/LEARNING_PROGRESS.md).

## M3 · Capacity and prompt work

Suppose you want room for a longer conversation. Will a short message become slower as soon as you enlarge the window? M3 lets us separate **capacity we reserve** from **tokens we actually process**. These are different engineering decisions.

![Logged 4K and 8K allocations and measured prefill time for short and long prompts.](assets/m3-measured.svg)

### Lesson 1 · A larger configured context can reserve memory before you use it

The frozen plan created three conditions on the **same A100-SXM4-80GB**. Two fresh servers handled A (4K) and B (8K), both receiving exactly **299 prompt tokens**. C reused B's 8K server but sent **4,739 prompt tokens**.

| Comparison | What stays the same | What changes | Question answered |
| --- | --- | --- | --- |
| **A → B** | Short 299-token input, model, inference settings, one slot | `--ctx-size 4096` → `8192` | Cost of reserving more capacity |
| **B → C** | Same live 8K server and model settings | Input 299 → 4,739 tokens | Cost of processing more input |

In the [M0 cache worksheet](../docs/ARCHITECTURE_STUDY.md#how-does-the-cache-grow), we predicted **20 KiB of main KV state per retained position** under the worksheet's assumptions. Moving from 4,096 to 8,192 adds **4,096 positions**:

```text
Extra main KV            = 4,096 × 20 KiB = 80 MiB
Extra key-only allocation = 4,096 ×  5 KiB = 20 MiB (from the logs)
--------------------------------------------------------------
Combined logged increase                      = 100 MiB
```

The logs show **80 → 160 MiB** main KV, **20 → 40 MiB** additional key-only storage, and unchanged **63.09 MiB** recurrent state. Ready GPU use rose from **20,696 to 20,796 MiB**. The 5 KiB/position key-only rate is *derived from this configuration's logged difference*, not a universal architectural constant. Other compute buffers also moved, so don't attribute every measured device byte solely to KV.

[Original conceptual M3 animation](assets/context-capacity.svg) · [Measured memory and timing illustration](assets/m3-measured.svg) · [Readiness-phase logs](../results/m3_20261223T024704Z_cf433b/README.md#a-and-b--what-changed-before-the-first-application-request)

### Lesson 2 · Faster tokens/s can coexist with a longer wait

An example is more helpful than the words “prompt throughput.” Here are our *measured medians* after excluding warmups:

| 8K condition | Actual input tokens | Median prefill | Prompt processing rate |
| --- | ---: | ---: | ---: |
| B · short | 299 | 219.445 ms | 1,362.53 tokens/s |
| C · long | 4,739 | 1,436.805 ms | 3,298.29 tokens/s |

The long input had **15.8×** as many tokens and required **6.55×** as much total prefill time, although its measured rate in *tokens per second* was higher. Divide input tokens by elapsed prefill seconds to reproduce either rate. Faster processing *per token* does not imply a shorter absolute wait when there is much more input.

This does not prove a generally faster long-context attention mechanism: **prompt content differed**, B and C ran sequentially on one warmed process, and both responses hit the **128-output-token limit**. We did not measure streaming time to first token. C was also **61 tokens below** the planned 4,800–5,500 range; the notebook warned but continued. We preserve that protocol deviation rather than revising the target after the fact.

**Try this without an A100:** Find both `CUDA0 KV buffer size` lines in the [4K log](../results/m3_20261223T024704Z_cf433b/logs/server_A.log) and [8K log](../results/m3_20261223T024704Z_cf433b/logs/server_B.log). Compare `predicted_per_second` with **127 divided by decode seconds**, not 128, in [C's third response](../results/m3_20261223T024704Z_cf433b/raw_responses/C_3.json). The server times 127 decode steps because the first generated token comes from prefill. The notebook's 128-output formula describes a different denominator. [Full M3 report](../results/m3_20261223T024704Z_cf433b/README.md) · [Offline verifier](../results/m3_20261223T024704Z_cf433b/verify.py)

## Notebook 04 · Reading the M2 comparison

Start with the [CPU export](04_Qwen4_M2_Expert_Placement_CPU.ipynb) for offline checks. Both A and B are profiles in the [A100 export](04_Qwen4_M2_Expert_Placement_A100.ipynb). **View the A100 outputs only.** Its opening status text is stale and `RUN_STAGE_B_GPU = True`. Running all cells can start a large download and paid work. Automatic runtime release is off.

Read the [M2 report](../results/m2_20261222T194723Z_731d00/README.md) alongside the [telemetry](../results/m2_20261222T194723Z_731d00/telemetry/telemetry.csv). Look at the `phase` column. Both profiles reached their highest resident host memory while loading, then the ordering reversed during measured requests. The [original plan](../docs/M2_EXPERIMENT_PLAN.md) explains why the two server commands differ by only one value.

## Engineering choices we made

### 1. Download model weights to the Colab VM, not the Google Drive mount

![Animated data flow from Hugging Face to Colab VM disk and A100, with small results persisted separately to Drive.](assets/colab-storage.svg)

[View editable SVG source](assets/colab-storage.svg)

**Our data path:**

```text
Hugging Face (pinned GGUF snapshot; 3 large shards)
    → Colab VM's temporary local filesystem
    → CUDA llama.cpp server / A100 inference
    → small logs, responses and telemetry
    → mounted Google Drive for persistence
    → selected evidence committed to this GitHub repository
```

A mounted Drive folder is convenient persistence, but it is not the same as the VM's local filesystem. Putting a ~33 GB, memory-mapped inference artifact on a mounted remote filesystem could add variable access overhead, especially when the runtime reads pages on demand. **We therefore downloaded the pinned Hugging Face shards directly onto Colab's ephemeral VM storage** and kept the active model in that local path.

This is an **engineering rationale, not a measured Drive-versus-local throughput comparison**. We did not benchmark both storage options and cannot claim a specific speedup. The tradeoff is that the downloaded weights are lost when the VM is recycled; a fresh runtime may require another download.

### 2. Persist the experiment's evidence to Drive, then publish a curated record

Colab's runtime can disappear while a research notebook is still useful weeks later. Logs, telemetry, request/response records and configuration manifests are much smaller than the model weights, so **durability outweighs their infrequent mounted-Drive writes**. The M1 export used Drive for some supporting evidence. Russell supplied additional files when the exported notebook alone proved insufficient; Codex checked the combined set, and we kept the originals with checksums under [the M1 results folder](../results/m1_20261222T062337Z/).

The general rule is **large, frequently accessed model data stays local; comparatively small, valuable evidence is copied to persistent storage and verified before shutdown**. In M1, the original build log and separate shard-checksum file were not among the supplied review files. That gap remains documented; the report does not pretend the notebook was fully self-contained.

### 3. Start with Ollama for usability; use llama.cpp to study a controlled configuration

**Ollama + Gradio** let us check the whole experience quickly: installed model → localhost OpenAI-compatible API → streamed conversation. This was the right first demonstration. But it gave us little instrumentation for the architecture questions we wanted to ask.

For M1 we used a **pinned CUDA-enabled llama.cpp checkout** and a **pinned GGUF revision**. That gives us explicit launch settings—context length, one slot, mapped/lazy loading, GPU-layer policy, reasoning mode—and logs we can use as a repeatable baseline. It does **not** prove llama.cpp is generally faster or more accurate than Ollama.

The recorded launch used `--ctx-size 4096`, `--parallel 1`, `--n-gpu-layers auto`, `--load-mode mmap`, `--lazy-mode auto`, and `--reasoning off`. The engine revision was `7b923e60` and the GGUF snapshot `3491e7cd`; see the [full pinned commands](../results/m1_20261222T062337Z/README.md#what-ran).

### 4. Treat GPU time, network exposure and shutdown as engineering constraints

Before a paid session we check the **actual GPU model/VRAM, CPU RAM, disk space, environment and CU rate**, and prepare what we can on CPU first. We keep the experimental API on **127.0.0.1**, stop when a preflight fails rather than silently changing the model, and terminate the server and runtime when evidence is saved.

The *historical* Ollama demonstration opened a temporary Gradio sharing link, which was closed. The cleaned notebook disables public sharing by default. M1 used a loopback API; its permissive CORS/no-key warning is another reason not to expose it publicly. Neither notebook demonstrates a production-hardened service.

### 5. Debug using observed state, not just our intentions

M1's first server attempt failed to bind **port 8080**. We relaunched successfully on **8081**, but the manifest and request settings still contained stale 8080 values. Codex compared the **actual successful command, listening log and API response** with the planned configuration, documented the mismatch and preserved the original bytes. This is a more useful lesson than silently editing the history to make it look perfect.

We also distinguish an **original executed A100 notebook** from a **CPU-default revision** that only passed CPU and simulated-response tests. "Improved code" is not automatically a newly verified A100 result.

## Separate exploration on the 80 GB A100

After M3, Russell received an uncommon A100-80GB allocation and approved a separate exploratory session. The Colab agent, powered by Gemini, designed and ran three additional investigations: configured windows through 128K, PLE lazy reads, and Q4_K_M versus Q8_0. Codex checked their archived evidence offline. **These observations are not additional controlled M3 conditions.**

### Lesson 3 · A 128K setting is not a 128K prompt

![Two capacity bars, separately normalized. M3's 4,739-token prompt filled about 57.8 percent of an 8K context; the bonus explorer's longest 1,841-token input filled just 1.4 percent of a 128K context. The experiments used different slot policies.](assets/context-configured-vs-used.svg)

In the bonus experiment, all four configured contexts—**16K, 32K, 64K and 128K**—could start and answer the tested requests. But the largest *actual* input was **1,841 tokens**. For 128K:

```text
Actual prompt / configured capacity
= 1,841 / 131,072 ≈ 1.4%
```

This is evidence that the engine **accepted the configuration and served small requests**, not that it reliably processes, retrieves information from, or maintains quality across a full 128K-token input. An experiment about genuine long-context behavior needs prompts near the limit, appropriate output headroom, task-specific checks and separately approved compute.

The bonus server also **automatically used four slots**, unlike M3's **one slot**. Four-slot cache allocations and the larger tested context settings cannot simply be appended to M3 as if they formed one controlled scaling curve. Within the bonus run, ready device memory rose from **21,202 MiB at 16K** to **24,336 MiB at 128K**. The reported highest sampled usage at 128K was **24,384 MiB**, not a guaranteed instantaneous peak.

[Read the per-window allocations and log links](../results/bonus_a100_80gb_20261223T031653Z/README.md#1--how-much-did-the-configured-window-reserve) · [View the illustration](assets/context-configured-vs-used.svg)

### Lesson 4 · Lazy weight reads and cached prompt tokens are different things

![Conceptual flow of lazy model-file pages and a separate example of prompt-token reuse. The bonus request reused 68 of 72 tokens and evaluated four new tokens. Neither illustration is a measured page-level access trace.](assets/lazy-vs-prompt-cache.svg)

Two very different kinds of reuse can make a test appear faster:

- **Lazy model reads / OS page caching:** with `--lazy-mode auto` and `on`, the server logged lazy reading of the **10,986 MiB PLE table** (`per_layer_token_embd.weight`). That describes how model data can be accessed and reused as pages; it does **not** prove how many PLE pages resided in RAM or VRAM at each moment.
- **Prompt caching:** the bonus repeated a **72-token** input and reused **68 tokens**, evaluating only **four new prompt tokens**. That is reuse of earlier *request processing*, not evidence that more model weights were loaded from disk or placed on a particular device.

This distinction matters when reading the [lazy-mode experiment](../results/bonus_a100_80gb_20261223T031653Z/README.md#2--what-changed-with-lazy-reads). One start per mode, fixed run order, unknown OS cache warmth, and substantial prompt reuse mean the observed first-versus-repeat timings do **not** isolate a lazy-loading speed benefit. The `off` log lacks the lazy-read enable message; we did not instrument physical page access well enough for a universal conclusion.

**Reader exercise:** In the [archived repeated request](../results/bonus_a100_80gb_20261223T031653Z/raw_responses/b2_q4km_lazy_auto_warm.json), find the reported prompt reuse. Which experiment would you design to separate prompt caching from warm OS pages? Think about fresh processes, counterbalanced order, disk/page observations and disabling prompt reuse where supported.

### Lesson 5 · Quantization is a storage choice, not a quality verdict

A 16-bit BF16 value takes two bytes. For an idealized million weights, 16, 8 and 4 bits each would take 2, 1 and 0.5 decimal MB respectively. That arithmetic assumes every weight uses the same encoding and there is no overhead. BF16 is common in mixed-precision training. The GGUF labels describe inference weights and tell us little about the original training process.

Quantization approximates weights at lower precision, with scales and other data stored alongside groups of values. The formats can also differ **within one file**. Search the [Q4 log](../results/bonus_a100_80gb_20261223T031653Z/logs/b3_q4_k_m_ctx4096.server.log) for `type q8_0`. Even this Q4_K_M file has 304 Q8_0 tensors. Both models retain BF16 and FP32 tensors. The loader reports averages of **4.74 and 7.06 bits per weight** across the two models.

| Recorded checkpoint / inference property | Q4_K_M | Q8_0 |
| --- | ---: | ---: |
| Three GGUF shard bytes | **32.90 GB** (M1/M2 pinned Q4_K_M snapshot) | **49.00 GB** (bonus checked Q8_0 shards) |
| Highest sampled GPU use in the bonus 4K comparison | **20,920 MiB** | **36,264 MiB** |
| Two short test questions | Both answered | Both answered |

![The Q8 file set is 1.49 times the size of Q4. Highest sampled GPU memory is 1.73 times as large.](assets/m4-quantization.png)

**Check the ratios.** Divide 49.00 by 32.90, then 36,264 by 20,920. The file ratio is **1.49×**. The GPU ratio is **1.73×**. Weight placement, caches and runtime buffers affect the GPU reading. See [the two loader logs compared](../docs/M4_SYNTHESIS.md#4--why-didnt-q8-double-the-footprint).

Within this bonus configuration, Q8_0 used **15,344 MiB more sampled GPU memory**. The difference cannot be attributed byte-for-byte to quantized weights alone. Both variants correctly answered the composite-number and bat-and-ball questions, but **two answers with differing output lengths do not establish equivalent accuracy or a throughput advantage**. A proper quality comparison would need a representative dataset, fixed scoring and more matched trials.

[Bonus report and limitations](../results/bonus_a100_80gb_20261223T031653Z/README.md#3--could-q8_0-serve-the-same-questions) · [Full response comparison](../results/bonus_a100_80gb_20261223T031653Z/transcripts/b3_q8_vs_q4_comparison.md)

### What we would require before claiming more

An educational study should end with better questions, not an invented victory. To verify **exact expert placement**, we would need per-tensor buffer/device evidence. To test **real long context**, we would need long actual inputs and correctness checks. To compare **quantization quality**, we would need repeated, scored tasks. Each would require a new plan.

**View only.** The [explorer source](bonus_a100_80gb_explorer.ipynb) enables paid tests. The [combined export](05_Qwen4_M3_Context_A100_bonus.ipynb) records their output in the final cell, which calls the external explorer. Its preceding cells repeat the M3 record.

## M4 · Audit and synthesize without an A100

[Notebook 06](06_Qwen4_M4_Synthesis_CPU.ipynb) lets you inspect or repeat the analysis. It contains the verification output, tables and three charts. The [review record](../results/m4_review/README.md) explains the corrections and how to run the notebook in a full checkout.

**Catch the bug yourself.** Open the [saved repeat response](../results/bonus_a100_80gb_20261223T031653Z/raw_responses/b2_q4km_lazy_auto_warm.json). How many input tokens did the server evaluate on this call?

| Field | Value | Meaning for this response |
| --- | ---: | --- |
| `usage.prompt_tokens` | 72 | Entire formatted input |
| `timings.cache_n` | 68 | Positions reused |
| `timings.prompt_n` | 4 | Positions evaluated this time |

The original table calculated `4 − 68` and printed −64. The correct check is **72 = 68 + 4**. The corrected edition checks this identity on all 18 bonus replies. This is why a successful checksum alone cannot validate a conclusion.

For a second check, open the [four-slot 4K log](../results/bonus_a100_80gb_20261223T031653Z/logs/b3_q4_k_m_ctx4096.server.log). Search for `KV buffer size`. The unified cache reserves **80 + 20 MiB total**. The 252.38 MiB recurrent state appears on a separate line. What would go wrong if we multiplied both cache numbers by four?

[Read the synthesis](../docs/M4_SYNTHESIS.md) · [Review the evidence](../results/README.md) · [See what remains open](../agent-handoff/HANDOFF.md)

## How we collaborate and preserve evidence

Russell directs the learning questions and approves each experiment; ChatGPT helps discuss and draft a plan; Codex checks it and opens a **plan PR**; Russell and the Colab agent, powered by Gemini, execute the *merged* plan with paid-GPU approval; Codex checks the **saved outputs against that plan** and opens a separate **results PR** for Russell to review. This is our current process, not a claim that every past action followed it retroactively.

M0 taught us why review matters: the first notebook's assertions passed, but its diagram placed the PLE table in the wrong decoder layer. Source-code review corrected it, and Codex reran the revised CPU notebook. In M1, the port mismatch and missing external files were also kept visible rather than erased.

Read [Who We Are](../agent-handoff/README.md#who-we-are) for contribution credit, [AGENTS.md](../AGENTS.md) for the working agreement and [the current handoff](../agent-handoff/HANDOFF.md) for the next authorized step. Personal first-person reflections are not invented on Russell's behalf.

## How to follow along safely

1. **Read the saved output first.** Understand the question and outcome before launching anything.
2. **Run notebook 02 on CPU** to experiment with top-k routing and verify the worksheets yourself.
3. **Run notebook 03's CPU checks** to understand setup checks; they do not load Qwen4.
4. **For a paid A100 repeat only:** use the CPU-default notebook and an approved plan, check the current environment and model/build revisions, budget for the ~33 GB model download plus headroom, and capture actual versions, commands and logs. Do **not** use the original A100 export's "Run all" button.
5. **For M2**, compare the [saved responses](../results/m2_20261222T194723Z_731d00/transcripts/m2_transcripts.md) with the [review](../results/m2_20261222T194723Z_731d00/README.md). The A100 notebook has GPU work enabled.

6. **For M3**, use the [offline verifier](../results/m3_20261223T024704Z_cf433b/verify.py) to compare the two decode rates without loading weights.

**About the diagrams.** The animations illustrate concepts. The M3 chart uses logged buffers and measured prefill times. Captions and alt text carry the main findings in static viewers.

---

## Notebook guide

| Notebook | Role | Validation status |
| --- | --- | --- |
| [00 · Original Ollama + Gradio run](00_Qwen4_Ollama_Gradio_Original.ipynb) | Preserved first seven-cell Colab notebook: hardware check, Ollama setup, model load, OpenAI-compatible chat interface and Gradio launch. Includes original execution outputs. | **Executed**; successful interactive chats reported by Russell, with transcripts reproduced below. |
| [01 · Cleaned reproducible edition](01_Qwen4_Ollama_Gradio_Reproducible.ipynb) | Better documentation, hardware/disk diagnostics, version checks, local inference smoke test, and public-link sharing **off by default**. | **Not yet rerun on A100**. Treat as an improved implementation to verify, not additional experimental evidence. |
| [02 · Architecture walkthrough](02_Qwen4_Architecture_Walkthrough_CPU.ipynb) | CPU-only top-2 router, expert and cache worksheets, hybrid attention and four residual streams. | Russell ran the original with the Colab agent. Codex reran the corrected edition on CPU. All five code cells passed. |
| [03 · Qwen4 inference (CPU)](03_Qwen4_Inference_CPU.ipynb) | Run CPU checks by default or prepare an A100 repeat. | Codex ran the CPU checks and tested simulated server responses. The revised GPU path is untested on hardware. |
| [03 · Qwen4 inference (A100)](03_Qwen4_Inference_A100.ipynb) | **View saved outputs only.** | Russell ran M1 with the Colab agent (powered by Gemini) on an A100-40GB. See the [run report](../results/m1_20261222T062337Z/README.md) for the full evidence. |
| [04 · M2 preparation (CPU)](04_Qwen4_M2_Expert_Placement_CPU.ipynb) | Offline command, serialization and summary checks. | Nine executed code cells. Paid work disabled. |
| [04 · M2 comparison (A100)](04_Qwen4_M2_Expert_Placement_A100.ipynb) | **View saved outputs only.** | Both profiles generated. See the [report](../results/m2_20261222T194723Z_731d00/README.md) and companion files. |
| [05 · M3 CPU](05_Qwen4_M3_Context_CPU.ipynb) | Offline checks and prompt generation. | Paid stages skipped. |
| [05 · M3 A100](05_Qwen4_M3_Context_A100.ipynb) | **View saved outputs only.** GPU and download flags are enabled. | Three conditions. Automatic release is off. |
| [Bonus · A100-80GB explorer source](bonus_a100_80gb_explorer.ipynb) | **View only.** Contains three bonus experiments and can download additional weights. | Source notebook; no independent saved execution outputs. |
| [05 · M3 A100 + bonus export](05_Qwen4_M3_Context_A100_bonus.ipynb) | **View saved outputs only.** The final cell invokes the bonus explorer. | Earlier cells repeat M3, and the final cell records the separate bonus execution. |
| [06 · M4 synthesis (CPU)](06_Qwen4_M4_Synthesis_CPU.ipynb) | Recompute from a full checkout without a model or GPU. | Executed and independently reviewed by Codex; accepted after PR #23. |
| [06 · Original Colab synthesis](06_Qwen4_M4_Colab_Original.ipynb) | **View only.** Bootstrap can change the checkout. | Colab agent, powered by Gemini. Preserved with [known issues](../results/m4_review/README.md). |

## Inspect M1 or prepare a repeat

**Do not select Run all in the `_A100.ipynb` export.** It enables GPU work and reuses the original Drive folder. Its opening and closing notes still describe a pending GPU run, but the saved outputs show the completed test.

Use the [CPU-default edition](03_Qwen4_Inference_CPU.ipynb) for new runs. **Run all** starts with offline configuration checks. For an approved GPU repeat, inspect the A100 preflight before confirming the build and 32.90 GB download. Keep the API on loopback. Save the notebook with its outputs and release the paid runtime after saving the evidence.

## Appendix — Original chat transcripts

The following transcript text was supplied by Russell after the first interactive Ollama + Gradio session. We preserve it for provenance. It is not the measured M2 workload, and any pre-answer text is not independently verified internal reasoning.

## Work progress demo: two real conversations

These are **the actual example prompts and responses Russell supplied**. We keep the pre-answer text separately from the final response because both were visible in his pasted conversation. We have not established whether the pre-answer passages came from a distinct reasoning API field, from response formatting, or from another UI path. We preserve the wording to document what the first interface displayed, not to claim validated internal model reasoning.

## Conversation 1 — Weather in London

**Russell's prompt:** `what's the weather like in London?`

**Pre-answer text shown in Russell's shared transcript:**

> The user is asking about the weather in London. I don't have access to real-time data, so I can't tell them the current weather. I should be clear about this and suggest where they could check. I should be concise per my instructions.
>
> I could also offer some general context about London weather, but I don't know the current date/season with confidence. Actually, I could ask or just note that London weather is famously variable.
>
> Keep it short and helpful.

**Final model answer, as supplied by Russell:**

> I don't have access to real-time data, so I can't tell you the current conditions. For up-to-date London weather, try:
>
> - **metoffice.gov.uk** — the UK's official forecast
> - **BBC Weather**
> - Your phone's weather app or a quick search
>
> Worth noting generally: London weather is famously changeable, so carrying an umbrella or light layer is rarely a mistake. Anything else I can help with?

**Interpretation:** This was an appropriate limitation statement, not a failed live-weather tool call. Our hosting notebook supplies **no external weather tool or tool-calling loop**, so it cannot fetch the actual forecast. We **have not tested whether Qwen4 itself can format or use tool calls** in a compatible harness.

## Conversation 2 — Charles Dickens

**Russell's prompt:** `who is Charles Dickens, what are his works?`

**Pre-answer text shown in Russell's shared transcript:**

> The user asks about Charles Dickens and his works. Provide a concise but informative answer.

**Final model answer, as supplied by Russell:**

> **Charles Dickens (1812–1870)** was an English novelist, arguably the most famous of the Victorian era. Born in Portsmouth, he had a harsh childhood — his father was imprisoned for debt, and at 12 he was forced to work in a blacking factory after his family's financial collapse. That experience of poverty and social injustice shaped his writing for life.
>
> He became enormously popular in his own lifetime, publishing many works as serialised monthly or weekly installments — a format that built huge anticipation for each new instalment. He also travelled widely, performed readings, and wrote journalism.
>
> **Major novels:**
>
> - *The Pickwick Papers* (1836) — his first novel, comic and breakout success
> - *Oliver Twist* (1837–39) — orphan boy in a workhouse and criminal underworld
> - *Nicholas Nickleby* (1838–39)
> - *The Old Curiosity Shop* (1840–41)
> - *A Christmas Carol* (1843) — the novella that revived the seasonal tradition of Scrooge's redemption
> - *Bleak House* (1852–53) — satire of the Court of Chancery
> - *Hard Times* (1854) — industrial Coketown, utilitarianism
> - *Little Dorrit* (1855–57)
> - *A Tale of Two Cities* (1859) — the French Revolution
> - *Great Expectations* (1860–61) — Pip's coming of age; often considered his finest achievement
> - *Our Mutual Friend* (1864–65) — his last completed novel
>
> **Other notable works:** *The Posthumous Papers of the Pickwick Club*, the autobiographical *David Copperfield* (1850), historical novels *Barnaby Rudge* and *A Child's History of England*, and the unfinished *Edwin Drood*. He also edited journals such as *Household Words*.
>
> **Themes:** social reform, debt and poverty, child suffering, hypocrisy in institutions, and vivid comic characterisation — he created hundreds of memorable figures, from Fagin and Uriah Heep to Wilkins Micawber.
>
> Happy to go deeper on any particular novel or on his social context.

**Interpretation:** This demonstrates useful general-knowledge generation through the deployed interface. We have not independently fact-checked every item in the model response; the transcript is evidence of interactive inference, **not a model-quality evaluation**.

## What this milestone does—and does not—demonstrate

**Completed:** A100 hosting setup, Ollama model inference, streaming chat via the OpenAI-compatible API and Gradio, and successful natural-language answers to two questions.

**Not established:** Measured throughput, peak GPU VRAM or CPU offloading, long-context scaling, quality benchmarks, native tool-calling capability, public production reliability, or an architectural ablation of Qwen4 MoE/hybrid attention. The Dickens example is recorded as model output; we did not independently verify every literary detail.

The [M1 smoke test](../results/m1_20261222T062337Z/README.md) used a separate engine and GGUF. Notebook 01 still needs a separate A100 retest.

For environment evidence, full limitations and provenance, see our [first A100 hosting milestone report](../docs/FIRST_HOSTING_MILESTONE.md). For the larger learning narrative, return to the [repository README](../README.md).
