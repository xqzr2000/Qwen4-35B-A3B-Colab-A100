# Learning Progress — Qwen4 A100 Inference Lab

**M4 CPU analysis and independent review are complete and accepted; the architecture-focused study is closed.** Exact M2 placement remains unverified. [M3 completed with a prompt-length deviation](../results/m3_20261223T024704Z_cf433b/README.md). [Current handoff](../agent-handoff/HANDOFF.md).

[Who We Are](../agent-handoff/README.md#who-we-are)

## December 20, 2026 — Decision to revise the project

- The original December 6 L4 project focused on fitting an oversized model on 24 GB VRAM with CPU MoE offloading.
- CS336 Track 3 completed the from-scratch 1.38B model, SFT/DPO post-training, Hugging Face model releases and a Colab T4 inference demo.
- Current direction: learn Qwen4 MoE, Gated DeltaNet, sparse attention, PLE and gated residuals on an allocated A100 with one GGUF quantization and narrow experiments.
- At the time of the planning revision, no Qwen4 A100 run was on record. Later on December 20, Russell reported his first successful Ollama/Gradio session, described below. No controlled architecture benchmark has yet been verified.

## December 20, 2026 — First Ollama + Gradio hosting session

- **Platform:** Colab A100-SXM4-40GB; notebook hardware check records 83 GiB host RAM and 199 GB free disk.
- **Implementation:** Ollama with `qwen4:35b-a3b`, localhost OpenAI-compatible API through the Python SDK, streamed Gradio chat. The original notebook captures Gradio's temporary public link and subsequent shutdown.
- **Observed outcome:** Russell confirmed that he had a successful conversation with the self-hosted model and supplied two transcripts: London weather and Charles Dickens.
- **Subjective speed:** Russell's description was **“great, fast and smooth”**, not an instrumented throughput result.
- **Tool limitation:** Our Gradio chat code does not register tools or fetch external data. The London weather answer appropriately stated it lacked current conditions; **the model's underlying tool-calling capability was not tested**.
- **Outputs:** [first hosting report](FIRST_HOSTING_MILESTONE.md) · [archived notebook](../notebooks/00_Qwen4_Ollama_Gradio_Original.ipynb) · [cleaned untested notebook](../notebooks/01_Qwen4_Ollama_Gradio_Reproducible.ipynb).
- **Not measured:** time-to-first-token, decode tokens/s, memory peak, actual GPU/CPU placement, 4K/8K/16K context behavior, or `llama.cpp` reproducibility.

## December 22, 2026 (UTC) — M0 CPU walkthrough

**Question.** Does selecting two experts per token let us keep just two experts?

**Prediction.** A token uses a subset of the weights, and different tokens can choose different subsets.

**Observed.** In the [walkthrough](../notebooks/02_Qwen4_Architecture_Walkthrough_CPU.ipynb), five mock tokens made ten selections across six experts. Each token used two of eight experts, or 2,048 out of 8,192 expert weights. We checked normalized weights, recomputed the weighted outputs, and verified the four-stream tensor shapes. The labels stand for random vectors.

| Run | Environment | Evidence |
| --- | --- | --- |
| Russell with help from the Colab agent (powered by Gemini), original export | Colab CPU, Python 3.13.18, PyTorch 2.14.1+cpu | Five sequential code cells and five figures. No saved errors or stderr. |
| Codex, revised edition | Linux CPU, Python 3.12.14, PyTorch 2.16.0+cpu | All five code cells executed again. The notebook contains the new outputs. Routing decisions and worksheet values reproduced. |

**Review.** Codex checked the [configuration and source links](ARCHITECTURE_STUDY.md), corrected the PLE marker to the second decoder layer and added checks for the expert totals, cache slope and stream updates. The worksheet estimates 60 MiB of recurrent state plus 20 KiB per token for retained keys and values under its stated assumptions.

**Limits and next step.** We did not load Qwen4 or trace its routing in M0. M1 requires a pinned GGUF and `llama.cpp` build, hardware logs, a health check and a real completion. Placement and context comparisons follow in M2 and M3.

## December 22, 2026 (UTC) — M1 A100 smoke test

**Prediction.** With enough disk space and a compatible build, the [planned configuration](https://github.com/xqzr2000/Qwen4-35B-A3B-Colab-A100/pull/7) should return a meaningful final answer.

**Observed.** Russell operated the Colab A100-SXM4-40GB with help from the Colab agent (powered by Gemini). The first port failed to bind. On 8081 the server became healthy in 9.01 s, returned 81 completion tokens in a 1.32 s request and exited with code 0. Russell confirmed 9.59 CU/hour and manual runtime shutdown after Drive unmounted.

**Review.** Codex checked the [six original artifacts](../results/m1_20261222T062337Z/README.md), matched the upstream pins and resolved stale port metadata against the launch output and server log. Russell accepted this combined evidence for M1. The revised [notebook 03 (CPU)](../notebooks/03_Qwen4_Inference_CPU.ipynb) passed CPU checks. Its live path still needs an independent A100 repeat.

**What we learned.** The 30.64 GiB GGUF served successfully with 20.21 GiB of device memory in use at readiness. The answer correctly identified dynamic routing but overstated residency requirements. One configuration cannot identify which tensors occupied that memory. M2 should test a specific placement change against a fresh baseline.

## December 22, 2026 (UTC) — M2 design before the run

**Question.** How do VRAM, host-memory residency and generation timings change if `llama.cpp` keeps MoE expert weights from the first **eight of 40 decoder layers** on CPU, compared with a new GPU-first baseline?

**Prediction, not observation.** CPU expert placement may save VRAM and slow decoding; any effect depends on actual tensor placement, host work/transfers and caches. [M2's exact protocol](M2_EXPERIMENT_PLAN.md) selects A = `--n-cpu-moe 0` and B = `--n-cpu-moe 8`, fixes the pinned model/build and 4K context, keeps the optional MoE GPU cache disabled, and requires an application warmup plus at least three measured repeats in each profile. The same A100 allocation must be used for A and B.

ChatGPT published [PR #13](https://github.com/xqzr2000/Qwen4-35B-A3B-Colab-A100/pull/13) at Russell’s request. The merge commit `4d05225` anchors the run.

## December 22, 2026 (UTC) — M2 measurements and review

Russell and the Colab agent (powered by Gemini) prepared the [CPU notebook](../notebooks/04_Qwen4_M2_Expert_Placement_CPU.ipynb) and ran [both profiles](../notebooks/04_Qwen4_M2_Expert_Placement_A100.ipynb) on one A100-SXM4-40GB. Codex checked the [13 original files and results](../results/m2_20261222T194723Z_731d00/README.md) offline. Russell confirmed that he ended the runtime after the export.

The predicted trade-off appeared. B’s highest sampled device memory fell by 3,354 MiB and notebook median decode fell from 106.74 to 72.27 tok/s. A hit the output cap at 256 tokens. B stopped at 223. B still took longer.

**What changed our interpretation.** The [memory trace](../results/m2_20261222T194723Z_731d00/rss.svg) puts the largest server RSS readings during loading. Looking only at measured requests reverses the comparison. B’s highest RSS exceeded A’s by 2,433.30 MiB. The logs do not identify how much of this difference came from mapped weights.

## December 22, 2026 (UTC) — What we will carry into M3

Russell merged [PR #14](https://github.com/xqzr2000/Qwen4-35B-A3B-Colab-A100/pull/14) and accepted the configuration comparison under the [M2 outcome criteria](M2_EXPERIMENT_PLAN.md#4--success-and-failure-criteria). The Colab agent (powered by Gemini) found no additional captures in the prior chat or shutdown inventory. Codex checked the notebook, logs and transcripts directly. Neither review accessed the ended VM or live Drive. We closed the search with exact placement unverified.

We learned to check whether the saved logs can answer the question before committing to a full run. For M3, that means looking for cache allocations at readiness, recording actual prompt and output lengths, and separating memory samples by phase. A larger window may reserve memory before a longer prompt arrives. The [handoff](https://github.com/xqzr2000/Qwen4-35B-A3B-Colab-A100/blob/f46f74e4eb8422147b5d6c68df6483bc226ec8d3/agent-handoff/HANDOFF.md) offers two ways to test that distinction.

## December 22, 2026 (UTC) — M3 design prepared, not executed

**Decision.** After merging [PR #16](https://github.com/xqzr2000/Qwen4-35B-A3B-Colab-A100/pull/16), Russell asked ChatGPT to prepare the next-stage repository plan and an executable Colab-agent handoff. We selected the **smallest useful three-condition comparison** instead of a broad 16K sweep: A = 4K/short, B = 8K/same short, C = 8K/long.

**Prediction before the run.** M0's component-level estimate suggests **80 MiB additional theoretical KV** for 4,096 more retained tokens. Whether the runtime reserves memory at startup, and how long prompts affect prefill and sampled memory, remain untested. Total GPU VRAM must be measured separately from logs of actual cache allocations.

**Method change after M2.** Save readiness-phase allocation evidence **before warmup**; mark memory samples by loading/ready/warmup/measured/shutdown; count real input/output tokens; verify evidence export before releasing the runtime. We explicitly exclude 16K and new expert-placement settings until another plan is approved.

**Status/roles.** [M3 protocol](M3_EXPERIMENT_PLAN.md) and [handoff](https://github.com/xqzr2000/Qwen4-35B-A3B-Colab-A100/blob/f46f74e4eb8422147b5d6c68df6483bc226ec8d3/agent-handoff/HANDOFF.md) are proposed documentation, not proof of a run or permission to spend. Russell reviews and merges the plan PR, and separately approves any GPU allocation. The Colab agent (powered by Gemini) prepares and runs after authorization; Codex reviews saved evidence in a later results PR. **No M3 notebook outputs, hardware metrics or benchmark results exist at this stage.**

## December 23, 2026 UTC — M3 on the 80 GB A100

We predicted 80 MiB of additional KV storage. The [two startup logs](../results/m3_20261223T024704Z_cf433b/logs) show that increase plus 20 MiB for keys alone. Recurrent state stayed at 63.09 MiB. This is why we check individual allocations as well as total VRAM.

On the same 8K process, 299 and 4,739 tokens took 219 and 1,437 ms to prefill. Russell accepted the [comparison](../results/m3_20261223T024704Z_cf433b/README.md) with the below-target count disclosed. The notebook printed a warning and kept running. For future runs, enforce the pause, check the formatted request and sample throughout generation. Codex verified saved evidence offline and separated the two decode conventions.

## Study log template

### Date / experiment

- Question:
- Prior prediction (written before the run):
- Sources and model configuration:
- Hardware (A100 variant, VRAM, RAM, disk, Colab rate):
- Software and model revisions:
- Exact configuration and controls:
- Observations with units:
- Errors / limitations:
- What we learned from the evidence:
- What we would test next, if anything:
- Russell's personal reflection (first person only if supplied or approved by Russell):

## December 23, 2026 UTC — Separate exploration on the high-RAM A100

Russell rarely receives this allocation and requested additional testing while it was available. He approved a 60-minute budget for the bonus experiment. The Colab agent (powered by Gemini) designed and ran [three exploratory comparisons](../results/bonus_a100_80gb_20261223T031653Z/README.md) in 9.76 minutes by the explorer timer. Codex reviewed the archived data offline.

The server configured 128K, though our largest input was 1,841 tokens. Lazy reads were visible in the logs and the repeated requests reused 68 of 72 tokens. Q8_0 served both questions and reached 36,264 MiB sampled. We keep these observations separate from M3 because the server selected four slots and we had one trial per setting.

## December 23, 2026 UTC — M4 synthesis decision and handoff (plan only)

Russell agreed with ChatGPT to end this phase of the Qwen4 study by synthesizing the **existing** architecture and experimental evidence, rather than scheduling another paid GPU test. The [M4 synthesis plan](M4_SYNTHESIS_PLAN.md) specifies a new **CPU-only** notebook, offline verification of the original M1–M3 and bonus archives, cross-study learning lessons, clear caveats and a separate Codex review. The [then-current handoff](https://github.com/xqzr2000/Qwen4-35B-A3B-Colab-A100/blob/e354c90b7e1ed7d945c55d13435e0577193540fb/agent-handoff/HANDOFF.md) documented the planned Colab step.

**At planning time** the synthesis had yet to run. No GPU use was approved. Historical files are frozen. Final conclusions and a release decision must wait for the executed CPU notebook, independent evidence review and Russell's acceptance.

## December 23, 2026 UTC — What carried over from CS336

Russell wanted to keep learning after training our 1.38B Track 3 Transformer. He remembered `Dense` from TensorFlow 2 and initially associated it with the phrase *dense model*. Following one token through a block clarified the distinction. A layer connects features. A router chooses which expert networks to evaluate. Both Track 3 and a sparse MoE can use dense projections. Hybrid attention concerns a separate choice about history.

Another prediction was testable from the archived files. If Q8 simply doubled every Q4 weight, would both disk and GPU readings double? The [two loader logs](M4_SYNTHESIS.md#4--why-didnt-q8-double-the-footprint) showed mixed formats. Q8_0 used **1.49×** the disk space and reached **1.73×** the highest sampled GPU memory. The file formats cannot tell us the full training precision recipe.

Russell also described a change in how we teach the work. Readers could run the Track 3 chat on a T4. Here the download and uncertain A100 access made a single run-along notebook impractical. The [illustrated README](../notebooks/README.md) became a lesson readers can follow from a diagram to a raw measurement, alongside the project story.

After [PR #22](https://github.com/xqzr2000/Qwen4-35B-A3B-Colab-A100/pull/22), the Colab agent, powered by Gemini, ran the original CPU synthesis. Codex checked all 119 digests and reran a corrected version on CPU. The [review record](../results/m4_review/README.md) explains why subtracting the cached count twice gave −64 and how a four-slot unified cache was overcounted in the original conclusion.

## Open questions

- Which measurements would survive a change of allocation or a reversal of the request order?
- What might denser memory sampling show between request boundaries?

## Results and evidence status

**M4 status** · [Executed analysis](../notebooks/06_Qwen4_M4_Synthesis_CPU.ipynb) and [synthesis](M4_SYNTHESIS.md) accepted after [PR #23](https://github.com/xqzr2000/Qwen4-35B-A3B-Colab-A100/pull/23) merged. [v1.0.0 release notes](releases/v1.0.0.md) document the completed study; the GitHub release is published separately.

**First hosting demonstration:** Russell confirms interactive inference succeeded using Ollama + Gradio on A100 and provided two transcripts; the original notebook records setup and interface launch/closure. This is **not** a quantitative verification of speed or memory behavior.

**M0** covers a CPU teaching example and analytical estimates. **M1** verifies one A100 generation. **M2** compares requested placement settings; exact placement remains unresolved. **M3** distinguishes capacity from actual prompt work on one A100-80GB.


## December 23, 2026 UTC — M4 acceptance and study closure

After PR #23 merged, Russell accepted the reviewed M4 synthesis. The project's completed scope is M0–M4 plus the separately labeled A100-80GB exploration. We will publish the first versioned release from the reviewed evidence and leave tensor-tracing, near-limit context tests, Q4/Q8 evaluation and MTP for separately planned work. No GPU rerun was needed for acceptance.

## December 23, 2026 — After v1.0.0: memory breakdown and a rewritten walkthrough

Russell asked Claude to review the [walkthrough](../notebooks/README.md) as a page that both a learner and a recruiter could use. The review found that it explained the experiments well but the architecture only briefly. Russell agreed to restructure it around the ideas first and the evidence second. The setup choices moved to the [engineering notes](ENGINEERING_NOTES.md).

**New finding.** The archived logs answer a question M1 left open. Routed experts take 55% of the Q4_K_M file and were all on the GPU. The PLE table takes 35% and was mapped on the CPU side. The [breakdown](../results/memory_breakdown/README.md) also accounts exactly for the difference between the Q4_K_M and Q8_0 GPU weight buffers. This is a separate, post-release analysis. The archives and the v1.0.0 conclusions are unchanged.

**Corrections.** The routing diagram labelled the toy experts E1–E8, while notebook 02 counts from E0 to E7. The walkthrough now says that M3 and the bonus exploration both used an A100-80GB, and names the extra key-only buffer in M3 as the sparse attention indexer's cache.

**Limits.** No GPU run was made. M2 placement is better supported by matching sizes, but no log lists each tensor.


## December 29, 2026 — Phase 2 M5–M7 source and placement study

We extended the released M0–M4 architecture work to test exact GGUF expert geometry, phase-separated timing and cross-GPU placement. Gemini's CPU notebook inspected the pinned source and GGUF headers; the A100-40GB and L4 notebooks recorded four clean serving arms. Russell supplied all three executed notebooks and original ZIP evidence archives.

The first lesson is methodological: source-level `--n-cpu-moe 8` selection covers layers 0–7 and exactly **24 routed expert tensors**. M5 calculated **3,456 MiB** from metadata; M7's verbose placement logs and GPU buffer-size difference independently matched it. This strengthens the new M7 result without rewriting M2's historical “requested placement, unverified tensor map” limitation.

The second lesson is architectural and practical: offload hit M7 prefill substantially harder than decode (A100 **3.69×** vs **1.46×**, L4 **2.92×** vs **1.26×**). We can report the effect for the fixed workload but **not** attribute it to a single bus bottleneck or claim that hypothetical traffic-rate calculations are measured bandwidth.

The third lesson was an unexpected feasibility result: the L4 **served the all-GPU arm**. Its ~19.98 GiB sampled usage came in below the original tight-fit >20.5 GiB threshold. We also recorded a warm L4 page cache, a warning about mmap plus CPU overrides, and compute-unit rates that are estimates rather than bills. The preserved P1–P4 scorecard acknowledges this threshold deviation and keeps the later observation of a narrowing A100/L4 gap separate from pre-registration.

For auditability we independently recomputed medians and verified 25 file digests across the three supplied ZIPs. The Phase 2 plan and proposed M5/M6→M7 authorization gate were **not merged to main before the runs**; we document a retrospective evidence review rather than assuming the process took place. No new GPU tests were used in the review, and M7b remains deferred. [Full report](../results/phase2_m5_m7/README.md) · [New notebook walkthrough](../notebooks/README.md#phase-2--what-we-learned-from-cpu-and-gpu-placement).
