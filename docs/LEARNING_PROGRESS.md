# Learning Progress — Qwen4 A100 Inference Lab

**M0 and M1 complete.** [The M2 controlled expert-placement plan](M2_EXPERIMENT_PLAN.md) is drafted for review and handoff. **No M2 execution or result exists yet.**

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
| Russell with help from the Colab agent, original export | Colab CPU, Python 3.13.18, PyTorch 2.14.1+cpu | Five sequential code cells and five figures. No saved errors or stderr. |
| Codex, revised edition | Linux CPU, Python 3.12.14, PyTorch 2.16.0+cpu | All five code cells executed again. The notebook contains the new outputs. Routing decisions and worksheet values reproduced. |

**Review.** Codex checked the [configuration and source links](ARCHITECTURE_STUDY.md), corrected the PLE marker to the second decoder layer and added checks for the expert totals, cache slope and stream updates. The worksheet estimates 60 MiB of recurrent state plus 20 KiB per token for retained keys and values under its stated assumptions.

**Limits and next step.** We did not load Qwen4 or trace its routing in M0. M1 requires a pinned GGUF and `llama.cpp` build, hardware logs, a health check and a real completion. Placement and context comparisons follow in M2 and M3.

## December 22, 2026 (UTC) — M1 A100 smoke test

**Prediction.** With enough disk space and a compatible build, the [planned configuration](https://github.com/xqzr2000/Qwen4-35B-A3B-Colab-A100/pull/7) should return a meaningful final answer.

**Observed.** Russell operated the Colab A100-SXM4-40GB with help from the Colab agent. The first port failed to bind. On 8081 the server became healthy in 9.01 s, returned 81 completion tokens in a 1.32 s request and exited with code 0. Russell confirmed 9.59 CU/hour and manual runtime shutdown after Drive unmounted.

**Review.** Codex checked the [six original artifacts](../results/m1_20261222T062337Z/README.md), matched the upstream pins and resolved stale port metadata against the launch output and server log. Russell accepted this combined evidence for M1. The revised [notebook 03 (CPU)](../notebooks/03_Qwen4_Inference_CPU.ipynb) passed CPU checks. Its live path still needs an independent A100 repeat.

**What we learned.** The 30.64 GiB GGUF served successfully with 20.21 GiB of device memory in use at readiness. The answer correctly identified dynamic routing but overstated residency requirements. One configuration cannot identify which tensors occupied that memory. M2 should test a specific placement change against a fresh baseline.

## December 22, 2026 (UTC) — M2 experiment design (not executed)

**Question.** How do VRAM, host-memory residency and generation timings change if `llama.cpp` keeps MoE expert weights from the first **eight of 40 decoder layers** on CPU, compared with a new GPU-first baseline?

**Prediction, not observation.** CPU expert placement may save VRAM and slow decoding; any effect depends on actual tensor placement, host work/transfers and caches. [M2's exact protocol](M2_EXPERIMENT_PLAN.md) selects A = `--n-cpu-moe 0` and B = `--n-cpu-moe 8`, fixes the pinned model/build and 4K context, keeps the optional MoE GPU cache disabled, and requires an application warmup plus at least three measured repeats in each profile. The same A100 allocation must be used for A and B.

**Next action.** Russell reviews and merges the M2 plan PR, then the Colab agent prepares a new notebook 04 on CPU and requests Russell's explicit permission before paid compute. Preserve all raw outputs for Codex's **separate M2 results PR**. This planning entry makes **no claim** about performance, savings, placement or completed hardware work.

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

## Open questions

- How might our recorded 40 GB A100 allocation differ from a future Colab allocation (40 or 80 GB), especially under different initial GPU availability?
- How can we verify which expert tensors move when using partial CPU offloading?
- How do page-cache and memory statistics actually look under this VM?

## Results and evidence status

**First hosting demonstration:** Russell confirms interactive inference succeeded using Ollama + Gradio on A100 and provided two transcripts; the original notebook records setup and interface launch/closure. This is **not** a quantitative verification of speed or memory behavior.

**M0** covers a CPU teaching example and analytical estimates. **M1** verifies one A100 generation. Controlled placement and context tests remain pending.

