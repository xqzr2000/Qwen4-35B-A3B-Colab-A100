# Learning Progress — Qwen4 A100 Inference Lab

**M0 complete on CPU.** The first chat and the architecture walkthrough answer separate questions. Controlled A100 measurements remain open.

## Who We Are

We are Russell and the AI agents he works with. **Russell directs the learning and makes project decisions**: he sets the goals, asks and evaluates questions, chooses the experiments, and reviews the results. **AI agents assist with research, technical explanations, planning, coding, troubleshooting, and much of the writing.**

Our work develops through discussion and revision. We use **“we”** for shared planning, investigation, and project work, without implying that every contributor performed every action. When the distinction matters, we identify who ran an experiment, verified a result, made a decision, or drafted a particular artifact. We name individual AI agents when their contribution is relevant.

Personal experiences and reflections belong to Russell: we use **“I”** only for words he has provided or reviewed and adopted as his own. AI-drafted documentation and experimental claims should be transparent and supported by actual work, not presented as firsthand AI experience.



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
- Does the selected llama.cpp build support the desired Qwen4 GGUF, PLE lazy loading and partial expert offloading?
- How do page-cache and memory statistics actually look under this VM?

## Results and evidence status

**First hosting demonstration:** Russell confirms interactive inference succeeded using Ollama + Gradio on A100 and provided two transcripts; the original notebook records setup and interface launch/closure. This is **not** a quantitative verification of speed or memory behavior.

**M0** covers a CPU teaching example and analytical estimates. **A100 measurements** of placement, throughput and context scaling remain pending.

