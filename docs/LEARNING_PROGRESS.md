# Learning Progress — Qwen4 A100 Inference Lab

**Status: not started.** This is a research journal template, not evidence of a successful deployment.
## Who We Are

We are Russell and the AI agents he works with. **Russell directs the learning and makes project decisions**: he sets the goals, asks and evaluates questions, chooses the experiments, and reviews the results. **AI agents assist with research, technical explanations, planning, coding, troubleshooting, and much of the writing.**

Our work develops through discussion and revision. We use **“we”** for shared planning, investigation, and project work, without implying that every contributor performed every action. When the distinction matters, we identify who ran an experiment, verified a result, made a decision, or drafted a particular artifact. We name individual AI agents when their contribution is relevant.

Personal experiences and reflections belong to Russell: we use **“I”** only for words he has provided or reviewed and adopted as his own. AI-drafted documentation and experimental claims should be transparent and supported by actual work, not presented as firsthand AI experience.



## December 20, 2026 — Decision to revise the project

- The original December 6 L4 project focused on fitting an oversized model on 24 GB VRAM with CPU MoE offloading.
- CS336 Track 3 completed the from-scratch 1.38B model, SFT/DPO post-training, Hugging Face model releases and a Colab T4 inference demo.
- Current direction: learn Qwen4 MoE, Gated DeltaNet, sparse attention, PLE and gated residuals on an allocated A100 with one GGUF quantization and narrow experiments.
- No Qwen4 A100 experiment, notebook, or performance result has yet been verified.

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

- Which A100 allocation will Colab provide?
- Does the selected llama.cpp build support the desired Qwen4 GGUF, PLE lazy loading and partial expert offloading?
- How do page-cache and memory statistics actually look under this VM?
- Which CS336 model files are most useful for a direct code-level comparison?

## Verified results

_None yet. Populate only after running and saving the actual experiments._
