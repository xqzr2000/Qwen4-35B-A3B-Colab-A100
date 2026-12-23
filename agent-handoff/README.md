# How we work on Qwen4

[Project overview](../README.md) · [Current handoff](HANDOFF.md) · [Learning log](../docs/LEARNING_PROGRESS.md)

## Who We Are

We are Russell and the AI agents he works with. The **Colab agent, powered by Gemini**, assists Russell with Colab runs. ChatGPT helps plan the studies. Codex independently reviews the saved evidence and prepares repository changes. **Russell directs the learning and makes project decisions**: he sets the goals, asks and evaluates questions, chooses the experiments, and reviews the results. **AI agents assist with research, technical explanations, planning, coding, troubleshooting, and much of the writing.**

Our work develops through discussion and revision. We use **“we”** for shared planning, investigation, and project work, without implying that every contributor performed every action. When the distinction matters, we identify who ran an experiment, verified a result, made a decision, or drafted a particular artifact. We name individual AI agents when their contribution is relevant.

Personal experiences and reflections belong to Russell: we use **“I”** only for words he has provided or reviewed and adopted as his own. AI-drafted documentation and experimental claims should be transparent and supported by actual work, not presented as firsthand AI experience.

## How we work together

Russell carries the work between three chats. Each begins with the [standing instructions](../AGENTS.md) and the [current handoff](HANDOFF.md) on GitHub. **The current M4 stage is a CPU-only synthesis, not a new GPU experiment.** Its frozen requirements are in the [M4 plan](../docs/M4_SYNTHESIS_PLAN.md). The [prompts for each agent](../README.md#prompts-for-each-agent) show what Russell asks at each step.

| Stage | Who does what | What moves to the next step |
| --- | --- | --- |
| Choose a study or synthesis | Russell discusses progress with ChatGPT in Hosting-Qwen and decides what to investigate. ChatGPT drafts the plan. | Codex normally checks/publishes the plan; at Russell's request ChatGPT may open it directly (as for M4). |
| Publish the plan | Codex checks the draft against the protocol and opens a plan PR. Russell reviews and merges it. | The Colab agent reads both files at the merged commit. |
| Execute the agreed work | Russell and the Colab agent prepare the notebook, perform the **authorized** test or offline synthesis, and preserve outputs and failures. | Russell gives Codex one executed notebook containing provenance and results. |
| Review the evidence | Codex checks the notebook against the plan and opens a results PR. Russell decides what to merge. | The updated handoff and learning log inform the next Hosting-Qwen discussion. |

## Who did what in M4

Russell set the learning goals and provided his reflections on Track 3, quantization and teaching without an A100. ChatGPT prepared the [plan](../docs/M4_SYNTHESIS_PLAN.md). The **Colab agent, powered by Gemini**, built and executed the [original CPU synthesis](../notebooks/06_Qwen4_M4_Colab_Original.ipynb). Codex preserved that export, checked the archives, corrected the notebook and ran the [reviewed edition](../notebooks/06_Qwen4_M4_Synthesis_CPU.ipynb) on CPU. Russell decides whether to accept the results.

## Who did what in M0

| Contributor | What they did during the CPU walkthrough |
| --- | --- |
| Russell | Ran the original notebook on Colab CPU with the Colab agent (powered by Gemini), chose to publish the corrected edition and merged PR #4. |
| Colab agent, powered by Gemini | Helped Russell run the notebook and prepared a handoff summarizing the saved outputs and proposed next steps. |
| Codex | Checked the export against the source code, reproduced the calculations on CPU, corrected the notebook and opened [PR #4](https://github.com/xqzr2000/Qwen4-35B-A3B-Colab-A100/pull/4). |

## How a correction travels from Colab to GitHub

The first walkthrough passed its assertions, yet the diagram showed the n-gram table in the third decoder layer. Codex checked the [implementation](https://github.com/huggingface/transformers/blob/0012fdd57534259b2415c32ae0b7430bdf6bc4ea/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py#L1548-L1553). It compares the configured ID with `layer_idx + 1`, so ID 2 means the second layer. The revised diagram counts from one.

The [published notebook](../notebooks/02_Qwen4_Architecture_Walkthrough_CPU.ipynb) shows the corrected CPU rerun. The [learning log](../docs/LEARNING_PROGRESS.md) distinguishes it from Russell’s original Colab run.

## How we reviewed M1

Russell and ChatGPT chose a local inference test. [PR #7](https://github.com/xqzr2000/Qwen4-35B-A3B-Colab-A100/pull/7) recorded the plan. Russell operated Colab with help from the Colab agent, powered by Gemini. The export sent some records to Drive, so Russell also supplied the original manifest, transcript, help output, telemetry and server log.

Codex matched the API fingerprint to the pinned checkout and checked the successful launch on port 8081 against two stale 8080 settings. Russell accepted the [combined evidence](../results/m1_20261222T062337Z/README.md) for M1. The [corrected notebook](../notebooks/03_Qwen4_Inference_CPU.ipynb) keeps CPU checks separate from paid execution and records the actual command at launch.

## Where to find the record

The [current handoff](HANDOFF.md) changes in place. The [learning log](../docs/LEARNING_PROGRESS.md) preserves dated observations. The [merged PRs](https://github.com/xqzr2000/Qwen4-35B-A3B-Colab-A100/pulls?q=is%3Apr+is%3Amerged) show how the plan and results changed. Our [writing conventions](../docs/WRITING_CONVENTIONS.md) explain how we credit each contribution.
