# How we work on Qwen4

[Project overview](../README.md) · [Current handoff](HANDOFF.md) · [Learning log](../docs/LEARNING_PROGRESS.md)

## Who We Are

We are Russell and the AI agents he works with. **Russell directs the learning and makes project decisions**: he sets the goals, asks and evaluates questions, chooses the experiments, and reviews the results. **AI agents assist with research, technical explanations, planning, coding, troubleshooting, and much of the writing.**

Our work develops through discussion and revision. We use **“we”** for shared planning, investigation, and project work, without implying that every contributor performed every action. When the distinction matters, we identify who ran an experiment, verified a result, made a decision, or drafted a particular artifact. We name individual AI agents when their contribution is relevant.

Personal experiences and reflections belong to Russell: we use **“I”** only for words he has provided or reviewed and adopted as his own. AI-drafted documentation and experimental claims should be transparent and supported by actual work, not presented as firsthand AI experience.

## Who did what in M0

| Contributor | What they did during the CPU walkthrough |
| --- | --- |
| Russell | Ran the original notebook on Colab CPU with the Colab agent, chose to publish the corrected edition and merged PR #4. |
| Colab agent | Helped Russell run the notebook and prepared a handoff summarizing the saved outputs and proposed next steps. |
| Codex | Checked the export against the source code, reproduced the calculations on CPU, corrected the notebook and opened [PR #4](https://github.com/xqzr2000/Qwen4-35B-A3B-Colab-A100/pull/4). |

## How a correction travels from Colab to GitHub

The first walkthrough passed its assertions, yet the diagram showed the n-gram table in the third decoder layer. Codex checked the [implementation](https://github.com/huggingface/transformers/blob/0012fdd57534259b2415c32ae0b7430bdf6bc4ea/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py#L1548-L1553). It compares the configured ID with `layer_idx + 1`, so ID 2 means the second layer. The revised diagram counts from one.

The [published notebook](../notebooks/02_Qwen4_Architecture_Walkthrough_CPU.ipynb) shows the corrected CPU rerun. The [learning log](../docs/LEARNING_PROGRESS.md) distinguishes it from Russell’s original Colab run.

## Continuing the work

We keep [one current handoff](HANDOFF.md) for the next session. When a result or decision changes the next step, we update that file in place. The [learning log](../docs/LEARNING_PROGRESS.md) records the observations over time, and [pull requests](https://github.com/xqzr2000/Qwen4-35B-A3B-Colab-A100/pulls?q=is%3Apr+is%3Amerged) show how the repository changed.

- **In Codex**, start from the repository’s [agent instructions](../AGENTS.md) and compare the handoff with the current branch.
- **In Colab**, share the handoff and the relevant notebook with the agent. After a run, save the executed notebook and record who ran it, the runtime and versions, what passed or failed, and what remains uncertain. Review outputs for credentials and private data before sharing them.

Our [writing conventions](../docs/WRITING_CONVENTIONS.md) explain how we credit contributions and separate measurements from predictions.
