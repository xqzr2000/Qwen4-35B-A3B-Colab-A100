# How we work on Qwen4

[Project overview](../README.md) · [Current handoff](HANDOFF.md) · [Learning log](../docs/LEARNING_PROGRESS.md)

## Who We Are

We are Russell and the four AI agents he works with: ChatGPT, the Colab agent (powered by Gemini), Codex and Claude. **Russell directs the learning and makes project decisions**: he sets the goals, asks and evaluates questions, chooses the experiments, and reviews the results. **AI agents assist with research, technical explanations, planning, coding, troubleshooting, and much of the writing.**

| Team member | Role | What they did here | What they did not do |
| --- | --- | --- | --- |
| **Russell** | Learner and decision-maker | Set the questions, approved GPU budgets, operated Colab, accepted results, and reviewed and merged the pull requests | Write every document or line of code himself |
| **ChatGPT** | Planning partner | Helped choose and plan the studies, prepared the M2, M3 and M4 plans, and helped with research and interpretation. Wrote the final text of the v1.0.0 release and first-person voice edits from Russell's detailed input | Run the experiments |
| **Colab agent, powered by Gemini** | Notebook partner | Worked with Russell on the Colab runs, designed and ran the bonus A100-80GB tests, and built the original M4 notebook | Review its own results independently |
| **Codex** | Evidence reviewer | Checked the M0–M4 and bonus records, corrected and reran the CPU notebooks, and prepared results for review | Rerun Qwen4 on a GPU |
| **Claude** | Walkthrough reviewer and editor | Joined early planning discussions. After v1.0.0, reviewed and rewrote the walkthrough, drew four diagrams and corrected one, and analyzed where the 33 GB go | Plan, run or review the M0–M4 experiments |

### Who worked on each part

| Part | Planned or chosen by | Carried out by | Checked by |
| --- | --- | --- | --- |
| First chat, December 20 | Russell, after discussing early drafts with ChatGPT and Claude | Russell | Not a measured experiment |
| M0 · Architecture | Russell | Russell with the Colab agent | Codex |
| M1 · First pinned run | Russell and ChatGPT | Russell with the Colab agent | Codex |
| M2 · Experts on the CPU | Russell and ChatGPT | Russell with the Colab agent | Codex |
| M3 · Context window | Russell and ChatGPT | Russell with the Colab agent | Codex |
| Bonus · A100-80GB | Russell, with tests designed by the Colab agent | The Colab agent, with Russell's approval | Codex |
| M4 · Synthesis | Russell and ChatGPT | The Colab agent, then a corrected edition by Codex | Codex |
| v1.0.0 release and voice edits, PRs [#24](https://github.com/xqzr2000/Qwen4-35B-A3B-Colab-A100/pull/24)–[#28](https://github.com/xqzr2000/Qwen4-35B-A3B-Colab-A100/pull/28) | Russell and ChatGPT | ChatGPT wrote the final text from Russell's detailed input | Russell |
| Walkthrough rewrite and memory breakdown | Russell, from Claude's review | Claude | Claude's own checks. This is post-review work on the walkthrough and knowledge notes, outside Codex's evidence review. |

Russell made the final decision on every part.

### What Claude changed

Claude took part in Russell's early planning discussions. Its first recorded change to this repository came after v1.0.0, in [PR #29](https://github.com/xqzr2000/Qwen4-35B-A3B-Colab-A100/pull/29), which Russell merged on December 23, 2026.

- **Reviewed** the walkthrough against notebook 02, the Track 3 code, the Transformers source and the saved logs.
- **Rewrote** the [walkthrough](../notebooks/README.md), and edited the main README, results index, learning log and handoff to match.
- **Added** the [memory breakdown](../results/memory_breakdown/README.md) and its check script. This is Claude's own analysis of the archived logs.
- **Moved** the setup choices into the [engineering notes](../docs/ENGINEERING_NOTES.md), and added notes on reading memory, counting token rates and repeating a run.
- **Corrected** the expert labels in the routing diagram, the note on which GPU M3 used, and the unnamed cache in M3.
- **Left alone** the run archives, notebooks, M4 synthesis and v1.0.0 release.

Claude also reworded some of Russell's first-person sentences. They describe his experience, not Claude's.

Claude drafted this team page's tables and this section too, from the repository's records.

### Reading the commit history

Most commits and every pull request appear under Russell's GitHub account, including work that agents prepared. The author name on a commit does not show who drafted it, so use the tables above. The records do not name a drafting agent for every documentation change.

Our work develops through discussion and revision. We use **“we”** for shared planning, investigation, and project work, without implying that every contributor performed every action. When the distinction matters, we identify who ran an experiment, verified a result, made a decision, or drafted a particular artifact. We name individual AI agents when their contribution is relevant.

Personal experiences and reflections belong to Russell: we use **“I”** only for words he has provided or reviewed and adopted as his own. AI-drafted documentation and experimental claims should be transparent and supported by actual work, not presented as firsthand AI experience.

## How we work together

For M0–M4, Russell carried the work between three chats: ChatGPT, the Colab agent and Codex. Each began with the [standing instructions](../AGENTS.md) and the [current handoff](HANDOFF.md) on GitHub. Claude's later editing was a separate conversation with Russell and used no GPU. The [prompts for each agent](../README.md#prompts-for-each-agent) show what Russell asks at each step.

| Stage | Who does what | What moves to the next step |
| --- | --- | --- |
| Choose a study or synthesis | Russell discusses progress with ChatGPT in Hosting-Qwen and decides what to investigate. ChatGPT drafts the plan. | Codex normally checks/publishes the plan; at Russell's request ChatGPT may open it directly (as for M4). |
| Publish the plan | Codex checks the draft against the protocol and opens a plan PR. Russell reviews and merges it. | The Colab agent reads both files at the merged commit. |
| Execute the agreed work | Russell and the Colab agent prepare the notebook, perform the **authorized** test or offline synthesis, and preserve outputs and failures. | Russell gives Codex one executed notebook containing provenance and results. |
| Review the evidence | Codex checks the notebook against the plan and opens a results PR. Russell decides what to merge. | The updated handoff and learning log inform the next Hosting-Qwen discussion. |

## Who did what in M4

Russell set the learning goals and provided his reflections on Track 3, quantization and teaching without an A100. ChatGPT prepared the [plan](../docs/M4_SYNTHESIS_PLAN.md). The **Colab agent, powered by Gemini**, built and executed the [original CPU synthesis](../notebooks/06_Qwen4_M4_Colab_Original.ipynb). Codex preserved that export, checked the archives, corrected the notebook and ran the [reviewed edition](../notebooks/06_Qwen4_M4_Synthesis_CPU.ipynb) on CPU. Russell accepted the results after [PR #23](https://github.com/xqzr2000/Qwen4-35B-A3B-Colab-A100/pull/23) merged.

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
