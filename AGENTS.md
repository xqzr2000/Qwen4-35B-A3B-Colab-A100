# Working in this repository

Start with the [current handoff](agent-handoff/HANDOFF.md). Check the latest `main`, the working branch and any relevant open PRs before relying on the recorded status. Preserve uncommitted work.

## Working with Russell, ChatGPT and the Colab agent

Keep standing guidance here and experiment-specific details in `agent-handoff/HANDOFF.md`. See the [prompts for each agent](README.md#prompts-for-each-agent).

1. **Plan.** Russell and ChatGPT agree on a draft in Hosting-Qwen. Codex checks it against the protocol and opens a plan PR. Russell reviews and merges the plan before Colab starts.
2. **Run.** Read both files at the same merged commit. Russell and the Colab agent return one executed notebook. Include the plan commit, operator, date, runtime, versions, settings, commands, outputs, units, deviations and failures inside it.
3. **Review.** Codex compares the notebook with the recorded plan and checks for changes since that commit. If evidence is missing, state what remains unverified. Preserve original outputs separately from any rerun and open a results PR for Russell to review and merge.

## Before handing work to the Colab agent

- **Check the gate.** An M1 plan PR is not a merged plan. Russell reviews and merges it first. The Colab agent must verify the plan is on `main`, identify its exact commit SHA, and read `AGENTS.md` and `agent-handoff/HANDOFF.md` at that same commit. If not merged or contradictory, stop and report the mismatch.
- **Respect the milestone.** For M1, do a CPU-first preparation and one verified local `llama.cpp` Q4_K_M completion on the allocated A100; **do not** launch M2 offload comparisons, M3 context experiments, alternate quantizations or public Gradio tunnels. The current handoff gives M1's question, prediction, steps, acceptance checks and stop conditions.
- **Ask before spending.** Hardware checks, model downloads and GPU runtime use require Russell's go-ahead; inspect actual hardware, disk and CU rate first. Never silently retry expensive operations or replace the agreed model or engine.
- **Preserve provenance.** Return one executed `.ipynb` with source/commit/revision identifiers, commands, run operator, timings when available, resource checks, server logs, actual response or error, exit status and limits of the evidence. Do not publish credentials or temporary public links. Codex takes the executed notebook into a separate **results PR**; the Colab agent does not mark M1 complete in documentation.

## Evidence and publication

- Follow the [project plan](docs/PROJECT_PLAN.md) and [experiment protocol](docs/EXPERIMENTS.md) for the milestone in scope. A proposed experiment in a handoff does not authorize spending Colab compute units.
- Follow [Who We Are](agent-handoff/README.md#who-we-are) and the [writing conventions](docs/WRITING_CONVENTIONS.md). Distinguish Russell’s reports, saved notebook outputs, independent reruns and estimates.
- For documentation-only notebook edits, compare code, execution counts and outputs with the original. Keep the first hosting notebook (00) as the historical record.
- When work changes the project status, update the single handoff in place. Link to evidence and record dated findings in the [learning log](docs/LEARNING_PROGRESS.md). Keep credentials and private session details out of public files.
