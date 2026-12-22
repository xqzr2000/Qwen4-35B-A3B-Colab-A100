# Working in this repository

Start with the [current handoff](agent-handoff/HANDOFF.md). Check the latest `main`, the working branch and any relevant open PRs before relying on the recorded status. Preserve uncommitted work.

## Working with Russell, ChatGPT and the Colab agent

Keep standing guidance here and experiment-specific details in `agent-handoff/HANDOFF.md`. See the [prompts for each agent](README.md#prompts-for-each-agent).

1. **Plan.** Russell and ChatGPT agree on a draft in Hosting-Qwen. Codex checks it against the protocol and opens a plan PR. Russell reviews and merges the plan before Colab starts.
2. **Run.** Read both files at the same merged commit. Russell and the Colab agent return one executed notebook. Include the plan commit, operator, date, runtime, versions, settings, commands, outputs, units, deviations and failures inside it.
3. **Review.** Codex compares the notebook with the recorded plan and checks for changes since that commit. If evidence is missing, state what remains unverified. Preserve original outputs separately from any rerun and open a results PR for Russell to review and merge.

## Evidence and publication

- Follow the [project plan](docs/PROJECT_PLAN.md) and [experiment protocol](docs/EXPERIMENTS.md) for the milestone in scope. A proposed experiment in a handoff does not authorize spending Colab compute units.
- Follow [Who We Are](agent-handoff/README.md#who-we-are) and the [writing conventions](docs/WRITING_CONVENTIONS.md). Distinguish Russell’s reports, saved notebook outputs, independent reruns and estimates.
- For documentation-only notebook edits, compare code, execution counts and outputs with the original. Keep the first hosting notebook (00) as the historical record.
- When work changes the project status, update the single handoff in place. Link to evidence and record dated findings in the [learning log](docs/LEARNING_PROGRESS.md). Keep credentials and private session details out of public files.
