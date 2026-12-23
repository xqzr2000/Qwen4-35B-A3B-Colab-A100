# Working in this repository

Start with the [current handoff](agent-handoff/HANDOFF.md). Check the latest `main`, the working branch and any relevant open PRs before relying on the recorded status. Preserve uncommitted work.

## Working with Russell, ChatGPT and the Colab agent

Keep standing guidance here and experiment-specific details in `agent-handoff/HANDOFF.md`. See the [prompts for each agent](README.md#prompts-for-each-agent).

1. **Plan.** Russell and ChatGPT agree on a draft in Hosting-Qwen. Codex normally checks and opens the plan PR; ChatGPT may prepare it directly at Russell's request, as for M2/M3 and M4. Russell reviews and merges the plan before Colab starts.
2. **Run.** Read both files at the same merged commit. Russell and the Colab agent return one executed notebook. Include the plan commit, operator, date, runtime, versions, settings, commands, outputs, units, deviations and failures inside it.
3. **Review.** Codex compares the notebook with the recorded plan and checks for changes since that commit. If evidence is missing, state what remains unverified. Preserve original outputs separately from any rerun and open a results PR for Russell to review and merge.

## Current stage: M4 synthesis on CPU only

The active [M4 plan](docs/M4_SYNTHESIS_PLAN.md) calls for one **new CPU-only executed synthesis notebook** from saved archives. It does **not** require an A100, a GGUF download, a fresh model inference run, or a new research budget. The Colab agent must first confirm that the M4 plan PR is merged into `main`, record its SHA, and follow the [M4 handoff](agent-handoff/HANDOFF.md). Do not execute historical GPU-enabled A100 exports. Run offline verifiers, preserve stdout/stderr and limitations, and leave all original run folders unchanged. M4 is **not complete** until the later independent Codex results PR is reviewed and accepted by Russell.

## Before handing work to the Colab agent

- Verify the plan for the current experiment has merged into `main`. Read `AGENTS.md` and `agent-handoff/HANDOFF.md` at that same revision and record its SHA in the notebook. Pause if the merged plan is missing or contradictory.
- Prepare on CPU first. Get Russell’s go-ahead for GPU allocation, hardware checks and model downloads. Check actual hardware, free resources and CU rate before large downloads. Avoid silent retries or substitutions.
- Run only the approved configuration or comparison. Keep the server on loopback. Record actual settings at launch, including any port change. Preserve failed attempts and reap the server even on errors.
- Include build identity, server logs, requests, final responses, telemetry with units and shutdown status in the executed notebook. Check that saved outputs are self-contained and safe to share. Report any gaps to Russell for review.

## Evidence and publication

- Follow the [project plan](docs/PROJECT_PLAN.md) and [experiment protocol](docs/EXPERIMENTS.md) for the milestone in scope. A proposed experiment in a handoff does not authorize spending Colab compute units.
- Follow [Who We Are](agent-handoff/README.md#who-we-are) and the [writing conventions](docs/WRITING_CONVENTIONS.md). Distinguish Russell’s reports, saved notebook outputs, independent reruns and estimates.
- For documentation-only notebook edits, compare code, execution counts and outputs with the original. Keep the first hosting notebook (00) as the historical record.
- When work changes the project status, update the single handoff in place. Link to evidence and record dated findings in the [learning log](docs/LEARNING_PROGRESS.md). Keep credentials and private session details out of public files.
