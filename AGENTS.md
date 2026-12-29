# Working in this repository

Start with the [current handoff](agent-handoff/HANDOFF.md). Check the latest `main`, the working branch and any relevant open PRs before relying on the recorded status. Preserve uncommitted work.

## Working with Russell, ChatGPT and the Colab agent

Keep standing guidance here and experiment-specific details in `agent-handoff/HANDOFF.md`. See the [prompts for each agent](README.md#prompts-for-each-agent).

1. **Plan.** Russell and ChatGPT agree on a draft in Hosting-Qwen. Codex normally checks and opens the plan PR; ChatGPT may prepare it directly at Russell's request, as for M2/M3 and M4. Russell reviews and merges the plan before Colab starts.
2. **Run.** Read both files at the same merged commit. Russell and the Colab agent return one executed notebook. Include the plan commit, operator, date, runtime, versions, settings, commands, outputs, units, deviations and failures inside it.
3. **Review.** Codex compares the notebook with the recorded plan and checks for changes since that commit. If evidence is missing, state what remains unverified. Preserve original outputs separately from any rerun and open a results PR for Russell to review and merge.

## Current stage · Phase 2 M5–M7 evidence review

The original M0–M4 architecture study remains closed and released as `v1.0.0`. **New** Phase 2 CPU/GPU work is documented in [M5–M7 evidence](results/phase2_m5_m7/README.md): M5 GGUF geometry, M6 phase-separated timing, M7 four-arm A100/L4 placement. Three executed notebooks have been archived as [07](notebooks/07_Qwen4_M5_M6_CPU_Analysis.ipynb), [08](notebooks/08_Qwen4_M7_A100_Arms1_2.ipynb), and [09](notebooks/09_Qwen4_M7_L4_Arms3_4_v2.ipynb).

This evidence came from already-completed Colab sessions and was supplied **after** execution. The earlier Phase 2 proposal and M5/M6 review gate were **not merged into `main` before M7**. Do not represent that intended approval sequence as completed retroactively; treat the results PR as a retrospective independent file/metric review. The saved A100 and L4 notebooks must not be rerun automatically. M7b Q8_0 on L4, `--load-mode none` tests, and any further GPU/CU use require **fresh explicit approval and a new plan**.

Honor [Who We Are](agent-handoff/README.md#who-we-are), preserve the executed notebooks intact, and keep requested placement distinct from M7's logged unique per-tensor `CUDA_Host` overrides. The [handoff](agent-handoff/HANDOFF.md) names the next reviewer tasks.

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
