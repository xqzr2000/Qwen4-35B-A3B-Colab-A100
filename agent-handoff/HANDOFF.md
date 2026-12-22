# Current handoff

**M0 complete · M1 next** · December 22, 2026 · [Who We Are](README.md#who-we-are) · [Learning log](../docs/LEARNING_PROGRESS.md)

## Start here

Can we serve the Q4_K_M model through a pinned CUDA build of `llama.cpp` on the A100 that Colab assigns and get a real answer from the local API?

**Next action.** Russell and ChatGPT will draft the M1 plan in Hosting-Qwen. Codex will open the plan PR. After Russell merges it, the Colab agent can begin preparing the notebook on CPU. The M1 plan PR and run are both pending.

**Notebook.** The [project plan](../docs/PROJECT_PLAN.md) proposes `notebooks/03_Qwen4_A100_Inference.ipynb`. The server build, GGUF revision and supported flags still need verification. Check [open PRs](https://github.com/xqzr2000/Qwen4-35B-A3B-Colab-A100/pulls) and `main` for work since this update.

## Evidence we have

| Work | What the evidence establishes |
| --- | --- |
| [First hosting run](../docs/FIRST_HOSTING_MILESTONE.md) · [PR #1](https://github.com/xqzr2000/Qwen4-35B-A3B-Colab-A100/pull/1) · [Chat examples in PR #3](https://github.com/xqzr2000/Qwen4-35B-A3B-Colab-A100/pull/3) | Russell confirmed chat through Ollama and Gradio on an A100-40GB. The cleaned notebook 01 still needs a separate retest. |
| [M0 walkthrough](../notebooks/02_Qwen4_Architecture_Walkthrough_CPU.ipynb) · [PR #4](https://github.com/xqzr2000/Qwen4-35B-A3B-Colab-A100/pull/4) | Russell ran the original with the Colab agent. Codex reran the corrected edition on CPU. The examples use toy inputs and calculated storage estimates. |

Neither run measured Qwen4 expert placement, peak VRAM or throughput with `llama.cpp`. The [archived L4 plans](https://github.com/xqzr2000/Qwen4-35B-A3B-Colab-A100/pull/2) describe an earlier approach.

## What to capture for M1

1. **Before downloading**, record GPU model, free VRAM, host RAM, disk space and Colab compute-unit rate. Check available space against the actual files and temporary storage needed.
2. **During setup**, record the tested `llama.cpp` commit, CUDA build details, exact GGUF revision and file, launch flags and startup logs. Bind the server to `127.0.0.1`.
3. **Verify inference** with both a successful `/health` check and a short completion. Save the prompt and answer, memory readings and shutdown status. If a step fails, record the error and the last successful step.

The [experiment protocol](../docs/EXPERIMENTS.md) covers M2 expert placement and M3 context length. Those comparisons follow a working M1 setup.

## Continue in a new chat

Use the [prompts for each agent](../README.md#prompts-for-each-agent), starting with ChatGPT in Hosting-Qwen. For M1, the question to settle before the plan PR is which short prompt and completion criteria will demonstrate that the local server can generate a usable response.

Return **one executed notebook** to Codex. Include the [run details](../AGENTS.md#working-with-russell-chatgpt-and-the-colab-agent), the M1 checks above and any failures in its saved cells. Remove credentials and private links before sharing.

In the results PR, update this handoff with the verified outcome, remaining uncertainty and next action. Link the plan PR, the notebook and the [dated observations](../docs/LEARNING_PROGRESS.md).
