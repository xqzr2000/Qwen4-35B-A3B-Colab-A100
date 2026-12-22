# Experiment results

Each folder records one run. Start with its **README** for the question, outcome and limitations. Follow the links inside to check the measurements against the saved evidence.

[Who We Are](../agent-handoff/README.md#who-we-are) · [Experiment protocol](../docs/EXPERIMENTS.md) · [Learning log](../docs/LEARNING_PROGRESS.md)

## Run index

| Run | Question | Outcome |
| --- | --- | --- |
| [`m1_20261222T062337Z`](m1_20261222T062337Z/README.md) | Could the pinned CUDA build of `llama.cpp` serve Qwen4 Q4_K_M on a Colab A100-40GB? | **Passed.** The local API returned a two-sentence answer and the server shut down cleanly. This was a single smoke test. |

## How to read a folder name

The folder name matches the run ID in the [M1 manifest](m1_20261222T062337Z/run_manifest.json). Read `m1_20261222T062337Z` as **Milestone 1, December 22, 2026 at 06:23:37 UTC**.

| Part | Meaning |
| --- | --- |
| `m1` | Milestone 1 in the [project plan](../docs/PROJECT_PLAN.md) |
| `20261222` | Calendar date in `YYYYMMDD` order |
| `T062337Z` | `T` separates date and time. `062337` gives hours, minutes and seconds. `Z` means UTC. |

The timestamp identifies the start of the run. Individual events have their own timestamps. For example, the [M1 telemetry](m1_20261222T062337Z/telemetry.csv) places the completed request at 06:54:10 UTC. The revised [notebook 03](../notebooks/03_Qwen4_A100_Inference.ipynb) also appends eight random hexadecimal characters to keep new run IDs unique.

## How future results will appear

- **Each new run gets a new folder and a row above.** A repeat of the same milestone keeps its own evidence alongside the earlier run.
- **Each report explains what happened.** It links the approved plan and notebook, identifies the hardware, model and software revisions, and reports measurements with units. Failed or incomplete runs include the last successful step and any available error output.
- **Comparisons link back to the runs.** For example, the planned M2 report will show GPU-first and partial CPU expert placement side by side, with VRAM use and decode speed for each setting. Readers will be able to distinguish warmups, measured repeats and summary values.

The [original M1 notebook](../notebooks/03_Qwen4_A100_Inference_tested.ipynb) is in `notebooks/` for viewing saved outputs. The run folder holds the report and supporting files, including the [server log](m1_20261222T062337Z/llama_server.log), [API response](m1_20261222T062337Z/m1_transcripts.jsonl) and [file checksums](m1_20261222T062337Z/SHA256SUMS). For runnable code, use the [notebook guide](../notebooks/README.md).
