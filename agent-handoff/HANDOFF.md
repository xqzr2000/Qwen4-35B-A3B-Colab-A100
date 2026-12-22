# Current handoff · M2 expert placement run (plan, not results)

**December 22, 2026 (UTC).** M0 was completed on CPU and **M1 passed** on A100. **M2 is planned, not executed**. This handoff does not authorize paid GPU time. Russell must **merge the M2 plan PR** before giving the repo to the Colab agent, who must then prepare on CPU and request Russell's approval for a GPU session.

[Who We Are](README.md#who-we-are) · [Agent instructions](../AGENTS.md) · [Detailed M2 experiment plan](../docs/M2_EXPERIMENT_PLAN.md) · [M1 original evidence](../results/m1_20261222T062337Z/README.md) · [Learning log](../docs/LEARNING_PROGRESS.md)

## Why we run M2

M1 served a 30.64 GiB Q4_K_M model using up to **20,726 MiB of sampled device VRAM**, but one configuration does not tell us where expert tensors resided. The next question is whether **keeping the first eight MoE layers' expert weights in host memory** changes GPU/CPU memory and decode speed.

**Prediction only:** CPU expert placement may save VRAM and may reduce throughput. Neither change is guaranteed. This is **not** an experiment on all quantizations, context sizes or placement configurations.

## One controlled comparison

| Condition | Explicit flag | Status |
| --- | --- | --- |
| **A · new GPU-first baseline** | `--n-cpu-moe 0` | Pending |
| **B · CPU experts in first eight decoder layers** | `--n-cpu-moe 8` | Pending |

Use precisely the M1-pinned `llama.cpp` commit **`7b923e60af99239b876f33c192b736623ab573cf`** and GGUF snapshot **`3491e7cd686ae33d406931faf76db98fc6cb9c06`**. Both profiles: Q4_K_M, one A100 allocation, `--ctx-size 4096`, one server slot, `--n-gpu-layers auto`, mmap/lazy auto, reasoning off, `--moe-cache-mib 0`, `--no-cache-prompt`, identical fixed CPU thread counts and request settings. Run A before B and restart the server. **One warmup plus three or more measured repeats per condition.** See the [full protocol](../docs/M2_EXPERIMENT_PLAN.md) for the exact prompt, sampling, logs and timing rules.

**Important:** `--n-cpu-moe` requests placement of expert *weights*, not proof of where all expert math executes. Check effective placement and non-MoE GPU allocation logs. If these cannot be verified, distinguish **requested configuration** from **observed tensor placement**.

## What the Colab agent must do

1. Read **`AGENTS.md`, this handoff and the M2 plan** from the **same merged `main` commit**, record the SHA, and stop if this plan is unmerged or contradictory.
2. Prepare a **new notebook `04_Qwen4_M2_Expert_Placement_CPU_First.ipynb`** on **CPU only**. Validate setup, controls, export and failure handling offline. Preserve notebooks 00–03 unchanged.
3. Seek Russell's **explicit go-ahead** before selecting a paid GPU, downloading ~32.90 GB of weights, or building/running CUDA inference. Capture actual GPU/VRAM, host RAM, VM disk, CUDA/driver, **CU/hour and Russell's session cap**. Preflight free VM disk **at least 50 GB** before a fresh download.
4. Keep large Hugging Face model files and active logs on VM-local storage; store small checkpointed artifacts in Google Drive and then in the returned executed notebook. Do not time frequent Drive I/O as part of inference.
5. For A and B, keep the same prompt, `seed=42`, `temperature=0`, `max_tokens=256`, port binding to **127.0.0.1**, and all other controls. Verify actual listening port (M1 required changing 8080 to 8081), health check, generation and startup logs. Stop/reap server between profiles.
6. Sample VRAM, process RSS and host memory about every 0.5 s and save the cadence; collect a labelled warmup, **3+ measured** nonstreaming requests each, raw responses/token counts/response timings, logs, full commands, actual placement evidence and clean exit. **Stop a hung call at 180 seconds** and stop at the agreed runtime budget.
7. Give Russell **one executed self-contained `.ipynb`** with the plan SHA, timestamps, hardware, versions, telemetry, summary table, failed attempts, deviations, links to extra archived evidence if essential, and clear limitations. Save/flush evidence and shut down the paid runtime.

## Review gate after the run

Russell gives **only the executed notebook** to Codex. Codex compares it to the plan commit, notes any missing evidence and independent checks, and opens **a separate results PR**. M2 is *not passed* merely because a plan or a notebook exists. Do not merge experimental results automatically.

This plan PR was created by **ChatGPT at Russell's request** (rather than via the customary Codex plan-PR step); the execution and results-review roles are unchanged. Continue to honor [Who We Are](README.md#who-we-are).
