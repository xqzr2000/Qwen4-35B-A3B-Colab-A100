# M2 · Controlled expert-placement experiment on Colab A100

**Plan dated December 22, 2026 · [Merged in PR #13](https://github.com/xqzr2000/Qwen4-35B-A3B-Colab-A100/pull/13).** The protocol below preserves the pre-run instructions. See the [M2 report](../results/m2_20261222T194723Z_731d00/README.md) for the executed comparison, deviations and remaining placement question. The [current handoff](../agent-handoff/HANDOFF.md) covers evidence retrieval only.

[Who We Are](../agent-handoff/README.md#who-we-are) · [Current handoff](../agent-handoff/HANDOFF.md) · [M1 evidence](../results/m1_20261222T062337Z/README.md) · [Standing experiment protocol](EXPERIMENTS.md)

## 1 · Question, prediction, and limits

**Question:** On one allocated Colab A100, what changes in *sampled GPU memory, host memory, and decode throughput* when we keep the routed MoE expert weights from the **first eight of Qwen4's 40 decoder layers** on the CPU instead of using the M1-style GPU-first default?

**Prediction (not a result):** The explicit CPU-expert profile should lower GPU memory use and increase the use of CPU-side resources. Decode speed might decrease due to host computation and/or transfers. The magnitude and even the direction of observed changes depend on runtime placement, model caching, prompt length, GPU/CPU characteristics, and implementation details; **do not prefill a result table with estimates**.

Eight layers are a manageable **20% of the model's 40 MoE-bearing decoder layers**. This is a single, preselected intervention rather than a parameter sweep. A measured VRAM reduction would not, on its own, prove that every chosen expert tensor moved or that the CPU performed the expert arithmetic. The flag specifies intended *weight placement*, not the full compute path.

**Out of scope:** other values of N, alternative quantizations, newer llama.cpp releases, MTP, 8K/16K contexts, Ollama comparisons, external tunnels, agent integration, and broad throughput optimization. Record surprises, do not silently broaden the test.

## 2 · Fixed revisions and the exact comparison

Use the **M1-verified** `llama.cpp` v1.2.0 checkout at `7b923e60af99239b876f33c192b736623ab573cf`, and the `ggml-org/Qwen4-35B-A3B-GGUF` Q4_K_M snapshot `3491e7cd686ae33d406931faf76db98fc6cb9c06`, using the three original shards (32,897,838,496 bytes in total). Download directly to the **VM-local disk**, not the Google Drive mount. Verify file sizes and, when practicable, SHA-256 digests against [M1's manifest](../results/m1_20261222T062337Z/run_manifest.json). Do not substitute revisions or quantizations without returning to Russell.

| Condition | MoE expert placement flag | Other controls |
| --- | --- | --- |
| **A · fresh GPU-first baseline** | `--n-cpu-moe 0` | Identical to B |
| **B · partial CPU expert placement** | `--n-cpu-moe 8` | Identical to A |

Both use `--n-gpu-layers auto`, `--ctx-size 4096`, `--parallel 1`, `--load-mode mmap`, `--lazy-mode auto`, `--reasoning off`, `--moe-cache-mib 0`, and `--no-cache-prompt`. The pinned [CLI help](../results/m1_20261222T062337Z/llama_help.txt) explicitly supports these options; in this version, `--n-cpu-moe N` means **keep MoE weights of the first N layers in CPU memory**, and a zero-sized optional MoE GPU cache disables that cache. Hold the selected CPU thread and batch-thread counts constant across A and B; choose feasible counts at preflight (e.g., six each if available) and record them. Do **not** add `--moe-cache-fit` or auto-tuning switches.

We intentionally retain M1's `--n-gpu-layers auto` setting rather than make an untested second change. **Inspect logs for effective GPU layer/tensor allocation in both cases**: if auto placement shifts other components, report that as a confounder, not an isolated MoE result.

Run the identical, predeclared prompt and API configuration in A and B:

> In eight numbered short sentences, explain how sparse mixture-of-experts routing differs from where expert weights are stored. Include why future tokens can need different experts, and why CPU expert offloading could change VRAM and generation speed. Do not claim measured numbers.

**Request settings:** `POST /v1/chat/completions`, nonstreaming, `temperature=0`, `seed=42`, `max_tokens=256`, the same chat message/template, and the same selected model endpoint. Keep reasoning off through the startup flag. The response length may differ across conditions; capture **actual** prompt and generated token counts and finish reasons. Do not substitute output text when comparing times.

## 3 · Gates and execution procedure

### Gate 0 — CPU-only preparation (free of paid GPU assumptions)

- The Colab agent reads `AGENTS.md`, `agent-handoff/HANDOFF.md`, and **this file** from the **same merged `main` SHA**, and records the SHA in the new notebook. **If the plan is only on a PR branch or conflicts with main, stop.**
- Create **`notebooks/04_Qwen4_M2_Expert_Placement_CPU_First.ipynb`** as a new, independent notebook. Do not modify or rerun the historical 00–03 notebooks. Default execution must validate the experiment matrix, prompt, expected flags, log/telemetry schema, file paths, and report generation with **mocked or offline inputs**. Do not trigger an install, model download, drive mount, or GPU runtime by default.
- Organize cells into readable, explicit gates: CPU preparation → hardware & budget preflight → download/build → profile A → profile B → summary/export → shutdown. Require an explicit opt-in / separate action to cross into paid work. Prepare the result table, then **leave its measurements blank**.
- On a CPU runtime, check the command argument construction, avoid the M1 stale-port bug by recording each actual launched command and bound port, validate JSON/CSV serialization, and make all paths independent of the historical M1 run ID. No fabricated measurements or CPU mock outputs may be presented as live results.

### Gate 1 — GPU and cost preflight (only after Russell's approval)

- Russell selects a GPU runtime and personally authorizes compute use. Record timestamp, **allocated GPU and VRAM**, CPU count/RAM, available VM disk, driver/CUDA/tool versions, Colab **CU/hour**, and Russell's **session CU or time cap**. Do not assume the allocation will be an A100-40GB or that costs match M1.
- Abort if the allocation is not the approved A100 class, if VM-local free disk lacks **at least 50 GB** before a fresh ~32.90 GB download, if memory is inadequate for the experiment with headroom, if GPU setup is incompatible, or if the budget cannot cover the planned comparison. Do not attempt a different model to bypass preflight.
- Pin revisions, show the exact tested binary's `--help` option lines, and check `--list-devices` if supported. Download model shards **once** to VM-local storage, reusing locally cached shards if verified. Build CUDA `llama-server` once. Check download/build output, hashes, success codes and sufficient disk headroom.
- Mount Google Drive **only as needed for persistence**. Conduct model I/O, server logs and telemetry writing on VM-local disk during timings; copy small artifacts to Drive at checkpoints and on final cleanup, rather than producing frequent Drive writes during measurement.

### Gate 2 — controlled profiles A then B

- Use **one Colab allocation** for A and B. Complete A first, then **stop and reap** its server process. Start a **fresh server** for B with only the `--n-cpu-moe` value changed. Use a verified available **127.0.0.1 port**, and record the *actual* successful command and listening address. No public sharing or tunnel.
- Poll `/health`; require a status-200 health response and one actual generation for each profile. Preserve failed launch attempts, errors, logs, and exit codes. Do not silently fallback from a profile to another.
- For **each profile**, run **one separately labelled application warmup** followed by **at least three measured, sequential, nonstreaming repetitions** of the same prompt with identical settings. The default server startup warmup is separate from this application-level warmup. Keep concurrency at one.
- Use `--no-cache-prompt` in both profiles and examine any `cached_tokens` and timings metadata to see if reuse remains. **Turning off prompt caching is not proof of a cold OS page cache**. Repeat prompts may still benefit from memory-mapped file and OS cache warming. Preserve request order and note warm/cold ambiguity. Do not drop system caches or re-download weights just to force cold start.
- Monitor **device-wide VRAM** and process RSS every ~0.5 second during launch and generation (or record the attainable cadence); also sample system MemAvailable/Cached, disk free, and process I/O counters if accessible. Mark maxima as **highest sampled values**, not continuous peaks. Capture startup placement logs and any per-device weight allocation summary.
- Read response/server-reported `prompt_n`/`prompt_ms` and `predicted_n`/`predicted_ms` where exposed, plus API usage/timings, wall-clock request seconds, successful response text, errors, and finish reason. Compute *prompt-processing* and *decode* tokens/second from each profile's actual counts and milliseconds. **Do not call overall response latency “time to first token”**; TTFT requires a separately described streaming probe and is not mandatory for M2.
- **Stop** if one profile cannot generate, fails to show a valid configured offload setting, has an unhandled allocation error, or a warmup/measured call exceeds **180 seconds**. Stop also at Russell's pre-authorized CU/time cap. Retain partial evidence. Do not continue trials with a modified N to make the benchmark finish.
- If A and B do not use the same effective non-MoE placement, record this and avoid claiming the timing difference is attributable only to CPU experts. If actual MoE tensor placement cannot be verified from logs, label it **placement unverified**. You may still report observable configuration-associated memory/timing differences, but not definitive tensor-migration conclusions.

### Gate 3 — preservation and interpretation

- Create unique run ID `m2_YYYYMMDDTHHMMSSZ_<randomsuffix>`; never overwrite M1 files or an earlier M2 run.
- Summarize **A vs B** as a table of median across **three or more measured repetitions** for decode tok/s, prefill tok/s and wall-clock seconds; include individual run values and generated-token counts. For memory, report sampled maximum GPU MiB, process RSS MiB, host MemAvailable GiB, and sampling cadence; record any server allocation breakdown **only if surfaced**. Report differences **B minus A** with units, and explicitly label unsuccessful/insufficient runs.
- Record: hypothesis, pinned GitHub plan commit, authors/operator, local timestamps and UTC, GPU/host details, CU rate and session cap, build/model hashes, full commands and actual ports, download/hashes, all raw server logs, device-placement lines, prompt and raw responses, warmup and measured runs, telemetry CSV, error/exit state, artifact SHA-256, a short “what the evidence does / does not establish” section, and cleanup/Drive flush confirmation.
- Keep the **executed notebook self-contained**: embed compact raw-response/telemetry tables and all critical evidence, including failed attempts, in notebook outputs or markdown. Companion files may also be copied to Drive; if notebook size is too large, explain exactly what lives externally and preserve copies for Codex. Never include credentials, access tokens, public tunnels or private Drive URLs.
- Stop/reap servers and confirm GPU release. Save the notebook with outputs, flush it and any companion files to Drive, and have Russell shut down the paid runtime. Return **only the executed `.ipynb` to Russell** for the review step. Codex must subsequently distinguish actual saved notebook evidence from any independent validation and publish a separate **results PR**; do not update M2 status to “passed” until that review occurs.

## 4 · Success and failure criteria

| Outcome | Honest conclusion |
| --- | --- |
| A & B both respond, placement verified, and 3+ measured repeats each | M2 comparison completed on the allocated A100; report observed differences and limitations. |
| Both respond but exact expert placement is not verifiable | Memory/timing comparison by requested **configuration** only; **no proof** of which tensor moved. |
| A succeeds but B OOMs, times out, is unsupported or otherwise fails | Document a useful negative result with failure point; not a successful throughput comparison. |
| Runtime, budget, download, model version, CLI option, or disk preflight fails | Stop and preserve partial evidence; M2 remains incomplete. |

The question is **how expert placement changes the behavior of this particular serving stack**. We are not measuring all possible MoE systems, claiming a universally optimal CPU split, or proving that expert arithmetic ran on a particular processor.

## 5 · Handoff roles

This M2 plan PR was drafted/published directly by **ChatGPT in the Hosting-Qwen discussion at Russell's request**, instead of the usual Codex-authored *plan* PR; this exception should be attributed accurately. All other review gates remain: **Russell merges this plan**, Russell and the Colab agent conduct the CPU preparation and explicitly authorized run, and **Codex opens the separate results PR** for Russell to review. The [Who We Are](../agent-handoff/README.md#who-we-are) convention applies.

**Copyable Colab-agent start prompt:**

> Open https://github.com/xqzr2000/Qwen4-35B-A3B-Colab-A100 on the merged main branch. Read AGENTS.md, agent-handoff/HANDOFF.md, and docs/M2_EXPERIMENT_PLAN.md at the same main SHA. If the M2 plan is not merged, stop. Prepare notebook 04 on CPU first, without a GPU/download. Present the actual hardware/CU/disk preflight to Russell and request his go-ahead before paid compute. Then run only profiles A (`--n-cpu-moe 0`) and B (`--n-cpu-moe 8`) as planned, save raw evidence and failures inside a unique executed notebook, shut down cleanly, and return that notebook to Russell for Codex results review.
