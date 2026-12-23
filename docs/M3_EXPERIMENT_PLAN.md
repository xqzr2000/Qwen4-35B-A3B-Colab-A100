# M3 · Context capacity versus actual prompt length on Colab A100

> **Historical plan.** [December 23 results and deviations](../results/m3_20261223T024704Z_cf433b/README.md) · [Original instructions at the merged revision](https://github.com/xqzr2000/Qwen4-35B-A3B-Colab-A100/blob/f46f74e4eb8422147b5d6c68df6483bc226ec8d3/agent-handoff/HANDOFF.md). The following text records the pre-run decisions.

**Plan prepared December 22, 2026 · status: proposed, not executed.** We are building on the accepted [M2 comparison](../results/m2_20261222T194723Z_731d00/README.md). This plan becomes actionable **only after Russell reviews and merges the plan PR**. CPU-only preparation may then begin; **paid Colab compute requires separate, explicit approval** at the GPU gate. No M3 result, notebook, benchmark or A100 run is claimed here.

[Who We Are](../agent-handoff/README.md#who-we-are) · [Original Colab handoff](https://github.com/xqzr2000/Qwen4-35B-A3B-Colab-A100/blob/f46f74e4eb8422147b5d6c68df6483bc226ec8d3/agent-handoff/HANDOFF.md) · [Standing protocol](EXPERIMENTS.md) · [Project gates](PROJECT_PLAN.md#milestone-gates) · [M0 estimate](ARCHITECTURE_STUDY.md#how-does-the-cache-grow)

## 1. Questions, predictions and what we can actually infer

**Question A — capacity:** With the **same short input**, what changes in server cache-allocation logs, sampled GPU VRAM and host residency when the *configured* context increases from 4,096 to 8,192 tokens?

**Question B — work:** With the **8,192-token configuration held constant**, how do measured prefill time, throughput, sampled device/host memory and generation behavior differ between the short and a much longer **actual** prompt?

The [M0 CPU worksheet](ARCHITECTURE_STUDY.md#how-does-the-cache-grow) estimates a constant **60 MiB of recurrent matrices** and **20 KiB of BF16 KV per retained token** (ten sparse attention layers, one sequence, all keys/values retained). A 4,096-token capacity increase therefore implies **80 MiB more *theoretical KV storage*** if that component is fully allocated. It does **not** predict an 80 MiB increase in total VRAM: the actual `llama.cpp` implementation may use different cache types, reservations, rounding, placement, buffers, or hybrid-state policies. We will treat these as predictions and compare with **recorded effective server allocations**.

**Predictions, not findings:**

- A versus B: A larger context capacity *may* reserve more memory at startup, even though both prompts are identical. Look at logs **before application warmup**, not just after the long request.
- B versus C: More actual input tokens should require more prefill work, but memory differences may be small if the server preallocates its caches, and speed/latency may depend on caching and runtime implementation.
- A lack of a visible change in sampled VRAM is still a reportable result, not proof that no allocation changed.

**Scope:** one pinned GGUF, one pinned server build, a single A100 allocation, **one placement policy** and three fixed conditions. Not a 16K sweep, a proof of isolated QSA/Gated DeltaNet behavior, a model-quality evaluation, a CPU/GPU expert placement repeat, or a TTFT benchmark.

## 2. Frozen experimental matrix

| Condition | Server context (`--ctx-size`) | Input length | Comparison served |
| --- | ---: | --- | --- |
| **A · 4K short** | 4096 | **S**: identical saved short input | Baseline for reservation |
| **B · 8K short** | 8192 | **S**: exact same bytes/message as A | **A vs B**: configured capacity |
| **C · 8K long** | 8192 | **L**: longer, saved deterministic input | **B vs C**: actual tokens processed |

**Two fresh server starts:** launch A with 4K, stop it fully, then launch 8K **once** for B and C, in that order. Each condition has **one application warmup and three measured nonstreaming requests**. The server process is shared by B and C, so order, OS cache warmth, GPU memory reuse and previous requests are **limitations**, not hidden randomization. Do not infer an isolated prompt-length effect if actual prompt caching occurs; preserve `cached_tokens` and effective allocation evidence.

**Prompt policy (freeze in the CPU notebook before GPU):**

1. Define a fixed system message and a **single, saved S prompt**, targeting **256–512 actual model tokens including template overhead** once measured. Use exactly the same JSON messages, parameters and prompt digest for A and B.
2. Create a reproducible **L prompt** from varied, deterministic, non-private synthetic paragraphs, seeded and checksumed; avoid relying on an unspecified online page or live random text. Target **4,800–5,500 actual prompt tokens** at the 8K server. Do not use an artificially huge output request to fill the window.
3. Keep `max_tokens=128` and **at least 512 tokens of context headroom** beyond counted input+output+template special tokens. Do not assume word count equals tokenizer count. Where supported, use the pinned server's tokenizer endpoint to check before timed calls; confirm authoritative **actual prompt tokens** from responses/server timings. If tokenization is unavailable, log the gap and verify the effective input length and absence of truncation via supported server metadata before calling a trial valid.
4. If the exact-count target cannot be obtained safely, **stop and ask Russell** rather than silently changing the stimulus after measured trials. An offline-generated input may be finalized at GPU preflight **before any measured requests** if the server tokenizer was not available on CPU; record the final message bytes, digest, token count and the revision time.

**Other controls (unless the pinned binary rejects them during preflight):**

- [M1/M2 verified llama.cpp commit](../results/m2_20261222T194723Z_731d00/README.md) **`7b923e60af99239b876f33c192b736623ab573cf`**; same CUDA-enabled binary for both server starts. Record its `--version`, full command, `--help`, and `--list-devices` when supported.
- [ggml-org/Qwen4-35B-A3B-GGUF](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF), **Q4_K_M snapshot `3491e7cd686ae33d406931faf76db98fc6cb9c06`**, three shards totaling **32,897,838,496 bytes** in M2. Verify local digests against [M2's original shard list](../results/m2_20261222T194723Z_731d00/logs/model_shards_sha256.txt). Never substitute model/quantization/revision to make the run fit without review.
- Server: `--n-cpu-moe 0`, `--n-gpu-layers auto`, `--parallel 1`, `--load-mode mmap`, `--lazy-mode auto`, `--reasoning off`, `--moe-cache-mib 0`, `--no-cache-prompt`, and the **same verified** thread/batch-thread count (six each if available). Keep other flags and model server options unchanged between starts. Do not introduce flash-attention, cache-type, slot, or auto-tuning changes.
- HTTP: `POST /v1/chat/completions`, nonstreaming, `temperature=0`, `seed=42`, `max_tokens=128`, and one independent request at a time. Save raw messages, parameters, final answer, usage, finish reason and timings. Keep reasoning control at the server.
- API binds **127.0.0.1** only. Use an actually free port and log the successful bound address; do not reuse stale 8080 metadata. Preserve the original command even when a launch fails.

**Why GPU-first?** M2's A profile is the pinned reference for available memory and generation behavior. We use the *same explicit* `--n-cpu-moe 0` across M3 so expert offload does not become a second manipulated variable. **This is a new measurement**, not reuse of M2's one 4K profile as an M3 baseline.

## 3. Execution gates for Russell and the Colab agent

### Gate 0 — prepare and validate on CPU only

- Open `AGENTS.md`, `agent-handoff/HANDOFF.md`, and **this M3 plan** at the same **merged `main` commit SHA**. If M3 is still on a PR branch, the files disagree, or another unreviewed plan is active, **stop**.
- Create **`notebooks/05_Qwen4_M3_Context_CPU.ipynb`** with a genuinely **CPU-default/offline** entry point. It must not install the model, mount Drive, select a GPU, download 33 GB, start a paid server, or produce fabricated live benchmark numbers in its default cells.
- Document the 3-condition matrix, exact generated prompts and hashes, CPU-only resource estimates, command templates, schema validation and synthetic test fixtures **explicitly labeled mock**. Test response parsing, phase labeling, CSV/JSON writing, idempotent cleanup, unique run directories, and calculated medians with small fixtures.
- Organize separate notebook gates: plan & CPU checks → hardware/CU authorization → pinned download/build → 4K server A → 8K server B/C → summary/verification → server + runtime cleanup.
- Prepare **`notebooks/05_Qwen4_M3_Context_A100.ipynb`** as the eventual executed export, derived from the same source with paid execution explicitly enabled only after authorization. **Do not overwrite notebooks 00–04.** The A100 export with output will be a later result, not created by this plan PR.

### Gate 1 — explicit paid-runtime authorization and preflight

- **Ask Russell for a clear go-ahead and a session time/CU limit.** Merging this PR, selecting a GPU, or passing the notebook to the Colab agent **does not grant spending approval**. Before download/build, record the actual allocation and available compute units or CU/hour.
- Probe allocated A100 type, device VRAM and free VRAM, CUDA/driver, CPU counts, host RAM and availability, VM-local disk and free space, Python/tool versions and estimated CU rate. The M2 allocation reported 40,960 MiB VRAM and 9.59 CU/h; these are historical examples, **not guaranteed current capacities or prices**.
- Stop if the runtime is not the authorized A100 class, resources are inadequate, or less than **50 GB VM-local free disk before a fresh 32.90 GB shard download**. Do not download to the Google Drive mount. Preserve logs and do not silently reduce quantization or context window.
- Reuse locally available verified shards if they exist; otherwise fetch the **pinned** three GGUF files only once to ephemeral VM storage. Check expected size and checksums. Build the pinned CUDA server once. Log CPU/GPU capability, exact build identity, commands and errors. Save model files locally; export only compact evidence to Drive.
- Before the full comparison, inspect startup logs and verify the pinned server actually reports **effective context, KV/state allocation, GPU/host buffers, cache policy** (if available). If no useful cache-allocation evidence is available, make that gap visible **before timing** and ask Russell whether a configuration-level result is still worth the paid run. Do not add unplanned debug flags silently.

### Gate 2 — run A, B, C with clean phase labels

1. Start **fresh 4K server** for A. Begin telemetry at/before process launch. Record phases **before launch, loading, ready (before application warmup), warmup, measured A1–A3, stop, post-stop**. Confirm `/health` HTTP 200 and a real warmup completion.
2. At A readiness, capture a device-wide VRAM sample, server RSS, host MemAvailable/Cached, and every server-reported KV/host-device cache-allocation line. **Save these before sending S**; they are primary evidence for the capacity question.
3. Run three sequential S requests; capture actual prompt/output token counts, timing, finish reason, `cached_tokens` if exposed, exact response JSON and server log lines. Stop the first server and verify its PID exit and memory cleanup.
4. Start **fresh 8K server** with *only* `--ctx-size` changed. Collect the same readiness-phase evidence. Verify **S's prompt bytes and token count** match A; if not, mark the capacity comparison invalid or stop.
5. Run B: one S application warmup plus three S measured calls. Then C: one L application warmup plus three L measured calls **without changing the server configuration**. Label the order and cache warmness. Validate L's effective prompt length and adequate output headroom before measured C calls.
6. Sample device VRAM, server `VmRSS`, system MemAvailable/Cached, disk free and optional process-I/O counters during startup and each phase; aim for **~0.5-second intervals**, recording actual timestamps and cadence. Report *highest sampled*, not guaranteed peaks. Keep one slot/one request, no external serving or UI tunnel.
7. Apply **180-second per-request timeout**, stop on OOM, truncation, invalid effective context, incompatible flags, server crash, missing critical metadata, or Russell's session cap. Preserve partial evidence. Do not add 16K, restart with new flags, or quietly alter prompts to get a positive result.

### Gate 3 — export, explain, and clean up

The **executed notebook** is the primary handoff to Codex. Embed the plan SHA, UTC and local timestamps, operator/hardware/CU information, actual launch commands and ports, pinned revision hashes, prompt source and SHA-256, real input/output counts, health status, original response/finish reasons, server allocation excerpts, memory telemetry by phase, failures, exit status, and result tables with units.

When useful, save companion `manifest.json`, `prompts.json`, `requests.jsonl`, `telemetry.csv`, `server_A.log`, `server_B.log`, and SHA-256 checksums under a unique **`m3_YYYYMMDDTHHMMSSZ_<suffix>`** local folder. Preserve them to Drive and give Russell the **executed .ipynb** first; if evidence cannot fit, explicitly identify and attach the **needed companion files** too instead of claiming the notebook is self-contained.

**Before runtime release:** reopen the saved notebook and verify it contains the actual outputs; check persisted logs, checksums and references without access to the original VM; stop/reap servers, verify GPU memory release, flush the compact evidence, and have Russell end paid Colab compute.

Codex later reviews the raw evidence against the **merged plan SHA**, performs any offline verification, and opens a **separate results PR**. No M3 performance numbers should appear in project status until that review.

## 4. Measurement schema and interpretation rules

**Primary capacity comparison A vs B** (same prompt S, different `--ctx-size`):

| Reported metric | Measurement phase | Interpretation |
| --- | --- | --- |
| Effective context capacity, KV/state/cache allocations if logged | Startup/ready **before application warmup** | Shows what the runtime reports reserving or allocating |
| Sampled device VRAM, server RSS, MemAvailable/Cached | Same ready phase on fresh 4K/8K server | Observed memory change, not per-tensor placement |
| Highest sampled VRAM/RSS and sample cadence | Loading and measured request phases separately | Prevents the M2 loading-peak/RSS interpretation error |
| Prompt tokens, output tokens, cached tokens | Every request | Guards against accidental workload differences |

**Primary input-length comparison B vs C** (same 8K server, different actual prompt):

| Reported metric | Requirement |
| --- | --- |
| Real prompt count and generation count | Save usage and/or logged `prompt_n`, `predicted_n`, including template overhead |
| Prefill time and prompt tok/s | Use the pinned server's measured `prompt_ms` and reported token count; give formula and any caching caveats |
| Decode time and tok/s | Record server steps/s and notebook generated-tokens/s **separately**, as M2 showed they differ by the first-token convention |
| End-to-end request time | Nonstreaming wall seconds; **not time to first token** |
| Phase-tagged memory | Ready, warmup, and B/C measured phases, with sampled maxima and effective context |
| Output length, finish reasons, response content | Differences can confound wall latency or decode-speed comparisons |

Summaries use the **median of three measured calls** per condition, excluding warmup, and preserve all individual values. Do not invent missing fields or calculate throughput with guessed denominators. If cache metrics are absent, state the absence and restrict the claim.

**Comparison validity:** A/B must have identical prompt bytes and generation controls; B/C must share the same actual 8K server and controls. If B's prompt work was unexpectedly cached or C's prompt was truncated, preserve the observations but label the comparison **inconclusive**. With only one 4K→8K start order and short/long order, acknowledge warm OS cache and order effects. We are examining **one serving stack**, not proving isolated architectural mechanisms or statistical generalization.

## 5. Outcome and stop rules

| Outcome | What to report |
| --- | --- |
| All conditions complete, actual prompt lengths confirmed and logs expose allocations | M3 completed on this allocation; compare capacity and input-work questions, with phase-separated evidence |
| All conditions complete but cache allocations unknown | Valid configuration-level memory/timing observations, **cache mechanism unverified** |
| 8K cannot start or L cannot fit without truncation | Useful negative/partial result, **not** a finished two-question M3 comparison |
| Data lost, insufficient authorization, budget/cap reached, driver/model mismatch | Stop, preserve what exists and request a new plan for further attempts |

Do **not** add 16K in this run. A separate, reviewed extension is justified only if M3's first report identifies a precise unanswered question and Russell approves the additional spend.

## 6. Collaboration and authorship

Russell asked ChatGPT in Hosting-Qwen to update the repository's M3 plan and handoff directly. This **plan PR is therefore ChatGPT-prepared**, an explicit exception to the usual Codex-authored plan PR recorded in [AGENTS.md](../AGENTS.md); Russell reviews and merges it. The Colab agent prepares/runs the notebook with Russell. Codex independently examines the saved evidence and drafts the **results PR**, rather than duplicating the already-approved M3 plan.

**Copyable handoff:** see [agent-handoff/HANDOFF.md](https://github.com/xqzr2000/Qwen4-35B-A3B-Colab-A100/blob/f46f74e4eb8422147b5d6c68df6483bc226ec8d3/agent-handoff/HANDOFF.md#copy-this-to-the-colab-agent-after-merging-the-plan-pr). The source of truth for experiment-specific decisions is **this plan at the merged main commit**.
