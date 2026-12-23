# Focused A100 Inference Experiments

**Study 0 complete on CPU.** M1 verified one live A100 completion. [M2 compared two requested configurations](../results/m2_20261222T194723Z_731d00/README.md). [M3 compared capacity and prompt work](../results/m3_20261223T024704Z_cf433b/README.md) with a prompt-length deviation. The detailed M3 plan governs where this overview differs. The separate [bonus A100-80GB run](../results/bonus_a100_80gb_20261223T031653Z/README.md) used different controls. **M4 now plans offline synthesis only**, under its [own frozen plan](M4_SYNTHESIS_PLAN.md).

[Who We Are](../agent-handoff/README.md#who-we-are)

## First hosting is not a benchmark

Russell's [first Ollama + Gradio A100 trial](FIRST_HOSTING_MILESTONE.md) demonstrated working interactive chat and provides hardware-check output, but not repeated timing, memory-placement measurements or a pinned `llama.cpp` build. Treat it as a separate qualitative milestone, **not Study 1 baseline A**. The shared controls below apply to future A100 runs.

## Shared controls

- Model: ggml-org/Qwen4-35B-A3B-GGUF, Q4_K_M; one snapshot revision for every run.
- Engine: CUDA-enabled llama.cpp with a Qwen4-compatible **pinned commit** determined during the first successful setup.
- A100: detect model, VRAM, CUDA, driver, CPU RAM, available disk, and Colab CU consumption at session start.
- Host: server bound to 127.0.0.1; no external tunnel; one concurrent request to avoid accidental cross-run interference.
- Sampling: hold seed, temperature, prompt template, reasoning mode and output-token cap constant in each comparison. First verify how the exact selected server build exposes reasoning control.
- Timing: start from clean server when changing placement or context flags; separate model loading, warmup, prefill, and decode; repeat measured prompts at least three times after one warmup when viable.
- Evidence: retain arguments, git/model hashes, stdout/stderr, results JSON, failures, and peak usage; preserve failed attempts rather than silently changing settings.

## Study 0 — CPU-only MoE understanding

**Prediction:** Top-k routing changes which subset of experts is computed for each token; the total number of stored expert matrices is unchanged.

**Result.** In [notebook 02](../notebooks/02_Qwen4_Architecture_Walkthrough_CPU.ipynb), five random inputs selected six distinct experts across ten assignments. Each input used two experts and the model stored all eight. The weighted outputs matched a separate calculation. See the [run record](LEARNING_PROGRESS.md) for versions and limitations.

## M1 — A100 setup verified

The [M1 run](../results/m1_20261222T062337Z/README.md) used `llama.cpp` v1.2.0, GGUF revision `3491e7cd`, one 4,096-token slot and a loopback server on 8081. Both readiness and generation succeeded. The report links the exact revisions and records the initial failed bind. This single request does not supply the repeated baseline for Study 1.

## Study 1 — Memory placement on A100 (M2)

**Question:** What moves when we offload a subset of MoE experts to CPU, and what is the speed/memory cost?

**Observed.** The [M2 report](../results/m2_20261222T194723Z_731d00/README.md) records lower sampled VRAM and slower decode with B. The logs confirm a CPU override in B but leave exact placement unresolved.

The [merged protocol](M2_EXPERIMENT_PLAN.md) specified zero optional MoE GPU cache, prompt caching disabled, one warmup and at least three measured requests per profile, plus a 180-second per-call stop. It takes precedence over this study outline. The calls were nonstreaming, so M2 reports total latency only.

**Prediction:** GPU-first has higher VRAM use; CPU-expert offload reduces GPU usage and may lower throughput, depending on caching, bus traffic and available resources.

**Baseline A:** a fresh GPU-first configuration using `--n-cpu-moe 0`, with the PLE table remaining in its supported lazy storage path; context 4096. Do not reuse the single M1 request as the baseline.

**Comparison B:** the same model/context/prompt/generation parameters, but request the **first eight layers'** MoE weights on CPU using `--n-cpu-moe 8`. The [saved CLI help](../results/m1_20261222T062337Z/llama_help.txt) supports the flag. Preserve proof of the actual settings and compare tensor allocation logs; requested placement is **not** proof that the CPU executed all expert arithmetic. Do not blindly paste December 6 flags.

**Record for both:**

| Field | Why |
| --- | --- |
| Model revision, quant format, GGUF file size | Reproducibility and persistent storage |
| GPU model and peak VRAM used | Actual accelerator footprint |
| Process RSS and available system RAM | Resident CPU memory, distinct from mapped file bytes |
| Page-cache evidence and disk read bytes (if accessible) | Lazy PLE and warm/cold behavior; treat attribution as approximate |
| KV/state and runtime allocation logs | Separate inference caches from weight residency where possible |
| Server load time, first-token latency, prefill and decode tokens/s | Placement trade-off |
| Error/exit code, generated output sanity check | Operational verification |

**Page reuse.** Record the first request separately from repeated prompts. Downloads and startup may already have warmed the page cache. Check for prompt-cache reuse before interpreting lower read counts.

**Interpretation rules:** PLE file accesses and OS page cache are not isolated to the PLE tensor unless instrumented. One GPU-first vs. offload contrast is not a claim about global optimal settings. Hardware-fit may change between 40 GB and 80 GB allocations.

## Study 2 — Context capacity and actual input length (M3)

**Completed December 23 UTC.** The [protocol](M3_EXPERIMENT_PLAN.md) targeted 4,800–5,500 tokens for L. The [review](../results/m3_20261223T024704Z_cf433b/README.md) records 4,739 including the template. We retained the measured comparison and disclosed that the notebook continued after a warning.

| Test | Context flag | Actual prompt | Comparison |
| --- | ---: | --- | --- |
| A | 4096 | Saved short S (299) | Baseline |
| B | 8192 | **Exactly the same S** (299) | A vs B: reserved/configured capacity |
| C | 8192 | Saved longer L (4,739) | B vs C: actual token processing |

**Prediction:** [M0's cache worksheet](ARCHITECTURE_STUDY.md#how-does-the-cache-grow) estimates 20 KiB per retained token and a fixed 60 MiB recurrent component under its assumptions. A 4,096-token capacity difference implies **80 MiB more theoretical KV**, but not necessarily 80 MiB more measured VRAM. A larger prompt should increase prefill work, though the server may reserve memory up front.

**Controls:** the same M2-pinned Q4_K_M weights and CUDA server build; `--n-cpu-moe 0` throughout; only `--ctx-size` changes between **two fresh server starts**. B/C share the 8K server. One application warmup and three measured calls per condition, nonstreaming. Log real prompt lengths/finish reasons and confirm no truncation or unacknowledged prompt reuse. The M3 design excluded 16K.

**Record:** effective context/cache allocation at readiness before warmup; phase-separated GPU VRAM, process RSS, MemAvailable and Cached; request wall time, prefill/decode time and real token counts; exact prompts and version hashes; metadata gaps and cleanup. Time to first token is **not** measured by these nonstreaming calls. See [M3's gates and result schema](M3_EXPERIMENT_PLAN.md#3-execution-gates-for-russell-and-the-colab-agent).

**Interpretation:** A/B isolates the requested context-capacity setting for the short prompt; B/C changes input length but occurs sequentially on the same warmed server. Neither is an isolated attention-architecture ablation or evidence of a statistically general effect.

## M4 — CPU-only synthesis (planned; no new inference)

[Full synthesis protocol](M4_SYNTHESIS_PLAN.md) · [Current handoff](../agent-handoff/HANDOFF.md)

The next task is not another inference experiment: the Colab agent will use a CPU-only notebook to audit archived M1 checksums and run the M2, M3 and bonus offline verifiers, then reconstruct selected figures from source evidence. We will compare M0 predictions against M1–M3 observations, keep the bonus exploration separate, and explain engineering decisions, uncertainties and open questions. **M4 has not been executed or independently reviewed yet.** A new A100 runtime, GGUF download, long-context run or quantization-quality benchmark is **outside this plan**.

M4's proposed new file is `notebooks/06_Qwen4_M4_Synthesis_CPU.ipynb`, to be created and executed by Russell with the Colab agent **after the plan PR merges**. Codex then reviews it separately and opens a results PR. Russell must approve that review before M4 can be marked complete or a release tagged.

## Optional Study 3 — MTP speculative decoding (deferred beyond M4)

Only if a separate post-M4 research proposal is approved and server support is verified. Hold everything else fixed and compare baseline decoding with one supported MTP setting, measuring net decoded tokens/s and acceptance statistics when available. If extra draft work makes throughput worse, report the negative result. No vision evaluation is planned.

## Preflight and failure workflow

1. On CPU: prepare the prompts, verify artifact paths, estimate checkpoint space.
2. On A100: inspect all hardware and free-space values before downloading; abort if insufficient.
3. Install supported llama.cpp and verify CUDA device visibility; pin the working revision.
4. Fetch a single Q4_K_M revision with cache hygiene; avoid duplicate 33 GB downloads.
5. Launch localhost server, require both /health success and an actual short completion before labeling operational.
6. Run one warmup and repeated measurements; terminate server before moving to a different profile.
7. Record failures, raw logs, and the exact change tried. Do not call an unverified fallback 'guaranteed'.

## Results schema (example keys, not sample numbers)

    run_id, timestamp_utc, model_revision, llama_commit, hardware,
    gpu_total_vram_gb, cpu_ram_gb, disk_free_gb, context_capacity,
    prompt_tokens, output_tokens, offload_profile, file_size_gb,
    peak_gpu_vram_gb, process_rss_gb, disk_read_bytes,
    kv_state_bytes_if_known, ttft_seconds, prefill_tps, decode_tps,
    readiness_passed, completion_passed, exit_code, failure_reason

## Stop conditions and final deliverables

- Stop experimenting when further runs do not address a concrete unresolved architecture question.
- Stop on insufficient resources or repeated compatibility failure; record the issue instead of changing model quantization without review.
- Deliver a memory table, context comparison, source-backed architecture explanation, complete logs and a learning reflection. No fabricated benchmark values.

For current M4 acceptance, use [M4_SYNTHESIS_PLAN.md](M4_SYNTHESIS_PLAN.md). The stop conditions above describe historical and future **GPU** studies, not permission to start a paid run now. See [PROJECT_PLAN.md](PROJECT_PLAN.md) and [LEARNING_PROGRESS.md](LEARNING_PROGRESS.md).
