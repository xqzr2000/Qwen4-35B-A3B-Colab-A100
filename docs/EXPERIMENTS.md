# Focused A100 Inference Experiments

**Status:** controlled architecture protocol only. The separate first Ollama/Gradio hosting trial succeeded according to Russell, but no controlled memory/throughput/context measurements have been run. Do not insert illustrative numbers into the results section as though observed.
## Who We Are

We are Russell and the AI agents he works with. **Russell directs the learning and makes project decisions**: he sets the goals, asks and evaluates questions, chooses the experiments, and reviews the results. **AI agents assist with research, technical explanations, planning, coding, troubleshooting, and much of the writing.**

Our work develops through discussion and revision. We use **“we”** for shared planning, investigation, and project work, without implying that every contributor performed every action. When the distinction matters, we identify who ran an experiment, verified a result, made a decision, or drafted a particular artifact. We name individual AI agents when their contribution is relevant.

Personal experiences and reflections belong to Russell: we use **“I”** only for words he has provided or reviewed and adopted as his own. AI-drafted documentation and experimental claims should be transparent and supported by actual work, not presented as firsthand AI experience.



## First hosting is not a benchmark

Russell's [first Ollama + Gradio A100 trial](FIRST_HOSTING_MILESTONE.md) demonstrated working interactive chat and provides hardware-check output, but not repeated timing, memory-placement measurements or a pinned `llama.cpp` build. Treat it as a separate qualitative milestone, **not Study 1 baseline A**. The following controls and procedures remain future work.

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

**Procedure:** Inspect official model configuration and contrast it with Track 3's dense feed-forward layer. Write a small PyTorch eight-expert top-2 router example, then demonstrate different token-to-expert assignments and output mixtures.

**Output:** a notebook with a concrete worked calculation and a note that toy routing is not instrumentation of Qwen's actual runtime.

## Study 1 — Memory placement on A100

**Question:** What moves when we offload a subset of MoE experts to CPU, and what is the speed/memory cost?

**Prediction:** GPU-first has higher VRAM use; CPU-expert offload reduces GPU usage and may lower throughput, depending on caching, bus traffic and available resources.

**Baseline A:** one GPU-first configuration with the PLE table remaining in its supported lazy storage path; context 4096.

**Comparison B:** identical model/context/prompt/generation parameters, but move a selected subset of routed experts to CPU. Candidate is the llama.cpp partial expert-offload control; choose the exact supported flag and parameter value after inspecting the tested build's help output. Do not blindly paste 2026-12-06 flags.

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

**Interpretation rules:** PLE file accesses and OS page cache are not isolated to the PLE tensor unless instrumented. One GPU-first vs. offload contrast is not a claim about global optimal settings. Hardware-fit may change between 40 GB and 80 GB allocations.

## Study 2 — Context-length behavior

**Question:** How does the complete hybrid model's memory and speed respond to longer prompts?

**Prediction:** Memory and prompt processing costs increase with context, but not necessarily with the same shape as an all-dense-attention model. We must measure actual state/cache allocations rather than infer from one aggregate VRAM number.

**Procedure:** Keep model, offload choice, concurrency and sampling fixed. Run fresh server configurations with context budgets of approximately 4096, 8192 and, if resources allow, 16384 tokens. Use near-limit prompt payloads, count actual prompt tokens, leave room for fixed answer length and avoid truncation. Always report measured prompt length, not just the configured limit.

**Record:** prompt tokens, max context, server allocation metrics, time to first token, prefill tokens/s, decode tokens/s, and whether the run succeeded. Make plots with clearly identified units and hardware metadata.

**Interpretation rule:** This is not an ablation between full attention and Gated DeltaNet/QSA, because we did not run identically trained dense and hybrid architectures. It teaches what this **whole inference stack** does on the chosen hardware.

## Optional Study 3 — MTP speculative decoding

Only if Studies 0–2 are complete and server support is verified. Hold everything else fixed and compare baseline decoding with one supported MTP setting, measuring net decoded tokens/s and acceptance statistics when available. If extra draft work makes throughput worse, report the negative result. No vision evaluation is planned.

## Preflight and failure workflow

1. On CPU: prepare the architecture notebook and prompts, verify artifact paths, estimate checkpoint space.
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

See [PROJECT_PLAN.md](PROJECT_PLAN.md) and [LEARNING_PROGRESS.md](LEARNING_PROGRESS.md).
