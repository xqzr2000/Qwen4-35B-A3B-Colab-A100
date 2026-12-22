> **Superseded historical plan (December 6, 2026).** This document describes the original L4 objective and is retained to show how the project evolved. It is not the current build specification. Since completing [CS336 Track 3](https://github.com/xqzr2000/Stanford-CS336-Llama-Adaptation), we chose an **A100 architecture-learning lab** instead of an L4 memory-fitting challenge. Read [README](../../README.md), [Why the plan changed](../../why-and-what.md), and [A100 v3 plan](../PROJECT_PLAN.md) first. For the current authorship perspective, see [Who We Are](../../agent-handoff/README.md#who-we-are). The flags, resource assumptions, and estimated checkpoints below may be outdated; revalidate against current upstream sources before use.

---

# Qwen4-35B-A3B on Google Colab L4: Deployment & GitHub Portfolio Plan (v2)

**Goal:** Build a foolproof, reproducible, L4-only deployment pipeline for **Qwen4-35B-A3B** inside Google Colab—served privately on `127.0.0.1:8000`—and package it as a clean, recruiter-ready GitHub repository that anyone can fork and run with their own Colab credits.

---

## 1. Dynamic Pre-Flight & Memory Accounting (P0)

Instead of hardcoding Colab quotas, RAM, or disk sizes (which vary by account and runtime), the notebook must **detect hardware dynamically** and validate against minimum viable thresholds before downloading anything.

### Pre-Flight Minimum Checks
* **GPU:** NVIDIA L4 detected via `nvidia-smi` (log exact usable VRAM, typically ~22.5 GB after ECC overhead).
* **System RAM:** Detected via `psutil` (warn if under 32 GB, as host RAM holds offloaded MoE experts and PLE page-cache buffers).
* **Local Disk (`/content`):** Detected via `shutil.disk_usage` (require at least **50 GB free** before downloading `Q4_K_M` to leave room for Hugging Face cache and build artifacts; never download two full quants simultaneously).
* **Compute Units:** Remind users in the README to verify active Colab Compute Units in *Settings → Subscription* rather than assuming a fixed monthly quota.

### Five-Part Memory Accounting
The official `ggml-org/Qwen4-35B-A3B-GGUF:Q4_K_M` checkpoint is ~36 GB on disk and uses mixed precision (IQ4_NL PLE table, Q8_0 smaller tensors, BF16 hyper-connections) with lazy-loaded Per-Layer Embeddings (PLE). **Do not collapse memory into a single number.** Log these five metrics separately on every run:
1. **GGUF File Size on Disk** (GB)
2. **Process Resident RAM (RSS)** (GB)
3. **GPU Model VRAM Allocation** (GB, from `llama-server` logs + `nvidia-smi`)
4. **PLE Page-Cache / Lazy-Loading Behavior** (verify `per_layer_token_embd` stays off GPU via `--load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU`)
5. **KV Cache & CUDA Runtime Overhead** (GB, measured at 4K vs. 8K context)

---

## 2. Smart L4 Memory Architecture & Controlled Offloading Sweep (P0)

Because `Q4_K_M` (~36 GB on disk) cannot sit 100% in 22.5 GB VRAM, the core engineering challenge is **selective MoE CPU offloading**—keeping attention, linear-attention (Gated DeltaNet), shared layers, and KV cache on the L4 while placing selected routed MoE experts in Colab host RAM.

### Distinct `llama.cpp` Offloading Controls
* `-ngl 99`: Offloads all non-overridden layers to GPU.
* `--cpu-moe`: Moves *all* MoE expert weights to CPU RAM.
* `--n-cpu-moe N` (`-ncmoe N`): Keeps MoE expert weights for the first `N` layers in CPU RAM.
* `--moe-cache-mib`: Controls the GPU expert cache size for CPU-resident experts.
* `--fit`: `llama.cpp`'s automatic memory-fitting mode (tested separately against manual `-ncmoe` sweeps).

### Controlled L4 Offloading Experiment
Establish the strict **P0 baseline** using only `ggml-org/Qwen4-35B-A3B-GGUF:Q4_K_M` at `4096` context with Flash Attention (`-fa on`) and quantized KV cache (`-ctk q8_0 -ctv q8_0`). Keep PLE lazy-loaded on CPU/SSD:

```bash
llama-server \
  -hf ggml-org/Qwen4-35B-A3B-GGUF:Q4_K_M \
  --load-mode mmap --lazy-mode on \
  -ot per_layer_token_embd=CPU \
  -ngl 99 \
  --n-cpu-moe 20 \
  -c 4096 \
  -fa on \
  -ctk q8_0 -ctv q8_0 \
  --host 127.0.0.1 --port 8000
```

Run a controlled sweep changing **only** `--n-cpu-moe` (and test `--fit` as a separate comparison):

| Run | `--n-cpu-moe` | Context | Goal |
| :--- | :--- | :--- | :--- |
| **A** | `0` | `4096` | Test whether full GPU experts OOM on 22.5 GB VRAM |
| **B** | `10` | `4096` | Light CPU expert offloading |
| **C** | `20` | `4096` | Balanced hybrid GPU/CPU offloading |
| **D** | `30` | `4096` | Heavy CPU expert offloading |
| **E** | All (`--cpu-moe`) | `4096` | Minimum VRAM baseline |
| **F** | `--fit` (auto) | `4096` | Compare `llama.cpp` auto-fit against manual sweep |

*Once the top two configurations are identified at `4096`, repeat them at `8192` context to measure scalability.*

> **Note on alternative quants:** Do **not** auto-substitute third-party quants (`UD-Q4_K_M`, `IQ4_XS`, `Q3_K_M`) in the primary fallback loop without first verifying their Qwen4 PLE compatibility. Keep them as an optional, separate experiment after the `ggml-org` `Q4_K_M` baseline is proven.

---

## 3. Best-Effort Recovery & Structured Failure Logging (P1)

Because ephemeral cloud VMs can still hit RAM pressure, PCIe stalls, or CUDA OOMs, frame the launcher as a **best-effort recovery pipeline**—never "guaranteed stability."

### Recovery Cascade
1. **Primary Profile:** Launch the winning `--n-cpu-moe` configuration from `configs/l4.yaml` at `4096` context.
2. **Verification Gate:** A profile is only marked **operational** after:
   * `GET http://127.0.0.1:8000/health` returns `200 OK`, **and**
   * A short live test completion generates valid tokens without crashing.
3. **Auto-Fallback on Failure:** If `llama-server` exits with CUDA OOM or fails the verification gate within 90 seconds, terminate the process, log a structured failure report, and step up `--n-cpu-moe` (or drop context from `8192` → `4096` → `2048`) without re-downloading the GGUF.

### Structured Failure Report (`results/failures/<timestamp>.json`)
Preserve failed experiments as first-class engineering artifacts:

```json
{
  "timestamp": "2026-12-06T18:00:00Z",
  "gpu": "NVIDIA L4",
  "quantization": "ggml-org/Qwen4-35B-A3B-GGUF:Q4_K_M",
  "context_size": 4096,
  "cpu_moe_layers": 0,
  "status": "failed",
  "failure_stage": "model_loading",
  "error": "CUDA out of memory",
  "peak_vram_mb": null
}
```

---

## 4. Step-by-Step Colab Notebook Architecture

Keep the primary notebook (`notebooks/01_l4_deployment.ipynb`) **beginner-friendly** so recruiters or readers can click **Open in Colab** and run **Runtime → Run all**.

1. **Stage 1 — Hardware Pre-Flight Check:** Detect GPU, usable VRAM, system RAM, CUDA version, and free `/content` disk space. Print a clear PASS/WARN/FAIL banner.
2. **Stage 2 — Pinned `llama.cpp` Setup:** Install a **pinned** CUDA-enabled `llama.cpp` release binary (with `LLAMA_CURL=ON` and Qwen4 PLE/MoE support) to avoid 15–20 minute source builds. Keep a pinned source-build cell collapsed as a fallback. Verify CUDA via `llama-cli --list-devices`.
3. **Stage 3 — Model Download & Cache Hygiene:** Download `ggml-org/Qwen4-35B-A3B-GGUF:Q4_K_M` into `/content/models` (ephemeral local SSD for fast I/O). Log file size and revision hash.
4. **Stage 4 — Server Launch & Best-Effort Recovery:** Start `llama-server` on `127.0.0.1:8000`, verify `/health` + live generation, and save any OOM fallbacks to `results/failures/`.
5. **Stage 5 — Core Verification & Reasoning Test:** Connect via the `openai` Python SDK (`base_url="http://127.0.0.1:8000/v1"`) and test:
   * Streaming text generation.
   * **Reasoning controls:** Verify `chat_template_kwargs` with `reasoning_effort` (`high` vs. `low`) and thinking-off mode (`"enable_thinking": false`), confirming that the Qwen4 reasoning parser cleanly separates reasoning channels from the final answer.
   * Structured JSON output.
6. **Stage 6 — Practical Two-Tier Benchmark (P1):**
   * **Performance Sweep (Fast, Quota-Friendly):** 5–10 fixed prompts × 3 repeated runs (after 1 warmup run) with fixed sampling and `max_tokens`. Record TTFT, prefill tok/s, generation tok/s, and all 5 memory metrics.
   * **Quality Evaluation (Winning Config Only):** Run 15–30 diverse prompts (coding, math, summarization, JSON extraction) *only* on the winning L4 configuration to avoid burning Colab Compute Units across every sweep step.
7. **Stage 7 — Optional Advanced Modules (P2, Disabled by Default):**
   * **Vision / Multimodal Input:** Download the matching `mmproj` file and relaunch with `--mmproj` (use `--no-mmproj-offload` if L4 VRAM is tight to keep the vision encoder in host RAM). Measure the *actual* extra VRAM and image-prefill latency on 2–3 sample images.
   * **Speculative Decoding (MTP):** Test the built-in MTP head with `--spec-type draft-mtp --spec-draft-n-max 1` (and compare against `3`). Measure acceptance rate and net tok/s—report the honest result even if heavy CPU offloading reduces MTP gains.

---

## 5. Lean, Config-Driven GitHub Repository Structure

Keep the repository shallow, beginner-friendly, and **100% tested on L4**—do not commit empty or untested A100 notebooks. Because configuration lives in `configs/l4.yaml`, A100 support can be added cleanly in a future milestone without refactoring.

```text
qwen4-35b-colab-l4/
├── README.md                        # Visual demo, 1-click Colab badge, architecture, real benchmarks
├── LICENSE                          # MIT License
├── .gitignore                       # Blocks *.gguf, *.bin, HF caches, local logs, .ipynb_checkpoints
├── requirements.txt                 # Pinned Python dependencies (openai, psutil, pyyaml, huggingface_hub)
├── notebooks/
│   └── 01_l4_deployment.ipynb       # Self-contained, foolproof Colab L4 notebook
├── configs/
│   └── l4.yaml                      # Pinned llama.cpp version, sweep presets, and recovery tiers
├── scripts/
│   ├── hardware_check.py            # Dynamic GPU/VRAM/RAM/Disk pre-flight validator
│   ├── server_manager.py            # Best-effort recovery launcher, health/gen gate, failure logger
│   └── run_benchmark.py             # Two-tier benchmark runner + JSON/Markdown table exporter
├── docs/
│   └── INTRODUCTION.md              # Beginner guide (downloads, Cloud vs. Local, MoE/PLE basics)
├── assets/
│   ├── demo_terminal.mp4            # 20–30s screen recording (H.264, 1080p)
│   ├── nvidia_smi_l4.png            # Proof of real L4 VRAM allocation during generation
│   └── test_images/                 # 2–3 lightweight sample images for optional vision tests
└── results/
    ├── l4_sweep.json                # Raw telemetry from the -ncmoe sweep
    ├── failures/                    # Structured JSON logs of OOM/failed runs
    └── summary_table.md             # Auto-generated Markdown table pasted into README
```

---

## 6. Step-by-Step GitHub Documentation & Showcase Checklist

1. **Repo Hygiene First:** Create `qwen4-35b-colab-l4`, commit `.gitignore` immediately (blocking `*.gguf` and cache folders), and pin your exact `llama.cpp` release tag in `configs/l4.yaml`.
2. **Capture Real Proof:**
   * Record a crisp 20–30 second clip (H.264 `.mp4`) showing the pre-flight check passing, `llama-server` starting, and live streaming output.
   * Capture `nvidia-smi` during active generation to prove real VRAM allocation.
3. **Write a Recruiter-Ready `README.md`:**
   * **Top:** Title + **Open in Colab** badge + `GPU: NVIDIA L4` + `Engine: llama.cpp` badges.
   * **30-Second Overview:** Explain *why* running a 56B-footprint MoE + PLE model on 22.5 GB usable VRAM is an interesting systems problem and how `--n-cpu-moe` offloading + best-effort recovery solves it.
   * **Quickstart (4 Steps):** Click *Open in Colab* → Select *L4 GPU* → Verify Compute Units → Click *Runtime → Run all*.
   * **Measured Results:** Paste your real `-ncmoe` sweep table, 5-part memory breakdown, and honest Vision/MTP findings (zero `TBD` placeholders).
   * **Troubleshooting FAQ & Lessons Learned:** Document real OOM failure logs, `/content` ephemeral disk hygiene, and the exact speed-vs-VRAM trade-off you observed.
4. **Final Verification Before Publishing:**
   * [ ] Run `01_l4_deployment.ipynb` from a **fresh Colab L4 runtime** (*Disconnect and delete runtime* → *Run all*).
   * [ ] Confirm all `TBD` values are replaced with measured numbers.
   * [ ] Tag a `v1.0.0` GitHub Release and add topics: `qwen4`, `moe`, `llama-cpp`, `google-colab`, `llm-deployment`, `quantization`, `multimodal`.
