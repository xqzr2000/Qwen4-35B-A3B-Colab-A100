> **Superseded historical plan (December 6, 2026).** This document describes the original L4 objective and is retained to show how the project evolved. It is not the current build specification. Since completing [CS336 Track 3](https://github.com/xqzr2000/Stanford-CS336-Llama-Adaptation), we chose an **A100 architecture-learning lab** instead of an L4 memory-fitting challenge. Read [README](../../README.md), [Why the plan changed](../../why-and-what.md), and [A100 v3 plan](../PROJECT_PLAN.md) first. For the current authorship perspective, see [Who We Are](../../agent-handoff/README.md#who-we-are). The flags, resource assumptions, and estimated checkpoints below may be outdated; revalidate against current upstream sources before use.

---

# Qwen4-35B-A3B on Google Colab L4: Deployment & GitHub Portfolio Plan

**Goal:** Build a foolproof, reproducible, L4-only deployment pipeline for **Qwen4-35B-A3B** (56B+ total parameters with Per-Layer Embeddings) inside Google Colab—served privately within the notebook—and package it as a clean, recruiter-ready GitHub repository that anyone can fork and run with their own Colab credits.

---

## 1. Resource Budget & L4 Hardware Reality Check

Before writing code, document these exact constraints so recruiters and readers immediately see that you engineered around real cloud hardware limits rather than guessing.

| Resource | Google Colab L4 Specification | Practical Implication for Qwen4-35B-A3B |
| :--- | :--- | :--- |
| **Compute Quota** | **200 Colab Compute Units (CCUs)/mo** (Google AI Pro paid tier; verify in *Settings → Subscription*) | L4 consumes ~1.5–1.9 CU/hr, giving **~100–130 hours/month**—plenty for iterative testing and benchmarking. |
| **GPU VRAM** | **24 GB physical / ~22.5 GB usable** (ECC overhead) | `Q4_K_M` has a ~21.9 GB resident footprint. Loading 100% onto GPU leaves almost zero room for CUDA context + KV cache. **Hybrid GPU/CPU MoE offloading is mandatory.** |
| **System RAM** | **~53 GB** (standard L4 runtime) | Comfortable headroom for offloaded MoE expert layers and lazy-loaded Per-Layer Embeddings (PLE). |
| **Local Disk (`/content`)** | **~78–112 GB ephemeral** | `Q4_K_M` download is ~36 GB. **Never download two full quants simultaneously** without clearing the Hugging Face cache first. |
| **Network Access** | **Localhost only** (`127.0.0.1:8000`) | No ngrok/Cloudflare tunnels. All inference runs privately inside the Colab VM via the OpenAI Python SDK or an inline notebook UI. |

---

## 2. Automatic Fallback & Tiered Deployment Strategy

To make the notebook resilient against Colab OOM crashes and disk limits, implement a **3-tier automatic fallback cascade**. The launcher script checks available VRAM, system RAM, and disk space, then attempts the highest viable tier and steps down automatically if `llama-server` fails to initialize or hits an OOM error.

### Tier 1 — Primary (Best Quality on L4)
* **Model:** `ggml-org/Qwen4-35B-A3B-GGUF:Q4_K_M` (~36.0 GB download, ~21.9 GB resident)
* **Memory Strategy:** Keep attention, KV cache, and shared layers on the L4; offload excess routed MoE experts to system RAM using `llama.cpp`'s `--fit` / MoE CPU offloading (`--cpu-moe` / `-ncmoe`) rather than blindly lowering `-ngl`.
* **Context:** `4096` tokens initially (scale to `8192` only after baseline passes).
* **KV Cache:** Quantized KV cache (`-ctk q8_0 -ctv q8_0`) + Flash Attention (`-fa on`) to protect VRAM headroom.

### Tier 2 — VRAM-Constrained Fallback (Auto-Trigger on OOM)
* **Trigger:** Tier 1 exits with CUDA OOM or fails health check within 90 seconds.
* **Action:** Keep the already-downloaded `Q4_K_M` file (saves time and disk), reduce context to `2048` or `4096`, and increase MoE expert offloading to CPU RAM (`-ncmoe` stepped up automatically).
* **Trade-off:** Slightly lower generation speed (tokens/sec), but guaranteed stability on 22.5 GB VRAM.

### Tier 3 — Low-Footprint Backup Quant (Auto-Trigger if Disk/RAM Tight)
* **Trigger:** User explicitly enables `LOW_VRAM_MODE=True` or Tier 2 still fails memory checks.
* **Action:** Clear `/content` Hugging Face cache, then pull a smaller quant (`unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M` or `IQ4_XS` / `Q3_K_M`) to fit more experts directly in L4 VRAM and restore higher tokens/sec.

---

## 3. Step-by-Step Colab Notebook Architecture

Keep the user experience **beginner-friendly**: recruiters or readers should be able to click **Open in Colab** and hit **Runtime → Run all** without editing code.

### Stage 1 — Hardware & Quota Pre-Flight Check
* Detect GPU name (`NVIDIA L4`), exact usable VRAM (`nvidia-smi`), system RAM (`psutil`), and free `/content` disk space (`shutil.disk_usage`).
* Print a clean status banner (e.g., `PASS: L4 detected (22.5 GB VRAM, 53 GB RAM, 92 GB free disk)`).
* Abort early with a clear message if the user accidentally left Colab on CPU or T4.

### Stage 2 — Fast `llama.cpp` Setup (No 20-Minute Builds)
* Pull a **pinned** prebuilt CUDA `llama.cpp` release binary (with `LLAMA_CURL=ON` and Qwen4 MoE/PLE support) to save compute units.
* Include a fallback source-build cell (collapsed by default) pinned to a specific commit hash.
* Verify GPU backend with `llama-cli --list-devices` to confirm CUDA is active.

### Stage 3 — Model Download & Cache Hygiene
* Download `Q4_K_M` directly into `/content/models` (ephemeral local SSD—fast I/O, avoids Google Drive bottlenecks).
* Log exact file size and SHA/revision for reproducibility.
* Provide a one-line cache-cleanup utility before switching quants.

### Stage 4 — Auto-Fallback Server Launcher
* Launch `llama-server` as a background subprocess bound to `127.0.0.1:8000` (private to the notebook).
* Poll `http://127.0.0.1:8000/health` in Python with a timeout.
* If OOM or crash is detected in server logs, automatically kill the process, log the failure reason, and relaunch with **Tier 2** parameters.
* Record the winning configuration (`tier`, `quant`, `ctx_size`, `offload_flags`, `peak_vram_mb`).

### Stage 5 — Private Interactive Client & Verification
* Connect using the standard `openai` Python SDK (`base_url="http://127.0.0.1:8000/v1"`, `api_key="local"`).
* Run a 3-part smoke test:
  1. Standard chat + streaming output.
  2. Reasoning / chain-of-thought mode verification.
  3. Structured JSON output test.

### Stage 6 — Dedicated Advanced Feature Tests (L4-Validated)

#### A. Vision / Multimodal Input Test
* Download the matching `mmproj` vision projector file for Qwen4-35B-A3B alongside the GGUF.
* Relaunch `llama-server` with `--mmproj /content/models/<mmproj-file>.gguf`.
* **L4 Guardrail:** Vision encoders add ~1–2 GB VRAM overhead. Keep context at `4096` and ensure MoE offloading leaves ≥2.5 GB VRAM headroom before loading `mmproj`.
* Test with 2–3 reproducible sample images (e.g., a chart/diagram, a code screenshot, and a dense receipt/table) via base64 image payloads to `/v1/chat/completions`.
* Log extra VRAM used and image-prefill latency.

#### B. Speculative Decoding Test (MTP / DFlash2)
* **MTP (Multi-Token Prediction):** Download the optional Qwen4 MTP sidecar and test with:
  ```bash
  --spec-type draft-mtp --spec-draft-n-max 3
  ```
* **DFlash2 (if supported by your pinned `llama.cpp` build):** Benchmark side-by-side against MTP and standard decoding.
* **L4 Guardrail:** Speculative decoding can *hurt* speed if CPU offloading is heavy (draft verification stalls on PCIe transfer). Measure **acceptance rate** and **net tokens/sec** against the baseline on the exact same prompts—and report the honest result even if MTP is slower on L4.

### Stage 7 — Reproducible Benchmark Suite
* Run a fixed set of **15–20 diverse prompts** (coding, math reasoning, summarization, JSON extraction, and 1–2 vision prompts) across:
  * Baseline `Q4_K_M` (4K context)
  * `Q4_K_M` + MTP speculative decoding
  * Fallback tier (if triggered)
* Auto-export results to `results/l4_benchmark_<date>.json` and a formatted Markdown table containing:
  * Hardware metadata (`GPU`, `VRAM`, `CUDA`, `llama.cpp` version/commit)
  * Model load time (s)
  * Peak VRAM (GB) & System RAM (GB)
  * Time to First Token (TTFT, s)
  * Prompt processing speed (tok/s)
  * Generation speed (tok/s)

---

## 4. Foolproof GitHub Repository Structure

Keep the repo shallow and scannable so a recruiter understands the entire project in under 60 seconds.

```text
qwen4-35b-colab-l4/
├── README.md                        # Visual hero, 1-click Colab badge, architecture, real benchmarks
├── LICENSE                          # MIT License
├── .gitignore                       # Blocks *.gguf, *.bin, HF caches, local logs, .ipynb_checkpoints
├── notebooks/
│   └── qwen4_35b_l4_deploy.ipynb    # Single self-contained, foolproof Colab notebook
├── configs/
│   └── l4_profiles.yaml             # Tier 1 / Tier 2 / Tier 3 + Vision + MTP parameter presets
├── scripts/
│   ├── hardware_check.py            # Pre-flight GPU/VRAM/RAM/Disk validator
│   ├── server_manager.py            # Auto-fallback llama-server launcher & health monitor
│   └── run_benchmark.py             # Reproducible prompt runner + JSON/Markdown exporter
├── assets/
│   ├── demo_terminal.mp4            # Short 15–30s screen recording (H.264, 1080p)
│   ├── nvidia_smi_l4.png            # Proof of real L4 VRAM allocation
│   └── test_images/                 # 2–3 lightweight sample images for the multimodal test
└── results/
    ├── l4_baseline.json             # Raw benchmark telemetry
    └── summary_table.md             # Auto-generated Markdown table pasted into README
```

---

## 5. Step-by-Step Guide to Documenting This on GitHub

Follow this exact sequence so anyone with minimal background can fork and run your project—and recruiters immediately see engineering rigor.

### Step 1 — Set Up Repo Hygiene First
1. Create a public GitHub repo named `qwen4-35b-colab-l4`.
2. Add a strict `.gitignore` immediately so you never accidentally push a 36 GB `.gguf` file or personal Colab Drive paths.
3. Pin exact versions (`llama.cpp` release tag, `openai` SDK version, Hugging Face repo revision) in `configs/l4_profiles.yaml` and `README.md`.

### Step 2 — Capture Proof & Visual Demos (High Recruiter Impact)
1. **Terminal / Notebook Recording:** Record a crisp 20–30 second clip showing:
   * Hardware pre-flight check passing on L4
   * Server launching cleanly with auto-fallback status
   * Live streaming response + vision/MTP test
   * Transcode to a lightweight H.264 `.mp4` or `.gif` and embed it at the top of `README.md`.
2. **`nvidia-smi` Screenshot:** Capture `nvidia-smi` while `llama-server` is actively generating tokens so readers can verify actual VRAM usage (~20–21 GB / 22.5 GB) rather than theoretical numbers.

### Step 3 — Write a Foolproof `README.md`
Structure your `README.md` in this exact order:
1. **Title + Badges:** Add an **Open in Colab** badge pointing directly to `notebooks/qwen4_35b_l4_deploy.ipynb`, plus badges for `GPU: NVIDIA L4 (24GB)` and `Engine: llama.cpp`.
2. **30-Second Overview:** One short paragraph explaining *why* running a 56B-footprint MoE model on a 24 GB L4 is non-trivial (35B MoE + 20.5B PLE + 22.5 GB usable VRAM) and how your auto-fallback pipeline solves it.
3. **Demo Visual:** Embed your short video/GIF and `nvidia-smi` screenshot right under the overview.
4. **Quickstart (4 Numbered Steps for Beginners):**
   * Fork the repo (optional) or click **Open in Colab**.
   * In Colab, go to **Runtime → Change runtime type → L4 GPU**.
   * Verify you have Colab compute units available.
   * Click **Runtime → Run all** (no API keys or tunnels required).
5. **How the Auto-Fallback Works:** Include a clean 3-row table summarizing Tier 1 → Tier 2 → Tier 3.
6. **Measured L4 Benchmarks:** Paste your *real* measured numbers from `results/summary_table.md` (load time, VRAM, RAM, TTFT, tok/s, MTP speedup/overhead, and vision latency). Never leave `TBD` placeholders in the final public version.
7. **Troubleshooting FAQ (Foolproof Guardrails):**
   * *"I got CUDA Out of Memory"* → Explain how Tier 2 auto-triggers and how to force `LOW_VRAM_MODE=True`.
   * *"Colab ran out of disk space"* → Explain `/content` ephemeral storage and the cache-cleanup cell.
   * *"Why is generation slower than expected?"* → Explain MoE CPU offloading trade-offs on 22.5 GB VRAM.
8. **Lessons Learned / Engineering Notes:** 3–5 bullet points highlighting what you actually observed (this is what hiring managers read most closely).

### Step 4 — Publish & Showcase Checklist
- [ ] Run the entire notebook from a **fresh Colab L4 runtime** (*Runtime → Disconnect and delete runtime* → *Run all*) to prove zero hidden dependencies.
- [ ] Confirm all `TBD` values in `README.md` are replaced with real logged numbers.
- [ ] Verify the **Open in Colab** badge opens the exact notebook on `main`.
- [ ] Tag a `v1.0.0` GitHub Release with a brief summary of your measured L4 throughput and memory footprint.
- [ ] Add GitHub repository topics: `qwen4`, `moe`, `llama-cpp`, `google-colab`, `llm-deployment`, `quantization`, `multimodal`.
