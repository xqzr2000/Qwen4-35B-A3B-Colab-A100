# Historical original Phase 2 draft (provided after execution)

> **Provenance warning:** This proposed plan was supplied with the December 29 experiment archives and was **not merged to main before the M5–M7 GPU sessions**. The forward-looking gate language below is historical intent, not evidence that the gates occurred. For actual results and corrections, see [M5–M7 review](../../results/phase2_m5_m7/README.md).

---

# Qwen4-35B-A3B Inference Systems — Phase 2 Final Plan (v2)

**Repository:** `https://github.com/xqzr2000/Qwen4-35B-A3B-Colab-A100`\
**Pinned `main` Commit:** `926b54e3ad61d93b10c803fd87690e5476d55588` (`926b54e3ad61`, PR #30, `2026-12-23T17:20:50Z`)\
**Release Baseline:** `v1.0.0` (`e43ec49bf163`, PR #24 — Phase 1 architecture study closed; M4 results accepted in PR #23 `964808a`)\
**Pinned `llama.cpp` Build:** `7b923e60af99239b876f33c192b736623ab573cf` (`v1.2.0`, build `13368`, response fingerprint `b13368-7b923e60a`)\
**Pinned Model Revision:** `ggml-org/Qwen4-35B-A3B-GGUF` @ `3491e7cd686ae33d406931faf76db98fc6cb9c06` (`Q4_K_M`, 3 shards, `32,897,838,496` bytes / `30.64 GiB`)

---

## 1. Objective & Scope

Phase 2 shifts from exploratory architecture study (v1.0.0) to a disciplined, inference-systems investigation: **Why does checkpoint size ≠ VRAM residency, and how does partial MoE CPU offloading reshape both prefill and decode latency across GPU classes?**

* **Strict Evidence Hygiene:** Keep *requested* placement (`--n-cpu-moe N`) strictly separate from *verified* per-tensor placement. Assign confidence labels (`measured`, `source-derived`, `estimated`, `unknown`) to every claim.
* **CPU-First Gating:** Batch **M5 + M6** into **one single free Colab CPU notebook** (`07_Qwen4_M5_M6_CPU_Analysis.ipynb`) with zero GPU spend and zero full-model downloads.
* **Separate Paid GPU Gate:** **Do NOT launch paid GPU sessions** until the M5+M6 evidence PR is reviewed and Russell explicitly approves M7 Colab compute units (CUs).
* **Repo Maintenance Note:** Clean up stale review headings during the Phase 2 plan PR: `AGENTS.md` still has `## Current stage · M4 results review`, and `docs/PROJECT_PLAN.md` still carries `(v4 · M4 results review)` in its title, even though both bodies reflect that M4 is accepted.

---

## 2. Phase Overview & Gating

| Stage | Runtime & Cost | Deliverable / Output | Gate Criteria |
| --- | --- | --- | --- |
| **M5 (Placement & Geometry Verification)** | Free Colab **CPU** (batched with M6) | `m5_source_evidence.json`, `m5_tensor_geometry.csv` | Independent pass of `results/memory_breakdown/check.py`, pinned `llama.cpp` source check, GGUF header-only geometry verification, M2 delta reconciliation |
| **M6 (Phase-Separated Timing Analysis)** | Free Colab **CPU** (batched with M5) | `m6_phase_analysis.csv`, `summary.json`, `SHA256SUMS` | Strict separation of M2 (A100-40GB) vs. M3 (A100-80GB); prefill vs. decode penalties recomputed; M7 prediction scorecard pre-registered |
| **Plan / M5+M6 Review Gate** | Human review (no GPU) | Merged PR with M5+M6 evidence | Russell reviews M5+M6 findings and **explicitly approves** M7 GPU CUs |
| **M7 (Cross-GPU Placement Matrix)** | Paid Colab GPU (**gated**) | 3- or 4-arm evidence bundle | One GPU class per session; A100-40GB *or* A100-80GB accepted; L4 Arm 3 gated behind a fast single-request probe |
| **M7b (Q8_0 on L4 Feasibility — Optional)** | Paid Colab **L4** (**separately gated**) | Feasibility note + memory log | Delete Q4_K_M shards first (or use fresh L4); verify free disk ≥ 2× shard size before downloading |

---

## 3. M5 Baseline Checks & Verified Repo State

Prior to running the combined CPU notebook, the repository already records the following verified baselines:

### 3.1 `results/memory_breakdown/check.py` (PR #29)

* Added post-`v1.0.0` in PR #29 (`results/memory_breakdown/check.py`). It uses published shapes (`40` layers × `256` experts × `3` matrices × `2,048 × 512` = `32,212,254,720` routed weights) and `Q4_K` storage cost (`144 bytes / 256 weights = 4.5 bits/weight`) to compute:
  * Total routed experts: **`17,280.00 MiB`** (`55.1%` of `31,363.34 MiB` logged buffers)
  * Per-layer routed experts: **`432.00 MiB/layer`**
  * 8 expert layers (`--n-cpu-moe 8`): **`3,456.00 MiB`**
* **Pending Verification:** PR #29 explicitly notes it has not yet been independently checked. M5 executes `python3 results/memory_breakdown/check.py` cleanly and independently asserts every check.

### 3.2 Reconciling All Three M2 `--n-cpu-moe 8` Deltas (`A − B`)

Previous draft v1 cited only the peak VRAM delta (`3,354 MiB`). Phase 2 tracks all three logged M2 deltas against the `3,456.00 MiB` geometry estimate:

| Metric (`results/m2_20261222T194723Z_731d00`) | Arm A (`--n-cpu-moe 0`) | Arm B (`--n-cpu-moe 8`) | Delta (`A − B`) | Gap vs. `3,456.00 MiB` Estimate | Label |
| --- | ---: | ---: | ---: | ---: | --- |
| Highest sampled GPU VRAM (`telemetry.csv`) | `20,726.0 MiB` | `17,372.0 MiB` | **`3,354.0 MiB`** | `−102.0 MiB` | `measured` |
| GPU VRAM at readiness (`telemetry.csv`, `phase=ready`) | `20,696.0 MiB` | `17,306.0 MiB` | **`3,390.0 MiB`** | `−66.0 MiB` | `measured` |
| Highest sampled server RSS (`telemetry.csv`) | `20,806.33 MiB` | `17,350.26 MiB` | **`3,456.07 MiB`** | **`+0.07 MiB`** | `measured` |
| 8 expert layers geometry (`check.py`) | — | — | **`3,456.00 MiB`** | `0.00 MiB` (ref) | `estimated` |

*Note on RSS:* `VmRSS` includes resident file-backed pages, and the pinned loader (`src/llama-model-loader.cpp#L2044-L2056`) may unmap portions of mapped files after loading. The `+0.07 MiB` agreement is encouraging, not a standalone proof of exact per-tensor placement.

### 3.3 Pinned `llama.cpp` Source Verification (`7b923e60af99239b876f33c192b736623ab573cf`)

M2's `README.md` already links the exact pinned source lines for `v1.2.0` (build `13368`, `b13368-7b923e60a`):

* Flag handler: `common/arg.cpp#L2753-L2762`
* Expert weight regex builder (`0..N-1`): `common/common.h#L1304-L1323`
* CPU-override-with-mmap warning (logged once on first matching override): `src/llama-model-loader.cpp#L1390-L1433`
* Post-load unmap path: `src/llama-model-loader.cpp#L2044-L2056`

M5 fetches these exact raw files from GitHub at commit `7b923e60af99239b876f33c192b736623ab573cf`, prints the relevant lines with line numbers, and records SHA-256 hashes of the fetched snippets in `m5_source_evidence.json`.

### 3.4 GGUF Header-Only Verification (No 30.64 GiB Download)

At HF revision `3491e7cd686ae33d406931faf76db98fc6cb9c06`, M5 reads **only GGUF metadata and tensor headers** (via Python HTTP Range requests or HF Hub metadata API) to confirm expert tensor names, `3` matrices per layer, `40` layers, and exact byte sums (`17,280 MiB`, `432 MiB/layer`, `3,456 MiB` for 8 layers). If Range/HF access is blocked or rate-limited, M5 gracefully falls back to repo-archived metadata/logs and marks the source explicitly.

### 3.5 Resolved M4 Note (`repeat_new_eval_n = -64`)

`repeat_new_eval_n = -64` is **already resolved** and does not require M5 rework. It remains only in the archived original export (`notebooks/06_Qwen4_M4_Colab_Original.ipynb`). It was fixed in `notebooks/06_Qwen4_M4_Synthesis_CPU.ipynb` with an explicit assertion verifying `[72, 68, 4]` across all three rows, documented in `results/m4_review/README.md`.

---

## 4. M6 Corrections (Replacing Draft v1 Section 7)

### 4.1 Fixed Cross-Run Conflation

Draft v1 Section 7 erroneously attributed M3's prefill timing (`218.498 ms` for `299` tokens) to M2 Arm A and divided M2 Arm A's decode (`9.37 ms/tok`) by M3 Arm A's prefill (`0.73 ms/tok`) to compute `12.8×`. Those are **two different GPUs and two different prompt lengths** and must never be mixed:

| Run & Arm | GPU Class | Prompt Tokens | Prefill Time | Prefill Rate | Decode Time / Token | Decode Rate | Within-Run Decode / Prefill Ratio |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **M2 Arm A** (`--n-cpu-moe 0`) | A100-SXM4-40GB | **74** | `~155.85 ms` (`74 / 474.83`) | **474.83 tok/s** (median) | **9.37 ms/tok** (`1000 / 106.74`) | **106.74 tok/s** (server `106.33 steps/s`) | `9.37 / 2.11 = 4.45×` *(74-tok prompt)* |
| **M2 Arm B** (`--n-cpu-moe 8`) | A100-SXM4-40GB | **74** | `~572.98 ms` (`74 / 129.15`) | **129.15 tok/s** (median) | **13.84 ms/tok** (`1000 / 72.27`) | **72.27 tok/s** (server `71.95 steps/s`) | `13.84 / 7.74 = 1.79×` *(74-tok prompt)* |
| **M3 Arm A** (`4K short`, `--n-cpu-moe 0`) | A100-SXM4-80GB | **299** | **218.498 ms** | **1,368.434 tok/s** (median) | **9.09 ms/tok** (`1000 / 110.022`) | **110.022 tok/s** (server median) | **`9.09 / 0.731 = 12.44×`** *(299-tok prompt)* |

### 4.2 Fixed Inverted Offload-Penalty Hypothesis

Draft v1 speculated that CPU offloading might penalize prefill much less than decode. **Saved M2 logs refute that speculation directly:**

* **M2 Prefill (`A → B`, `--n-cpu-moe 0 → 8`):** **`474.83 → 129.15 tok/s`** (**−72.8%**, **`3.68×` slower**)
* **M2 Decode (`A → B`, `--n-cpu-moe 0 → 8`):** **`106.74 → 72.27 tok/s`** (**−32.3%**, **`1.48×` slower**)
* **Ratio of Slowdown Factors:** `3.68 / 1.48 ≈` **`2.49×`** (**\~2.5× harder hit on prefill than decode**)

**Revised M6 Working Hypothesis (to report explicitly as *hypothesis*, not measured hardware utilization):** On the 74-token M2 prompt, batched prompt evaluation with CPU-overridden experts triggers heavier CPU-side matmul/sync or PCIe transfer stalls across all active prompt tokens than single-token decode does. M6 computes implied traffic rates from `3,456 MiB` and the observed latency deltas, strictly labeled as *hypotheses*.

---

## 5. M7 & M7b Experimental Plan (Colab-Realistic)

### 5.1 M7 Cross-GPU Placement Matrix (**Paid GPU — Separately Gated**)

* **GPU Class Flexibility:** Accept **A100-40GB *or* A100-80GB** for Arms 1–2 (Q4_K_M uses \~20.7 GiB VRAM at 4K, so Colab's A100 lottery should not stall the run). Always record the actual GPU name and total VRAM in `manifest.json`.
* **One GPU Class per Session:** Do **not** alternate A100 and L4 runtimes inside one execution plan, which forces redundant `30.64 GiB` Q4_K_M downloads and wastes CUs. Run both A100 arms in a single A100 session (one download), and run L4 arm(s) in a single L4 session (one download). Disclose the fixed session order (or alternate placement order `0 → matched` vs. `matched → 0` within a session).
* **Arm 3 Fast Probe Gate (L4 `--n-cpu-moe 0`):** With `20,696 MiB` sampled readiness VRAM on A100, Q4_K_M sits directly on a 24 GB L4's VRAM cliff (\~22–23 GiB usable). Execute Arm 3 as a **single fast preflight probe** (1 health check + 1 short completion) *before* committing repeat budget. If it OOMs or thrashes mmap, preserve the failure logs and **pivot cleanly to a 3-arm comparison** (A100-0, A100-matched, L4-matched).

| Arm | GPU Session | Placement Flag | Purpose | Execution Gate |
| --- | --- | --- | --- | --- |
| **Arm 1** | A100 (40GB *or* 80GB) | `--n-cpu-moe 0` | All-GPU baseline on A100 | Requires explicit M7 CU approval |
| **Arm 2** | A100 (same session) | `--n-cpu-moe <matched>` | Offload penalty isolated on A100 | Same session & single download as Arm 1 |
| **Arm 3** | L4 (24GB) | `--n-cpu-moe 0` | All-GPU cliff test on L4 | **Single-request probe first**; pivot to 3-arm on OOM/thrash |
| **Arm 4** | L4 (same session) | `--n-cpu-moe <matched>` | Practical L4 offloaded operating point | Runs regardless of Arm 3 probe outcome |

### 5.2 M7b Optional Quantization Follow-Up (`Q8_0` on L4 — **Separately Gated**)

* **Disk & Host RAM Safeguard:** Do **not** keep `30.64 GiB` (Q4_K_M) and `Q8_0` (\~46 GiB total weights) on L4's ephemeral disk simultaneously. **Delete Q4_K_M shards first** (or run M7b in a fresh L4 session) and explicitly assert **`free_disk_bytes >= 2 * expected_shard_bytes`** before starting any download.

---

## 6. M7 Pre-Registered Prediction Scorecard Template

*(Populated after M5+M6 CPU review, before any M7 GPU spend.)*

| Prediction ID | Hypothesis / Comparison | Direction / Threshold | Metric Source | Status |
| --- | --- | --- | --- | --- |
| `P1` | Offload hurts prefill harder than decode (`A100: 0 → matched`) | `prefill_slowdown > decode_slowdown` (expect \~2–3× ratio on short prompts) | `server` + notebook phase timings | Pending M7 |
| `P2` | GPU VRAM reduction matches `N × 432 MiB/layer` | Within `±120 MiB` at readiness and peak | `telemetry.csv` (`phase=ready`, peak) | Pending M7 |
| `P3` | L4 `--n-cpu-moe 0` sits at VRAM cliff | Either fits tightly (`>20.5 GiB`) or OOM/thrashes on probe | Arm 3 single-request probe | Pending M7 |
| `P4` | Matched offload stays usable on L4 without OOM | Completes warmup + repeats cleanly | Arm 4 `telemetry.csv` + transcripts | Pending M7 |

---

## 7. Immediate Next Steps

1. Open the **Phase 2 Plan PR** incorporating this document and cleaning up the stale `M4 results review` headings in `AGENTS.md` and `docs/PROJECT_PLAN.md`.
2. Run **`07_Qwen4_M5_M6_CPU_Analysis.ipynb`** on a standard **free Colab CPU** runtime (`Runtime → Run all`, zero GPU spend).
3. Review the archived `MyDrive/qwen4_runs/m5_m6_<UTC_STAMP>/` evidence bundle (`< 2 MB` total) and open the M5+M6 results PR.
4. Only after Russell explicitly approves M7 CUs, lock the exact launch flags and `<matched>` layer count for M7.