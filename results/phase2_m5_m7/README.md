# M5–M7 · Source geometry, prefill/decode and cross-GPU expert placement

**Status:** completed Colab runs; uploaded ZIPs independently checksum-verified and their compact measurements rechecked on December 29, 2026. **Review status:** results proposed for Russell's review in a PR; not part of the frozen v1.0.0 release.

[Learning walkthrough](../../notebooks/README.md) · [M4 baseline](../m4_review/README.md) · [Current handoff](../../agent-handoff/HANDOFF.md) · [Who We Are](../../agent-handoff/README.md#who-we-are)

## Question and experimental design

Why is a 30.64 GiB quantized checkpoint not the same as GPU residency, and how does moving MoE experts to host memory change prefill and decoding across an A100-40GB and an L4? We used **one Q4_K_M quantization and one pinned 74-token prompt**, 128 generated tokens, `n_ctx=4096`, `n_parallel=1`, 1 warmup and 3 measured repetitions per arm. The controlled change *within* each GPU was `--n-cpu-moe 0` versus `--n-cpu-moe 8`. This tests placement/performance, not text quality, production serving or general hardware rankings.

| Identity | Exact run reference |
| --- | --- |
| Source `main` | `926b54e3ad61d93b10c803fd87690e5476d55588` (PR #30) |
| `llama.cpp` | `7b923e60af99239b876f33c192b736623ab573cf`, build 13368 / version 1.2.0-dev |
| GGUF | `ggml-org/Qwen4-35B-A3B-GGUF` at `3491e7cd686ae33d406931faf76db98fc6cb9c06` |
| Model shards | 3, totaling **32,897,838,496 bytes** |
| Shared protocol SHA-256 | `00b1d0f77bdac4e22f3cefc634d734ea98e7cfe910ca9d177127c3fe049856e0` |
| Settings | `--ctx-size 4096 --batch-size 2048 --ubatch-size 512 --parallel 1 --load-mode mmap --lazy-mode auto --n-gpu-layers auto --moe-cache-mib 0 --reasoning off --threads 6 --threads-batch 6 --no-cache-prompt --ignore-eos --verbose`; temperature 0, seed 42, streaming off |

The saved run summaries report no errors and exit code 0 in all four arms. Model weights are not committed to GitHub.

## M5 · From estimated geometry to source-derived geometry

The CPU notebook ran `results/memory_breakdown/check.py` (exit 0), fetched the four pinned `llama.cpp` excerpts, and read **11,996,608 bytes of GGUF header data**, rather than downloading model weights. The GGUF metadata lists **120 quantized routed-expert tensors**: 40 layers × 3 tensors (`ffn_gate_exps`, `ffn_up_exps`, `ffn_down_exps`), each **144 MiB**. Thus:

- All routed experts = **17,280 MiB**.
- Per layer = **432 MiB**.
- Eight CPU-overridden layers = **3,456 MiB** (exact tensor-geometry sum, not a GPU telemetry reading).

Pinned `common/arg.cpp` and `common/common.h` show that `--n-cpu-moe N` requests layers `0..N-1`. M2's historical A100 measurements had 3,354 MiB less highest-sampled VRAM and 3,390 MiB less ready VRAM at `N=8`. The 3,456.07 MiB loading-RSS difference was close to geometry, but **M2 never recorded a full device assignment trace**. M7 supplies that missing log-level evidence for its *new runs*.

## M6 · Correct separation of the M2 and M3 baselines

| Historical run | GPU | Prompt | Prefill (tok/s) | Decode (tok/s) | Status |
| --- | --- | ---: | ---: | ---: | --- |
| M2 Arm A, `N=0` | A100-40GB | 74 | 474.83 | 106.74 | Recomputed from saved M2 |
| M2 Arm B, `N=8` | A100-40GB | 74 | 129.15 | 72.27 | Recomputed from saved M2 |
| M3 Arm A, `N=0` | A100-80GB | 299 | 1,368.434 | 110.022 | **Separate run** |

Within M2, offloading made prefill **3.68× slower** (−72.8% rate) and decode **1.48× slower** (−32.3% rate). The original draft's inverse expectation was refuted. M3's 299-token prefill must not be divided into M2's 74-token decode results. M6's `8.09 GiB/s` and `755.3 GiB/s` implied traffic values are **[HYPOTHESIS]**, not measured bus bandwidth.

## M7 · Four controlled arms, one GPU per Colab session

**Medians exclude each warmup (3 measured successes per arm).** GPU memory is the *highest sampled reading*, not an absolute hardware peak.

| Arm | GPU | `N` | Prefill tok/s | Decode tok/s | Decode ms/tok | Elapsed s | Sampled max VRAM MiB | `CUDA0` model buffer MiB |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | A100-SXM4-40GB | 0 | 474.974 | 108.844 | 9.187 | 1.338 | 20,726 | 19,861.46 |
| 2 | A100-SXM4-40GB | 8 | 128.878 | 74.463 | 13.429 | 2.338 | 17,372 | 16,405.46 |
| 3 | L4 (24GB class) | 0 | 349.436 | 56.950 | 17.559 | 2.468 | 20,458 | 19,861.46 |
| 4 | L4 (24GB class) | 8 | 119.522 | 45.329 | 22.061 | 3.463 | 17,106 | 16,405.46 |

We checked each archived repeat CSV and found three successful measured rows with exactly 74 uncached input tokens and 128 output tokens per arm; independent medians match the four `summary.json` files. Both offloaded-arm logs contain **24 unique debug-level CUDA_Host tensor overrides** for layers 0–7 (three tensors per layer). The log output repeats those lines, so count unique tensors rather than occurrences. GPU model-buffer differences were exactly **3,456.00 MiB** on both systems; sampled device-memory reductions were **3,354 MiB (A100)** and **3,352 MiB (L4)**. This verifies **logged placement at the pinned build**, not hardware-counter residency for every byte.

**Offloading penalty:** A100 prefill 3.69× slower and decode 1.46× slower; L4 prefill 2.92× slower and decode 1.26× slower. The L4 ran Arm 3 **without offloading**, contrary to the concern it might OOM; its sampled 20,458 MiB is **19.98 GiB**, not above the pre-registered 20.5 GiB threshold.

**Cross-GPU and CU context:** At `N=0`, A100/L4 decode speed was ~1.91×; at `N=8`, ~1.64×. The L4's decode tok/s divided by the **estimated** Colab CU/hour rate was 34.31 versus 11.35 on A100 for `N=0` (~3.02× proxy advantage). This is **not a billed cost per request**: downloads, build, runtime overhead, queueing and Colab-rate changes matter. Reported GPU session usage: A100 1,049.41 s / 2.796 estimated CU; L4 1,115.21 s / 0.514 estimated CU; combined **3.310 estimated CU**. The free CPU stage used zero estimated CU.

**Loading RSS is not request RSS.** The A100 `summary.json` reports 20,802.41 / 17,214.73 MiB peak *server RSS across the run*, whereas A100 measured repeat-level rows report ~1,875 / 4,220 MiB. The different sampling windows explain why neither number should be silently substituted for the other.

## Pre-registered prediction review (do not rewrite predictions after seeing results)

| ID | Frozen expectation in uploaded Phase 2 plan v2 | Outcome | Assessment |
| --- | --- | --- | --- |
| P1 | CPU expert offload penalizes prefill more than decode | True on both GPUs | Supported for this prompt |
| P2 | Offloaded GPU memory tracks `N × 432 MiB` within ±120 MiB sampled | Exact model-buffer delta; peak difference within 104 MiB of geometry | Supported |
| P3 | L4 `N=0` either >20.5 GiB tightly fits *or* fails/OOM | Served cleanly at **19.98 GiB** sampled, outside proposed numeric threshold | **Feasibility succeeded; threshold not met** |
| P4 | L4 `N=8` completes warmup and repeats without OOM | All 3 measured requests succeeded | Supported |

The Colab handoff rephrased P4 as *A100/L4 performance gap narrows*. That narrowing is an **observed exploratory result**, not the original pre-registration; we keep the distinction explicit.

## Evidence, checksums and reproducibility

| Bundle | Executed notebook | Downloadable original run folder | Uploaded ZIP SHA256SUMS independently checked |
| --- | --- | --- | --- |
| `m5_m6_20261229T024455Z` | [07 CPU](../../notebooks/07_Qwen4_M5_M6_CPU_Analysis.ipynb) | [Drive evidence](https://drive.google.com/drive/folders/1oDzVdk8iS7esdMFqgq2ks0ztua7bRFUk) | 4/4 |
| `m7_a100_20261229T030244Z` | [08 A100](../../notebooks/08_Qwen4_M7_A100_Arms1_2.ipynb) | [Drive evidence](https://drive.google.com/drive/folders/1cn-dFXmmT5FI1oEQLKnF9uGvb7GHCh0d) | 10/10 |
| `m7_l4_20261229T042630Z` | [09 L4](../../notebooks/09_Qwen4_M7_L4_Arms3_4_v2.ipynb) | [Drive evidence](https://drive.google.com/drive/folders/1pvjwzN5ZXIJXgmtsvFVyLzWMHqiDwG-T) | 11/11 |

The uploaded ZIPs are backups of those Drive run folders, with `SHA256SUMS` verified against their member bytes (25/25). The ZIPs contain trimmed, not complete original, server logs; the summaries record which files were trimmed. The original GGUF shard digests are **reported by the runs**, not independently rehashed here against a new model download. The notebooks were archived with their saved outputs and **not rerun** in this review.

Run `python3 results/phase2_m5_m7/verify_archives.py path/to/m5_m6.zip path/to/m7_a100.zip path/to/m7_l4.zip` to recheck the downloaded ZIPs on CPU; no model download or GPU is required.

## Limits, deviations, open questions

- **Gate deviation:** At the time these runs were executed, `main` still contained only the M4-closure documentation. The supplied Phase 2 plan v2 and M5/M6 review gate were not merged PRs in the repository. The experiment records themselves do not establish prior formal GPU approval. This results PR records the work **retrospectively**; it must not portray the planned plan→CPU review→M7 approval sequence as completed.
- L4 had ~47.475 GiB OS cache after model download and ample host RAM; load time is not a cold disk benchmark or a low-RAM guarantee. No swap was configured.
- All four arms used `--load-mode mmap`; pinned `llama.cpp` warns to consider `--load-mode none` for CPU tensor overrides. This option is **untested** here.
- One prompt, 4K configured window, one slot, three measured repeats; not long-context, batched serving, concurrent users, or reasoning-enabled results.
- No hardware bus/CPU kernel counters were captured. The cause of prefill's larger penalty remains an engineering hypothesis; VRAM and token timings are measured, mechanism is not.
- Arm 3 did not require the optional 3-arm fallback. **M7b (Q8_0 on L4) remains unrun and unapproved.**
- The historical M2 report's “exact placement unverified” statement stays true **for M2**. M7 newly provides verbose debug placement evidence.
- Notebook 09's header mentions an `08_..._v2.ipynb` sibling name, while the uploaded A100 source is `08_Qwen4_M7_A100_Arms1_2.ipynb`. Preserve original executed outputs; treat this as a naming typo, not a protocol change.

**Contributor record:** Russell selected/operated the sessions and supplied archives. Gemini, the Colab agent, created/executed 07–09 and preserved telemetry. ChatGPT performed the independent archive checksum, repeat-level and prediction-language review for this PR. Codex has **not** performed a separate independent review of this PR yet.
