# Exploring an A100-80GB allocation

**December 23, 2026 UTC · Exploratory tests outside M3**

Russell reports that he rarely gets a high-RAM A100 on Colab. When he received an A100-SXM4-80GB, he asked the Colab agent to use the opportunity for additional tests and approved a **60-minute bonus budget**. The Colab agent designed and ran the tests. Codex checked the archived evidence offline. We keep these observations separate from the [controlled M3 protocol](../../docs/M3_EXPERIMENT_PLAN.md).

The [summary](bonus_summary.json) records **9.76 minutes** for the explorer, an estimated **2.132 CU** at 13.1 CU/hour. That estimate covers the bonus code only. Russell reported ending the runtime manually. The notebook left automatic release disabled.

[Who We Are](../../agent-handoff/README.md#who-we-are) · [Explorer source](../../notebooks/bonus_a100_80gb_explorer.ipynb) · [Execution output in the final cell](../../notebooks/05_Qwen4_M3_Context_A100_bonus.ipynb) · [Raw replies](raw_responses) · [Logs](logs) · [Telemetry](telemetry/telemetry.csv)

> **View saved outputs only.** The explorer has all three experiments enabled and can download 49 GB of additional weights. The combined export includes the earlier M3 run and executes an external notebook in its last cell. Those earlier cells do not represent a repeat. Public copies include reader notes and omit the private account balance. The explorer source has no embedded execution outputs.

## 1 · How much did the configured window reserve?

At each setting we sent a 47-token question followed by a 1,841-token prompt. Both had zero cached tokens. The four Q4_K_M servers accepted their configured windows, including 131,072. **The largest input used only 1.4% of that window.** Full-length processing, retrieval accuracy and near-limit memory remain untested.

| Configured tokens | Main KV + keys only, MiB | Ready MiB | Highest sampled MiB including completion | Medium prefill tok/s | Medium decode steps/s |
|---:|---:|---:|---:|---:|---:|
| [16,384](logs/b1_q4km_ctx16384.server.log) | 320 + 80 | 21,202 | 21,250 | 2,923.95 | 97.79 |
| [32,768](logs/b1_q4km_ctx32768.server.log) | 640 + 160 | 21,618 | 21,666 | 2,914.17 | 98.04 |
| [65,536](logs/b1_q4km_ctx65536.server.log) | 1,280 + 320 | 22,508 | 22,556 | 2,917.81 | 96.30 |
| [131,072](logs/b1_q4km_ctx131072.server.log) | 2,560 + 640 | 24,336 | 24,384 | 2,925.09 | 96.30 |

Ready device usage rose **3,134 MiB (3.06 GiB)** from 16K to 128K. Logged cache storage rose 2,800 MiB and the CUDA compute buffer grew from 184.73 to 518.33 MiB. The recurrent buffer stayed at 252.38 MiB. The server automatically chose **four slots and unified KV**, whereas M3 specified one slot. The two experiments cannot be joined into one controlled curve.

The JSON summary captures 24,366 MiB during the 128K medium request. The CSV also records 24,384 MiB on its final `:done` row. We include those completion samples throughout. Device readings are sparse and may miss transient peaks.

## 2 · What changed with lazy reads?

At 4K, the [auto](logs/b2_q4km_lazy_auto.server.log) and [on](logs/b2_q4km_lazy_on.server.log) logs both enable lazy reads for the 10,986 MiB `per_layer_token_embd.weight` tensor. The [off log](logs/b2_q4km_lazy_off.server.log) lacks that line.

| Lazy mode | Load s | First wall s | Repeat wall s | First / repeat decode steps/s |
|---|---:|---:|---:|---:|
| off | 10.49 | 1.720 | 1.375 | 100.92 / 105.43 |
| auto | 8.15 | 1.601 | 1.290 | 104.20 / 105.29 |
| on | 8.15 | 1.606 | 1.274 | 103.18 / 106.92 |

The repeat [reused 68 tokens](raw_responses/b2_q4km_lazy_auto_warm.json) out of 72 in every mode. The server evaluated only four new prompt tokens. The first call was first for that process, with unknown OS cache warmth. One launch per mode and a fixed order leave the cause of the timing differences unresolved.

## 3 · Could Q8_0 serve the same questions?

| At 4K | Load s | Startup MiB | Highest sampled MiB | Arithmetic / bat-and-ball decode steps/s |
|---|---:|---:|---:|---:|
| [Q4_K_M](logs/b3_q4_k_m_ctx4096.server.log) | 8.14 | 20,890 | 20,920 | 94.66 / 104.23 |
| [Q8_0](logs/b3_q8_0_ctx4096.server.log) | 15.31 | 36,234 | 36,264 | 96.10 / 105.85 |

Q8_0 loaded and generated both answers. Its highest sampled reading was **15,344 MiB higher**. Both variants correctly identified 391 as composite and the ball as costing $0.05. See the [complete responses](transcripts/b3_q8_vs_q4_comparison.md). The second request reused 13 tokens on both servers and produced 126 and 150 output tokens respectively. Two questions with different output lengths cannot establish quality equivalence or a throughput advantage.

## Rechecking the evidence

The source records `ggml-org/llama.cpp` commit `7b923e60af99239b876f33c192b736623ab573cf` and `ggml-org/Qwen4-35B-A3B-GGUF` revision `3491e7cd686ae33d406931faf76db98fc6cb9c06`. The execution output reports successful hash checks for all three Q8_0 shards totaling 49,003,965,856 bytes. Weights are excluded. The servers used loopback port 8081, mmap, `--n-gpu-layers 999`, reasoning off, temperature 0 and seed 42. The two questions ran once per configuration. Each rate comes from the server timing fields.

Run `python3 verify.py` in this directory to check the [64 archived files](SHA256SUMS), reconcile all 18 requests against the summary and inspect the device samples across nine launches. See also the [process memory snapshots](smaps). The verifier and report were added during review.
