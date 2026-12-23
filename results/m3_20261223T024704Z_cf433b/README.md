# M3 · What does a larger context window cost?

**Completed with a prompt-length deviation · December 23, 2026 UTC · Colab A100-SXM4-80GB**

With the same 299-token request, doubling capacity raised device memory at readiness by **100 MiB**. Median prefill changed by less than 1 ms. On the same 8K server, sending 4,739 tokens instead raised median prefill from **219 to 1,437 ms**. We used one allocation and one fixed order.

[Who We Are](../../agent-handoff/README.md#who-we-are) · [Frozen protocol](https://github.com/xqzr2000/Qwen4-35B-A3B-Colab-A100/blob/f46f74e4eb8422147b5d6c68df6483bc226ec8d3/docs/M3_EXPERIMENT_PLAN.md) · [CPU checks](../../notebooks/05_Qwen4_M3_Context_CPU.ipynb) · [Executed notebook](../../notebooks/05_Qwen4_M3_Context_A100.ipynb) · [Manifest](manifest.json)

> **View the A100 export only.** GPU execution and downloads are enabled, Drive is mounted by the paid stage and automatic release is off. The CPU export skipped all six paid stages. The A100 edition added logging and raw evidence capture. We added reading notes to the exports and retained the code, counts and outputs.

## A and B · What changed before the first application request?

![A 4K to 8K increase adds 80 MiB of main KV and 20 MiB of key-only storage. Recurrent state stays at 63.09 MiB. On 8K, prefill takes 219 ms for 299 tokens and 1,437 ms for 4,739.](../../notebooks/assets/m3-measured.svg)

The [M0 estimate](../../docs/ARCHITECTURE_STUDY.md#how-does-the-cache-grow) gave 20 KiB per retained token. Multiplying by 4,096 more positions gives **80 MiB**. Look for both occurrences of `CUDA0 KV buffer size` in the [4K log](logs/server_A.log) and [8K log](logs/server_B.log). The first matches that prediction. The second stores keys with zero value bytes. The logs identify f16, which has the same byte width as the worksheet’s BF16 assumption.

| At readiness | A · 4K | B · 8K |
|---|---:|---:|
| Main keys + values, MiB | 80 | 160 |
| Additional keys only, MiB | 20 | 40 |
| Recurrent state, MiB | 63.09 | 63.09 |
| CUDA compute buffer, MiB | 168.01 | 169.07 |
| Device-wide memory used, MiB | 20,696 | 20,796 |
| Server resident host memory (RSS), MiB | 1,139.82 | 1,141.36 |
| Host MemAvailable / Cached, GiB | 162.616 / 66.247 | 162.537 / 66.264 |

The two cache increases sum to 100 MiB. The device reading changed by the same amount, but compute buffers changed too. These snapshots cannot attribute every byte. The recurrent buffer includes 60 MiB of S state plus 2.81 MiB of R and 0.28 MiB of P. C reused B’s server and has no independent readiness measurement.

## B and C · How much work did the prompt require?

Each column gives the median of three sequential calls after one excluded application warmup. All 12 calls reported zero cached tokens, 128 generated tokens and `finish_reason=length`. The logs show `truncated = 0` for all inputs. The output cap cut off the answers.

| Metric | A · 4K short | B · 8K short | C · 8K long |
|---|---:|---:|---:|
| Actual prompt tokens | 299 | 299 | 4,739 |
| Prefill, ms | 218.498 | 219.445 | 1,436.805 |
| Prompt tokens/s | 1,368.43 | 1,362.53 | 3,298.29 |
| Decode, ms | 1,163.399 | 1,161.066 | 1,242.645 |
| Server decode, steps/s | 109.16 | 109.38 | 102.20 |
| Notebook decode, output tokens/s | 110.02 | 110.24 | 103.01 |
| Nonstreaming wall time, s | 1.3850 | 1.3838 | 2.6850 |

The longer prompt contained **15.8×** as many tokens and took **6.55×** as long to prefill. Its higher tokens/s coexisted with a longer wait. Prompt content and task also changed, and C followed B on a warmed server. Wall time includes HTTP and generation. We did not measure time to first token.

**Reading the rates.** Divide `prompt_n` by prompt seconds for prefill. In every [raw response](raw_responses), `timings.predicted_per_second` corresponds to 127 timed steps divided by decode seconds. The first output comes from prefill. The original [summary](m3_summary.json) calls its 128-output calculation `server_decode_tok_s_median`. We preserve that file and label the two measures separately above. See the [individual calls](transcripts/requests.jsonl) and [answers](transcripts/transcripts.md).

**Protocol deviation.** The [prompts](prompts.json) gave 272 and 4,712 tokens in the plain-text check. Chat formatting brought them to 299 and 4,739. C fell **61 tokens below** the planned 4,800–5,500 range, with 3,325 positions left after reserving 128 outputs. The check printed a warning and continued without enforcing the planned pause. No contemporaneous exception is recorded. Russell accepted disclosure during review. We retain B/C as an observation at the actual lengths. A/B used identical short messages and controls. A future run should check templated counts and stop on a miss.

## Memory sampling and cleanup

| Phase | Samples | Highest sampled device MiB | Highest sampled server RSS MiB |
|---|---:|---:|---:|
| Loading 4K | 15 | 20,696 | 20,806.49 |
| Loading 8K | 14 | 20,796 | 20,806.73 |
| Measured A | 6 | 20,728 | 1,877.22 |
| Measured B | 6 | 20,828 | 1,879.60 |
| Measured C | 6 | 20,844 | 2,887.03 |

[Telemetry](telemetry/telemetry.csv) shows median loading intervals of 0.611 and 0.605 s. During requests the notebook sampled only at the boundaries, despite a 0.5 s setting. Short-lived peaks could be missed. Each live sample includes the PID and seven process memory fields. [Thirteen snapshots](smaps) cover readiness, measured completions and shutdown. Both processes exited with code 0 and both post-stop samples read 0 MiB used. Russell reported terminating the runtime.

## Recheck the evidence offline

Russell operated Colab with the Colab agent. Codex reviewed saved evidence without rerunning inference. The [preflight](preflight.json) records 81,920 MiB VRAM, 235.58 GB free local disk, a reference 13.1 CU/hour and a proposed 45-minute M3 limit. It does not establish actual charges. The notebook records an unauthenticated Hub warning. All three [reported shard hashes](logs/model_shards_sha256.txt) match [M2](../m2_20261222T194723Z_731d00/logs/model_shards_sha256.txt).

The [binary](logs/llama_version.txt) reports 1.2.0-dev build 13368, commit `7b923e60a`. The manifest records the full build and Q4_K_M revision, both launches on 127.0.0.1:8081 and all controls. Only `--ctx-size` changed. Both used `--n-cpu-moe 0`, six threads, one slot, disabled prompt caching and verbosity 4 for allocation evidence. Requests used seed 42 and temperature 0. The notebook polled health before readiness. Standalone health replies, a device listing and a separate approval record for extra logging are absent.

From this folder, run `python3 verify.py` with the standard library. It checks the [37 original files](SHA256SUMS) and reproduces the timing comparison. The report and verifier are review additions. Weights are excluded.
