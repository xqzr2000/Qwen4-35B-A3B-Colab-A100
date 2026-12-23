# M4 · Independent CPU review

**December 23, 2026 UTC** · Reviewed by Codex · Accepted for completed M4 study

[Study synthesis](../../docs/M4_SYNTHESIS.md) · [Plan at merge](https://github.com/xqzr2000/Qwen4-35B-A3B-Colab-A100/blob/e354c90b7e1ed7d945c55d13435e0577193540fb/docs/M4_SYNTHESIS_PLAN.md) · [Who we are](../../agent-handoff/README.md#who-we-are)

## Two editions, two executions

1. **[Original Colab export](../../notebooks/06_Qwen4_M4_Colab_Original.ipynb) · view only.** The Colab agent, powered by Gemini, prepared and executed it for Russell. Only the filename changed. Its SHA-256 is `f8e9818a9648c81cfd61ca7002c3ef45516a524f8d8fcfc746e4ab55441b10ca`. The first code cell can clone the repository and change its checkout. The export contains known errors listed below.
2. **[Reviewed CPU edition](../../notebooks/06_Qwen4_M4_Synthesis_CPU.ipynb) · use this version.** Codex first reproduced the original calculations locally, skipping the Colab bootstrap. Codex then ran the corrected version from beginning to end in a fresh Jupyter kernel on Linux x86_64 with Python 3.12.14, NumPy 2.3.5, pandas 2.2.3 and Matplotlib 3.10.8. All 11 code cells executed, including the three plotted figures.

The merged plan and the original export identify `e354c90b7e1ed7d945c55d13435e0577193540fb` ([PR #22](https://github.com/xqzr2000/Qwen4-35B-A3B-Colab-A100/pull/22)). The export contains 12 executed code cells numbered 2–13. Its output reports Python 3.13.18 at 04:35:41 UTC. Notebook metadata says Python 3.11.2 and some cell timestamps fall around 04:31 UTC. We retain both records. We cannot resolve that discrepancy or independently establish the Colab hardware allocation from those fields. The new run records its own environment.

## Checks performed

| Evidence | Check | Outcome |
| --- | --- | --- |
| [M0](../../notebooks/02_Qwen4_Architecture_Walkthrough_CPU.ipynb) | Read saved CPU outputs and checked the scope of the toy example | Routing and residual shapes are teaching examples |
| [M1](../m1_20261222T062337Z/README.md) | 6 digests including the A100 export | 20,726 MiB highest sampled GPU memory |
| [M2](../m2_20261222T194723Z_731d00/README.md) | 12 digests, 8 calls, 90 samples and summary | −3,354 MiB and −32.29% median notebook decode |
| [M3](../m3_20261223T024704Z_cf433b/README.md) | 37 digests, launch controls and 12 requests | +100 MiB at readiness and 61-token shortfall |
| [Bonus](../bonus_a100_80gb_20261223T031653Z/README.md) | 64 digests, 9 launches and 18 responses | +15,344 MiB highest sampled GPU memory for Q8_0 |

All four commands exited with code 0 and empty stderr. Section 3 of the reviewed edition retains their output. The 119 digest checks establish agreement with the archived lists. The weight files, exact GPU billing, live expert placements and actual near-limit context behavior remain outside this review.

## Corrections readers can verify

- **Prompt counts.** The original bonus table subtracted 68 cached tokens from 4 already evaluated tokens. In the [response](../bonus_a100_80gb_20261223T031653Z/raw_responses/b2_q4km_lazy_auto_warm.json), `usage.prompt_tokens = timings.cache_n + timings.prompt_n`. The corrected analysis checks all 18 responses, including three repeats (72 = 68 + 4) and both second quantization questions (72 = 13 + 59).
- **Cache scope.** The [four-slot 4K log](../bonus_a100_80gb_20261223T031653Z/logs/b3_q4_k_m_ctx4096.server.log) records 80 + 20 MiB of unified KV storage in total. Recurrent state is a separate 252.38 MiB allocation. The original per-slot KV interpretation would quadruple the observed number.
- **Startup and sampling.** Q8_0 recorded 36,234 MiB at readiness and 36,264 MiB as the highest sample. The updated code requires a ready row and includes completion samples. The bonus logs show cleanup messages. We found no saved process exit codes for those launches.
- **Interpretation and readability.** The revised figures separate RSS phases, cache allocations, prefill time, file bytes and sampled device use. Captions give the rate denominators and caveats. Lazy-mode timings and throughput changes remain specific to the observed inputs and order.

## Repeat the review

Use a full Git clone with the plan commit in local history and unchanged historical inputs. Have Python 3.10+, Git, GNU sha256sum, Jupyter, NumPy, pandas and Matplotlib installed before going offline. From the repository root, run the four [archive checks](../README.md) or open the reviewed notebook in Jupyter and run all cells in a fresh CPU kernel. For a separate executed copy with Jupyter nbconvert installed, use

```bash
jupyter nbconvert --to notebook --execute notebooks/06_Qwen4_M4_Synthesis_CPU.ipynb \
  --output 06-local-review.ipynb --output-dir .
```

The notebook checks tracked inputs against the merged plan revision before executing the archived verifiers. A missing revision, changed input or failed check warrants investigation. The analysis reads the historical notebooks as JSON. It never runs their code or changes the checkout.
