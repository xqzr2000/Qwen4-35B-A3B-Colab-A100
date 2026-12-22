# Handoff to Hosting-Qwen · Plan the M3 context study

**December 22, 2026 · M2 complete with a documented limitation.** Russell merged [PR #14](https://github.com/xqzr2000/Qwen4-35B-A3B-Colab-A100/pull/14). The search for additional M2 records is closed. The next step is a planning discussion with ChatGPT. No M3 run or paid compute has been approved.

[Who We Are](README.md#who-we-are) · [Standing instructions](../AGENTS.md) · [Learning log](../docs/LEARNING_PROGRESS.md) · [M2 evidence](../results/m2_20261222T194723Z_731d00/README.md) · [Study 2 outline](../docs/EXPERIMENTS.md#study-2--context-length-behavior-m3)

## Prompt for Russell to paste into ChatGPT

> Read AGENTS.md, agent-handoff/HANDOFF.md and docs/LEARNING_PROGRESS.md from the same main commit at https://github.com/xqzr2000/Qwen4-35B-A3B-Colab-A100. We accepted M2 as a comparison of requested configurations. Exact expert placement remains unverified.
>
> Help me design M3. Start by asking what we want to learn about the configured context window and the actual number of prompt tokens. Explain what each comparison can show, then help me choose the smallest useful test. Use the M0 cache estimate to make a prediction and the M2 review to decide what evidence to save. After we agree, draft a plan for Codex to check against docs/EXPERIMENTS.md. Include controls, CPU preparation, cost and stop conditions, and how to interpret missing evidence. Keep this discussion at the planning stage.

## Two questions to separate

| Question | A comparison to discuss | What to inspect |
| --- | --- | --- |
| Does reserving a larger window cost memory before a request? | Start fresh servers with 4,096 and 8,192 token limits. Keep the same short prompt for both. | Compare cache allocation logs and device memory at readiness, before the application warmup. |
| What does processing more tokens cost? | Keep the 8,192 token window fixed. Compare a shorter prompt with a longer one that leaves room for the answer. | Compare actual prompt tokens, prefill time, decode rate and memory during requests. |

The shared short prompt at 8,192 could serve both comparisons. If we only run near-limit prompts at each window size, the results describe the combined change. The [project outline](../docs/PROJECT_PLAN.md#milestone-gates) leaves 16K conditional on feasibility.

The [M0 worksheet](../docs/ARCHITECTURE_STUDY.md#how-does-the-cache-grow) predicts **80 MiB more KV storage** for 4,096 additional retained tokens at 20 KiB per token. Its 60 MiB recurrent component stays fixed. A server that reserves cache up front might show the increase at startup and little change as the prompt grows. Total device VRAM includes other allocations.

## Lessons to carry forward

- **Check the evidence before timing.** M2’s default logs showed a CPU override without naming individual buffers. For M3, check whether startup logs expose actual context capacity, placement and cache sizes. Decide in advance which claims remain possible if fields are missing.
- **Compare like phases.** M2’s server RSS ordering reversed between loading and measured calls. Mark loading, readiness, warmup, measured requests and shutdown separately. Keep the model, build, placement policy and concurrency fixed.
- **Count the work.** M2 generated 256 versus 223 tokens under the same cap. Save token counts, cached tokens, finish reasons, raw timings and the decode formula. For time to first token, define a streaming measurement separately from total latency.
- **Check the export before releasing the runtime.** Reopen the saved notebook and verify that the commands, logs, responses, telemetry, failures and shutdown evidence are readable without the VM. Record gaps while they can still be investigated.

Russell and ChatGPT choose the comparison. Codex reviews the draft and opens a separate plan PR. After Russell merges that plan, the Colab agent prepares on CPU and waits for Russell’s explicit approval before paid work.
