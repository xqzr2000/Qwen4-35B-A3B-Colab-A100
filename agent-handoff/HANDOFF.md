# Handoff · Review M3 and choose the next question

**December 23, 2026 UTC** · M0–M3 have evidence. M3 is complete with a documented prompt-length deviation. No further paid run is scheduled.

[Who We Are](README.md#who-we-are) · [Standing guidance](../AGENTS.md) · [Learning log](../docs/LEARNING_PROGRESS.md) · [Results index](../results/README.md) · [M3 review](../results/m3_20261223T024704Z_cf433b/README.md)

## What to carry forward

- Russell and the Colab agent ran the [merged M3 plan](../docs/M3_EXPERIMENT_PLAN.md) on one A100-SXM4-80GB. Codex checked the saved outputs and archives offline. Run `python3 results/m3_20261223T024704Z_cf433b/verify.py` from the repository root.
- A and B used identical 299-token messages. Doubling capacity added 80 MiB of main KV and 20 MiB of key-only allocation. Ready device usage rose 100 MiB. Recurrent state stayed at 63.09 MiB.
- B and C shared an 8K process. Median prefill rose from 219 to 1,437 ms. The 4,739-token input missed the 4,800 minimum. The notebook printed a warning and continued. Russell accepted reporting the deviation during review.
- Keep the server’s 127 timed steps separate from the notebook’s 128 outputs. Request memory samples bracketed each call. Keep the separate 80 GB exploration outside M3.
- Read the saved A100 exports without running them. They enable paid work. The [original Colab handoff](https://github.com/xqzr2000/Qwen4-35B-A3B-Colab-A100/blob/f46f74e4eb8422147b5d6c68df6483bc226ec8d3/agent-handoff/HANDOFF.md) is archived for provenance.

## Next discussion with Russell

Review the [illustrated walkthrough](../notebooks/README.md#m3--capacity-and-prompt-work) and decide whether M4 synthesis can answer the remaining questions from existing evidence. Exact M2 placement remains unverified. Any new experiment needs its own plan and spending decision. For future prompt studies, verify chat-formatted counts before measurements, enforce the stop rule and sample throughout generation.
