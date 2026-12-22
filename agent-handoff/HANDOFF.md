# M2 follow-up for the Colab agent

**Russell can paste this section directly into the Colab chat.**

> Please look for **existing evidence only** from the December 22, 2026 A100 run `m2_20261222T194723Z_731d00`. I ended the runtime. Use our previous chat, saved notebook outputs and any already accessible project exports or Drive checkpoints. Don’t start or reconnect to a runtime, mount Drive, download weights, build, launch a server or spend compute units. If you can’t access a location, say so.
>
> The plan was merged in [PR #13](https://github.com/xqzr2000/Qwen4-35B-A3B-Colab-A100/pull/13) at `4d05225e8c628d112ddec77fa021152d40917208`. Both profiles ran on the same A100. A requested `--n-cpu-moe 0` (PID 11461) and B requested `--n-cpu-moe 8` (PID 11649). The servers ran from 20:05:00 to 20:05:42 UTC on port 8081. The CPU prep run `m2_20261222T193907Z_9a656e` is separate.
>
> Codex already has both executed notebooks and all 13 files from `MyDrive/qwen4_runs/m2_20261222T194723Z_731d00/`, including `logs/llama_server_A.log` (4,904 bytes) and `logs/llama_server_B.log` (5,465 bytes). **Please do not resend those files.** Both logs show verbosity 3. B reports a CPU override with mmap, but the logs omit tensor names and final buffer assignments.
>
> 1. Look for any **additional** original startup output, verbose loader logs, terminal captures or allocation dumps from **both** profiles. Search for `buffer type overridden`, `blk.`, `ffn_`, `exps`, `assigned to device`, `offloaded` and `model buffer size`. We need evidence of the selected buffers for expert weights in blocks 0–7, plus any spillover or other placement changes under `--n-gpu-layers auto`. A count of offloaded layers alone cannot establish that.
> 2. If already saved, include per-process memory maps or `smaps_rollup` snapshots tagged by PID and phase, and original API response JSON or token traces. These would help interpret the RSS and output differences. They are secondary to the placement logs.
> 3. Return only new, shareable files with their original names, profile, capture time if known, source and any redactions. Keep originals intact. Exclude credentials, private links, session identifiers and unrelated Drive content. Separate original output from any interpretation.
>
> **If nothing else was saved, a short reply is enough.** Tell me which locations you checked, what you couldn’t access and whether any extra logging was enabled. Do not reconstruct missing output or rerun the experiment. I’ll take your reply back to Codex.

## Where the review stands

The [M2 comparison](../results/m2_20261222T194723Z_731d00/README.md) is complete for the two requested configurations. **M2 remains open for exact placement verification.** The Colab notebook redirects both server output streams to the supplied logs. With the runtime gone and default verbosity, extra evidence may never have been recorded.

If more evidence surfaces, Codex should match it to each launch before revising the conclusion. If nothing survives, Russell can accept the limited comparison or discuss a separate diagnostic plan with ChatGPT. The [pinned help](../results/m2_20261222T194723Z_731d00/logs/llama_help.txt) lists debug verbosity 5. Any future capture would have its own run ID and could only establish placement for that new run. M3 context testing still needs its own plan and approval.

[Who We Are](README.md#who-we-are) · [Standing instructions](../AGENTS.md) · [M2 plan](../docs/M2_EXPERIMENT_PLAN.md) · [Learning log](../docs/LEARNING_PROGRESS.md)
