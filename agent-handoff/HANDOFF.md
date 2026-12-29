# Phase 2 M5–M7 · Review handoff

**Updated December 29, 2026.** The M0–M4 architecture study remains complete and preserved in v1.0.0. The subsequent M5–M7 Colab experiment bundles were supplied to ChatGPT and assembled on a **results PR branch** for Russell's review. The new evidence does not rewrite the original release.

[Who We Are](README.md#who-we-are) · [M5–M7 report](../results/phase2_m5_m7/README.md) · [Notebook learning guide](../notebooks/README.md#phase-2--what-we-learned-from-cpu-and-gpu-placement) · [Results index](../results/README.md)

## What was received and independently checked

- **07, M5/M6:** Colab CPU executed; pinned `llama.cpp` excerpts and GGUF headers show 40 layers × 3 routed expert tensors × 144 MiB = 17,280 MiB; the first eight layers represent 3,456 MiB. M2 and M3 were kept strictly distinct in prefill/decode analysis. Original bundle checksums: **4/4**.
- **08, M7 A100-40GB:** Arms 1–2 finished without run errors and recorded 3 measured repeats each. Offloaded CPU expert layers have 24 unique verbose `CUDA_Host` overrides; model GPU buffer reduced by 3,456 MiB. Original bundle checksums: **10/10**.
- **09, M7 L4:** Arms 3–4 finished without run errors and recorded 3 measured repeats each; L4 all-GPU configuration fit without a fallback. The L4 host cache was warm after shard download. Original bundle checksums: **11/11**.
- **Independent work in this review:** recomputed all four M7 medians from saved repeat CSVs, checked 25 SHA-256 member digests against ZIP bytes, inspected server logs for unique override names, reconciled geometric and measured VRAM deltas, and checked the original pre-registered P1–P4 wording. **No new GPU experiment, weight rehash or fresh Colab execution.**

The [three executed notebooks](../notebooks/README.md#phase-2--what-we-learned-from-cpu-and-gpu-placement) are archived as received. Compact derived medians and the [CPU-only ZIP verifier](../results/phase2_m5_m7/verify_archives.py) live beside the [evidence report](../results/phase2_m5_m7/README.md). Original run ZIPs, trimmed logs, and telemetry remain in the linked Drive folders; do not pretend that this PR contains the complete untrimmed raw logs.

## Decisions and caveats to preserve

1. **The planned review gate did not occur on main:** the Colab plan v2 and source handoff were supplied after the runs. The repository at pinned `926b54e` closed M4 and contained no merged Phase 2 gate. Do not backdate approval, invent a missing plan PR, or claim the GPU sessions were triggered by a merged M5/M6 approval.
2. **Pre-registration corrections:** P4 in the original plan meant L4 `--n-cpu-moe 8` completes warmup and repeats; the narrowing hardware gap is additional exploratory observation, not P4. P3's `>20.5 GiB` threshold was not reached (`20,458 MiB ~= 19.98 GiB`) although the feasibility probe succeeded.
3. **Measurements vs mechanism:** source-derived 3,456 MiB geometry; logged CUDA buffer delta exactly 3,456 MiB; highest *sampled* VRAM deltas 3,354/3,352 MiB. Prefill slowdown exceeds decode slowdown, but no hardware counters identify the cause.
4. **Cache and runtime:** L4 had approximately 47.475 GiB of cached host pages after download. All four arms used mmap; loader warns that `--load-mode none` might perform better with overrides. Neither cold-host performance nor `--load-mode none` has been measured.
5. **Spending:** A100 + L4 sessions report **3.310 estimated CUs** (not a billing record). M7b Q8_0 on L4 remains **deferred and not authorized**. Do not run existing 08/09 notebooks from a review task.

## Next agent's work

**Codex: independent results-PR review after Russell requests it.** Check `main` and the PR branch, independently run the CPU-only archive verifier against the **original three ZIPs**, verify files and output metadata remain unchanged, audit all math and predictions, and review links, GitHub notebook rendering and source lines. File a review rather than silently rewriting the original executed notebooks. If review finds an error, document the correction in a follow-up PR commit. Make no GPU allocation or download.

**Russell:** review and merge the results PR only after comfortable with the retrospective gate disclosure. Decide separately whether the new phase warrants an M8 final synthesis/release addendum; v1.0.0 remains the original frozen release.

**Future ChatGPT planning:** propose only a tightly scoped follow-up if a concrete unanswered question matters. Potential candidates are mmap vs non-mmap CPU override performance, long prompts, or optional L4 Q8_0 (M7b). Each needs a fresh experimental protocol, estimated CU budget and Russell's explicit authorization before execution.

## Attribution

- Russell — research decisions, runtime operation and submitted archives.
- Gemini (Colab agent) — M5/M6 and M7 notebooks, GPU execution, log collection and original handoff.
- ChatGPT — this PR's archive checksum and numerical review, reader-facing synthesis and handoff update.
- Codex — recommended subsequent independent PR reviewer; do **not** imply that Codex reviewed these new files already.

[Previous M4 closure and release](../docs/releases/v1.0.0.md) remain authoritative for the first phase.
