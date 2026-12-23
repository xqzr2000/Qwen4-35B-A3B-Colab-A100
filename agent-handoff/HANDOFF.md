# Completed Qwen4 architecture study · v1.0.0 handoff

**December 23, 2026 UTC** · M0–M4 accepted; architecture-focused phase complete. No additional GPU work is authorized.

[Who We Are](README.md#who-we-are) · [Evidence synthesis](../docs/M4_SYNTHESIS.md) · [Independent review](../results/m4_review/README.md) · [Release notes](../docs/releases/v1.0.0.md)

## Completion decision

Russell accepted the M4 CPU synthesis after [PR #23](https://github.com/xqzr2000/Qwen4-35B-A3B-Colab-A100/pull/23) merged. The Colab agent, powered by Gemini, produced the original CPU synthesis notebook; Codex independently verified the four prior archives, corrected analysis mistakes and executed the [reviewed edition](../notebooks/06_Qwen4_M4_Synthesis_CPU.ipynb). The [review record](../results/m4_review/README.md) documents **119 successful file-digest checks** and the distinction between the original and corrected notebooks.

M0 architecture, M1 live inference, M2 placement comparison, M3 context comparison, bonus A100-80GB exploration and M4 synthesis are now complete **within their recorded evidence limits**. The archival run folders, original notebooks and frozen milestone plans remain unchanged.

## Publication

The [v1.0.0 notes](../docs/releases/v1.0.0.md) define the release's scope and reproducibility instructions. A one-time GitHub Actions publication workflow verifies the four archives and publishes v1.0.0 once the closure PR is merged to main. If the workflow cannot publish due to repository Actions permissions, Russell can create the same GitHub Release using the prepared notes. Verify the published release rather than assuming the workflow succeeded.

## After the release

The [walkthrough](../notebooks/README.md) was rewritten as the main learning page, and the [memory breakdown](../results/memory_breakdown/README.md) was added as a post-release analysis. Both use the existing archives. Neither changes the v1.0.0 conclusions or authorizes a GPU run.

## Questions we intentionally leave open

- **M2:** exact device assignment of routed expert tensors was not traced. The later memory breakdown supports the requested placement by size.
- **M3:** the longer prompt missed the planned 4,800-token minimum by 61 tokens.
- **Bonus:** a configured 128K context was exercised only with short prompts; lazy-read timing was confounded by prompt reuse; two Q4/Q8 answers cannot establish quality parity.
- **Telemetry:** GPU readings are highest sampled values, not continuously captured true peaks.

These are transparent limitations, not incomplete acceptance gates. Any future experiment needs its own question, protocol, approval and evidence review. **Do not run saved A100 notebooks or start paid Colab jobs as part of release verification.**

## For a reader or future collaborator

Start with the [illustrated walkthrough](../notebooks/README.md), then [M4's synthesis](../docs/M4_SYNTHESIS.md), then the [results index](../results/README.md). To reproduce our archive checks without Qwen4 weights, follow the [offline verification guide](../results/m4_review/README.md#repeat-the-review). Retain the project's [human–AI authorship convention](README.md#who-we-are).
