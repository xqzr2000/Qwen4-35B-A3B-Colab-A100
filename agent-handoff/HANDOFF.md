# M4 · Results ready for Russell’s review

**December 23, 2026 UTC** · CPU execution and independent review finished. Acceptance and merge are pending. No release tag or further GPU work is proposed.

[Who We Are](README.md#who-we-are) · [Frozen plan](../docs/M4_SYNTHESIS_PLAN.md) · [Results index](../results/README.md) · [Learning log](../docs/LEARNING_PROGRESS.md)

## What changed

[PR #22](https://github.com/xqzr2000/Qwen4-35B-A3B-Colab-A100/pull/22) merged the plan at `e354c90b7e1ed7d945c55d13435e0577193540fb`. The **Colab agent, powered by Gemini**, prepared and ran the [original export](../notebooks/06_Qwen4_M4_Colab_Original.ipynb) for Russell. View that file only. Its bootstrap can change a local checkout.

Codex verified the archives, reproduced the reported error and executed the [corrected notebook](../notebooks/06_Qwen4_M4_Synthesis_CPU.ipynb) on CPU. The [review](../results/m4_review/README.md) records all 119 digest checks, the original file hash, runtime metadata differences, corrected cache counts and the distinction between unified KV and recurrent allocations. Historical notebooks and run directories remain unchanged.

## Decision for Russell

1. Read [the synthesis](../docs/M4_SYNTHESIS.md) and [illustrated walkthrough](../notebooks/README.md). Check the connection to CS336 Track 3, the distinction between a dense layer and a dense model, and the explanation of quantization.
2. Review notebook 06 and the [evidence limits](../results/m4_review/README.md). The M2 comparison leaves final placement unresolved. M3 missed its minimum by 61 tokens. Bonus launches used four slots and at most 1,841 prompt tokens. Two questions provide limited quality evidence.
3. Accept and merge the results PR if satisfied, or request revisions. Record completion only after acceptance. Any new hardware experiments or release decision are separate.
