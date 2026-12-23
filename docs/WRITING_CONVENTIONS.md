# Writing and Authorship Convention

**Scope:** Reader-facing README files, illustrated guides, educational explanations, project motivations, and reflections. Formal experiment reports, provenance logs, release records, agent instructions, and historical archived plans may use neutral or third-person attribution when it improves auditability. Preserve the original archived evidence rather than rewriting its authorial voice.

[Who We Are](../agent-handoff/README.md#who-we-are)

## Perspective

**One narrator, honest collaboration:** In educational and reflective writing, tell the learning journey from my perspective. “I” identifies the human learner; “we” identifies genuine shared work with AI collaborators. Do not switch into referring to me as “Russell” halfway through that first-person narrative.

| Context | Voice | Example |
| --- | --- | --- |
| My curiosity, learning goals, experiences, decisions and reflections | **I / my** | “I wanted to understand why sparse compute still requires access to many weights.” |
| Shared research, experiment design, coding, troubleshooting, testing, review and documentation | **We / our** | “We compared requested CPU expert placement against the GPU-first baseline.” |
| Specific agent contribution | **Name the agent** | “Codex checked the archived logs and corrected the worksheet.” |
| My individual action in a first-person guide | **I**, with collaborator credit where applicable | “I ran the Colab notebook with help from the Colab agent.” |
| Formal evidence logs and independent reviews | **Neutral or explicit third-person provenance** | “Russell approved the run; Codex checked the archive.” |
| General technical explanations | **Neutral factual voice** | “The decoder alternates attention and recurrent layers.” |

## Attribution and evidence

1. **“We” describes actual collaboration**, not equal authorship, identical roles, or joint physical execution of every action.
2. I set the learning goals, select or approve the experiments, make budget and publication decisions, and review the results. We should not portray those personal choices as decisions made by AI agents on my behalf.
3. AI agents contribute substantially to research, code, technical explanations, debugging, evidence review, and writing. Credit specific agents when their role matters; do not imply that I independently wrote or verified their work.
4. **First person does not authorize invented experience.** Only use “I” for personal observations or reflections I supplied, confirmed, or subsequently reviewed and adopted. If uncertain, state the artifact or measurable fact without guessing how I felt.
5. Describe measurements, assumptions, deviations, and limitations accurately. A plan is not a completed experiment, a smoke test is not a benchmark, and an independent CPU rerun is not an A100 rerun.
6. In reader-facing documents, keep **I** for the personal story and **we** for shared work throughout. Formal logs, preserved transcripts, frozen releases, handoffs, and audit reports can retain third-person names for provenance; do not silently rewrite historical records.
7. Link major guides and reports to [Who We Are](../agent-handoff/README.md#who-we-are), and identify contributor-specific actions close to the evidence.
8. Use ordinary dates in prose. Preserve machine-generated UTC timestamps, commit identifiers, folder names, and log metadata exactly as recorded; do not add UTC to every narrative date.
9. **Describe the lived event, not a later report about the event.** In the learning narrative, prefer “I asked two questions, and the replies felt fast and smooth to me” over “I later confirmed that the model answered successfully and described it as fast.” Keep how that claim was verified or preserved in a separate evidence link or technical record. Do not upgrade a subjective impression into a measured result.

## Relationship to the existing CS336 work

Track 3 provides the already-completed training, SFT/DPO and Colab T4 chat baseline. In this Qwen4 project, I wanted to learn a different architecture, and we worked together to investigate MoE design and inference behavior. Keep that motivation distinct from the evidence we gathered.

See [README](../README.md), [Why this project changed](../why-and-what.md), [Illustrated walkthrough](../notebooks/README.md), and [CS336 Track 3](https://github.com/xqzr2000/Stanford-CS336-Llama-Adaptation).
