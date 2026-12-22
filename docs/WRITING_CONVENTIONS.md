# Writing and Authorship Convention

**Scope:** current project READMEs, plans, architecture studies, experiment reports, and learning journals. The original December 6 L4 plans remain historical documents; their headers point readers to our current narrative.

[Who We Are](../agent-handoff/README.md#who-we-are)

## Perspective

| Context | Voice | Example |
| --- | --- | --- |
| Shared research direction, plans, code, investigations, decisions and documented project results | **We / our** | “We revised the L4 plan after completing Track 3.” |
| Personal motivation, emotional reactions or learning reflections authored or adopted by Russell | **I / my**, clearly labeled as Russell’s words | “Russell’s reflection: I initially thought…” |
| Individual action or ownership that affects attribution | Identify the actual contributor | “Russell renamed the repository after our discussion.” |
| AI-assisted drafting or implementation | Disclose AI contribution without pretending the AI experienced the work | “AI agents prepared the draft and code; Russell reviewed the plan.” |
| General technical facts | Neutral factual voice is fine; do not force every sentence to use ‘we’ | “The decoder contains alternating attention mechanisms.” |

## Attribution and evidence

1. **“We” means collaborative process**, not equal authorship or joint physical execution of every action.
2. Russell sets goals, supplies questions and constraints, makes decisions, and reviews or performs experiments. Do not invent the person who performed a task; when unknown, describe the artifact or process neutrally.
3. AI agents write substantial documentation and may contribute research, code, analysis and debugging. Name a specific agent only when that identification adds relevant provenance; otherwise say “AI agents.”
4. AI-drafted first-person reflections must be reviewed and adopted by Russell before being published as his personal experience. Otherwise use collaborative or attributed language.
5. Do not claim experiments have run merely because they are planned or code has been generated. Report model revisions, hardware, commands, logs and limitations where possible.
6. Do not refer to Russell as “the owner” or toggle between third-person “Russell” and first-person “I” in the same collective narrative.
7. In new guides, reports and notebooks, link to the shared statement in `agent-handoff/README.md#who-we-are`. Credit specific contributions alongside the work.

## Relationship to the existing CS336 work

Track 3 provides the already-completed training, SFT/DPO and Colab T4 chat baseline. Our Qwen A100 project shifts to MoE architecture and focused inference investigation. Maintain that distinction, and describe performed work and planned work accurately.

See [README](../README.md), [Why this project changed](../why-and-what.md), and [CS336 Track 3](https://github.com/xqzr2000/Stanford-CS336-Llama-Adaptation).
