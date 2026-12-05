# Two-rank MoE LoRA

Start here. This folder contains the research produced on December 4, 2026, about what to do after the Sink-Null LoRA report.

## The proposed direction

Give each routed expert a narrow private read of its own features, but let all experts write into one wider shared output space. Add their small messages together and expand the result once per token:

`delta D_e = U C_e A_e`

`A_e` is private and narrow, `C_e` chooses that expert's directions inside the shared space, and `U` is shared. The native experts and router stay unchanged. This is a proposal to test, not a demonstrated improvement.

## Read in this order

1. [recommendation.md](recommendation.md) — the method, why it might work, the required baseline, and when to stop.
2. [notes/evidence.md](notes/evidence.md) — what the local Sink-Null experiments actually establish.
3. [notes/sharing.md](notes/sharing.md) — prior work on sharing adapters across native MoE experts.
4. [notes/retention.md](notes/retention.md) — LoRA capacity, forgetting, and subspace-protection literature.
5. [notes/alternatives.md](notes/alternatives.md) — a different sparse-untying experiment that was considered and not selected as the lead direction.

## Related files outside this folder

- Original paper: [docs/report/main.pdf](../docs/report/main.pdf)
- Existing layout results: [GROUPING_EXPERIMENTS.md](../GROUPING_EXPERIMENTS.md), [RESEARCH_NOTES.md](../RESEARCH_NOTES.md), and [RESEARCH_PROPOSAL.md](../RESEARCH_PROPOSAL.md)
- Rank-6 kernel replay: [results/rank6_padding_replay.md](../results/rank6_padding_replay.md)
- Interactive parameter and arithmetic calculator: [routed-lora-budget.canvas.tsx](/home/dev_patel/.cursor/projects/home-dev-patel-lora-research/canvases/routed-lora-budget.canvas.tsx). It remains outside this folder because Cursor only loads canvases from that directory.
