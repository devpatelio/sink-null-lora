"""Build the colleague-facing progress post (PDF) from docs/figures/*.png.
  <venv with reportlab>/bin/python scripts/build_blog.py  ->  docs/blog/sink_experts_progress.pdf
Numbers are copied from RESULTS.md (the same values the figures plot); update both together."""
import os

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import inch
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (Image, KeepTogether, ListFlowable, ListItem, Paragraph, SimpleDocTemplate, Spacer,
                                Table, TableStyle)

ROOT = "/home/dev_patel/lora_research"
FIG = f"{ROOT}/docs/figures"
OUT = f"{ROOT}/docs/blog/sink_experts_progress.pdf"
FONTS = "/opt/conda/lib/python3.10/site-packages/matplotlib/mpl-data/fonts/ttf"
pdfmetrics.registerFont(TTFont("Sans", f"{FONTS}/DejaVuSans.ttf"))
pdfmetrics.registerFont(TTFont("Sans-Bold", f"{FONTS}/DejaVuSans-Bold.ttf"))
pdfmetrics.registerFont(TTFont("Sans-Oblique", f"{FONTS}/DejaVuSans-Oblique.ttf"))
pdfmetrics.registerFontFamily("Sans", normal="Sans", bold="Sans-Bold", italic="Sans-Oblique", boldItalic="Sans-Bold")

INK, INK2, RULE, BLUE = colors.HexColor("#191919"), colors.HexColor("#666666"), colors.HexColor("#e6e6e6"), colors.HexColor("#257de0")
body = ParagraphStyle("body", fontName="Sans", fontSize=9.6, leading=14.2, textColor=INK, spaceAfter=7, alignment=TA_LEFT)
small = ParagraphStyle("small", parent=body, fontSize=8.2, leading=11.5, textColor=INK2, spaceAfter=4)
h1 = ParagraphStyle("h1", parent=body, fontName="Sans-Bold", fontSize=19, leading=24, spaceAfter=4)
sub = ParagraphStyle("sub", parent=body, textColor=INK2, fontSize=10, spaceAfter=14)
h2 = ParagraphStyle("h2", parent=body, fontName="Sans-Bold", fontSize=12.5, leading=17, spaceBefore=12, spaceAfter=5)
h3 = ParagraphStyle("h3", parent=body, fontName="Sans-Bold", fontSize=10, leading=14, spaceBefore=6, spaceAfter=3)
cap = ParagraphStyle("cap", parent=small, spaceBefore=2, spaceAfter=12)
cell = ParagraphStyle("cell", parent=body, fontSize=8.6, leading=11.5, spaceAfter=0)
cellb = ParagraphStyle("cellb", parent=cell, fontName="Sans-Bold")

W = letter[0] - 2 * 1.0 * inch
S = []


def P(t, st=body):
    S.append(Paragraph(t, st))


def bullets(items, st=body):
    S.append(ListFlowable([ListItem(Paragraph(t, st), leftIndent=12, bulletColor=INK2) for t in items],
                          bulletType="bullet", start="•", leftIndent=12, bulletFontSize=8, spaceAfter=6))


def fig(name, caption, width=W):
    from reportlab.lib.utils import ImageReader
    iw, ih = ImageReader(f"{FIG}/{name}.png").getSize()
    S.append(KeepTogether([Image(f"{FIG}/{name}.png", width=width, height=width * ih / iw), Paragraph(caption, cap)]))


def table(rows, widths, header=True):
    data = [[Paragraph(c, cellb if (header and i == 0) else cell) for c in r] for i, r in enumerate(rows)]
    t = Table(data, colWidths=widths, hAlign="LEFT")
    t.setStyle(TableStyle([("LINEBELOW", (0, 0), (-1, 0), 0.8, INK2), ("LINEBELOW", (0, 1), (-1, -1), 0.4, RULE),
                           ("VALIGN", (0, 0), (-1, -1), "TOP"), ("TOPPADDING", (0, 0), (-1, -1), 4),
                           ("BOTTOMPADDING", (0, 0), (-1, -1), 4), ("LEFTPADDING", (0, 0), (-1, -1), 3)]))
    S.append(t)
    S.append(Spacer(1, 10))


# ------------------------------------------------------------------------------------------------------------ text
P("Where RL fine-tuning forgets in MoE-LoRA", h1)
P("Progress notes for colleagues · 4 Dec 2026 · draft, some runs still in flight", sub)

P("TL;DR", h2)
bullets([
    "When RL with LoRA makes <b>Qwen3-30B-A3B</b> forget general knowledge, the damage sits in <b>3 of its 6,144 expert "
    "slots</b>, the “super experts”. Zeroing their LoRA brings MMLU fully back to the base model: +0.82 [+0.43, +1.20] "
    "points, n = 14,042.",
    "The mechanism is the <b>attention sink</b>. Gating those experts at the first token alone gives 86% of the "
    "recovery; gating them everywhere else gives none. Without intervention, RL spends 20–33% of its early-layer update "
    "on the sink direction, 146–256× chance.",
    "<b>The method:</b> leave those experts out of the LoRA <i>during training</i>. MMLU stays at base on both seeds, "
    "with no measurable math cost, using 0.05% of the slots and no data or hyperparameters. A data-free detector finds "
    "exactly these 3 experts.",
    "<b>Not working yet:</b> removing the experts <i>after</i> training has an unpredictable math cost (+2.85 to "
    "−3.02 points). On a second model (OLMoE, SFT) no expert gate helps, while a 4× lower learning rate recovers 86% "
    "of the forgetting. Forgetting on Qwen depends on the seed.",
])

P("Setup", h2)
P("Qwen3-30B-A3B-Base (48 layers × 128 experts, top-8 routing). GRPO on DAPO-math with LoRA on the expert MLPs only: "
  "one shared adapter per layer, rank 768, 30 steps. Forgetting is MMLU 5-shot (14,042 questions); the task is DAPO "
  "held-out accuracy (500 problems). All comparisons are paired bootstraps over items with 95% CIs. Each test's "
  "success rule was written down before its result existed, and deviations are logged.")
P("<b>Terms.</b> <i>Super experts</i> (Su et al., 2025) are a handful of experts that produce huge activations; "
  "pruning them breaks the model. The <i>attention sink</i> is the first token, which most attention heads park "
  "attention on. <i>Post-hoc</i> means changing the adapter after training; <i>during training</i> means the gate is "
  "on while RL runs.", small)

P("1 · Forgetting is real, and it is localized", h2)
P("Two of the three large-step RL runs lost about 0.9 MMLU points, a clear effect at n = 14,042. Zeroing the LoRA on "
  "the 3 super experts puts both back at the base model. Training with those experts gated from the start ends at "
  "base too. In absolute terms this is under a point. But RL is known to forget little (Shenfeld et al.'s “RL's "
  "Razor”), and published MoE-LoRA methods report gains of +0.3 to +2.2 points (in SFT). So a full, statistically "
  "clean recovery from 0.05% of the slots is a real result, not noise.")
fig("f1_forgetting_recovery", "Figure 1. MMLU change vs the base model. Seed 7 didn't forget at all, so there was "
    "nothing to recover; both gates sit at base there too.")

P("2 · The mechanism: it runs through the attention sink", h2)
P("We gated the super experts on different subsets of tokens. At token 0 only, we got 86% of the MMLU recovery "
  "(CI 59–115%) and 95% of the WikiText-KL reduction. On every token except token 0, essentially nothing. Feeding all "
  "151,669 token ids through the model one at a time shows why: every first token is routed through these experts, "
  "and from layer 2 on their input at token 0 is a single direction.")
fig("f2_sink_dissociation", "Figure 2. Share of the whole-expert effect recovered when the gate acts on only some "
    "tokens.")
P("The trained adapters show the same thing. Without the gate, 19–33% of the update in layers 1–3 lies along that "
  "one sink direction, 146–256× chance, on both seeds. With the gate during training it drops to chance. (Credit "
  "to a second research agent for proposing this diagnostic; the numbers here were recomputed.)")
fig("f3_sink_alignment", "Figure 3. Share of the adapter's layer-1–3 update along the sink direction (log scale). "
    "OLMoE shows no such alignment; see “What isn't working”.")

P("3 · The method: detect sink experts, exclude them during training", h2)
bullets([
    "<b>Detect, with no data:</b> feed every token id at position 0. Flag experts that (a) receive the first token "
    "for at least half of all ids and (b) produce outlier outputs, within the first 75% of layers. On Qwen this returns "
    "exactly the 3 super experts. On OLMoE it returns 6, overlapping the activation rule from the super-experts paper.",
    "<b>Exclude:</b> set those experts' LoRA scale to 0 while training. That is 0.05% of slots, and the adapter still "
    "merges like normal LoRA.",
    "<b>Result (Qwen, seed 42):</b> MMLU +0.85 [+0.46, +1.23] over the ungated run, ending at 80.99 vs base 81.01. "
    "Math held-out +1.25 (not significant). Answer churn vs base was 142 lost / 139 gained, against 436 / 314 "
    "ungated. <b>Seed 7:</b> at base, math +0.65. <b>Pooled over both seeds:</b> +0.35 [+0.09, +0.62] over "
    "ungated.",
])
fig("f4_detector", "Figure 4. Detector output. Blue = flagged. Hatched = late-layer experts, which also have huge "
    "token-0 outputs but are excluded by the depth cutoff.")
fig("f5_method_vs_posthoc", "Figure 5. Removing the experts after training has an unpredictable math cost (not shown: "
    "the α362 checkpoint gained +2.85); gating during training was never negative. On seed 42, Sink-Null recovers all "
    "of the mask's MMLU gain (+1.01).")

P("What's working", h2)
table([
    ["Claim", "Evidence", "Strength"],
    ["Forgetting localizes to 3 / 6,144 slots", "Post-hoc mask → base in both forgetting runs (+0.82, +1.02)", "Strong"],
    ["It runs through the attention sink", "Token-0 gating 86% vs 0%; KL 95% vs 6%; update 146–256× chance-aligned", "Strong (Qwen)"],
    ["Training-time gating prevents it, free", "MMLU = base on 2 seeds; math +1.25 / +0.65", "Good (2 seeds)"],
    ["Data-free detector", "Exactly the 3 super experts on Qwen; plausible set on OLMoE", "Good, but needed a fix"],
    ["Layout doesn't matter at matched step size", "Shared vs per-expert all 44–46% math at matched α/√r", "Good"],
], [1.9 * inch, 3.4 * inch, 1.2 * inch])

P("What isn't working, and why", h2)
table([
    ["What", "Result", "Likely why"],
    ["Post-hoc removal", "Math +2.85 (α362 s42), −0.95 (α256 s42), −3.02 (s7): unpredictable",
     "The sink edit carries part of the math gain as well as the forgetting, so cutting it out afterwards can take both"],
    ["Sink-Null (project out only the sink direction)",
     "Same as masking: KL identical; MMLU +1.01 (s42, R = 1.23; random direction R = −0.20); math −2.62 (s7)",
     "Nearly everything these experts do runs through that one direction"],
    ["Token-0-only gating as a more surgical fix", "Keeps 56 of 314 gained answers vs 57 for whole-expert",
     "Gains and losses both run through the sink"],
    ["Second model (OLMoE, SFT)", "No sink alignment; all 4 expert gates null over 3 seeds (best +0.16); a random gate is worse (−0.85). A 4× lower lr recovers 86% and raises GSM8K (+2.87)",
     "Not sink strength (normalized, 1,096× vs Qwen's 1,170×). The forgetting there is a step-size artifact of over-stepped SFT, not sink-mediated"],
    ["Seed robustness", "Ungated seed 7 didn't forget (+0.06)",
     "Forgetting is seed-dependent at this step size; the gate is a guard, not a cure"],
    ["Detector rule", "As written, also flagged 6 layer-46 experts",
     "Late layers have their own massive activations; fixed with the source paper's depth cutoff (margin is thin)"],
], [1.75 * inch, 2.1 * inch, 2.65 * inch])

P("In flight", h2)
bullets([
    "OLMoE: <b>our training-time gate with the 6 detected experts</b>, 3 seeds, plus post-hoc variants. Given the "
    "other gate results, we expect a null; it is pre-registered and runs anyway.",
    "DeepSeek-V2-Lite (single sink expert, L3 E54): an RL run in a separate workstream.",
    "SFT stress test on Qwen (MetaMathQA) on a separate A100 node, where forgetting should be larger.",
], small)

P("Where I'd love your input", h2)
bullets([
    "<b>Forgetting regime.</b> On Qwen, forgetting is seed-dependent and small. Is there a better-known setup "
    "(longer RL, a different reward, a different benchmark than MMLU) where RL forgetting is reliable?",
    "<b>Prior work.</b> Have you seen the “update aligned with the sink direction” diagnostic, or attention-sink effects "
    "on fine-tuning, written up anywhere?",
    "<b>OLMoE.</b> If not the sink, where would you look for forgetting in a model with weak super experts? Cheap "
    "experiments welcome.",
    "<b>A better fix?</b> Projecting out only the sink direction <i>during training</i> (rather than after) might keep "
    "these experts useful for other tokens. Worth it, or is whole-expert gating good enough?",
    "<b>Late-layer experts.</b> Any intuition for why layer-46 experts also produce massive token-0 outputs?",
    "<b>Framing.</b> Does “mechanism + targeted method + a test of when it applies” read as a solid contribution "
    "to you, or would you push it somewhere else?",
])
P("Full numbers, pre-registrations and code: RESULTS.md, docs/superpowers/specs/2026-12-02-sensitivity-probe.md, "
  "docs/POSTER_OUTLINE.md and scripts/ in the project directory.", small)


def footer(c, d):
    c.saveState()
    c.setFont("Sans", 7.5)
    c.setFillColor(INK2)
    c.drawString(inch, 0.6 * inch, "Where RL fine-tuning forgets in MoE-LoRA · progress notes, 4 Dec 2026")
    c.drawRightString(letter[0] - inch, 0.6 * inch, str(d.page))
    c.restoreState()


os.makedirs(os.path.dirname(OUT), exist_ok=True)
SimpleDocTemplate(OUT, pagesize=letter, leftMargin=inch, rightMargin=inch, topMargin=0.9 * inch, bottomMargin=0.9 * inch,
                  title="Where RL fine-tuning forgets in MoE-LoRA", author="").build(S, onFirstPage=footer, onLaterPages=footer)
print("wrote", OUT)
