# fix(peft): keep small expert LoRA ranks on grouped_mm

With top-8 routing, `normalize_moe_lora` turns rank 48 into rank 6. That sends Bridge through a Python loop over experts because BF16 `grouped_mm` needs the rank to be a multiple of 8. This change pads rank 6 to 8 for the matrix multiplies. The trainable weights and LoRA scaling still use rank 6. The grouped path also skips copying tokens when they need no padding.

Median forward + backward time over 15 runs on one H100 with PyTorch 2.14, BF16, rank 6 and 896 tokens per expert across 32 experts.

| Projection | Expert loop | This change |
|---|---:|---:|
| FC1 (2048 → 1536) | 9.13 ms | 0.97 ms |
| FC2 (768 → 2048) | 7.42 ms | 0.96 ms |

The largest relative L2 difference across outputs and gradients was 0.00362.
