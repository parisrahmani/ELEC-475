# Lab 5 results: sketch-to-photo retrieval

Test-set results of every full run. Each run folder holds the files the notebook saved:
`results.json` (settings and test scores), `history.json` (per-epoch log), `curves.png` and `class_guesses.png`.
Model weights (`best.pt`) and the large retrieval figures are not in git; they are in the shared Drive `runs/` folder.

All runs: DINOv3 ViT-S/16 (`facebook/dinov3-vits16-pretrain-lvd1689m`), all 12 blocks trained, batch 128,
20 epochs unless listed, NVIDIA T4 on Colab. Settings not listed are the notebook defaults.

| Run | Change | R@1 | R@5 | R@10 | cat R@1 | p2s R@1 | class acc | minutes | vs base | Commit | Folder |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Raw DINOv3 (no training) | — | 14.7 | 37.3 | 48.7 | 39.5 | 36.6 | – | – | -25.4 | – | `baseline_dinov3-vits16-pretrain-lvd1689m.json` |
| Base | — | 40.2 | 79.0 | 90.6 | 88.1 | 56.5 | 86.4 | 34.7 | base | `f8a9bd4` | `dinov3-vits16-pretrain-lvd1689m_blocks12_aug-none` |
| Base, seed 1 | `SEED=1` | 40.4 | 79.5 | 91.0 | 88.6 | 55.4 | 86.5 | 27.0 | +0.2 | `86275b5` | `dinov3-vits16-pretrain-lvd1689m_blocks12_aug-none_seed1_seed1` |
| A: strong aug | `AUG='strong'` | 36.1 | 77.1 | 89.9 | 88.4 | 50.5 | 86.9 | 34.6 | -4.0 | `195844d` | `dinov3-vits16-pretrain-lvd1689m_blocks12_aug-strong_augstrong` |
| B: triplet + class | `LOSS='triplet_cls'` | 14.8 | 48.9 | 68.8 | 73.6 | 20.2 | 80.9 | 32.8 | -25.3 | `195844d` | `dinov3-vits16-pretrain-lvd1689m_blocks12_aug-none_tripletcls` |
| A + B | `AUG='strong'`, `LOSS='triplet_cls'` | 14.6 | 49.0 | 68.5 | 73.6 | 21.2 | 81.5 | 34.3 | -25.6 | `195844d` | `dinov3-vits16-pretrain-lvd1689m_blocks12_aug-strong_augstrong_tripletcls` |
| C: A without flip | `AUG='strong_noflip'` | 40.1 | 79.1 | 90.5 | 88.3 | 55.4 | 86.3 | 28.3 | -0.0 | `86275b5` | `dinov3-vits16-pretrain-lvd1689m_blocks12_aug-strong_noflip_augnoflip` |
| D: hard negatives | `HARD_NEG_K=4` | 44.4 | 80.2 | 89.5 | 85.3 | 57.0 | 83.0 | 26.8 | +4.3 | `86275b5` | `dinov3-vits16-pretrain-lvd1689m_blocks12_aug-none_hardneg4` |
| D, seed 1 | `HARD_NEG_K=4`, `SEED=1` | 44.1 | 80.5 | 89.8 | 85.2 | 59.8 | 83.1 | 27.0 | +4.0 | `86275b5` | `dinov3-vits16-pretrain-lvd1689m_blocks12_aug-none_seed1_hardneg4_seed1` |
| D, 40 epochs | `HARD_NEG_K=4`, `EPOCHS=40` | 43.0 | 78.6 | 87.5 | 82.5 | 55.0 | 81.7 | 54.3 | +2.9 | `86275b5` | `dinov3-vits16-pretrain-lvd1689m_blocks12_aug-none_hardneg4_ep40` |

R@1/5/10 = sketch → exact photo; cat R@1 = sketch → photo of the right class; p2s R@1 = photo → its own sketch;
class acc = Task 6 class-from-list accuracy (%). "vs base" = R@1 minus the base run's R@1 (unrounded values).

## Run names
- **A**: strong sketch augmentation (flip, ±10° rotation, ±5% shift, 0.9–1.1 scale).
- **B**: triplet + classification loss (cosine triplet, margin 0.2, all in-batch negatives; linear class head).
- **C**: A without the horizontal flip.
- **D**: same-class hard negatives (`HARD_NEG_K=4`: 32 classes × 4 photos per batch).
- The run "D, seed 1" was saved with `RUN_TAG='seed1'`; its folder was renamed afterwards to show that it is a hard-negative run.
