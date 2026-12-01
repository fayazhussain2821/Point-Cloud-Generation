# PTv3 with cross-attention conditioning: x, v and eps prediction (30k steps)

Two PTv3 models conditioned with cross-attention, compared with DiT, PTv3 and PTv3+DiT from [README.md](README.md).

## Setup

| | PTv3 | PTv3+DiT (`ptv3_dit`) | PTv3+XAttn (`ptv3_xattn`) | Split (`ptv3_dit_xattn`) |
|---|---|---|---|---|
| Time | added once at the input | adaLN-Zero in every block | cross-attention in every block | adaLN-Zero in every block |
| Class | added once at the input | adaLN-Zero in every block | cross-attention in every block | cross-attention in every block |
| Output head | LayerNorm + linear | adaLN-modulated | LayerNorm + linear | adaLN-modulated |
| Parameters | 10.82M | 15.09M | 13.61M | 17.89M |

Cross-attention block (both new models, every encoder and decoder block):

- Placed after the patch self-attention, with a residual: `h = h + xattn(norm(h), ctx)`.
- Every point is a query. The condition tokens are the keys and values.
- Heads of 16 channels, full block width. The output projection is zero-initialised, so every block starts as the identity.
- The class becomes 4 learned tokens instead of 1. With a single key, softmax gives it weight 1 for every point, so cross-attention would only add the same vector to all points (a per-class bias).
- PTv3+XAttn: condition tokens = [time token, 4 class tokens] (5 tokens), LayerNorm. No adaLN anywhere.
- Split: condition tokens = 4 class tokens. Time goes through adaLN-Zero (shift, scale, gate on xCPE, attention and MLP) as in `ptv3_dit`.

Training is identical to the other runs: 30k steps, batch 128, lr 1e-4, EMA 0.999, 8 default shapes, 256 points, patch 256 (global attention), training seed 0.
Evaluation (same scripts as the other runs):
- 128 clouds per class, 50 Heun steps, no guidance (cfg 1.0)
- 5 noise seeds scored by mean ± std
- Classifier accuracy with the same classifier (trained with fixed seeds, 1.0 on real clouds)

**Real vs real (best possible score):** MMD-CD 0.0098 · COV-CD 0.5986 · 1-NNA 0.4839 · class acc 0.7402 · NN-Chamfer 0.0098 · NN-EMD 0.1255

Bold = best of the five models in each column.

## Evaluation results

### x-prediction

| Model | MMD-CD ↓ | COV-CD ↑ | 1-NNA (0.5 ideal) | Class acc ↑ | NN-Chamfer ↓ | NN-EMD ↓ |
|---|---|---|---|---|---|---|
| DiT | 0.0112 ± 0.0002 | 0.5867 ± 0.0095 | 0.5204 ± 0.0077 | 0.6959 ± 0.0094 | 0.0109 ± 0.0003 | **0.1268 ± 0.0007** |
| PTv3 | 0.0104 ± 0.0001 | 0.5820 ± 0.0139 | 0.5309 ± 0.0096 | 0.6918 ± 0.0111 | 0.0102 ± 0.0002 | 0.1282 ± 0.0006 |
| PTv3+DiT | 0.0105 ± 0.0002 | 0.5867 ± 0.0060 | 0.5224 ± 0.0153 | **0.7275 ± 0.0037** | 0.0104 ± 0.0001 | 0.1282 ± 0.0010 |
| PTv3+XAttn | **0.0101 ± 0.0001** | **0.5945 ± 0.0091** | 0.5184 ± 0.0077 | 0.7184 ± 0.0050 | **0.0099 ± 0.0002** | 0.1274 ± 0.0010 |
| Split | 0.0106 ± 0.0001 | 0.5932 ± 0.0108 | **0.5146 ± 0.0087** | 0.7234 ± 0.0135 | 0.0102 ± 0.0003 | 0.1278 ± 0.0008 |
| *Real vs real* | *0.0098* | *0.5986* | *0.4839* | *0.7402* | *0.0098* | *0.1255* |

- PTv3+XAttn has the lowest MMD and NN-Chamfer of all runs (NN-Chamfer 0.0099, real 0.0098).

### v-prediction

| Model | MMD-CD ↓ | COV-CD ↑ | 1-NNA (0.5 ideal) | Class acc ↑ | NN-Chamfer ↓ | NN-EMD ↓ |
|---|---|---|---|---|---|---|
| DiT | 0.0107 ± 0.0001 | 0.5887 ± 0.0186 | **0.5021 ± 0.0129** | 0.7217 ± 0.0111 | 0.0107 ± 0.0002 | 0.1268 ± 0.0009 |
| PTv3 | 0.0107 ± 0.0003 | 0.5850 ± 0.0068 | 0.5181 ± 0.0183 | 0.7135 ± 0.0161 | 0.0106 ± 0.0003 | 0.1274 ± 0.0011 |
| PTv3+DiT | 0.0108 ± 0.0004 | 0.5842 ± 0.0066 | 0.5137 ± 0.0142 | 0.7152 ± 0.0051 | 0.0108 ± 0.0003 | 0.1278 ± 0.0013 |
| PTv3+XAttn | **0.0105 ± 0.0002** | 0.5898 ± 0.0030 | 0.5099 ± 0.0118 | 0.7260 ± 0.0142 | **0.0104 ± 0.0001** | 0.1267 ± 0.0007 |
| Split | 0.0106 ± 0.0001 | **0.5906 ± 0.0090** | 0.5108 ± 0.0110 | **0.7277 ± 0.0127** | **0.0104 ± 0.0002** | **0.1261 ± 0.0011** |
| *Real vs real* | *0.0098* | *0.5986* | *0.4839* | *0.7402* | *0.0098* | *0.1255* |

### eps-prediction

| Model | MMD-CD ↓ | COV-CD ↑ | 1-NNA (0.5 ideal) | Class acc ↑ | NN-Chamfer ↓ | NN-EMD ↓ |
|---|---|---|---|---|---|---|
| DiT | 0.0117 ± 0.0003 | 0.5801 ± 0.0137 | 0.5293 ± 0.0133 | 0.6809 ± 0.0106 | 0.0118 ± 0.0004 | 0.1310 ± 0.0015 |
| PTv3 | 0.0111 ± 0.0002 | 0.5883 ± 0.0105 | 0.5571 ± 0.0033 | 0.6287 ± 0.0207 | 0.0116 ± 0.0001 | 0.1313 ± 0.0009 |
| PTv3+DiT | 0.0108 ± 0.0001 | **0.5998 ± 0.0082** | **0.5147 ± 0.0136** | 0.7105 ± 0.0109 | 0.0107 ± 0.0002 | 0.1284 ± 0.0007 |
| PTv3+XAttn | **0.0106 ± 0.0002** | 0.5881 ± 0.0039 | 0.5330 ± 0.0111 | **0.7160 ± 0.0068** | **0.0104 ± 0.0002** | 0.1279 ± 0.0008 |
| Split | 0.0107 ± 0.0002 | 0.5875 ± 0.0145 | 0.5210 ± 0.0076 | 0.7105 ± 0.0102 | 0.0106 ± 0.0001 | **0.1278 ± 0.0017** |
| *Real vs real* | *0.0098* | *0.5986* | *0.4839* | *0.7402* | *0.0098* | *0.1255* |

### Average over x, v, eps

| Model | Params | MMD-CD ↓ | COV-CD ↑ | 1-NNA (0.5 ideal) | Class acc ↑ | NN-Chamfer ↓ | NN-EMD ↓ |
|---|---|---|---|---|---|---|---|
| DiT | 15.2M | 0.0112 | 0.5852 | 0.5173 | 0.6995 | 0.0111 | 0.1282 |
| PTv3 | 10.82M | 0.0107 | 0.5851 | 0.5354 | 0.6780 | 0.0108 | 0.1290 |
| PTv3+DiT | 15.09M | 0.0107 | 0.5902 | 0.5169 | 0.7177 | 0.0106 | 0.1281 |
| PTv3+XAttn | 13.61M | **0.0104** | **0.5908** | 0.5204 | 0.7201 | **0.0102** | 0.1273 |
| Split | 17.89M | 0.0106 | 0.5904 | **0.5155** | **0.7205** | 0.0104 | **0.1272** |
| *Real vs real* | | *0.0098* | *0.5986* | *0.4839* | *0.7402* | *0.0098* | *0.1255* |

- These distance metrics barely separate the PTv3 models with per-block conditioning (PTv3+DiT, PTv3+XAttn, Split). Most differences are within one std.
- PTv3+XAttn has the best average MMD, COV and NN-Chamfer.
- Both cross-attention models lift the nearest-reference class accuracy of base PTv3 from 0.678 to 0.720, level with PTv3+DiT (0.718).

### Per-class MMD-CD (mean over 5 seeds)

| Run | triangle | square | rectangle | pentagon | hexagon | circle | star | cross |
|---|---|---|---|---|---|---|---|---|
| PTv3+XAttn x | **0.01287** | **0.00978** | **0.01509** | **0.00827** | **0.00735** | **0.00687** | **0.00851** | **0.01223** |
| PTv3+XAttn v | 0.01343 | 0.01021 | 0.01580 | 0.00849 | 0.00778 | 0.00704 | 0.00876 | 0.01278 |
| PTv3+XAttn eps | 0.01316 | 0.01013 | 0.01511 | 0.00859 | 0.00795 | 0.00777 | 0.00901 | 0.01286 |

| Run | triangle | square | rectangle | pentagon | hexagon | circle | star | cross |
|---|---|---|---|---|---|---|---|---|
| Split x | **0.01370** | **0.01029** | 0.01593 | **0.00860** | **0.00785** | **0.00711** | 0.00865 | 0.01272 |
| Split v | 0.01374 | 0.01061 | **0.01540** | 0.00874 | 0.00788 | 0.00716 | 0.00909 | **0.01238** |
| Split eps | 0.01409 | 0.01058 | 0.01554 | 0.00861 | 0.00838 | 0.00748 | **0.00859** | 0.01257 |

- Same pattern as the other models: rectangle, triangle and cross are the hardest shapes, circle and hexagon the easiest.

## Confusion matrix (classifier accuracy)

- Same classifier as for the other runs (trained on augmented real clouds, 1.0 on real clouds).
- 128 clouds per class × 5 noise seeds, matrix counts summed over the seeds (640 clouds per class).

| Model | x | v | eps | average |
|---|---|---|---|---|
| DiT | 0.9383 ± 0.0088 | 0.9764 ± 0.0053 | 0.9221 ± 0.0083 | 0.9456 |
| PTv3 | 0.8992 ± 0.0044 | 0.9414 ± 0.0090 | 0.6168 ± 0.0221 | 0.8191 |
| PTv3+DiT | **0.9836 ± 0.0033** | 0.9785 ± 0.0054 | 0.9611 ± 0.0068 | 0.9744 |
| PTv3+XAttn | 0.9664 ± 0.0034 | 0.9705 ± 0.0055 | 0.8141 ± 0.0171 | 0.9170 |
| Split | 0.9799 ± 0.0052 | **0.9863 ± 0.0012** | **0.9748 ± 0.0039** | **0.9803** |

| Run | top 3 mix-ups |
|---|---|
| PTv3+XAttn x | circle → hexagon (69), pentagon → square (25), hexagon → pentagon (16) |
| PTv3+XAttn v | circle → hexagon (61), hexagon → pentagon (19), pentagon → square (13) |
| PTv3+XAttn eps | **pentagon → square (152)**, **hexagon → square (95)**, **hexagon → pentagon (95)** |

| Run | top 3 mix-ups |
|---|---|
| Split x | circle → hexagon (42), pentagon → hexagon (18), pentagon → square (7) |
| Split v | circle → hexagon (37), rectangle → triangle (5), hexagon → pentagon (4) |
| Split eps | circle → hexagon (49), hexagon → pentagon (15), cross → star (9) |

- **Split v is the best run of all 15** (0.986 ± 0.001), and Split eps (0.975) is the best eps run by a clear margin (PTv3+DiT eps 0.961).
- **Split is the most robust to the prediction space:** 0.975–0.986, against 0.961–0.984 for PTv3+DiT.
- **PTv3+XAttn fixes most of base PTv3** (average 0.819 → 0.917, eps 0.617 → 0.814) but stays below PTv3+DiT, mainly because eps is still weak. Its eps errors go towards shapes with fewer sides (pentagon/hexagon/circle → square).
- **Circle → hexagon is the leading mix-up of every good run**, as for PTv3+DiT. Split has slightly fewer (37–49) than PTv3+DiT (44–55).

## Observations

- Classifier accuracy is the metric that separates the models. MMD, COV and EMD barely do.
- **Time through adaLN-Zero matters, class through cross-attention helps on top:**
  1. Split (time adaLN, class cross-attention) 0.980
  2. PTv3+DiT (time and class adaLN) 0.974
  3. PTv3+XAttn (time and class cross-attention) 0.917
  4. PTv3 (time and class at the input) 0.819
- Without adaLN for time (PTv3+XAttn), eps-prediction fails most. The noise level is the same for every point, and a global modulation passes it to every block more reliably than a token the points must attend to.
- Split costs 2.8M parameters more than PTv3+DiT (17.89M vs 15.09M), so part of the small gain may come from capacity.
- One training seed per model. The std is over noise seeds only and does not include training-seed variance.
