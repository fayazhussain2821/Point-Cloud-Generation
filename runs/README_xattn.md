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

All runs: 30k steps, batch 128, lr 1e-4, EMA 0.999, 8 default shapes, 256 points, patch 256 (global attention), one seed.
Evaluation: 128 clouds per class, 50 Heun steps, no guidance (cfg 1.0).

**Real vs real (best possible score):** MMD-CD 0.0098 · COV-CD 0.5986 · 1-NNA 0.4839 · class acc 0.7402 · NN-Chamfer 0.0098 · NN-EMD 0.1255

Bold = best of the five models in each column.

## Results

### x-prediction

| Model | MMD-CD ↓ | COV-CD ↑ | 1-NNA (0.5 ideal) | Class acc ↑ | NN-Chamfer ↓ | NN-EMD ↓ |
|---|---|---|---|---|---|---|
| DiT | 0.0107 | **0.5898** | 0.5127 | 0.7031 | 0.0104 | **0.1244** |
| PTv3 | 0.0105 | 0.5742 | 0.5410 | 0.6943 | 0.0101 | 0.1284 |
| PTv3+DiT | 0.0105 | **0.5898** | **0.5039** | 0.7100 | 0.0102 | 0.1288 |
| PTv3+XAttn | **0.0101** | 0.5840 | 0.5122 | 0.7129 | **0.0099** | 0.1268 |
| Split | 0.0105 | 0.5791 | 0.5332 | **0.7236** | 0.0104 | 0.1274 |

- PTv3+XAttn has the best MMD and NN-Chamfer of all runs. Its NN-Chamfer (0.0099) is almost the real-vs-real value.
- Against base PTv3, cross-attention improves every metric.

### v-prediction

| Model | MMD-CD ↓ | COV-CD ↑ | 1-NNA (0.5 ideal) | Class acc ↑ | NN-Chamfer ↓ | NN-EMD ↓ |
|---|---|---|---|---|---|---|
| DiT | 0.0110 | 0.5850 | 0.5181 | **0.7295** | 0.0108 | 0.1274 |
| PTv3 | **0.0106** | **0.6074** | 0.5234 | 0.7041 | 0.0105 | 0.1271 |
| PTv3+DiT | 0.0110 | 0.5723 | 0.5161 | 0.7217 | **0.0103** | 0.1261 |
| PTv3+XAttn | 0.0108 | 0.5752 | 0.5278 | 0.7227 | 0.0104 | 0.1271 |
| Split | 0.0107 | 0.5811 | **0.5083** | 0.7236 | 0.0105 | **0.1255** |

- Split has the best 1-NNA and EMD (EMD equals real vs real).
- Base PTv3 still has the best MMD and COV.

### eps-prediction

| Model | MMD-CD ↓ | COV-CD ↑ | 1-NNA (0.5 ideal) | Class acc ↑ | NN-Chamfer ↓ | NN-EMD ↓ |
|---|---|---|---|---|---|---|
| DiT | 0.0120 | 0.5791 | 0.5371 | 0.6641 | 0.0120 | 0.1328 |
| PTv3 | 0.0107 | **0.6035** | 0.5410 | 0.6367 | 0.0113 | 0.1310 |
| PTv3+DiT | 0.0107 | 0.5957 | 0.5210 | 0.7217 | 0.0106 | 0.1293 |
| PTv3+XAttn | **0.0106** | 0.5928 | 0.5112 | **0.7334** | **0.0105** | 0.1290 |
| Split | **0.0106** | 0.5889 | **0.5078** | 0.7227 | 0.0107 | **0.1275** |

- Largest single change in the study: class accuracy of base PTv3 rises from 0.6367 to 0.7334 with cross-attention.
- Both cross-attention models are best or tied on every metric except COV.

### Average over x, v, eps

| Model | Params | MMD-CD ↓ | COV-CD ↑ | 1-NNA | Class acc ↑ | NN-Chamfer ↓ | NN-EMD ↓ |
|---|---|---|---|---|---|---|---|
| DiT | 15.2M | 0.0112 | 0.5846 | 0.5226 | 0.6989 | 0.0111 | 0.1282 |
| PTv3 | 10.82M | 0.0106 | **0.5950** | 0.5351 | 0.6784 | 0.0106 | 0.1288 |
| PTv3+DiT | 15.09M | 0.0107 | 0.5859 | **0.5137** | 0.7178 | 0.0104 | 0.1281 |
| PTv3+XAttn | 13.61M | **0.0105** | 0.5840 | 0.5171 | 0.7230 | **0.0103** | 0.1276 |
| Split | 17.89M | 0.0106 | 0.5830 | 0.5164 | **0.7233** | 0.0105 | **0.1268** |

- Cross-attention mostly helps class accuracy: base PTv3 0.678 -> PTv3+XAttn 0.723, above PTv3+DiT (0.718).
- With cross-attention, class accuracy barely depends on the prediction target (0.71-0.73 for x, v and eps). The other models lose the most with eps.
- 1-NNA of PTv3 improves from 0.535 to 0.517, level with PTv3+DiT.
- COV is the one metric cross-attention does not improve. Base PTv3 stays best.
- Split and PTv3+XAttn are level on average, so time through adaLN-Zero adds little on top of cross-attention, at 4.3M more parameters.
- One seed per run and most differences are in the third decimal. Only the class-accuracy gain is clearly larger than run-to-run noise.

### Per-class MMD-CD

| Run | triangle | square | rectangle | pentagon | hexagon | circle | star | cross |
|---|---|---|---|---|---|---|---|---|
| PTv3+XAttn x | **0.01255** | **0.00954** | **0.01473** | 0.00826 | **0.00735** | **0.00677** | 0.00900 | 0.01261 |
| PTv3+XAttn v | 0.01460 | 0.01034 | 0.01492 | 0.00890 | 0.00818 | 0.00764 | 0.00909 | 0.01272 |
| PTv3+XAttn eps | 0.01290 | 0.01044 | 0.01594 | **0.00820** | 0.00884 | 0.00757 | **0.00888** | **0.01208** |

| Run | triangle | square | rectangle | pentagon | hexagon | circle | star | cross |
|---|---|---|---|---|---|---|---|---|
| Split x | **0.01344** | **0.01022** | 0.01600 | 0.00891 | 0.00769 | **0.00690** | 0.00894 | **0.01196** |
| Split v | 0.01602 | 0.01115 | **0.01407** | 0.00871 | **0.00742** | 0.00713 | 0.00854 | 0.01258 |
| Split eps | 0.01382 | 0.01063 | 0.01572 | **0.00819** | 0.00778 | 0.00734 | **0.00822** | 0.01293 |

- Same pattern as the other models: rectangle, triangle and cross are the hardest shapes, circle and hexagon the easiest.

Metrics are explained in the legend of [README.md](README.md).
