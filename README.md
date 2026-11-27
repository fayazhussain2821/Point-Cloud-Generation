## DiT architecture
![DiT architecture](runs/visual/dit.png)

## PTv3 simple architecture
![PTv3 architecture](runs/visual/ptv3.png)

## PTv3 + DiT architecture combined
![PTv3 + DiT architecture](runs/visual/ptv3_dit.png)

## PTv3 + cross-attention architecture
Time and class enter through cross-attention in every block.
![PTv3 + cross-attention architecture](runs/visual/ptv3_xattn.png)

## PTv3 + DiT split architecture
Time enters through adaLN-Zero, class through cross-attention, in every block.
![PTv3 + DiT split architecture](runs/visual/ptv3_dit_xattn.png)

Diagrams of the two cross-attention models are generated with `python make_diagrams.py`.

## Model settings:
1. Data: 256 points, full rotation, scale 0.6 - 1.0, translation ±0.3, jitter 0.01
2. Flow matching: clamp 0.05, label dropout 0.1
3. Optimisation: AdamW, lr 1e-4 no schedule, weight decay 0, batch 128, gradient clipping 1.0, EMA 0.999, 10k 0r 30k steps
4. Models: DiT with --dim 320 --heads 5 --depth 8 (15.2M param), and PTv3 and PTv3+DiT with --patch 256 (about 10M and 15.09M param), PTv3+XAttn and Split with --patch 256 (13.61M and 17.89M param)
5. Sampling and evaluation: Heun with 50 steps, no guidance, 128 clouds per class

## Results
- DiT, PTv3, PTv3+DiT: [runs/README.md](runs/README.md)
- PTv3+XAttn and Split, compared with all three: [runs/README_xattn.md](runs/README_xattn.md)
