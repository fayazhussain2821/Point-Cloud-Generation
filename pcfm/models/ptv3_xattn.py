"""PTv3 with cross-attention conditioning (two variants).

The backbone, serialization, patch attention, xCPE, pooling and U-Net are reused from ptv3.py unchanged; only the
block type and the output head differ.

  PointPTv3XAttn     time AND class enter through cross-attention (DiT paper, Sec. 3.2, "cross-attention block").
                     Condition tokens = [time token, class tokens]. No adaLN anywhere.
  PointPTv3DiTXAttn  "split" conditioning (as in PixArt-alpha): time enters through adaLN-Zero (shift, scale, gate),
                     class enters through cross-attention.

Cross-attention: every point is a query; the condition tokens are the keys and values. Placed after the patch
self-attention, with a residual, and its output projection is zero-initialised (the block starts as the identity).

The class is turned into `cls_tokens` tokens instead of one: with a single key, softmax gives it weight 1 for every
point, so cross-attention would collapse to adding the same vector to all points (= a per-class bias).

Size: both models use full-width cross-attention (xattn_ratio=1.0, heads of 16 channels): PointPTv3XAttn about 13.6M
parameters, PointPTv3DiTXAttn about 17.9M. xattn_ratio < 1 makes the cross-attention narrower (0.25 gives about 15.8M
for the split model, close to ptv3_dit's 15.09M).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from pcfm.models.layers import FourierEmbed, TimestepEmbedder, modulate
from pcfm.models.ptv3 import XCPE, PatchAttention, PTv3
from pcfm.models.ptv3_dit import ModulatedHead


class CrossAttention(nn.Module):
    """points (B,N,dim) attend to condition tokens (B,T,cond_dim) -> (B,N,dim).
    Attention runs in a space of width dim*ratio (heads of 16 channels); ratio < 1 lowers the parameter count."""

    def __init__(self, dim, cond_dim, ratio=1.0, head_dim=16):
        super().__init__()
        self.inner = max(int(dim * ratio), head_dim)
        self.heads, self.hd = self.inner // head_dim, head_dim
        self.q = nn.Linear(dim, self.inner)
        self.kv = nn.Linear(cond_dim, 2 * self.inner)
        self.proj = nn.Linear(self.inner, dim)
        nn.init.zeros_(self.proj.weight); nn.init.zeros_(self.proj.bias)

    def forward(self, h, ctx):
        B, N, _ = h.shape
        T, H, d = ctx.shape[1], self.heads, self.hd
        q = self.q(h).view(B, N, H, d).transpose(1, 2)                             # (B,H,N,d)
        k, v = self.kv(ctx).view(B, T, 2, H, d).permute(2, 0, 3, 1, 4)             # (B,H,T,d) each
        out = F.scaled_dot_product_attention(q, k, v)                              # (B,H,N,d)
        return self.proj(out.transpose(1, 2).reshape(B, N, self.inner))


class ClassTokens(nn.Module):
    """class id -> `n` learned tokens; row num_classes is the null class (classifier-free guidance)"""

    def __init__(self, num_classes, cond_dim, n):
        super().__init__()
        self.n, self.cond_dim = n, cond_dim
        self.table = nn.Embedding(num_classes + 1, n * cond_dim)
        nn.init.normal_(self.table.weight, std=0.02)

    def forward(self, y):
        return self.table(y).view(-1, self.n, self.cond_dim)


class XAttnBlock(nn.Module):
    """xCPE -> LN -> patch self-attention -> LN -> cross-attention -> LN -> MLP, residuals everywhere"""

    def __init__(self, dim, heads, patch, grid_res, mlp_ratio=4.0, cond_dim=256, xattn_ratio=1.0):
        super().__init__()
        self.cpe = XCPE(dim, grid_res)
        self.norm1 = nn.LayerNorm(dim)
        self.attn = PatchAttention(dim, heads, patch)
        self.norm_x = nn.LayerNorm(dim)
        self.xattn = CrossAttention(dim, cond_dim, xattn_ratio)
        self.norm2 = nn.LayerNorm(dim)
        hid = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(dim, hid), nn.GELU(), nn.Linear(hid, dim))

    def forward(self, h, st, order_i, c):                          # c = dict(ctx=(B,T,cond_dim))
        h = h + self.cpe(h, st["cell"])
        h = h + self.attn(self.norm1(h), st["perm"][order_i], st["inv"][order_i])
        h = h + self.xattn(self.norm_x(h), c["ctx"])
        return h + self.mlp(self.norm2(h))


class AdaLNXAttnBlock(nn.Module):
    """Anja's AdaLNBlock (adaLN-Zero, 7 outputs incl. the xCPE gate) driven by time only, plus cross-attention to the
    class tokens between self-attention and MLP. The cross-attention is not modulated (as in PixArt-alpha)."""

    def __init__(self, dim, heads, patch, grid_res, mlp_ratio=4.0, cond_dim=256, xattn_ratio=1.0):
        super().__init__()
        self.cpe = XCPE(dim, grid_res)
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False)
        self.attn = PatchAttention(dim, heads, patch)
        self.norm_x = nn.LayerNorm(dim)
        self.xattn = CrossAttention(dim, cond_dim, xattn_ratio)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False)
        hid = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(dim, hid), nn.GELU(), nn.Linear(hid, dim))
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(cond_dim, 7 * dim))
        nn.init.zeros_(self.ada[1].weight); nn.init.zeros_(self.ada[1].bias)     # adaLN-Zero

    def forward(self, h, st, order_i, c):                          # c = dict(t=(B,cond_dim), ctx=(B,T,cond_dim))
        perm, inv = st["perm"][order_i], st["inv"][order_i]
        g0, s1, sc1, g1, s2, sc2, g2 = self.ada(c["t"]).chunk(7, dim=-1)
        h = h + g0.unsqueeze(1) * self.cpe(h, st["cell"])
        h = h + g1.unsqueeze(1) * self.attn(modulate(self.norm1(h), s1, sc1), perm, inv)
        h = h + self.xattn(self.norm_x(h), c["ctx"])
        return h + g2.unsqueeze(1) * self.mlp(modulate(self.norm2(h), s2, sc2))


class PointPTv3XAttn(nn.Module):
    """forward(x_t (B,N,2), t (B,), y (B,)) -> (B,N,2). Condition tokens = [time, class_1..class_n] in every block."""

    def __init__(self, num_classes, in_ch=2, fourier=8, in_dim=64, cond_dim=256, cls_tokens=4, xattn_ratio=1.0,
                 **backbone_kw):
        super().__init__()
        self.embed = FourierEmbed(in_ch, fourier, in_dim)
        self.t_embed = TimestepEmbedder(cond_dim)
        self.y_tokens = ClassTokens(num_classes, cond_dim, cls_tokens)
        self.ctx_norm = nn.LayerNorm(cond_dim)
        self.net = PTv3(in_dim=in_dim, block_cls=XAttnBlock, block_kw=dict(cond_dim=cond_dim, xattn_ratio=xattn_ratio), **backbone_kw)
        self.out_norm = nn.LayerNorm(self.net.out_dim)
        self.out = nn.Linear(self.net.out_dim, in_ch)
        nn.init.normal_(self.t_embed.mlp[0].weight, std=0.02)
        nn.init.normal_(self.t_embed.mlp[2].weight, std=0.02)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)

    def forward(self, x, t, y):
        ctx = torch.cat([self.t_embed(t).unsqueeze(1), self.y_tokens(y)], 1)      # (B, 1+n, cond_dim)
        h = self.net(x, self.embed(x), dict(ctx=self.ctx_norm(ctx)))
        return self.out(self.out_norm(h))


class PointPTv3DiTXAttn(nn.Module):
    """forward(x_t (B,N,2), t (B,), y (B,)) -> (B,N,2). Time -> adaLN-Zero in every block and the head;
    class -> cross-attention to `cls_tokens` class tokens in every block."""

    def __init__(self, num_classes, in_ch=2, fourier=8, in_dim=64, cond_dim=256, cls_tokens=4, xattn_ratio=1.0,
                 **backbone_kw):
        super().__init__()
        self.embed = FourierEmbed(in_ch, fourier, in_dim)
        self.t_embed = TimestepEmbedder(cond_dim)
        self.y_tokens = ClassTokens(num_classes, cond_dim, cls_tokens)
        self.ctx_norm = nn.LayerNorm(cond_dim)
        self.net = PTv3(in_dim=in_dim, block_cls=AdaLNXAttnBlock, block_kw=dict(cond_dim=cond_dim, xattn_ratio=xattn_ratio), **backbone_kw)
        self.head = ModulatedHead(self.net.out_dim, cond_dim, in_ch)
        nn.init.normal_(self.t_embed.mlp[0].weight, std=0.02)
        nn.init.normal_(self.t_embed.mlp[2].weight, std=0.02)

    def forward(self, x, t, y):
        te = self.t_embed(t)
        h = self.net(x, self.embed(x), dict(t=te, ctx=self.ctx_norm(self.y_tokens(y))))
        return self.head(h, te)
