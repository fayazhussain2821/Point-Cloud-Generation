"""Draws the architecture diagrams for ptv3_xattn and ptv3_dit_xattn as SVG (same style as runs/visual/ptv3_dit.png).
Run from the repository root:  python3 make_diagrams.py   -> runs/visual/ptv3_xattn.svg, runs/visual/ptv3_dit_xattn.svg"""
from xml.sax.saxutils import escape

STYLE = {  # fill, stroke
    "blue": ("#e8effc", "#3b5bdb"),
    "grey": ("#f1f3f5", "#495057"),
    "white": ("#ffffff", "#212529"),
    "green": ("#d3f9d8", "#2b8a3e"),
    "red": ("#ffe3e3", "#c92a2a"),
    "orange": ("#fff3bf", "#e8590c"),
    "purple": ("#f3e8ff", "#7048e8"),
}
FONT = "Helvetica, Arial, 'DejaVu Sans', sans-serif"


class SVG:
    def __init__(self, w, h):
        self.w, self.h, self.items = w, h, []

    def box(self, x, y, w, h, color, title, sub=(), bold=True, size=15, thick=False):
        f, s = STYLE[color]
        self.items.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="9" fill="{f}" stroke="{s}" '
                          f'stroke-width="{2.6 if thick else 2}"/>')
        lines = [(title, size, "bold" if bold else "normal")] + [(t, 12, "normal") for t in sub]
        total = sum(sz + 5 for _, sz, _ in lines) - 5
        ty = y + (h - total) / 2
        for t, sz, wt in lines:
            ty += sz
            self.text(x + w / 2, ty - 2, t, sz, wt, anchor="middle")
            ty += 5

    def text(self, x, y, t, size=13, weight="normal", color="#343a40", anchor="start"):
        self.items.append(f'<text x="{x}" y="{y}" font-family="{FONT}" font-size="{size}" font-weight="{weight}" '
                          f'fill="{color}" text-anchor="{anchor}">{escape(t)}</text>')

    def line(self, pts, color="#495057", dashed=False, arrow=True, width=2):
        mid = {"#495057": "g", "#3b5bdb": "b", "#2b8a3e": "gr", "#e8590c": "o", "#7048e8": "p", "#868e96": "s"}[color]
        d = " ".join(f"{x},{y}" for x, y in pts)
        dash = 'stroke-dasharray="6,5" ' if dashed else ""
        mark = 'marker-end="url(#a_%s)"' % mid if arrow else ""
        self.items.append(f'<polyline points="{d}" fill="none" stroke="{color}" stroke-width="{width}" {dash}{mark}/>')

    def panel(self, x, y, w, h, color="#adb5bd", fill="none"):
        self.items.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="12" fill="{fill}" stroke="{color}" stroke-width="2"/>')

    def save(self, path):
        marks = "".join(
            f'<marker id="a_{k}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
            f'<path d="M0,0 L10,5 L0,10 z" fill="{c}"/></marker>'
            for k, c in [("g", "#495057"), ("b", "#3b5bdb"), ("gr", "#2b8a3e"), ("o", "#e8590c"), ("p", "#7048e8"), ("s", "#868e96")])
        with open(path, "w") as fh:
            fh.write(f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.w}" height="{self.h}" viewBox="0 0 {self.w} {self.h}">'
                     f'<defs>{marks}</defs><rect width="100%" height="100%" fill="#ffffff"/>' + "\n".join(self.items) + "</svg>")


def flow_matching_column(s):
    s.text(26, 78, "FLOW MATCHING (same for all models)", 15, "bold", "#3b5bdb")
    s.box(26, 96, 338, 64, "blue", "TRAINING step", ["x, y ~ ShapeSampler (random class, augmented)"])
    s.box(26, 184, 338, 64, "blue", "t ~ U(0,1), eps ~ N(0,I)", ["z = t·x + (1−t)·eps   (t=0 noise, t=1 data)"])
    s.box(26, 272, 338, 52, "blue", "label dropout 10%", ["y → null class (for CFG)"])
    s.box(26, 390, 338, 74, "blue", "to_velocity(out, z, t)", ["pred = x | eps | v  →  velocity", "t clamped at 0.05"])
    s.box(26, 488, 338, 52, "blue", "loss = MSE(v_pred, v),  v = x − eps")
    s.box(26, 585, 338, 110, "blue", "SAMPLING (after training)",
          ["eps ~ N → 50 Heun steps, t: 0 → 1 (Euler last)", "cfg 1.0 = no guidance", "EMA weights; z(1) = generated cloud"])
    for y0, y1 in [(160, 184), (248, 272), (464, 488)]:
        s.line([(195, y0), (195, y1)], "#3b5bdb")


def backbone(s, block_name, xattn_heads):
    """input path, encoder, decoder, skips (shared by both diagrams)"""
    X, W = 442, 300
    s.box(X, 120, W, 54, "white", "z_t (B, 256, 2) coords", thick=True)
    s.box(X, 196, W, 54, "grey", "FourierEmbed(8) + Linear → 64")
    s.box(X, 272, W, 52, "grey", "Serialize: Z, Z-trans, Hilbert, Hilbert-trans", ["(curve order cycles per block, shuffled in training)"], size=13)
    s.box(X, 346, W, 46, "grey", "stem Linear 64 + LN + GELU", size=14)
    for y0, y1 in [(174, 196), (250, 272), (324, 346), (392, 414)]:
        s.line([(X + W / 2, y0), (X + W / 2, y1)])
    s.text(X, 408, "ENCODER", 14, "bold", "#2b8a3e")
    s.text(792, 408, "DECODER (dashed = skip from encoder)", 14, "bold", "#2b8a3e")
    widths, heads, pts = (64, 128, 256, 512), (2, 4, 8, 16), (256, 128, 64, 32)
    ys = (414, 562, 710, 858)
    for i, y in enumerate(ys):
        s.box(X, y, W, 66, "green", f"Enc stage {i + 1}: 2× {block_name}",
              [f"width {widths[i]}, {pts[i]} pts", f"{heads[i]} heads self-attn, {xattn_heads[i]} heads cross-attn"], size=14)
        if i < 3:
            s.line([(X + W / 2, y + 66), (X + W / 2, y + 86)])
            s.box(X, y + 86, W, 46, "red", "SerializedPool: pairs along Z-curve", ["Linear + LN + GELU, max feat, mean coord"], size=13)
            s.line([(X + W / 2, y + 132), (X + W / 2, y + 148)])
    DX, DW = 792, 262
    for i, y in enumerate(ys[:3]):
        s.box(DX, y, DW, 66, "green", f"Unpool + Dec stage {i + 1}", [f"1× {block_name}, width {widths[i]}"], size=14)
        s.line([(X + W, y + 33), (DX, y + 33)], "#868e96", dashed=True, arrow=False)
        s.line([(DX + DW / 2, ys[i + 1]), (DX + DW / 2, y + 66)], "#2b8a3e")
    s.box(DX, 858, DW, 66, "green", "bottom: 512 @ 32 pts", size=14)
    s.line([(X + W, 891), (DX, 891)], "#2b8a3e")
    s.line([(DX + DW, 447), (DX + DW + 18, 447), (DX + DW + 18, 994)], "#2b8a3e")


def head_and_output(s, title, sub):
    s.box(752, 996, 340, 60, "grey", title, [sub], size=14)
    s.box(752, 1086, 340, 52, "white", "output (B, 256, 2)", thick=True)
    s.line([(922, 1056), (922, 1086)])
    s.line([(752, 1112), (390, 1112), (390, 427), (366, 427)], "#3b5bdb")


def block_detail(s, title, rows):
    s.panel(1222, 404, 446, 300, "#2b8a3e", "#f8f9fa")
    s.text(1238, 430, title, 15, "bold", "#2b8a3e")
    y = 446
    for color, t in rows:
        s.box(1240, y, 410, 46, color, t, bold=False, size=13)
        y += 62


def footnotes(s, lines, y=1190):
    for t in lines:
        s.text(442, y, t, 13, "normal", "#495057")
        y += 24


# ---------------------------------------------------------------- 1) ptv3_xattn
s = SVG(1700, 1330)
s.text(26, 38, "PointPTv3XAttn = PTv3 backbone + cross-attention conditioning + flow matching  (--model ptv3_xattn, 13.61M)", 22, "bold", "#212529")
flow_matching_column(s)
s.panel(416, 66, 1268, 1244)
s.text(442, 100, "network net(z_t, t, y)", 15, "bold", "#495057")
backbone(s, "XAttnBlock", (4, 8, 16, 32))
s.box(800, 120, 150, 46, "white", "t", thick=True)
s.box(990, 120, 150, 46, "white", "y", thick=True)
s.box(785, 190, 180, 58, "orange", "TimestepEmbedder", ["→ 1 time token (256)"], size=14)
s.box(975, 190, 190, 58, "orange", "ClassTokens (+ null class)", ["→ 4 class tokens (4×256)"], size=14)
s.line([(875, 166), (875, 190)], "#e8590c"); s.line([(1065, 166), (1065, 190)], "#e8590c")
s.box(810, 278, 340, 62, "purple", "ctx = LayerNorm([t_tok, y_1 … y_4])", ["(B, 5, 256): 5 condition tokens"], size=14)
s.line([(875, 248), (875, 278)], "#7048e8"); s.line([(1065, 248), (1065, 278)], "#7048e8")
s.line([(1150, 309), (1196, 309), (1196, 820), (1222, 820)], "#7048e8", dashed=True)
block_detail(s, "XAttnBlock (one block)", [
    ("green", "xCPE: 3×3 depthwise conv on grid → residual add"),
    ("green", "LayerNorm → PatchAttention (curve order, patch 256) → residual"),
    ("purple", "LayerNorm → CROSS-ATTENTION to ctx → residual add"),
    ("green", "LayerNorm → MLP 4× → residual add"),
])
s.box(1222, 730, 446, 200, "purple", "Cross-attention (new)", [
    "Q = Linear(points)  (B, N, D)     K, V = Linear(ctx)  (B, 5, D)",
    "each point: softmax over the 5 tokens",
    "→ every point takes its own mix of time and class",
    "heads of 16 channels (D/16 heads)",
    "output Linear zero-init → block starts as identity",
], size=15)
s.text(1222, 952, "ctx goes to EVERY block (encoder + decoder)", 13, "normal", "#7048e8")
s.text(1222, 974, "no adaLN anywhere: t and y enter only here", 13, "normal", "#7048e8")
head_and_output(s, "Output head: LayerNorm + Linear (zero-init)", "no conditioning in the head")
footnotes(s, [
    "Why 4 class tokens: with 1 token, softmax gives it weight 1 for every point → the same vector is added to all points (= a per-class bias).",
    "Same as DiT paper Sec. 3.2 'cross-attention block': condition tokens as keys/values, an extra cross-attention layer after self-attention.",
    "Pool: pairs of consecutive points on the Z-curve → max feature, mean coordinate.  256 → 128 → 64 → 32 points.  Unpool: copy to children + Linear(skip).",
    "Backbone, xCPE, pooling and U-Net identical to ptv3 / ptv3_dit; only the conditioning differs.  Base ptv3 10.82M, ptv3_xattn 13.61M.",
])
s.save("runs/visual/ptv3_xattn.svg")

# ---------------------------------------------------------------- 2) ptv3_dit_xattn
s = SVG(1700, 1330)
s.text(26, 38, "PointPTv3DiTXAttn = PTv3 + DiT split: time → adaLN-Zero, class → cross-attention  (--model ptv3_dit_xattn, 17.89M)", 22, "bold", "#212529")
flow_matching_column(s)
s.panel(416, 66, 1268, 1244)
s.text(442, 100, "network net(z_t, t, y)", 15, "bold", "#495057")
backbone(s, "AdaLNXAttnBlock", (4, 8, 16, 32))
s.box(800, 120, 150, 46, "white", "y", thick=True)
s.box(1000, 120, 150, 46, "white", "t", thick=True)
s.box(775, 190, 200, 58, "purple", "ClassTokens (+ null class)", ["→ 4 class tokens (4×256)"], size=14)
s.box(995, 190, 160, 58, "orange", "TimestepEmbedder", ["t_emb (B, 256)"], size=14)
s.line([(875, 166), (875, 190)], "#7048e8"); s.line([(1075, 166), (1075, 190)], "#e8590c")
s.box(775, 278, 200, 58, "purple", "ctx = LayerNorm(tokens)", ["(B, 4, 256)"], size=14)
s.line([(875, 248), (875, 278)], "#7048e8")
s.line([(975, 307), (1208, 307), (1208, 900), (1222, 900)], "#7048e8", dashed=True)
s.line([(1155, 219), (1192, 219), (1192, 790), (1222, 790)], "#e8590c", dashed=True)
s.line([(1192, 790), (1192, 1026), (1094, 1026)], "#e8590c", dashed=True)
block_detail(s, "AdaLNXAttnBlock (one block)", [
    ("green", "xCPE → × gate → residual add"),
    ("green", "LN + modulate(t) → PatchAttention → × gate → residual"),
    ("purple", "LayerNorm → CROSS-ATTENTION to class tokens → residual"),
    ("green", "LN + modulate(t) → MLP 4× → × gate → residual"),
])
s.box(1222, 724, 446, 120, "orange", "adaLN-Zero from TIME only: 7 vectors per block", [
    "t_emb → SiLU → Linear →",
    "gate(xCPE), shift/scale/gate(attn), shift/scale/gate(MLP)",
    "zero-init → block starts as identity",
], size=14)
s.box(1222, 860, 446, 150, "purple", "Cross-attention from CLASS only", [
    "Q = Linear(points)  (B, N, D)     K, V = Linear(ctx)  (B, 4, D)",
    "each point: softmax over the 4 class tokens",
    "not modulated by t (as in PixArt-α)",
    "heads of 16 channels; output Linear zero-init",
], size=14)
s.text(1222, 1036, "t_emb and ctx go to EVERY block (encoder + decoder)", 13, "normal", "#495057")
head_and_output(s, "ModulatedHead (adaLN + Linear, zero-init)", "shift/scale from t_emb")
footnotes(s, [
    "Difference to ptv3_dit (Anja): same adaLN-Zero block, but driven by t_emb only (not t_emb + y_emb); the class moves to cross-attention.",
    "Difference to ptv3_xattn: time leaves the cross-attention and enters through adaLN-Zero → isolates how TIME should be conditioned.",
    "Pool: pairs of consecutive points on the Z-curve → max feature, mean coordinate.  256 → 128 → 64 → 32 points.  Unpool: copy to children + Linear(skip).",
    "Backbone, xCPE, pooling and U-Net identical to ptv3 / ptv3_dit.  ptv3_dit 15.09M, ptv3_dit_xattn 17.89M (+2.8M from cross-attention).",
])
s.save("runs/visual/ptv3_dit_xattn.svg")
print("wrote runs/visual/ptv3_xattn.svg, runs/visual/ptv3_dit_xattn.svg")
