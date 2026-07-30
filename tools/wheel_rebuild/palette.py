"""Rebuild the Schema & Cadence palette and recolour the notation buttons."""
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage

rng = np.random.default_rng(11)
SRC = 'ui_final.png'
ui = np.array(Image.open(SRC).convert('RGB')).astype(np.float32)
H, W, _ = ui.shape
orig = ui.copy()

FONT_PATH = '/usr/share/fonts/truetype/liberation/LiberationSerif-Bold.ttf'
CONDENSE = 0.90
INK = np.array([58.0, 43.0, 28.0], np.float32)

# cap-height ratio of the font, measured once
_f = ImageFont.truetype(FONT_PATH, 200)
_im = Image.new('L', (400, 300), 255)
ImageDraw.Draw(_im).text((20, 20), 'H', font=_f, fill=0)
_ys = np.nonzero((np.array(_im) < 128).any(1))[0]
CAP_RATIO = (_ys.max() - _ys.min() + 1) / 200.0


def text_alpha(text, cap_h, condense=CONDENSE, ss=4):
    """Antialiased coverage map for a string at a given cap height."""
    size = max(4, int(round(cap_h / CAP_RATIO * ss)))
    f = ImageFont.truetype(FONT_PATH, size)
    pad = size
    im = Image.new('L', (int(len(text) * size * 1.2) + 2 * pad, size * 3), 0)
    ImageDraw.Draw(im).text((pad, pad), text, font=f, fill=255)
    a = np.array(im)
    ys, xs = np.nonzero(a > 12)
    a = a[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h = max(1, int(round(a.shape[0] / ss)))
    w = max(1, int(round(a.shape[1] / ss * condense)))
    a = np.array(Image.fromarray(a).resize((w, h), Image.LANCZOS)).astype(np.float32) / 255.0
    return np.clip(a, 0, 1)


def draw_ink(dst, alpha, x0, y0, colour=INK):
    h, w = alpha.shape
    x0, y0 = int(round(x0)), int(round(y0))
    reg = dst[y0:y0 + h, x0:x0 + w]
    a = alpha[:reg.shape[0], :reg.shape[1], None]
    reg[:] = reg * (1 - a) + colour[None, None, :] * a


# ================================================================= textures
def tiled(patch, h, w, ox=0, oy=0):
    ph, pw = patch.shape[:2]
    block = np.concatenate([np.concatenate([patch, patch[:, ::-1]], 1),
                            np.concatenate([patch[::-1], patch[::-1, ::-1]], 1)], 0)
    reps = (h // (2 * ph) + 2, w // (2 * pw) + 2, 1)
    big = np.tile(block, reps)
    return big[oy:oy + h, ox:ox + w]


PANEL_PATCH = ui[600:772, 44:88].copy()          # clean panel parchment
DAMASK = PANEL_PATCH / np.maximum(ndimage.gaussian_filter(PANEL_PATCH, (6, 6, 0)), 1.0)

# ================================================================= 1. palette
PX0, PX1 = 86, 444                    # wipe window
PY0, PY1 = 594, 776

wipe = tiled(PANEL_PATCH, PY1 - PY0, PX1 - PX0)
tone = np.median(ui[PY0:PY1, PX0:PX1].reshape(-1, 3), axis=0)
wipe = wipe * (tone / np.maximum(np.median(PANEL_PATCH.reshape(-1, 3), axis=0), 1.0))[None, None, :]
ui[PY0:PY1, PX0:PX1] = wipe

# ---- plate profiles taken from the original "Slur" button ------------------
SX0, SY0, SX1, SY1 = 90, 613, 239, 652           # incl. 3 px drop shadow
plate_src = orig[SY0:SY1, SX0:SX1]
fill = np.median(orig[620:640, 200:232].reshape(-1, 3), axis=0)
vprof = np.median(orig[SY0:SY1, 222:235], axis=1) / fill        # (39,3)
hrow = np.median(orig[641:646, SX0:SX1], axis=0) / fill         # (149,3)
hprof = hrow / vprof[643 - SY0]

SHADOW = 2


def resample_profile(p, new_len, keep_a, keep_b):
    """9-slice style 1-D resample: keep the ends, stretch the middle."""
    n = len(p)
    out = np.empty((new_len, p.shape[1]), np.float32)
    out[:keep_a] = p[:keep_a]
    out[new_len - keep_b:] = p[n - keep_b:]
    mid_src = p[keep_a:n - keep_b]
    m = new_len - keep_a - keep_b
    idx = np.linspace(0, len(mid_src) - 1, m)
    for c in range(3):
        out[keep_a:new_len - keep_b, c] = np.interp(idx, np.arange(len(mid_src)), mid_src[:, c])
    return out


def make_plate(w, h):
    """Parchment button plate of size w x (h + SHADOW), matching the UI style."""
    v = resample_profile(vprof, h + SHADOW, 4, 3 + SHADOW)
    v[-SHADOW:] = 1.0 + (v[-SHADOW:] - 1.0) * 0.45          # softer drop shadow
    hh = resample_profile(hprof, w, 5, 5)
    plate = fill[None, None, :] * v[:, None, :] * hh[None, :, :]
    plate *= tiled(DAMASK, h + SHADOW, w, ox=rng.integers(0, 40), oy=rng.integers(0, 120))
    return plate


def blit(dst, img, x0, y0, alpha=None):
    h, w = img.shape[:2]
    reg = dst[y0:y0 + h, x0:x0 + w]
    if alpha is None:
        reg[:] = img[:reg.shape[0], :reg.shape[1]]
    else:
        a = alpha[:reg.shape[0], :reg.shape[1], None]
        reg[:] = reg * (1 - a) + img[:reg.shape[0], :reg.shape[1]] * a


# ---- line art kept from the current Slur / Phrase Division buttons ---------
def art_alpha(x0, y0, x1, y1):
    sub = orig[y0:y1, x0:x1].mean(2)
    bg = float(np.median(orig[620:640, 200:232].mean(2)))
    return np.clip((bg - sub) / (bg - 70.0), 0, 1)


SLUR_ART = art_alpha(118, 619, 198, 634)
SLUR_ART[11:, 30:60] = 0.0          # drop the top of the old 'Slur' lettering
PHRASE_ART = art_alpha(318, 619, 411, 631)


def scale_alpha(a, w, h):
    return np.clip(np.array(Image.fromarray((a * 255).astype(np.uint8)).resize(
        (w, h), Image.LANCZOS)).astype(np.float32) / 255.0, 0, 1)


# ---- title ----------------------------------------------------------------
title = text_alpha('Schema & Cadence Palette', 12)
draw_ink(ui, title, 264 - title.shape[1] / 2, 596)

# ---- buttons --------------------------------------------------------------
LABELS = [
    ['Slur', 'Phrase Division', 'LIP / Sequence'],
    ['Romanesca', 'Do-Re-Mi', 'Jupiter'],
    ['Prinner', 'Fonte', 'Monte'],
    ['Meyer', 'Sol-Fa-Mi', 'Fenaroli'],
    ['Ponte', 'Indugio', 'Quiescenza'],
    ['Simple Cadence', 'Compound Cadence', 'Double Cadence'],
]
COL_X = [90, 208, 326]
BW, BH = 113, 21
ROW_Y = [613 + i * 27 for i in range(6)]  # 22 px plate + 5 px air

for r, row in enumerate(LABELS):
    for c, label in enumerate(row):
        x, y = COL_X[c], ROW_Y[r]
        blit(ui, make_plate(BW, BH), x, y)

        art = None
        if label == 'Slur':
            art = scale_alpha(SLUR_ART, 24, 6)
        elif label == 'Phrase Division':
            art = scale_alpha(PHRASE_ART, 22, 7)

        pad_l = 6
        avail = BW - 12 if art is None else BW - 16 - art.shape[1]
        cap = 8.5
        a = text_alpha(label, cap)
        while a.shape[1] > avail and cap > 6.0:
            cap -= 0.5
            a = text_alpha(label, cap)

        if art is not None:
            draw_ink(ui, art, x + pad_l, y + (BH - art.shape[0]) / 2)
            left = x + pad_l + art.shape[1] + 4
            tx = left + (x + BW - 5 - left - a.shape[1]) / 2
        else:
            tx = x + (BW - a.shape[1]) / 2
        draw_ink(ui, a, tx, y + (BH - a.shape[0]) / 2 + 0.5)

# ================================================================= 2. buttons
mark = np.array(Image.open('mark_src.jpeg').convert('RGB')).astype(np.float32)
R_, G_, B_ = mark[..., 0], mark[..., 1], mark[..., 2]
is_btn = ((B_ > R_ + 8) | (G_ > R_ + 8)) & (mark.max(2) > 50)

SRC_ROWS = [(16, 59), (77, 119), (138, 181)]
SRC_COLS = [
    [(10, 127), (145, 262), (280, 397), (416, 533), (550, 668), (686, 803), (821, 939)],
    [(10, 114), (133, 236), (256, 359), (378, 482), (501, 605), (624, 727), (746, 850),
     (869, 973), (992, 1095), (1114, 1218), (1237, 1341)],
    [(10, 115), (132, 237), (255, 360), (378, 483), (500, 605), (623, 728), (746, 851),
     (868, 973), (991, 1096), (1114, 1219), (1236, 1341)],
]
BORDER = 5                                   # brown frame around the colour fill

DST_C = [272, 367, 460, 552, 643, 734, 825, 914, 1003, 1091, 1179, 1265]
DST_ROWS = [(779, 806), (807, 834), (835, 863)]

# background used to erase the old parchment buttons
BG_PATCH = orig[780:806, 940:1252].copy()   # empty grid background


def octagon(w, h, chamfer):
    gy, gx = np.mgrid[0:h, 0:w].astype(np.float32)
    m = np.ones((h, w), np.float32)
    for sx, sy in ((0, 0), (1, 0), (0, 1), (1, 1)):
        px = gx if sx == 0 else (w - 1 - gx)
        py = gy if sy == 0 else (h - 1 - gy)
        m = np.minimum(m, np.clip((px + py) - (chamfer - 1.2), 0, 1))
    return m


for ri, (sy0, sy1) in enumerate(SRC_ROWS):
    dy0, dy1 = DST_ROWS[ri]
    dh = dy1 - dy0
    # erase the whole row of old parchment buttons in one pass
    ex0 = DST_C[0] - 4
    ex1 = DST_C[len(SRC_COLS[ri])] + 6
    ey0, ey1 = dy0 - 3, dy1 + 4
    band = tiled(BG_PATCH, ey1 - ey0, ex1 - ex0, ox=ri * 11, oy=ri * 5)
    ui[ey0:ey1, ex0:ex1] = band
    fill_col = np.median(mark[sy0 + 8:sy1 - 8, SRC_COLS[ri][0][0] + 8:SRC_COLS[ri][0][0] + 20]
                         .reshape(-1, 3), axis=0)
    for ci, (sx0, sx1) in enumerate(SRC_COLS[ri]):
        # --- source plate incl. its brown frame
        px0, px1 = sx0 - BORDER, sx1 + BORDER + 1
        py0, py1 = sy0 - BORDER, sy1 + BORDER + 1
        src = mark[py0:py1, px0:px1].copy()
        sh, sw = src.shape[:2]

        # text = light pixels in the interior; lift it out, then rebuild the plate
        inner = np.zeros((sh, sw), bool)
        inner[BORDER + 3:sh - BORDER - 3, BORDER + 3:sw - BORDER - 3] = True
        lum = src.mean(2)
        tmask = (np.abs(lum - fill_col.mean()) > 18) & inner
        tmask = ndimage.binary_dilation(tmask, np.ones((3, 3)))
        plate = src.copy()
        for y in range(sh):
            row_ok = ~tmask[y] & inner[y]
            if row_ok.sum() > 5:
                med = np.median(src[y][row_ok], axis=0)
                plate[y][tmask[y]] = med

        # clean stray light pixels the screenshot left in the gaps
        ring = np.ones((sh, sw), bool)
        ring[BORDER + 2:sh - BORDER - 2, BORDER + 2:sw - BORDER - 2] = False
        rl = plate.mean(2)
        frame_col = np.median(plate[ring & (rl <= np.percentile(rl[ring], 70))], axis=0)
        plate[ring & (rl > np.median(rl[ring]) + 18)] = frame_col

        # --- destination geometry
        dx0, dx1 = DST_C[ci] + 2, DST_C[ci + 1] - 2
        dw = dx1 - dx0

        # --- plate: 9-slice horizontally, plain resize vertically
        pl = Image.fromarray(np.clip(plate, 0, 255).astype(np.uint8))
        keep = 10
        left = pl.crop((0, 0, keep, sh)).resize((keep, dh), Image.LANCZOS)
        right = pl.crop((sw - keep, 0, sw, sh)).resize((keep, dh), Image.LANCZOS)
        mid = pl.crop((keep, 0, sw - keep, sh)).resize((dw - 2 * keep, dh), Image.LANCZOS)
        out = Image.new('RGB', (dw, dh))
        out.paste(left, (0, 0)); out.paste(mid, (keep, 0)); out.paste(right, (dw - keep, 0))
        plate_d = np.array(out).astype(np.float32)

        alpha = octagon(dw, dh, max(4, int(round(9 * dh / sh))))

        # --- text, uniformly scaled
        ys, xs = np.nonzero(tmask)
        if len(ys):
            tx0, tx1, ty0, ty1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
            f = dh / sh
            tw = max(1, int(round((tx1 - tx0) * f)))
            th = max(1, int(round((ty1 - ty0) * f)))
            tim = Image.fromarray(np.clip(src[ty0:ty1, tx0:tx1], 0, 255).astype(np.uint8))
            tim = tim.resize((tw, th), Image.LANCZOS)
            tmi = Image.fromarray((tmask[ty0:ty1, tx0:tx1] * 255).astype(np.uint8))
            tmi = tmi.resize((tw, th), Image.LANCZOS)
            trgb = np.array(tim).astype(np.float32)
            ta = np.array(tmi).astype(np.float32) / 255.0
            ox = int(round((dw - tw) / 2))
            oy = int(round((dh - th) / 2))
            reg = plate_d[oy:oy + th, ox:ox + tw]
            aa = ta[:reg.shape[0], :reg.shape[1], None]
            reg[:] = reg * (1 - aa) + trgb[:reg.shape[0], :reg.shape[1]] * aa

        # --- contact shadow, then the plate
        sha = np.zeros((dh + 4, dw + 4), np.float32)
        sha[2:2 + dh, 2:2 + dw] = alpha
        sha = ndimage.gaussian_filter(sha, 1.4)
        reg = ui[dy0 - 1:dy0 - 1 + dh + 4, dx0 - 1:dx0 - 1 + dw + 4]
        reg *= (1 - 0.28 * sha[:reg.shape[0], :reg.shape[1]])[..., None]
        blit(ui, plate_d, dx0, dy0, alpha)

Image.fromarray(np.clip(ui, 0, 255).astype(np.uint8)).save('ui_final_v2.png')
print('saved ui_final_v2.png  cap_ratio=%.3f' % CAP_RATIO)
