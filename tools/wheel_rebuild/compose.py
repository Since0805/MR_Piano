"""Drop the rebuilt wheel into the scroll UI and complete the bass staves."""
import numpy as np
from PIL import Image, ImageFilter
from scipy import ndimage

rng = np.random.default_rng(7)

ui = np.array(Image.open('img3.png').convert('RGB')).astype(np.float32)
H, W, _ = ui.shape

# ================================================================ 1. wheel swap
WCX, WCY, WR = 263.0, 372.0, 221.5        # target circle in the UI panel
yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
dx_, dy_ = xx - WCX, yy - WCY
rr = np.hypot(dx_, dy_)
th = np.arctan2(dy_, dx_)

panel = ui.copy()

# --- wipe the old wheel's outer ring where it would peek past the new disc
#     (kept clear of the panel frame and of the two captions above / below)
patch = ui[180:222, 45:101].copy()                     # clean panel parchment
ph, pw = patch.shape[:2]
tiled = np.tile(np.concatenate([np.concatenate([patch, patch[:, ::-1]], 1),
                                np.concatenate([patch[::-1], patch[::-1, ::-1]], 1)], 0),
                (H // (2 * ph) + 2, W // (2 * pw) + 2, 1))[:H, :W]
ring = ((rr > WR - 5) & (rr < 236) &
        (xx >= 43) & (xx <= 491) & (yy >= 168) & (yy <= 592)).astype(np.float32)
ring = ndimage.gaussian_filter(ring, 0.6)
tone = np.median(ui[(rr > WR - 5) & (rr < 236) & (yy > 250) & (yy < 500)], axis=0)
tiled = tiled * (tone / np.maximum(np.median(patch.reshape(-1, 3), axis=0), 1.0))[None, None, :]
panel = panel * (1 - ring[..., None]) + tiled * ring[..., None]

# --- old wheel tone reference (for matching the new one to the scene)
ref_mask = (rr < 200) & (ui.mean(2) > 150)
ref_tone = np.median(ui[ref_mask], axis=0)

# --- prepare the new wheel
wheel = Image.open('wheel_new.png').convert('RGB')
WSRC = wheel.size[0]
R_SRC = 998.0 * WSRC / 2048.0                      # disc radius in wheel_new.png
tgt = int(round(WSRC * (WR / R_SRC)))
wsm = wheel.resize((tgt, tgt), Image.LANCZOS)
wsm = wsm.filter(ImageFilter.UnsharpMask(radius=0.8, percent=55, threshold=2))
wa = np.array(wsm).astype(np.float32)

n = tgt
gy, gx = np.mgrid[0:n, 0:n].astype(np.float32)
c0 = (n - 1) / 2.0
wrad = np.hypot(gx - c0, gy - c0)
new_mask = (wrad < 200 * WR / R_SRC * (R_SRC / WR)) & (wa.mean(2) > 150)
new_mask = (wrad < 0.9 * WR) & (wa.mean(2) > 150)
new_tone = np.median(wa[new_mask], axis=0)
gain = np.clip(ref_tone / np.maximum(new_tone, 1.0), 0.80, 1.15)
print('ref', ref_tone, 'new', new_tone, 'gain', gain)
wa *= gain[None, None, :]

alpha = np.clip((WR - 0.3 - wrad) / 1.4, 0, 1)

x0 = int(round(WCX - c0))
y0 = int(round(WCY - c0))

# seat it: soft contact shadow on the panel
sh = np.clip((WR + 7.0 - rr) / 9.0, 0, 1) ** 1.2
sh = ndimage.gaussian_filter(sh, 3.5)
sh = np.clip(sh - np.clip((WR - 1.0 - rr) / 1.5, 0, 1) * 0.6, 0, 1)
panel *= (1.0 - 0.30 * sh)[..., None]

reg = panel[y0:y0 + n, x0:x0 + n]
panel[y0:y0 + n, x0:x0 + n] = reg * (1 - alpha[..., None]) + wa * alpha[..., None]
ui = panel

# ================================================================ 2. bass staves
SYSTEMS = [
    dict(t=(267.5, 293.5), b=(324.5, 353.5),
         bars=[679, 753, 829, 902, 974, 1050, 1121], timesig=True),
    dict(t=(413.5, 440.0), b=(472.5, 501.5),
         bars=[655, 714, 775, 836, 896, 956, 1014, 1074, 1133], timesig=False),
    dict(t=(559.0, 586.5), b=(619.0, 647.5),
         bars=[689, 779, 875, 968, 1063], timesig=False),
]

def row_bg(y0i, y1i):
    """Per-row, per-channel paper+staff-line background of the score area."""
    strip = ui[y0i:y1i, 566:1180]
    return np.median(strip, axis=1)


def apply_ratio(ratio, dst_x0, dst_y0):
    """Multiply a ratio patch onto the page (ink darkens, halo lightens)."""
    h, w = ratio.shape[:2]
    reg = ui[dst_y0:dst_y0 + h, dst_x0:dst_x0 + w]
    ui[dst_y0:dst_y0 + h, dst_x0:dst_x0 + w] = np.clip(reg * ratio, 0, 255)


for sysd in SYSTEMS:
    t_top, t_bot = sysd['t']
    b_top, b_bot = sysd['b']
    k = (b_bot - b_top) / (t_bot - t_top)

    sy0, sy1 = int(np.floor(t_top)) - 4, int(np.ceil(t_bot)) + 5
    bg = row_bg(sy0, sy1)                        # (rows, 3)

    dy0 = int(np.floor(b_top - 4 * k))
    dy1 = int(np.ceil(b_bot + 5 * k))
    dst_rows = np.arange(dy0, dy1 + 1, dtype=np.float32)
    src_rows = t_top + (dst_rows - b_top) / k - sy0        # index into the strip

    # ---- bar lines -------------------------------------------------
    for bx in sysd['bars']:
        half = 4
        src = ui[sy0:sy1, bx - half:bx + half + 1]          # (rows, cols, 3)
        ratio = src / np.maximum(bg[:, None, :], 1.0)
        out = np.empty((len(dst_rows), src.shape[1], 3), np.float32)
        for c in range(3):
            out[..., c] = ndimage.map_coordinates(
                ratio[..., c], np.meshgrid(src_rows, np.arange(src.shape[1]), indexing='ij'),
                order=1, mode='nearest')
        # no effect outside the staff span
        inside = ((dst_rows >= b_top - 3.2) & (dst_rows <= b_bot + 3.2)).astype(np.float32)
        inside = inside[:, None, None]
        out = 1.0 + (out - 1.0) * inside
        apply_ratio(out, bx - half, dy0)

    # ---- common-time signature -------------------------------------
    if sysd['timesig']:
        gx0, gx1 = 588, 605
        gy0, gy1 = int(np.floor(t_top)) + 1, int(np.ceil(t_bot)) - 1
        g_bg = row_bg(gy0, gy1 + 1)
        gsrc = ui[gy0:gy1 + 1, gx0:gx1 + 1]
        gratio = gsrc / np.maximum(g_bg[:, None, :], 1.0)
        gh, gw = gratio.shape[:2]
        nh, nw = int(round(gh * k)), int(round(gw * k))
        res = np.empty((nh, nw, 3), np.float32)
        for c in range(3):
            res[..., c] = ndimage.zoom(gratio[..., c], (nh / gh, nw / gw), order=1)
        # centre it on the middle line of the bass staff, same x as the treble sign
        src_cx = (gx0 + gx1) / 2.0
        src_cy = (gy0 + gy1) / 2.0
        dst_cy = (b_top + b_bot) / 2.0 + (src_cy - (t_top + t_bot) / 2.0) * k
        px0 = int(round(src_cx - nw / 2.0))
        py0 = int(round(dst_cy - nh / 2.0))
        apply_ratio(res, px0, py0)

Image.fromarray(np.clip(ui, 0, 255).astype(np.uint8)).save('ui_final.png')
print('saved ui_final.png')
