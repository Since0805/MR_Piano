"""Rebuild the circle-of-fifths wheel: aged-parchment material + new bronze badge."""
import numpy as np
from PIL import Image, ImageFilter
from scipy import ndimage

rng = np.random.default_rng(20260730)
S = 2048
CX = CY = 1024.0

# ---------------------------------------------------------------- helpers
def fbm(shape, res_list, seed_rng):
    out = np.zeros(shape, np.float32)
    amp_sum = 0.0
    for res, amp in res_list:
        n = seed_rng.random((res, res)).astype(np.float32)
        z = ndimage.zoom(n, (shape[0] / res, shape[1] / res), order=3)
        z = z[:shape[0], :shape[1]]
        if z.shape != shape:
            z = np.pad(z, ((0, shape[0] - z.shape[0]), (0, shape[1] - z.shape[1])), mode='edge')
        out += amp * z
        amp_sum += amp
    out /= amp_sum
    out -= out.min()
    out /= max(out.max(), 1e-6)
    return out


def streaks(shape, angle, sigma_long, sigma_short, seed_rng):
    big = int(max(shape) * 1.45)
    n = seed_rng.random((big, big)).astype(np.float32)
    n = ndimage.gaussian_filter(n, (sigma_short, sigma_long))
    n = ndimage.rotate(n, angle, reshape=False, order=1, mode='reflect')
    o = (big - shape[0]) // 2
    n = n[o:o + shape[0], o:o + shape[1]]
    n -= n.min()
    n /= max(n.max(), 1e-6)
    return n


yy, xx = np.mgrid[0:S, 0:S].astype(np.float32)
dx_, dy_ = xx - CX, yy - CY
rr = np.hypot(dx_, dy_)
th = np.arctan2(dy_, dx_)

# ---------------------------------------------------------------- load
src = np.array(Image.open('img1.png').convert('RGB')).astype(np.float32)

R_OUT = 998.0
R_RIM_IN = 950.0
disc_soft = np.clip((R_OUT + 1.5 - rr) / 3.0, 0, 1)

# ------------------------------------------------- 1. crude fill of the badge area
R_CLEAR = 305.0
tmp = src.copy()
inside = rr < R_CLEAR + 6
jit = rng.normal(0, 5.0, size=int(inside.sum())).astype(np.float32)
sr = R_CLEAR + 14.0 + jit
sx = np.clip(CX + sr * np.cos(th[inside]), 0, S - 1)
sy = np.clip(CY + sr * np.sin(th[inside]), 0, S - 1)
for c in range(3):
    tmp[..., c][inside] = ndimage.map_coordinates(src[..., c], [sy, sx], order=1, mode='nearest')

# ------------------------------------------------- 2. ink-free paper field
paper = np.empty_like(tmp)
for c in range(3):
    m = ndimage.maximum_filter(tmp[..., c], size=45)
    m = ndimage.minimum_filter(m, size=45)
    paper[..., c] = ndimage.gaussian_filter(m, 22)
paper = np.maximum(paper, 8.0)

# clean sheet in the middle: paper field only, no smeared ink
work = src.copy()
mid = np.clip((R_CLEAR - rr) / 10.0, 0, 1)[..., None]
work = work * (1 - mid) + paper * mid

# ------------------------------------------------- 3. redraw the 12 radial spokes
spoke_ratio = np.array([0.60, 0.52, 0.42], np.float32)   # measured line/paper ratio
HALF = 3.4
spoke_a = np.zeros((S, S), np.float32)
for k in range(12):
    phi = np.deg2rad(15.0 + 30.0 * k)
    d = np.abs(dx_ * np.sin(phi) - dy_ * np.cos(phi))
    along = dx_ * np.cos(phi) + dy_ * np.sin(phi)
    a = np.clip((HALF + 0.4 - d) / 1.6, 0, 1)
    a *= (along > 0)
    a *= np.clip((R_CLEAR + 6 - rr) / 16.0, 0, 1)        # fade into the original lines
    a *= np.clip((rr - 150.0) / 30.0, 0, 1)
    spoke_a = np.maximum(spoke_a, a)
spoke_rgb = paper * spoke_ratio[None, None, :]
work = work * (1 - spoke_a[..., None]) + spoke_rgb * spoke_a[..., None]

ratio = np.clip(work / paper, 0, 1.3)

# ------------------------------------------------- 4. new parchment field
BASE = np.array([230.0, 205.0, 162.0], np.float32)

mottle = fbm((S, S), [(6, 0.5), (14, 0.8), (30, 0.6), (70, 0.4), (150, 0.25)], rng)
mottle = ndimage.gaussian_filter(mottle, 2.5)
shade = 0.935 + 0.088 * mottle

fib1 = streaks((S, S), 18.0, 30.0, 1.0, rng)
fib2 = streaks((S, S), -63.0, 38.0, 1.2, rng)
fibre = 0.968 + 0.036 * (0.6 * fib1 + 0.4 * fib2)

# brown stains / foxing
blob = fbm((S, S), [(4, 1.0), (9, 0.6), (20, 0.35)], rng)
stain_m = np.clip((blob - 0.66) / 0.34, 0, 1) ** 1.6
spots = ndimage.gaussian_filter(rng.random((S, S)).astype(np.float32), 1.5)
spots = np.clip((spots - 0.66) / 0.34, 0, 1) ** 3
spots = ndimage.gaussian_filter(spots, 1.1)
stain_amt = np.clip(0.13 * stain_m + 0.45 * spots, 0, 0.5)
stain_col = np.array([0.99, 0.93, 0.82], np.float32)     # warm brown staining

grain = ndimage.gaussian_filter(rng.random((S, S)).astype(np.float32), 0.65)
grain_f = 0.984 + 0.032 * grain

edge = np.clip((rr - R_RIM_IN * 0.66) / (R_RIM_IN * 0.34), 0, 1)
vign = 1.0 - 0.13 * edge ** 2.0
under_rim = np.clip(1.0 - np.abs(rr - (R_RIM_IN - 6)) / 80.0, 0, 1)
vign *= 1.0 - 0.08 * under_rim ** 1.6

paper_l = paper.mean(2)
band = paper_l / max(float(np.median(paper_l[rr < R_RIM_IN])), 1e-6)
band = 1.0 + 0.25 * (np.clip(band, 0.78, 1.22) - 1.0)

field = (shade * fibre * grain_f * vign * band)[..., None]
parch = BASE[None, None, :] * field
parch = parch * (1 - stain_amt[..., None]) + parch * stain_col[None, None, :] * stain_amt[..., None]

# gentle warm/cool drift so the sheet is not one flat hue
drift = fbm((S, S), [(3, 1.0), (7, 0.5)], rng)[..., None]
parch *= 1.0 + (drift - 0.5) * np.array([0.02, 0.012, 0.035], np.float32)[None, None, :]

# ------------------------------------------------- 5. re-ink (aged, sepia bias)
ink = np.clip(1.0 - ratio.mean(2), 0, 1)
tint = np.array([1.0, 0.88, 0.70], np.float32)
ratio_aged = ratio * (1 - ink[..., None]) + (ratio * tint[None, None, :]) * ink[..., None]
fade = 1.0 - 0.14 * ((grain_f - 0.984) / 0.032) * ink
ratio_aged = 1.0 - (1.0 - ratio_aged) * np.clip(fade, 0.82, 1.0)[..., None]

face = parch * ratio_aged

# ------------------------------------------------- 6. antique gold rim
rim_m = np.clip((rr - (R_RIM_IN - 10)) / 16.0, 0, 1) * disc_soft
gl = work.mean(2, keepdims=True)
tarnish = (0.84 + 0.24 * fbm((S, S), [(6, 1.0), (18, 0.6), (60, 0.4), (160, 0.25)], rng))[..., None]
rim_rgb = (work * 0.86 + gl * 0.14)
rim_rgb = rim_rgb * np.array([0.97, 0.85, 0.60], np.float32)[None, None, :] * tarnish
rim_rgb *= (0.95 + 0.08 * grain)[..., None]
wear = np.clip((fbm((S, S), [(24, 1.0), (80, 0.6)], rng) - 0.62) / 0.38, 0, 1)
rim_rgb *= (1.0 - 0.20 * wear)[..., None]

out = face * (1 - rim_m[..., None]) + rim_rgb * rim_m[..., None]

# ------------------------------------------------- 7. outer edge + background
bg = np.array([26.0, 24.0, 22.0], np.float32)
out = out * (1.0 - 0.32 * np.clip((rr - (R_OUT - 14)) / 14.0, 0, 1))[..., None]
out = out * disc_soft[..., None] + bg[None, None, :] * (1 - disc_soft[..., None])

wheel = Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))
wheel.save('wheel_parchment_2048.png')

# ------------------------------------------------- 8. bronze badge
OUT = 1400
scale = OUT / S
wheel_s = wheel.resize((OUT, OUT), Image.LANCZOS)
wheel_s = wheel_s.filter(ImageFilter.UnsharpMask(radius=1.2, percent=45, threshold=3))

b_src = Image.open('img2.png').convert('RGB')
BCX, BCY, BR = 218.11, 221.00, 130.6
PAD = 1.55
box = tuple(int(round(v)) for v in (BCX - BR * PAD, BCY - BR * PAD,
                                    BCX + BR * PAD, BCY + BR * PAD))
crop = b_src.crop(box)
R_BADGE = 281.0 * scale
up = int(round(crop.size[0] * (R_BADGE / BR)))
crop = crop.resize((up, up), Image.LANCZOS)
crop = crop.filter(ImageFilter.UnsharpMask(radius=1.6, percent=95, threshold=2))
crop = crop.filter(ImageFilter.UnsharpMask(radius=0.6, percent=55, threshold=1))

n = up
gy, gx = np.mgrid[0:n, 0:n].astype(np.float32)
c = (n - 1) / 2.0
rad = np.hypot(gx - c, gy - c)
alpha = np.clip((R_BADGE + 0.4 - rad) / 1.8, 0, 1)

badge = np.array(crop).astype(np.float32)
bn = ndimage.gaussian_filter(rng.random((n, n)).astype(np.float32), 0.6)
badge *= (0.975 + 0.05 * bn)[..., None]

wa = np.array(wheel_s).astype(np.float32)
x0 = int(round(OUT / 2 - c))
y0 = int(round(OUT / 2 - c))

sh = np.clip((R_BADGE + 12.0 - rad) / 15.0, 0, 1) ** 1.3
sh = ndimage.gaussian_filter(sh, R_BADGE * 0.045)
sh = np.clip(sh - alpha * 0.55, 0, 1)
region = wa[y0:y0 + n, x0:x0 + n]
region *= (1.0 - 0.40 * sh)[..., None]
region[:] = region * (1 - alpha[..., None]) + badge * alpha[..., None]
wa[y0:y0 + n, x0:x0 + n] = region

Image.fromarray(np.clip(wa, 0, 255).astype(np.uint8)).save('wheel_new.png')
print('saved wheel_new.png', OUT)
