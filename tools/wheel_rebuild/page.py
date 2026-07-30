"""Turn the white score sheets of the other two screens into aged book pages."""
import numpy as np
from PIL import Image
from scipy import ndimage

rng = np.random.default_rng(5)

REF = np.array(Image.open('ui_final_v2.png').convert('RGB')).astype(np.float32)
REF_SCALE = 1672.0                       # width the reference was authored at

# ---- clean paper texture lifted from the reference score sheet -------------
sheet = REF[186:665, 528:1344]
lum = sheet.mean(2)
mn = ndimage.minimum_filter(lum, size=(56, 56))
ys, xs = np.nonzero(mn > 205)
cy, cx = int(ys[len(ys) // 2]), int(xs[len(xs) // 2])
PATCH = sheet[cy - 28:cy + 28, cx - 28:cx + 28].copy()
PAPER_TONE = np.median(sheet[lum > 205].reshape(-1, 3), axis=0)
INK = np.array([54.0, 41.0, 26.0], np.float32)


def tiled(patch, h, w, ox=0, oy=0):
    ph, pw = patch.shape[:2]
    block = np.concatenate([np.concatenate([patch, patch[:, ::-1]], 1),
                            np.concatenate([patch[::-1], patch[::-1, ::-1]], 1)], 0)
    big = np.tile(block, (h // (2 * ph) + 2, w // (2 * pw) + 2, 1))
    return big[oy:oy + h, ox:ox + w]


def fbm(shape, res_list):
    out = np.zeros(shape, np.float32)
    s = 0.0
    for res, amp in res_list:
        n = rng.random((res, res)).astype(np.float32)
        z = ndimage.zoom(n, (shape[0] / res + 1e-6, shape[1] / res + 1e-6), order=3)
        out += amp * z[:shape[0], :shape[1]]
        s += amp
    out /= s
    out -= out.min()
    return out / max(out.max(), 1e-6)


def age_sheet(path, out_path, rect):
    img = np.array(Image.open(path).convert('RGB')).astype(np.float32)
    H, W, _ = img.shape
    x0, y0, x1, y1 = rect                       # inclusive
    h, w = y1 - y0 + 1, x1 - x0 + 1

    # texture at the target image's scale
    k = W / REF_SCALE
    pt = np.array(Image.fromarray(PATCH.astype(np.uint8)).resize(
        (int(round(PATCH.shape[1] * k)), int(round(PATCH.shape[0] * k))), Image.LANCZOS)
    ).astype(np.float32)

    paper = tiled(pt, h, w, ox=3, oy=7)
    paper = paper * (PAPER_TONE / np.maximum(np.median(pt.reshape(-1, 3), axis=0), 1.0))

    # break up the tiling with a very soft large-scale drift
    drift = 0.975 + 0.05 * fbm((h, w), [(3, 1.0), (7, 0.6), (17, 0.35)])
    paper *= drift[..., None]

    # a hair of edge shading so the page has a body
    gy, gx = np.mgrid[0:h, 0:w].astype(np.float32)
    e = np.minimum(np.minimum(gx, w - 1 - gx) / (0.16 * w),
                   np.minimum(gy, h - 1 - gy) / (0.16 * h))
    paper *= (0.955 + 0.045 * np.clip(e, 0, 1))[..., None]

    # ink coverage of the printed notation
    sub = img[y0:y1 + 1, x0:x1 + 1]
    a = np.clip(1.0 - sub.mean(2) / 255.0, 0, 1) * 0.96
    img[y0:y1 + 1, x0:x1 + 1] = paper * (1 - a[..., None]) + INK[None, None, :] * a[..., None]

    # seat the page: soft shadow below / right, faint highlight on top / left
    sh = np.zeros((H, W), np.float32)
    sh[y0 + 2:min(y1 + 4, H), x0 + 2:min(x1 + 4, W)] = 1.0
    sh = ndimage.gaussian_filter(sh, 2.2)
    sh[y0:y1 + 1, x0:x1 + 1] = 0.0
    img *= (1.0 - 0.22 * sh)[..., None]

    img[y0, x0:x1 + 1] *= 1.03
    img[y0:y1 + 1, x0] *= 1.03

    Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).save(out_path)
    print('saved', out_path, 'paper tone', PAPER_TONE)


age_sheet('rot.png', 'rot_aged.png', (500, 332, 1418, 636))
age_sheet('schema_ui.png', 'schema_ui_aged.png', (190, 366, 869, 591))
