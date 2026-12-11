"""挑一張偽彩色影像最像哪個色表（ironbow／inferno），規則同 self_train_test.invert_auto。"""
import numpy as np

from pseudo_stress import lut_of


def pick_palette(rgb):
    flat = rgb.reshape(-1, 3).astype(np.int32)
    code = (flat[:, 0] << 16) | (flat[:, 1] << 8) | flat[:, 2]
    uc, cnt = np.unique(code, return_counts=True)
    cols = np.stack([(uc >> 16) & 255, (uc >> 8) & 255, uc & 255], 1)
    keep = cols.max(1) > 8
    best = None
    for cm in ("ironbow", "inferno"):
        lut = lut_of(cm).astype(np.int32)
        d = ((cols[:, None, :] - lut[None]) ** 2).sum(-1)
        err = float((np.sqrt(d.min(1)) * cnt)[keep].sum() / max(cnt[keep].sum(), 1))
        if best is None or err < best[0]:
            best = (err, cm)
    return best[1]
