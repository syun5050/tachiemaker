"""白い縁を消す (A): the light rim left around a character cut out of a white (or other plain)
background. Applied when the PSD is written (``sets.build_export_spec``), to the outer rim only;
``base_rgba.png`` is never rewritten (the made variants stay valid).

A rim pixel's colour is taken to be a mix of the colour just inside it (same part) and the old
background ``B``: ``C = t F + (1 - t) B``. ``t`` comes from where ``C`` lies between ``B`` and the
inner colour ``F``; the colour goes back to ``B + (C - B) / t`` (as ``compose.unmix_backdrop``, also
on alpha-255 pixels). Only whitish pixels (close to ``B``, not thin) may get a lower alpha; a
pixel almost exactly ``B`` becomes transparent. Coloured pixels and thin parts (hair tips) keep
their alpha.
"""

from __future__ import annotations

import numpy as np

from . import compose, mingparts
from .parts import ARM_BACKDROP_CHROMA  # 「色の付いた画素」: RGB の最大−最小がこれより大きい（腕の背景と同じ）

HALO_RIM_PX = 2  # ふち: 合成で alpha=0 の所からこの幅（幅 1024 の絵で。幅に比例）以内の画素だけ直す
HALO_INNER_GAP_PX = 2  # 「すぐ内側」: ふちからさらにこの幅（比例）だけ離れた、ほぼ不透明（HALO_INNER_ALPHA 以上）の画素
HALO_INNER_ALPHA = 240  # 「ほぼ不透明」: anime-seg は体の中でも 254 などを付けるので 255 だけにしない
HALO_INNER_REACH_PX = 4  # その内側の画素を、ふちの画素からこの幅（比例）＋上の 2 つの幅まで探して平均する
HALO_THIN_PX = 3  # 細い所（毛先・アホ毛・指先）: 太さがこの幅（比例）以下。alpha を下げない
HALO_MIN_CONTRAST = 32  # 内側の色と背景の色の差（RGB のいちばん大きい差）がこれより小さいと、混ざり具合を決められないので直さない
HALO_NEAR_INNER = 40  # 内側の色との差（RGB の距離）がこれ以下なら「色の付いた画素」: alpha を下げない
HALO_CLEAR_DIFF = 6  # 背景の色との差（RGB のいちばん大きい差）がこれ以下の白っぽい画素だけ alpha=0 にする
HALO_PASSES = 2  # 白い縁は 3 画素ほどあるので、透明にした所から 2 回目をかける（3 回目で減る白っぽい画素は、2 枚とも 1.5 ポイント以下）
HALO_T_MIN = 0.05  # 混ざり具合 t がこれより小さいと、色は内側の色にする（割り算で色が飛ばないように）
WHITE = np.array([255.0, 255.0, 255.0])


def _box_sum(v: np.ndarray, r: int) -> np.ndarray:
    """Sum over the (2r+1)^2 square around each pixel (zero outside), by an integral image."""
    h, w = v.shape[:2]
    pad = ((r + 1, r), (r + 1, r)) + ((0, 0),) * (v.ndim - 2)
    ii = np.pad(v.astype(np.float64), pad).cumsum(0).cumsum(1)
    k = 2 * r + 1
    return ii[k:k + h, k:k + w] - ii[:h, k:k + w] - ii[k:k + h, :w] + ii[:h, :w]


def _distance_to(clear: np.ndarray, reach: int) -> np.ndarray:
    """Steps (square) from ``clear`` up to ``reach``; further = ``reach + 1``."""
    d = np.full(clear.shape, reach + 1, np.int32)
    d[clear] = 0
    done = clear.copy()
    for k in range(1, reach + 1):
        ring = mingparts._dilate(done, 1) & ~done
        if not ring.any():
            break
        d[ring] = k
        done |= ring
    return d


def thin_parts(alpha: np.ndarray, width: int) -> np.ndarray:
    """細い所 (bool): visible pixels an opening of ``HALO_THIN_PX`` (scaled) wide removes."""
    on = alpha > 0
    rr = max(1, int(round(HALO_THIN_PX * width / mingparts.GROW_REF_WIDTH / 2.0)))
    return on & ~(mingparts._dilate(mingparts._erode(on, rr), rr) & on)


def dehalo(img: np.ndarray, clear: np.ndarray, backdrop: np.ndarray | None = None,
           labels: np.ndarray | None = None) -> np.ndarray:
    """``img`` (RGBA) with the light rim taken out: only visible pixels within ``HALO_RIM_PX`` of
    ``clear`` (where the picture is transparent in the composite) change. ``backdrop``: the old
    background colour (white when None). ``labels``: the part of each pixel (the inner colour is
    taken from the same part); None = one part. ``HALO_PASSES`` times: a pass starts again from
    what the one before made transparent."""
    out = compose.to_rgba(img)
    clear = np.asarray(clear, bool)
    for _ in range(HALO_PASSES):
        before = out[:, :, 3] > 0
        out = _dehalo_once(out, clear, backdrop, labels)
        gone = before & (out[:, :, 3] == 0)
        if not gone.any():
            break
        clear = clear | gone
    return out


def _dehalo_once(img: np.ndarray, clear: np.ndarray, backdrop: np.ndarray | None,
                 labels: np.ndarray | None) -> np.ndarray:
    out = compose.to_rgba(img)
    a = out[:, :, 3]
    w = a.shape[1]
    b = WHITE if backdrop is None else np.asarray(backdrop, np.float64)
    r = max(1, mingparts.scaled_px(HALO_RIM_PX, w))
    gap = mingparts.scaled_px(HALO_INNER_GAP_PX, w)
    reach = r + gap + max(1, mingparts.scaled_px(HALO_INNER_REACH_PX, w))
    d = _distance_to(clear & (a == 0), r + gap + 1)
    rim = (a > 0) & (d <= r)
    if not rim.any():
        return out
    inner = (a >= HALO_INNER_ALPHA) & (d > r + gap)
    rgb = out[:, :, :3].astype(np.float64)
    ref = np.full(rgb.shape, np.nan)
    labs = np.zeros(a.shape, np.int32) if labels is None else np.asarray(labels)
    for k in np.unique(labs[rim]):
        m = inner & (labs == k)
        if not m.any():
            continue
        cnt = _box_sum(m.astype(np.float64), reach)
        s = _box_sum(np.where(m[:, :, None], rgb, 0.0), reach)
        here = rim & (labs == k) & (cnt > 0)
        ref[here] = s[here] / cnt[here][:, None]
    has = rim & np.isfinite(ref[:, :, 0])
    if not has.any():
        return out
    c = rgb[has]
    f = ref[has]
    fb = f - b
    contrast = np.abs(fb).max(axis=1) >= HALO_MIN_CONTRAST
    t = np.clip(((c - b) * fb).sum(axis=1) / np.maximum((fb * fb).sum(axis=1), 1e-9), 0.0, 1.0)
    fix = contrast & (t < 1.0)
    new_c = np.where((t >= HALO_T_MIN)[:, None], b + (c - b) / np.maximum(t, HALO_T_MIN)[:, None], f)
    new_c = np.clip(new_c, 0, 255)
    chroma = c.max(axis=1) - c.min(axis=1)
    coloured = (chroma > ARM_BACKDROP_CHROMA) | (np.sqrt(((c - f) ** 2).sum(axis=1)) <= HALO_NEAR_INNER)
    thin = thin_parts(a, w)[has]
    may_fade = fix & ~coloured & ~thin
    al = a[has].astype(np.float64)
    new_a = np.where(may_fade, np.minimum(al, np.rint(255.0 * t)), al)
    gone = may_fade & (np.abs(c - b).max(axis=1) <= HALO_CLEAR_DIFF)
    new_a[gone] = 0
    px = out[has]
    px[fix, :3] = np.rint(new_c[fix]).astype(np.uint8)
    px[:, 3] = new_a.astype(np.uint8)
    px[new_a == 0] = 0
    out[has] = px
    return out

