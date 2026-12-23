#!/usr/bin/env python3
"""Vật trơn cùng tông màu với tấm gỗ (hộp các-tông, khối gỗ): không có màu lạ để bám, chỉ có đường kẻ bị che mất. Dựng vật rồi sơn lại đúng U V của gỗ,
chỉ khác độ sáng, xem tách được bao nhiêu.

    python3 thu_nghiem/cung_mau_go.py
"""
import sys

import cv2
import numpy as np

import mo_phong as mp
import tach_vat as t

VAT = (("hop_cao", 6, 9, 30), ("hop_thap", 13, 8, 10), ("lap_phuong", 10, 17, 50), ("hop_thap", 5, 20, 70), ("lon", 14, 14, 0), ("nap_chai", 9, 6, 0))


def son(a, m, go, k, rng):
    """Sơn lại vùng m: U V của gỗ, sáng bằng k lần gỗ, giữ sáng tối giữa các mặt."""
    yv = cv2.cvtColor(a, cv2.COLOR_BGR2YUV).astype(np.float32)
    s = yv[..., 0][m]
    yv[m] = np.column_stack([np.clip(np.clip(s / s.mean(), .6, 1.4) * go[0] * k, 16, 235), np.full(m.sum(), go[1]), np.full(m.sum(), go[2])])
    return cv2.cvtColor(np.clip(yv + rng.normal(0, 1.2, yv.shape), 0, 255).astype(np.uint8), cv2.COLOR_YUV2BGR)


def chinh():
    nen, H, K, cot, hang = mp.nen_that()
    h, w = nen.shape[:2]
    rng = np.random.default_rng(1)
    lech = cv2.warpAffine(nen, np.float32([[1, 0, .25], [0, 1, -.2]]), (w, h), borderMode=cv2.BORDER_REPLICATE)
    f = t.Rust(t.nv12(t.yuv(lech.astype(np.float32))), H, K, cot, hang)
    vung = cv2.resize(f.vung, (w, h), interpolation=0) > 0
    go = np.median(cv2.cvtColor(nen, cv2.COLOR_BGR2YUV)[vung], 0)
    print("sáng so với gỗ | IoU từng vật:", ", ".join(v[0] for v in VAT))
    for k in (.35, .45, .6, .8, 1., 1.2):
        r = []
        for ten, x, y, goc in VAT:
            a, _, so = mp.ve(nen, H, K, [dict(q, van=0) for q in mp.dat(ten, x, y, goc, "xám", 1)], mp.den((-.3, .4, 1), .6, .35), nhieu=0)
            m0 = so > 0
            m = f(t.nv12(t.yuv(son(a, m0, go, k, rng).astype(np.float32)))) > 0
            m0 &= vung
            r.append((m & m0).sum() / max((m | m0).sum(), 1))
        print(f"{k:14.2f} | " + "  ".join(f"{x:.2f}" for x in r) + f"   giữa {np.median(r):.2f}", flush=True)


if __name__ == "__main__":
    sys.exit(chinh())
