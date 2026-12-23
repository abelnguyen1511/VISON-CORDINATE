#!/usr/bin/env python3
"""Thêm góc nhìn thì mặt nạ 3D tốt lên bao nhiêu? Góc thứ hai có thể tới từ camera thứ hai, hoặc từ chính camera này khi xoay tấm gỗ.

    python3 thu_nghiem/nhieu_goc.py                  # mọi cách (15 phút)
    python3 thu_nghiem/nhieu_goc.py khoét "khoét sâu"  # chỉ vài cách; ảnh và nhiễu vẫn y như khi chạy đủ

Chỉ thử phần dựng khối: mặt nạ lấy từ bộ mô phỏng rồi làm sai mép cỡ 0,35 pixel, độ cao thêm sai số giống mạng đo độ sâu thật.
"""
import os
import sys
from collections import defaultdict
from multiprocessing import Pool

os.environ.setdefault("RAYON_NUM_THREADS", "1")
import cv2  # noqa: E402
import numpy as np  # noqa: E402

import bo_de  # noqa: E402
import khoi_3d as k3  # noqa: E402
import loi  # noqa: E402
import mo_phong as mp  # noqa: E402
from do_sau import tu_the  # noqa: E402

cv2.setNumThreads(1)
nen, H, K, cot, hang, _ = bo_de.chung()


def xoay_go(do):
    """H khi tấm gỗ đã xoay quanh tâm của nó `do` độ (vật nằm yên trên gỗ)."""
    a, x, y = np.radians(do), cot / 2, hang / 2
    c, s = np.cos(a), np.sin(a)
    return H @ np.array([[c, -s, x - c * x + s * y], [s, c, y - s * x - c * y], [0, 0, 1]])


def camera_hai(ngang):
    """H nhìn từ camera thứ hai, đặt song song và lệch sang phải `ngang` ô."""
    R, T = tu_the(H, K)
    return K @ np.c_[R[:, 0], R[:, 1], T - [ngang, 0, 0]]


CAC_GOC = {
    "1 góc": [H],
    "+ camera 2 cách 6,5 cm": [H, camera_hai(6.5)],
    "+ xoay gỗ 30°": [H, xoay_go(30)],
    "+ xoay gỗ 90°": [H, xoay_go(90)],
    "4 góc, cách 90°": [xoay_go(a) for a in range(0, 360, 90)],
    "8 góc, cách 45°": [xoay_go(a) for a in range(0, 360, 45)],
}


CACH = [a for a in sys.argv[1:]] or ["khối", "khoét", "khoét sâu"]


def nhin(h, ds, so, rng):
    """(mặt nạ, độ cao) của vật `so` nhìn từ góc h, đã thêm sai số."""
    _, cao, nh = mp.ve(nen, h, K, [k for k in ds if k["vat"] == so], mau_phu=1, nhieu=0, mo=0)
    m = (nh > 0).astype(np.float32)
    # mép gợn khoảng 0,35 pixel
    g = cv2.GaussianBlur(rng.normal(0, 1, m.shape).astype(np.float32), (0, 0), 3)
    b = cv2.GaussianBlur(m, (0, 0), 1)
    m = (b + 4 * b * (1 - b) * g / g.std() * .14 > .5).astype(np.uint8)
    n = cv2.resize(rng.normal(0, 1, (12, 20)).astype(np.float32), m.shape[::-1], interpolation=cv2.INTER_CUBIC)
    z = cao * np.exp(rng.normal(.1, .12)) * (1 + .06 * n) + .1 * rng.normal()
    return m, np.where(m > 0, np.maximum(z, 0), 0).astype(np.float32)


def khoet(cac, V, sau=False):
    """Khoét khối đặc: ô nào chiếu ra ngoài mặt nạ ở bất kỳ góc nào thì bỏ. sau: bỏ thêm ô nằm trước bề mặt mà mạng độ sâu đo được.

    Góc nào vật chạm biên ảnh thì đã bị loại từ trước, nên chỗ chiếu ra ngoài ảnh chắc chắn không phải vật.
    """
    v = np.ones((V.nz, V.ny, V.nx), bool)
    z = (np.arange(V.nz) + .5) * k3.BUOC
    for h, m, cao in cac:
        R, T = tu_the(h, K)
        for k in range(V.nz):
            if not v[k].any():
                continue
            A = K @ np.c_[R[:, 0], R[:, 1], R[:, 2] * z[k] + T]
            w = A[2, 0] * V.x + A[2, 1] * V.y + A[2, 2]
            i = np.round((A[1, 0] * V.x + A[1, 1] * V.y + A[1, 2]) / w).astype(int)
            j = np.round((A[0, 0] * V.x + A[0, 1] * V.y + A[0, 2]) / w).astype(int)
            ok = (i >= 0) & (j >= 0) & (i < m.shape[0]) & (j < m.shape[1])
            t = np.zeros(i.shape, bool)
            t[ok] = m[i[ok], j[ok]] > 0
            if sau:                                                 # tia nhìn đi xuống: ô cao hơn bề mặt ở cùng pixel là nằm trước bề mặt
                t[ok] &= z[k] < cao[i[ok], j[ok]] * 1.1 + .1
            v[k] &= t
    return v


def lam(i):
    _, _, so, ds, mo_ta = bo_de.mo(i)
    rng, kq = np.random.default_rng(i), []
    if len(mo_ta) > 1:
        return kq
    o = mo_ta[0]
    V = k3.Vung(k3.Goc(H, K), so > 0)
    ra, goc = np.empty((V.nz, V.ny, V.nx), np.uint8), np.array([V.x0, V.y0, 0], np.float32)
    g = mp.dong_goi([dict(k, vat=1) for k in ds])
    mp._so.gl_the_tich(g, len(g), mp._p(goc), mp.C.c_float(k3.BUOC), V.nx, V.ny, V.nz, mp._p(ra))
    dap = ra > 0
    for ten, hs in CAC_GOC.items():
        cac = [(h, *nhin(h, ds, o["so"], rng)) for h in hs]
        # góc nào vật ra ngoài ảnh hoặc chạm biên thì bỏ
        cac = [c for c in cac if c[1].any() and not (c[1][0].any() or c[1][-1].any() or c[1][:, 0].any() or c[1][:, -1].any())]
        if len(cac) < len(hs):
            continue
        for cach in CACH:
            v = loi.dac_hinh(loi.hinh([loi.goc(h, K, m, 1, z) for h, m, z in cac]), V) if cach == "khối" else khoet(cac, V, cach == "khoét sâu")
            kq.append((ten, cach, o["ten"], k3.cham(V, v, dap)))
    return kq


if __name__ == "__main__":
    with Pool(5) as p:
        kq = [r for x in p.imap_unordered(lam, range(84)) for r in x]
    g = defaultdict(list)
    for ten, cach, vat, c in kq:
        g[ten, cach].append((vat, c))
    for ten in CAC_GOC:
        for cach in CACH:
            v = g.get((ten, cach))
            if v:
                x = lambda k: np.array([c[k] for _, c in v])  # noqa: E731, B023
                kho = [c["iou3"] for t, c in v if t in ("chu_L", "tai_nghe", "coc_quai", "nem", "cuon_bang")]
                print(f"{ten:24s} {cach:9s} n{len(v):3d}  IoU 3D tb {x('iou3').mean():.3f} giữa {np.median(x('iou3')):.3f} xấu20% {np.percentile(x('iou3'), 20):.2f} | IoU đáy {np.median(x('iou_day')):.3f} | bề mặt giữa {10 * np.median(x('be_mat')):.2f} mm | vật phức tạp {np.mean(kho):.2f}")
