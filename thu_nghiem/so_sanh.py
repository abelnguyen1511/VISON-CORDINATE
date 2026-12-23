#!/usr/bin/env python3
"""Chấm các cách dựng khối 3D trên bộ đề (xem bo_de.py và tinh_do_sau.py).

    python3 thu_nghiem/so_sanh.py tam/do_sau 5678        # các cách 5, 6, 7, 8 trên mặt nạ đúng: chỉ so phần 3D
    python3 thu_nghiem/so_sanh.py tam/do_sau AB tu_tach  # mặt nạ do máy tự tách: chấm trọn dây chuyền
"""
import json
import os
import sys
import time
from collections import defaultdict
from multiprocessing import Pool

for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(k, "1")
import cv2  # noqa: E402
import numpy as np  # noqa: E402
from scipy.ndimage import map_coordinates  # noqa: E402

import bo_de  # noqa: E402
import khoi_3d as k3  # noqa: E402
import loi  # noqa: E402
import mo_phong as mp  # noqa: E402
from do_sau import do_cao  # noqa: E402

cv2.setNumThreads(1)
KHUNG = (150, 0, 924, 692)                                          # phần ảnh đưa vào mạng: trọn tấm gỗ
SAU = sys.argv[1] if len(sys.argv) > 1 else None
CHON = sys.argv[2] if len(sys.argv) > 2 else "123456789AB"
TU_TACH = len(sys.argv) > 3 and sys.argv[3] == "tu_tach"
nen, H, K, cot, hang, so_canh = bo_de.chung()
_may_tach = None


def tach(a, so, mo_ta):
    """Mặt nạ máy tự tách, đánh số lại theo đáp án (vật nào trùng nhiều nhất). Không thấy thì mất số đó."""
    global _may_tach
    import tach_vat as tv
    if _may_tach is None:
        rng = np.random.default_rng(5)
        lech = cv2.warpAffine(nen, np.float32([[1, 0, .25], [0, 1, -.2]]), nen.shape[1::-1], borderMode=cv2.BORDER_REPLICATE)
        _may_tach = tv.Rust(tv.nv12(tv.yuv(np.clip(lech + rng.normal(0, .8, nen.shape), 0, 255))), H, K, cot, hang)
    m, ra = _may_tach(tv.nv12(tv.yuv(a))), np.zeros_like(so)
    for k in range(1, m.max() + 1):
        d = np.bincount(so[m == k], minlength=256)
        d[0] = 0
        if d.max() > 20:
            ra[m == k] = d.argmax()
    return ra


def cao_anh(q, vat, m):
    """Độ cao (ô) cho từng điểm ảnh gốc quanh vật m, từ nghịch đảo độ sâu q của khung KHUNG."""
    x0, y0, w, h = KHUNG
    z, _ = do_cao(q, KHUNG, H, K, cot, hang, vat, "gan")
    x, y, ww, hh = cv2.boundingRect(m.astype(np.uint8))
    r = np.zeros(m.shape, np.float32)
    u, v = np.meshgrid(np.arange(x - 3, x + ww + 3), np.arange(y - 3, y + hh + 3))
    a = map_coordinates(z, [(v - y0 + .5) * q.shape[0] / h - .5, (u - x0 + .5) * q.shape[1] / w - .5], order=1, mode="nearest")
    ok = (u >= 0) & (v >= 0) & (u < m.shape[1]) & (v < m.shape[0])
    r[v[ok], u[ok]] = a[ok]
    return r


def that(V, ds, so):
    """Đáp án: khối đặc của riêng vật `so`."""
    ds = [dict(k, vat=1) for k in ds if k["vat"] == so]
    ra, goc, g = np.empty((V.nz, V.ny, V.nx), np.uint8), np.array([V.x0, V.y0, 0], np.float32), mp.dong_goi(ds)
    mp._so.gl_the_tich(g, len(g), mp._p(goc), mp.C.c_float(k3.BUOC), V.nx, V.ny, V.nz, mp._p(ra))
    return ra > 0


def p10_rust(g, m, V, zd=None, nhan=None, so=1, **_):
    k = loi.khop([loi.goc(H, K, nhan, so, zd)])[0]
    return loi.dac(k[0], k[1], V)


def p11_rust(g, m, V, zd=None, nhan=None, so=1, **_):
    return loi.hinh([loi.goc(H, K, nhan, so, zd)], V)[0]


CACH = {**k3.CACH, "A khớp khối bản Rust": p10_rust, "B khối hoặc dáng tự do": p11_rust}


def mot_canh(i):
    a, cao, so, ds, mo_ta = bo_de.mo(i)
    so_that = so
    if TU_TACH:
        so = tach(a, so, mo_ta)
    g, kq = k3.Goc(H, K), []
    q = np.load(f"{SAU}/{i:03d}.npy") if SAU else None
    for o in mo_ta:
        m = so == o["so"]
        if (so_that == o["so"]).sum() < 30 or m.sum() < 30:
            continue
        # bị vật khác che nhiều thì để riêng: mặt nạ nhìn thấy không còn là cả vật
        rieng = mp.ve(nen, H, K, [k for k in ds if k["vat"] == o["so"]], mau_phu=1, nhieu=0, mo=0)[2] > 0 if len(mo_ta) > 1 else so_that == o["so"]
        che = 1 - (so_that == o["so"]).sum() / max(rieng.sum(), 1)
        V = k3.Vung(g, m)
        b = that(V, ds, o["so"])
        zd = cao_anh(q, so > 0, m) if SAU else np.where(m, cao, 0).astype(np.float32)
        for ten, f in CACH.items():
            if ten[0] not in CHON:
                continue
            t = time.perf_counter()
            try:
                v = f(g, m, V, zd=zd, anh=a, nhan=so, so=o["so"])
            except Exception as e:  # noqa: BLE001
                print("LỖI", i, o["ten"], ten, repr(e), flush=True)
                v = np.zeros(b.shape, bool)
            kq.append(dict(canh=i, ten=o["ten"], cach=ten, che=float(che), giay=time.perf_counter() - t, **k3.cham(V, v, b)))
    return kq


def bang(kq, loc=lambda r: True, ten="cach"):
    g = defaultdict(list)
    for r in kq:
        if loc(r):
            g[r[ten]].append(r)
    print(f"{'':26s} {'n':>4s} | IoU 3D giữa  xấu20% | IoU đáy giữa  xấu20% | lệch tâm mm giữa  xấu20% | lệch cao mm giữa  xấu20% | bề mặt mm giữa  xấu20% | giây")
    for k, v in g.items():
        x = lambda c, p: np.percentile([r[c] for r in v], p)  # noqa: E731, B023
        c = np.abs([r["cao"] for r in v]) * 10
        d = np.nan_to_num([r["lech"] for r in v], nan=9) * 10
        print(f"{k:26s} {len(v):4d} | {x('iou3', 50):10.2f} {x('iou3', 20):7.2f} | {x('iou_day', 50):11.2f} {x('iou_day', 20):7.2f} | {np.median(d):14.1f} {np.percentile(d, 80):8.1f} | {np.median(c):14.1f} {np.percentile(c, 80):8.1f} | {10 * x('be_mat', 50):12.1f} {10 * x('be_mat', 80):8.1f} | {x('giay', 50):.2f}")


if __name__ == "__main__":
    with Pool(5) as p:
        kq = [r for ds in p.imap_unordered(mot_canh, range(so_canh)) for r in ds]
    kq.sort(key=lambda r: (r["cach"], r["canh"]))
    ra = bo_de.RA.parent / f"cham_{os.path.basename(SAU) if SAU else 'cao_dung'}_{CHON}{'_tu_tach' if TU_TACH else ''}.json"
    ra.write_text(json.dumps(kq))
    print("độ cao lấy từ:", SAU or "đáp án", "| vật không bị che quá 10%")
    bang(kq, lambda r: r["che"] < .1)
    print("vật bị che từ 10%")
    bang(kq, lambda r: r["che"] >= .1)
