#!/usr/bin/env python3
"""Chấm các cách dựng khối 3D trên bộ đề (xem bo_de.py và tinh_do_sau.py).

    python3 thu_nghiem/so_sanh.py tam/do_sau 5678        # các cách 5, 6, 7, 8 trên mặt nạ đúng: chỉ so phần 3D
    python3 thu_nghiem/so_sanh.py tam/do_sau AC tu_tach  # mặt nạ do máy tự tách: chấm trọn dây chuyền

C là dây chuyền cuối cùng: ghép nhiều khối, tách vật che nhau.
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

import bo_de  # noqa: E402
import khoi_3d as k3  # noqa: E402
import loi  # noqa: E402
import mo_phong as mp  # noqa: E402

cv2.setNumThreads(1)
SAU = sys.argv[1] if len(sys.argv) > 1 else None
CHON = sys.argv[2] if len(sys.argv) > 2 else "123456789AB"
TU_TACH = len(sys.argv) > 3 and sys.argv[3] == "tu_tach"
nen, H, K, cot, hang, so_canh = bo_de.chung()
_may = None


def do_cao_va_mat_na(q, a, so):
    """(ảnh số theo đáp án, độ cao từng điểm ảnh, ảnh số do máy tự đánh, ảnh Y và UV). Chạy trọn dây chuyền thì mặt nạ do máy tự tách, đánh số
    lại theo đáp án: vật nào trùng nhiều nhất thì lấy số của vật đó, không trùng vật nào thì bỏ."""
    global _may
    import tach_vat as tv
    if _may is None:
        rng = np.random.default_rng(5)
        lech = cv2.warpAffine(nen, np.float32([[1, 0, .25], [0, 1, -.2]]), nen.shape[1::-1], borderMode=cv2.BORDER_REPLICATE)
        _may = tv.RustSau(tv.nv12(tv.yuv(np.clip(lech + rng.normal(0, .8, nen.shape), 0, 255))), H, K, cot, hang)
    x = tv.nv12(tv.yuv(a))
    m, cao = _may.chay(x, q, None if TU_TACH else so)
    if not TU_TACH:
        return m, cao, m, _may.tach(x)
    ra = np.zeros_like(so)
    for k in range(1, m.max() + 1):
        d = np.bincount(so[m == k], minlength=256)
        d[0] = 0
        if d.max() > 20:
            ra[m == k] = d.argmax()
    return ra, cao, m, _may.tach(x)


def that(V, ds, so):
    """Đáp án: khối đặc của riêng vật `so`."""
    ds = [dict(k, vat=1) for k in ds if k["vat"] == so]
    ra, goc, g = np.empty((V.nz, V.ny, V.nx), np.uint8), np.array([V.x0, V.y0, 0], np.float32), mp.dong_goi(ds)
    mp._so.gl_the_tich(g, len(g), mp._p(goc), mp.C.c_float(k3.BUOC), V.nx, V.ny, V.nz, mp._p(ra))
    return ra > 0


def p_a(V, zd, nhan, so, **_):
    k = loi.khop([loi.goc(H, K, nhan, so, zd)])[0]
    return loi.dac(k[0], k[1], V)


def p_b(V, zd, nhan, so, **_):
    return loi.dac_hinh(loi.hinh([loi.goc(H, K, nhan, so, zd)]), V)


def p_d(V, zd, nhan, so, **_):
    return loi.tu_do(loi.goc(H, K, nhan, so, zd), V, 1)


def p_e(V, zd, nhan, so, **_):
    return loi.tu_do(loi.goc(H, K, nhan, so, zd), V, 2)


CACH = {**{t: lambda V, g=None, m=None, f=f, **k: f(g, m, V, **k) for t, f in k3.CACH.items()},
        "A một khối (Rust)": p_a, "B ghép vài khối (Rust)": p_b, "C trọn dây chuyền (Rust)": None, "D lăng trụ (Rust)": p_d, "E trường cao (Rust)": p_e}


def mot_canh(i):
    a, cao, so, ds, mo_ta = bo_de.mo(i)
    so_that, zc = so, np.where(so > 0, cao, 0).astype(np.float32)
    tho = so
    if SAU:
        so, zc, tho, yuv = do_cao_va_mat_na(np.load(f"{SAU}/{i:03d}.npy"), a, so)
    g, kq = k3.Goc(H, K), []
    if "C" in CHON:
        t = time.perf_counter()
        nhan, hinh = loi.dung(yuv, H, K, tho, zc)
        tc = (time.perf_counter() - t) / max(len(mo_ta), 1)
        thua = set(range(1, len(hinh) + 1))
    for o in mo_ta:
        m, mt = so == o["so"], so_that == o["so"]
        if mt.sum() < 30:
            continue
        # bị vật khác che nhiều thì để riêng: mặt nạ nhìn thấy không còn là cả vật
        rieng = mp.ve(nen, H, K, [k for k in ds if k["vat"] == o["so"]], mau_phu=1, nhieu=0, mo=0)[2] > 0 if len(mo_ta) > 1 else mt
        che = float(1 - mt.sum() / max(rieng.sum(), 1))
        V = k3.Vung(g, m | mt)
        b = that(V, ds, o["so"])
        zd = np.where(m, zc, 0).astype(np.float32)
        for ten, f in CACH.items():
            if ten[0] not in CHON:
                continue
            t, v, giay = time.perf_counter(), np.zeros(b.shape, bool), 0
            if f is None:
                d = np.bincount(nhan[mt], minlength=2)
                d[0] = 0
                # đúng vật của nó: phần chung phải là phần lớn của cả hai mặt nạ
                k = int(d.argmax())
                if d[k] > .3 * mt.sum() and d[k] > .3 * (nhan == k).sum():
                    v = loi.dac_hinh(hinh[k - 1], V)
                    thua.discard(k)
                giay = tc
            elif m.sum() >= 30:
                try:
                    v = f(V=V, g=g, m=m, zd=zd, anh=a, nhan=so, so=o["so"])
                except Exception as e:  # noqa: BLE001
                    print("LỖI", i, o["ten"], ten, repr(e), flush=True)
            kq.append(dict(canh=i, ten=o["ten"], cach=ten, che=che, mat=not v.any(), giay=giay or time.perf_counter() - t, **k3.cham(V, v, b)))
    if "C" in CHON:
        kq.append(dict(canh=i, thua=len(thua)))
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
    if "C" in CHON:
        print("C: số vật báo thừa trên cả bộ đề:", sum(r["thua"] for r in kq if "thua" in r))
    kq = [r for r in kq if "ten" in r]
    print("mất:", {c[0]: sum(r["mat"] for r in kq if r["cach"] == c) for c in CACH if c[0] in CHON})
    kq.sort(key=lambda r: (r["cach"], r["canh"]))
    ra = bo_de.RA.parent / f"cham_{os.path.basename(SAU) if SAU else 'cao_dung'}_{CHON}{'_tu_tach' if TU_TACH else ''}.json"
    ra.write_text(json.dumps(kq))
    print("độ cao lấy từ:", SAU or "đáp án", "| vật không bị che quá 10%")
    bang(kq, lambda r: r["che"] < .1)
    print("vật bị che từ 10%")
    bang(kq, lambda r: r["che"] >= .1)
