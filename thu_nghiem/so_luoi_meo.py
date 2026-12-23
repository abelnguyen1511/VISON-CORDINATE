#!/usr/bin/env python3
"""So phần tìm lưới, khử méo viết bằng Rust với bản Python và OpenCV: ra cùng số không, nhanh hơn bao nhiêu.

    python3 thu_nghiem/so_luoi_meo.py
"""
import ctypes as C
import glob
import os
import sys
import time

import cv2
import numpy as np

import mo_phong as mp
import cam as camera
import luoi

S, p = mp._so, mp._p


def lu(a, K, kieu=0, l=None):  # noqa: E741
    a = np.ascontiguousarray(a, np.float32)
    H = np.array(l[0] if l else np.eye(3), np.float64)
    c, h, e, ms = C.c_int(l[1] if l else 0), C.c_int(l[2] if l else 0), C.c_double(), C.c_double()
    ok = S.lu_tim(p(a), a.shape[1], a.shape[0], p(np.ascontiguousarray(K, np.float64)), kieu, p(H), C.byref(c), C.byref(h), C.byref(e), C.byref(ms))
    return (H / H[2, 2], c.value, h.value, e.value, ms.value) if ok else (None, 0, 0, 0, ms.value)


def lech(H1, H2, cot, hang):
    """Hai lưới lệch nhau bao nhiêu pixel: (trung bình, lớn nhất) trên mọi giao điểm."""
    g = np.array([[x, y] for x in range(cot + 1) for y in range(hang + 1)], float)
    d = np.linalg.norm(luoi.chieu(H1, g) - luoi.chieu(H2, g), axis=1)
    return d.mean(), d.max()


def khu_meo(y, uv, K, D, kh, lan=1):
    x0, y0, w, h = kh
    ry, ruv, ms = np.empty((h, w), np.uint8), np.empty((h // 2, w // 2, 2), np.uint8), C.c_double()
    S.me_khu(p(y), p(uv), y.shape[1], y.shape[0], p(K), p(np.ascontiguousarray(D, np.float64).ravel()[:5].copy()), p(np.array(kh, np.int32)), p(ry), p(ruv), lan, C.byref(ms))
    return ry, ruv, ms.value


if __name__ == "__main__":
    K, D = camera.thong_so(1)
    a = cv2.imread(str(mp.GOC / "du_lieu" / "go_trong.png"))
    xam = (a[..., 0].astype(np.float32) - 16) * 255 / 219
    t = time.perf_counter()
    P = luoi.tim(xam, K)
    tp = time.perf_counter() - t
    R = lu(xam, K)
    print(f"tìm từ đầu, ảnh gỗ trống trọn khung: Python {tp * 1e3:.0f} ms {P[1:]}, Rust {R[4]:.0f} ms {R[1:3]}, lệch nhau (tb, max) %.3f %.3f px" % lech(P[0], R[0], P[1], P[2]))
    ds = sorted(glob.glob(os.environ.get("CANH", "") + "/canh_*.npz"))
    if ds:
        e, n, t1, t2 = [], 0, [], []
        for f in ds[::4]:
            z = np.load(f)
            g = z["bgr"].astype(np.float32) @ np.float32([.114, .587, .299])
            K2 = K.copy()
            H = z["H"]
            # lưới trọn khung và lưới trên phần cắt khác nhau một phép dời: suy ra tâm ảnh mới
            x0, y0, *_ = mp.khung(P[0], P[1], P[2])
            K2[0, 2] -= x0
            K2[1, 2] -= y0
            r = lu(g, K2)
            t1.append(r[4])
            if r[0] is None:
                print("  không thấy lưới:", os.path.basename(f))
                continue
            n += 1
            b = lu(g, K2, 1, (H, int(z["cot"]), int(z["hang"])))
            t2.append(b[4])
            e.append((*lech(r[0], H, 19, 26), *lech(b[0], H, 19, 26), b[3]))
        e = np.array(e)
        print(f"ảnh thật đang có vật ({n}/{len(ds[::4])} cảnh): tìm từ đầu {np.median(t1):.0f} ms, lệch với lưới của chương trình Python tb {np.median(e[:, 0]):.2f} max {e[:, 1].max():.2f} px;"
              f" bám {np.median(t2):.1f} ms, lệch tb {np.median(e[:, 2]):.2f} max {e[:, 3].max():.2f} px, sai dư {np.median(e[:, 4]):.2f}")
    # bám khi tấm gỗ bị dời một chút
    for d in (1, 3, 8, 20):
        T = np.array([[1, 0, d], [0, 1, d * .5], [0, 0, 1.]])
        v = cv2.warpPerspective(xam, T, xam.shape[1::-1], borderValue=128)
        t = time.perf_counter()
        q = luoi.bam(v, *P)
        t = (time.perf_counter() - t) * 1e3
        b, c = lu(v, K, 1, P), lu(v, K, 2, P)
        f = lambda H: "không" if H is None else "%.2f px" % lech(H, T @ P[0], P[1], P[2])[1]  # noqa: E731
        print(f"dời {d} px: bám Python {f(q[0] if q else None)} {t:.1f} ms | bám Rust {f(b[0])} {b[4]:.1f} ms | tìm lại Rust {f(c[0])} {c[4]:.1f} ms")
    # khử méo
    y, uv = np.ascontiguousarray(a[..., 0]), np.ascontiguousarray(a[::2, ::2, 1:])
    x0, y0, x1, y1 = mp.khung(P[0], P[1], P[2])
    kh = (x0, y0, x1 - x0, y1 - y0)
    m = camera.KhuMeo(K, D, kh)
    for n in (6, 1):
        cv2.setNumThreads(n)
        t = time.perf_counter()
        for _ in range(50):
            m.xam(y)
            cv2.remap(uv, *m.c, cv2.INTER_LINEAR, borderValue=(128, 128))
        print(f"khử méo {kh[2]}x{kh[3]}, OpenCV {n} luồng: {(time.perf_counter() - t) * 20:.2f} ms")
    ry, ruv, ms = khu_meo(y, uv, K, D, kh, 50)
    oy, ouv = m.xam(y), cv2.remap(uv, *m.c, cv2.INTER_LINEAR, borderValue=(128, 128))
    dy, dc = np.abs(ry.astype(int) - oy), np.abs(ruv.astype(int) - ouv)
    print(f"khử méo Rust ({os.environ.get('RAYON_NUM_THREADS', 'mọi')} luồng): {ms:.2f} ms; so với OpenCV: Y lệch tb {dy.mean():.3f} max {dy.max()}, UV tb {dc.mean():.3f} max {dc.max()}")
