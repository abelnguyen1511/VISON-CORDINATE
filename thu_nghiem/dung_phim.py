#!/usr/bin/env python3
"""Đo thời gian và sai số dựng hình trên các khung phim giả lập có vật che nhau (phim của phim.py).

    python3 thu_nghiem/dung_phim.py [số luồng]
"""
import json
import os
import pickle
import sys
import time

if __name__ == "__main__":
    os.environ["RAYON_NUM_THREADS"] = sys.argv[1] if len(sys.argv) > 1 else "6"
import cv2
import numpy as np

import loi
import mo_phong as mp
import tach_vat as tv

R, F = mp.GOC / "tam" / "phim", mp.GOC / "tam" / "dung_phim.pkl"
KHUNG = [("yen", 20), ("che", 15), ("che", 85), ("nhac", 20), ("dat_lay", 15), ("day", 15), ("day", 250), ("tu_do", 12), ("tu_do", 120), ("nhanh", 100)]


def mau():
    if F.exists() and len(ds := pickle.loads(F.read_bytes())) == len(KHUNG):
        return ds
    from do_sau import Mang
    m, ds = Mang(), []
    for ten, i in KHUNG:
        d = json.loads((R / ten / "mo_ta.json").read_text())
        w, h = d["rong"], d["cao"]
        n = w * h * 3 // 2
        a = np.array(np.memmap(R / ten / "hinh.nv12", np.uint8, "r")[i * n:(i + 1) * n])
        a = cv2.cvtColor(a.reshape(h * 3 // 2, w), cv2.COLOR_YUV2BGR_NV12)
        ds.append((tv.nv12(tv.yuv(a)), m(a[:692, 150:1074])))
    F.write_bytes(pickle.dumps(ds))
    return ds


def cham():
    nen, H, K, cot, hang = mp.nen_that()
    may = tv.RustSau(tv.nv12(tv.yuv(nen)), H, K, cot, hang)
    tong, sai = 0, []
    for (ten, i), (a, q) in zip(KHUNG, mau()):
        m, cao = may.chay(a, q, None)
        ts = []
        for _ in range(3):
            t, c = time.perf_counter(), time.process_time()
            _, hs = loi.dung(may.tach(a), H, K, m, cao)
            ts.append((time.perf_counter() - t, time.process_time() - c))
        t = min(ts)
        tong += t[0]
        that = json.loads((R / ten / "that.json").read_text())["khung"][i]["vat"]
        o = []
        for v in that:
            if v["vt"][2] < 8:
                e = min((np.hypot(k[1][0] - v["vt"][0], k[1][1] - v["vt"][1]) * 10, k[0]) for h in hs for k in h["cac"][:1]) if hs else (99, "mất")
                o.append(f"{v['ten']} {e[1]} {e[0]:.1f} mm")
                sai.append(e[0])
        print(f"{ten:8s}{i:4d}: {t[0] * 1e3:4.0f} ms (CPU {t[1] * 1e3:5.0f} ms), {len(hs)} vật | " + ", ".join(o))
    print(f"tổng {tong * 1e3:.0f} ms, lệch giữa {np.median(sai):.1f} mm, trên 5 mm: {sum(e > 5 for e in sai)}/{len(sai)}")


if __name__ == "__main__":
    cham()
