#!/usr/bin/env python3
"""Sinh bộ đề thử mặt nạ 3D: ảnh dựng, độ cao thật từng điểm ảnh, vật nào ở đâu.

    python3 thu_nghiem/bo_de.py            # 80 cảnh một vật (20 loại x 4 chỗ) + 40 cảnh nhiều vật, ghi vào tam/bo_de
"""
import json
import pickle
import sys
import time

import numpy as np

import mo_phong as mp

RA = mp.GOC / "tam" / "bo_de"


def sinh():
    RA.mkdir(parents=True, exist_ok=True)
    nen, H, K, cot, hang = mp.nen_that()
    np.savez(RA / "chung.npz", nen=nen, H=H, K=K, cot=cot, hang=hang)
    rng, t0 = np.random.default_rng(2026), time.time()
    viec = [(1, t) for t in mp.VAT for _ in range(4)] + [(int(rng.integers(2, 4)), None) for _ in range(40)]
    for i, (n, ten) in enumerate(viec):
        ds, mo_ta = mp.canh_ngau_nhien(rng, cot, hang, n, ten)
        a, cao, so = mp.ve(nen, H, K, ds, mp.den_ngau_nhien(rng), mau_phu=3, rng=rng)
        np.savez(RA / f"{i:03d}.npz", anh=a, cao=cao.astype(np.float16), so=so)
        (RA / f"{i:03d}.pkl").write_bytes(pickle.dumps((ds, mo_ta)))
    print(f"{len(viec)} cảnh trong {time.time() - t0:.0f} giây")
    (RA / "ds.json").write_text(json.dumps([len(viec)]))


def mo(i):
    z, (ds, mo_ta) = np.load(RA / f"{i:03d}.npz"), pickle.loads((RA / f"{i:03d}.pkl").read_bytes())
    return z["anh"], z["cao"].astype(np.float32), z["so"], ds, mo_ta


def chung():
    z = np.load(RA / "chung.npz")
    return z["nen"], z["H"], z["K"], int(z["cot"]), int(z["hang"]), json.loads((RA / "ds.json").read_text())[0]


if __name__ == "__main__":
    sys.exit(sinh())
