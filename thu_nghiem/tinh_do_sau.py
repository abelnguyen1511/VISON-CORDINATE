#!/usr/bin/env python3
"""Chạy mạng độ sâu trên cả bộ đề, ghi nghịch đảo độ sâu vào tam/do_sau (hay thư mục khác, để so các bản của mạng).

    python3 thu_nghiem/tinh_do_sau.py [engine] [thư mục ra]
"""
import sys
import time
from pathlib import Path

import numpy as np

import bo_de
from do_sau import Mang

RA = Path(sys.argv[2]) if len(sys.argv) > 2 else bo_de.RA.parent / "do_sau"
RA.mkdir(exist_ok=True)
m, tt = Mang(*sys.argv[1:2]), []
for i in range(bo_de.chung()[-1]):
    a = bo_de.mo(i)[0]
    t = time.perf_counter()
    q = m(a[:692, 150:1074])
    tt.append(time.perf_counter() - t)
    np.save(RA / f"{i:03d}.npy", q)
print(f"{len(tt)} ảnh, {1e3 * np.median(tt):.0f} ms mỗi ảnh")
