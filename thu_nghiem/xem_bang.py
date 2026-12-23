#!/usr/bin/env python3
"""Xem kết quả chấm theo từng loại vật: python3 thu_nghiem/xem_bang.py tam/cham_xxx.json A"""
import json
import sys

import numpy as np

kq = json.load(open(sys.argv[1]))
for c in sys.argv[2]:
    v = [r for r in kq if r["cach"][0] == c and r["che"] < .1]
    print(v[0]["cach"])
    for t in sorted({r["ten"] for r in v}):
        w = [r for r in v if r["ten"] == t]
        x = lambda k: np.median([r[k] for r in w])  # noqa: E731, B023
        print(f"  {t:12s} n{len(w):3d}  IoU3 {x('iou3'):.2f}  IoU đáy {x('iou_day'):.2f}  lệch tâm {10 * x('lech'):5.1f} mm  cao {10 * x('cao'):+6.1f}/{10 * x('cao_that'):.0f} mm  thể tích x{x('tt'):.2f}  bề mặt {10 * x('be_mat'):4.1f} mm")
