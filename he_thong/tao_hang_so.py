#!/usr/bin/env python3
"""Tính sẵn các số cố định của ba vật cho phần đo viết bằng Rust: rust/src/vi_tri/hang_so.json. Chỉ chạy lại khi đổi khoi_6.json, khoi_nhe.json hay mẫu màu của bút, rồi dựng lại dinh-vi.

    khoi     các mảnh lồi của khối dùng để khớp        tua   các mặt vật có thể úp xuống bàn: (hướng ra ngoài, tâm vật cao hơn mặt đó bao nhiêu mm)
    manh     khối đã thưa bớt để xét vướng                 gap   các chỗ kẹp trên vật           hinh_3d   khối cho khung 3D của trang xem
"""
import json
import os
import sys

import numpy as np
from scipy.spatial import ConvexHull

sys.dont_write_bytecode = True
O = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, O)
import doc_than

TEN = ("camera_mount", "but", "hop_tai_nghe")
KHOI, NHE = (json.load(open(os.path.join(O, t))) for t in ("khoi_6.json", "khoi_nhe.json"))
KHOI = {k: [np.array(m, float) for m in v] for k, v in KHOI.items()}


def mat_tua(ten):
    h, ra = ConvexHull(np.concatenate(KHOI[ten])), {}
    for t, e in zip(h.simplices, h.equations):
        a, b, c = h.points[t]
        k = tuple(np.round(e[:3], 1))
        n, d, s = ra.get(k, (np.zeros(3), 0, 0))
        m = np.linalg.norm(np.cross(b - a, c - a)) / 2
        ra[k] = n + e[:3] * m, d - e[3] * m, s + m
    return [((n / np.linalg.norm(n)).tolist(), float(d / s)) for n, d, s in ra.values() if s > 150]


def hinh_3d(ten, n=90):
    """Các đỉnh nằm ngoài cùng theo n hướng rải đều, và các tam giác bao chúng."""
    i = np.arange(n) + .5
    ph, th, ra = np.arccos(1 - 2 * i / n), np.pi * (1 + 5 ** .5) * i, []
    h = np.c_[np.cos(th) * np.sin(ph), np.sin(th) * np.sin(ph), np.cos(ph)]
    for m in KHOI[ten]:
        m = m[np.unique((m @ h.T).argmax(0))]
        c = ConvexHull(m)
        ra.append(dict(dinh=m.round(2).tolist(), mat=[[int(i) for i in (s if np.cross(m[s[1]] - m[s[0]], m[s[2]] - m[s[0]]) @ e[:3] > 0 else s[::-1])] for s, e in zip(c.simplices, c.equations)]))
    return ra


r = dict(vat={t: dict({k: NHE[t][k] for k in ("co", "sai", "sai_doc", "sai_goc", "gap", "manh")}, khoi=[m.tolist() for m in KHOI[t]], tua=[] if t == "but" else mat_tua(t)) for t in TEN},
         mau_but=doc_than.MAU["but"].tolist(), hinh_3d={t: hinh_3d(t) for t in TEN})
with open(os.path.join(O, "../rust/src/vi_tri/hang_so.json"), "w") as f:
    json.dump(r, f, separators=(",", ":"))
print({t: (len(v["tua"]), len(v["manh"])) for t, v in r["vat"].items()}, len(r["mau_but"]))
