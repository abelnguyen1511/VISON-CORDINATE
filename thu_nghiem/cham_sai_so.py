#!/usr/bin/env python3
"""Con số `sai_so` mà chương trình tự khai có thật không: lấy sai số thật chia cho số tự khai.

Khai đúng thì khoảng 68 % số lần thương không quá 1 và 95 % không quá 2. Chạy cham_phim.py trước để có nhật ký.

    python3 thu_nghiem/cham_sai_so.py [phim...]
"""
import json
import sys

import numpy as np

import cham_phim
import mo_phong as mp

TEN = ("yên", "dời", "nhấc", "che")
O = np.array([9.6, -24.4, 16.6])    # chỗ đặt camera, cho phim thô không kèm thông số camera


def lay(ten):
    """Mỗi lần thấy một vật: (tình trạng, tên vật, [ngang, dọc, đứng, góc] lệch thật, số tự khai, có thấy chân không)"""
    that, nk = cham_phim.doc(ten)
    K = json.loads((cham_phim.PHIM / ten / "mo_ta.json").read_text()).get("K")
    for i, j, x, b in cham_phim.ghep(that, nk)[0]:
        if x["H"] is None:
            continue
        v = that["khung"][i]["vat"][j]
        o = O
        if K is not None:
            R, t = mp.camera_tt(np.array(x["H"]).reshape(3, 3), np.array(K))
            o = -R.T @ t.ravel()
        p, q = np.array(v["vt"], float), np.array(b["vt"])
        e = q - p
        d = q[:3] - o
        if b["vt"][2] <= .3:
            d[2] = 0
        d /= np.linalg.norm(d)
        doc = e[:3] @ d
        ngang = np.hypot(*(e[:2] - doc * d[:2]))
        dung = abs(e[2] - doc * d[2])
        yield b["tinh_trang"], v["ten"], (ngang, abs(doc), dung, abs(np.radians(cham_phim.lech_goc(np.degrees(q[3]), p[3], cham_phim.DOI_XUNG[v["ten"]])))), b["sai"], b["chan_ro"]


if __name__ == "__main__":
    ds = [r for t in (sys.argv[1:] or sorted(p.parent.name for p in cham_phim.PHIM.glob("*/nhat_ky.jsonl"))) for r in lay(t)]
    print("tình trạng        lần | thật 68 % / 95 % (ô, độ): ngang, dọc, đứng, góc                          | thật chia khai, 68 % / 95 %")
    for s, ten in enumerate(TEN):
        for nhan, loc in (("", lambda r: r[4] >= .3), (" (chân khuất)", lambda r: r[4] < .3)):
            v = [r for r in ds if r[0] == s and loc(r)]
            if len(v) < 5:
                continue
            e, k = np.array([r[2] for r in v]), np.array([r[3] for r in v])
            a, b = np.percentile(e, 68, 0), np.percentile(e, 95, 0)
            a[3], b[3] = np.degrees([a[3], b[3]])
            c, d = np.percentile(e / k, 68, 0), np.percentile(e / k, 95, 0)
            print(f"{ten + nhan:18s}{len(v):4d} | " + "  ".join(f"{x:5.2f}/{y:5.2f}" for x, y in zip(a, b)) + " | " + "  ".join(f"{x:4.2f}/{y:4.2f}" for x, y in zip(c, d)))
