#!/usr/bin/env python3
"""Chấm kỹ một bản: AP viền, tìm ra / sót / báo nhầm từng lớp, và lỗi rơi vào loại vật nào.  cham_ky.py tot.pt ra.json [ngưỡng=0.45] [cat]

cat: bỏ phần mặt nạ nằm trong dải đệm xám trên và dưới hình trước khi chấm (bản 1 bị tràn ra đó)."""
import json
import sys
from collections import Counter

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from du_lieu import CAO, DEM, G, TEN, doc, hinh, ve
from mang import mo

DOI = json.loads((G / "gia_test_doi_dau.json").read_text()) if (G / "gia_test_doi_dau.json").exists() else {}
MOC = np.arange(.5, .96, .05)


@torch.no_grad()
def nhan(m, f, cat=False):
    """[(điểm, lớp, mặt nạ bool 384x640)] xếp điểm giảm dần, và [(lớp, mặt nạ)] của nhãn."""
    a, v = doc(f)
    x = torch.from_numpy(cv2.copyMakeBorder(a, 12, 12, 0, 0, cv2.BORDER_CONSTANT, value=(114,) * 3)[..., ::-1].transpose(2, 0, 1).copy())[None].cuda().float() / 255
    with torch.autocast("cuda", torch.float16):
        d, z = m(x)
    d, z = d[0].float().cpu().numpy(), (F.interpolate(z.float(), scale_factor=4, mode="bilinear")[0] > 0).cpu().numpy()
    ra = []
    for k in np.argsort(-d[:, 4]):
        if d[k, 4] < .02:
            continue
        x1, y1, x2, y2 = d[k, :4].round().astype(int).clip(0)
        b = np.zeros((384, 640), bool)
        b[y1:y2, x1:x2] = z[k, y1:y2, x1:x2]
        if cat:
            b[:DEM] = b[CAO - DEM:] = False
        ra.append((float(d[k, 4]), int(d[k, 5]), b))
    return ra, [(c, ve(p) > 0) for c, p in v]


def cham(m, tep, nguong, cat=False):
    ds, n, loi, dem, sot = {c: [] for c in range(len(TEN))}, Counter(), Counter(), Counter(), []
    iou = {c: [] for c in range(len(TEN))}
    for f in tep:
        D, g = nhan(m, f, cat)
        doi = DOI.get(f.stem, []) if "gia_test" in str(f) else []
        g = [(c, q, bool(doi and i < len(doi) and doi[i])) for i, (c, q) in enumerate(g)]
        B = np.array([[(a & q).sum() / max((a | q).sum(), 1) for _, q, _ in g] for _, _, a in D]).reshape(len(D), len(g))
        for c, _, _ in g:
            n[c] += 1
        lay = [set() for _ in MOC]
        for i, (s, c, a) in enumerate(D):
            dung = []
            for t, co in zip(MOC, lay):
                j = max((j for j in range(len(g)) if g[j][0] == c and j not in co), key=lambda j: B[i, j], default=None)
                ok = j is not None and B[i, j] >= t
                ok and co.add(j)
                dung.append(ok)
            ds[c].append((s, *dung))
        con = set(range(len(g)))
        for i, (s, c, a) in enumerate(D):
            if s < nguong:
                continue
            j = max((j for j in con if g[j][0] == c), key=lambda j: B[i, j], default=None)
            if j is not None and B[i, j] > .5:
                con.discard(j), iou[c].append(float(B[i, j]))
                continue
            cung = max((B[i, j] for j in range(len(g)) if g[j][0] == c), default=0)
            khac = max((B[i, j] for j in range(len(g)) if g[j][0] != c), default=0)
            loi[f"{TEN[c]}: " + ("trùng lần hai" if cung > .5 else "nhầm lớp" if khac > .5 else "viền lệch" if cung > .1 else "không có vật")] += 1
        for j, (c, q, dau) in enumerate(g):
            dt = int(q.sum())
            co = "<400" if dt < 400 else "400-1500" if dt < 1500 else ">1500"
            dem[f"{TEN[c]} {co} px"] += 1
            if dau:
                dem["vật thuôn chĩa vào camera"] += 1
            if j in con:
                i = int(B[:, j].argmax()) if len(D) else -1
                k = [i for i, d in enumerate(D) if d[1] == c and B[i, j] > .5]
                sot.append(dict(hinh=f.stem, lop=TEN[c], co=co, dt=dt, dau=dau, vi="điểm thấp" if k else "nhầm lớp" if i >= 0 and B[i, j] > .5 else "viền lệch" if i >= 0 and B[i, j] > .2 else "không thấy", diem=round(D[k[0]][0], 2) if k else 0))
    ap, tot = {}, {}
    for c, r in ds.items():
        if not n[c]:
            continue
        r = np.array(sorted(r, reverse=True), float).reshape(-1, 11)
        e = []
        for t in range(10):
            tp = np.cumsum(r[:, t + 1])
            p, th = tp / np.arange(1, len(tp) + 1), tp / n[c]
            p = np.maximum.accumulate(p[::-1])[::-1]
            e.append(np.mean([p[np.searchsorted(th, q)] if len(th) and q <= th[-1] else 0 for q in np.linspace(0, 1, 101)]))
        s, k = r[:, 0], np.cumsum(r[:, 1])
        f1 = 2 * k / (np.arange(1, len(s) + 1) + n[c])                        # ngưỡng cho F1 cao nhất; chỉ được lấy từ tập val, không lấy từ test
        tot[TEN[c]] = (round(float(s[f1.argmax()]), 2), round(float(f1.max()), 3)) if len(s) else (0, 0)
        ap[TEN[c]] = (round(float(e[0]), 3), round(float(np.mean(e)), 3))
    return dict(ap50_ap5095=ap, tb=[round(float(np.mean([a[i] for a in ap.values()])), 3) for i in (0, 1)],
                tim={TEN[c]: f"{len(iou[c])}/{n[c]} IoU trung vị {np.median(iou[c] or [0]):.3f}" for c in n}, nham=dict(loi),
                nguong_tot_f1=tot, sot_theo=dict(Counter(f"{s['lop']} {s['co']} px" for s in sot)), dem=dict(dem), sot_vi=dict(Counter(s["vi"] for s in sot)),
                sot_chia=sum(s["dau"] for s in sot), sot=sot)


if __name__ == "__main__":
    nguong = float(sys.argv[3]) if len(sys.argv) > 3 and sys.argv[3] != "cat" else .45
    if not any(hinh(t) for t in ("that_val", "that_test", "gia_val", "gia_test")):
        sys.exit("Chưa có hình để chấm: chạy factory.py chay trước, và đặt BO_HINH là thư mục tác vụ")
    m = mo(sys.argv[1]).cuda()
    if m.tam.out_channels != len(TEN):
        sys.exit(f"Model biết {m.tam.out_channels} vật nhưng bộ hình khai {len(TEN)} ({', '.join(TEN)}): xem lại vat.txt")
    ra = {}
    for t in ("that_val", "that_test", "gia_val", "gia_test", "that_train", "gia_train"):
        h = hinh(t)
        if not h:
            continue
        ra[t] = cham(m, h[::max(1, len(h) // 150)], nguong, "cat" in sys.argv)
        print(t, json.dumps({k: v for k, v in ra[t].items() if k != "sot"}, ensure_ascii=False), flush=True)
    json.dump(ra, open(sys.argv[2], "w"), ensure_ascii=False, indent=1)
