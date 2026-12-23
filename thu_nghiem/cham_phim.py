#!/usr/bin/env python3
"""Chấm phần theo dõi trên phim giả lập của phim.py: chạy chương trình đúng nhịp camera thật rồi so nhật ký với đáp án.

    python3 thu_nghiem/cham_phim.py                # mọi phim trong tam/phim
    python3 thu_nghiem/cham_phim.py day --giu      # chấm lại nhật ký đã có, không chạy lại
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

GOC = Path(__file__).resolve().parent.parent
PHIM = GOC / "tam" / "phim"
MAY = os.environ.get("TAM_GO") or GOC / "rust" / "target" / "release" / "tam-go"      # TAM_GO: chấm một bản dịch khác
# vật nào xoay bao nhiêu độ thì trông như cũ (0: tròn), và nửa chiều dài để đổi góc ra khoảng cách
DOI_XUNG = {"hop_cao": 180, "hop_thap": 180, "lap_phuong": 90, "lon": 0, "nap_chai": 0, "pin_nam": 180}


def chay(ten, them=()):
    nk = PHIM / ten / "nhat_ky.jsonl"
    # đọc trước cả phim vào bộ nhớ đệm: ổ đĩa của máy này thỉnh thoảng đứng 30 giây, đừng để lẫn vào phép đo
    with open(PHIM / ten / "hinh.nv12", "rb", buffering=0) as f:
        while f.read(1 << 24):
            pass
    subprocess.run([str(MAY), "--tep", str(PHIM / ten), "--nhat-ky", str(nk), "--cong", "0", "--chia-se", "", *them], check=True, stdout=subprocess.DEVNULL)


def doc(ten):
    """(đáp án, danh sách (số khung, dòng nhật ký))"""
    that = json.loads((PHIM / ten / "that.json").read_text())
    d = [json.loads(x) for x in (PHIM / ten / "nhat_ky.jsonl").read_text().splitlines()]
    goc = d[0]["bat_dau"]
    return that, [(int(round((x["luc"] - goc) * that["fps"])), x) for x in d[1:]]


def lech_goc(a, b, dx):
    if not dx:
        return 0.
    d = a - b
    return d - np.round(d / dx) * dx


def ghep(that, nk):
    """Ghép từng vật nhìn thấy với vật thật gần nhất: danh sách (khung, vật thật, dòng, vật thấy); và số vật thừa, vật sót mỗi khung."""
    cap, thua, sot = [], [], []
    for i, x in nk:
        if i >= len(that["khung"]):
            continue
        v = that["khung"][i]["vat"]
        d = sorted((np.hypot(a["vt"][0] - b["vt"][0], a["vt"][1] - b["vt"][1]), j, k) for j, a in enumerate(v) for k, b in enumerate(x["vat"]))
        jj, kk = set(), set()
        for e, j, k in d:
            if e < 3 and j not in jj and k not in kk:
                jj.add(j), kk.add(k)
                cap.append((i, j, x, x["vat"][k]))
        thua += [(i, b["so"]) for k, b in enumerate(x["vat"]) if k not in kk]
        sot += [(i, j) for j, a in enumerate(v) if j not in jj and a["vt"][2] < 8]
    return cap, thua, sot


def toc_do(that, j, i):
    k = that["khung"]
    a, b = np.array(k[max(i - 1, 0)]["vat"][j]["vt"]), np.array(k[min(i + 1, len(k) - 1)]["vat"][j]["vt"])
    n = (min(i + 1, len(k) - 1) - max(i - 1, 0)) / that["fps"]
    return (b - a) / n


def cham(ten):
    that, nk = doc(ten)
    cap, thua, sot = ghep(that, nk)
    tre = [(x["xong"] - x["luc"]) * 1e3 for _, x in nk]
    print(f"\n== {ten}: {len(nk)}/{len(that['khung'])} khung được xử lý, trễ {np.median(tre):.0f} ms (95%: {np.percentile(tre, 95):.0f}); vật thừa {len(thua)}, sót {len(sot)} lượt")
    for j, v in enumerate(that["khung"][0]["vat"]):
        c = [(i, x, b) for i, jj, x, b in cap if jj == j]
        if not c:
            print(f"   {v['ten']}: không bao giờ thấy")
            continue
        dx = DOI_XUNG[v["ten"]]
        e = {"yen": [], "dong": [], "che": []}
        for i, x, b in c:
            t = that["khung"][i]["vat"][j]["vt"]
            s = np.linalg.norm(toc_do(that, j, i)[:2])
            loai = "che" if b["tinh_trang"] == 3 else "dong" if s > .5 or abs(toc_do(that, j, i)[3]) > 5 or t[2] > .1 else "yen"
            e[loai].append((np.hypot(b["vt"][0] - t[0], b["vt"][1] - t[1]) * 10, abs(b["vt"][2] - t[2]) * 10, abs(lech_goc(np.degrees(b["vt"][3]), t[3], dx))))
        dau = c[0][0] / that["fps"]
        r = " | ".join(f"{t} {len(a):3d} khung: lệch {np.median(a, 0)[0]:.2f} mm (95%: {np.percentile(np.array(a)[:, 0], 95):.2f}), z {np.median(a, 0)[1]:.1f}, góc {np.median(a, 0)[2]:.1f}° ({np.percentile(np.array(a)[:, 2], 95):.1f})" for t, a in e.items() if a)
        print(f"   {v['ten']}: thấy từ {dau:.2f} s, số {sorted({b['so'] for _, _, b in c})}, dáng {len({b['ban'] for _, _, b in c})} lần | {r}")


if __name__ == "__main__":
    ds = [a for a in sys.argv[1:] if not a.startswith("--")] or sorted(p.parent.name for p in PHIM.glob("*/that.json"))
    for a in ds:
        if "--giu" not in sys.argv:
            chay(a)
        cham(a)
