#!/usr/bin/env python3
"""Vẽ vài khoảnh khắc của phim giả lập kèm những gì tam-go báo ra ở đúng khung đó (chạy cham_phim.py trước để có nhật ký).

    python3 thu_nghiem/ve_theo_doi.py            # -> docs/anh/theo_doi.jpg

Mọi thứ ngoài tấm gỗ bị che đi, trừ vật ảo và tay ảo, kẻo lộ khung cảnh phòng.
"""
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import cham_phim
import phim
from do_sau import tu_the
from ve_hinh import che, day

TEN = ("hộp", "trụ", "cầu", "bầu dục", "trụ nằm", "nón", "vòm", "cốc", "vòng", "nêm")
CO_GOC = ("hộp", "bầu dục", "trụ nằm", "vòm", "nêm")
KIEU = {0: ("nằm yên", (60, 220, 60)), 1: ("đang chạy", (0, 190, 255)), 2: ("đã nhấc lên", (255, 150, 40)), 3: ("bị che, giữ chỗ cũ", (190, 90, 235))}
CANH = [("day", 2.55, "Ngón tay đẩy hộp"), ("nhanh", 1.47, "Vụt nhanh rồi dừng"), ("nhac", 2.75, "Tay kẹp nhấc hộp lên"), ("nhac", 6., "Đặt xuống chỗ mới, đã xoay 45°"),
        ("che", 2.3, "Tay đưa ngang trước vật"), ("xe_go", 3.4, "Tấm gỗ bị đẩy lệch và xoay 6°")]
RONG, CAO = 760, 470
NEN, CHU, PHU = (250, 249, 245), (27, 26, 23), (94, 90, 80)
phong = lambda co, dam=False: ImageFont.truetype(f"/usr/share/fonts/truetype/dejavu/DejaVuSans{'-Bold' if dam else ''}.ttf", co)  # noqa: E731
so = lambda x, n=1: f"{x:.{n}f}".replace(".", ",")  # noqa: E731


def net(khoi, vt):
    """Các đường gấp khúc của vật ở chỗ đứng vt, từ các khối ghi theo trục riêng của nó."""
    c, s = np.cos(vt[3]), np.sin(vt[3])
    for d, p in khoi:
        p = np.array(p, float)
        p[0], p[1] = vt[0] + c * p[0] - s * p[1], vt[1] + s * p[0] + c * p[1]
        if TEN[d] in CO_GOC:
            p[2] += vt[3]
        for q in day(TEN[d], p):
            yield q + [0, 0, vt[2]]


def o(ten, giay, tua):
    that, nk = cham_phim.doc(ten)
    i, x = min(nk, key=lambda a: abs(a[0] / that["fps"] - giay))
    w, h = phim.rong, phim.cao
    n = w * h * 3 // 2
    a = np.array(np.memmap(cham_phim.PHIM / ten / "hinh.nv12", np.uint8, "r")[i * n:(i + 1) * n])
    a = cv2.cvtColor(a.reshape(h * 3 // 2, w), cv2.COLOR_YUV2BGR_NV12)
    H = np.array(x["H"], float).reshape(3, 3)
    # vật ảo và tay ảo: chỗ khác hẳn ảnh nền
    nen = cv2.warpPerspective(phim.nen, np.array(that["khung"][i]["H"]) @ np.linalg.inv(phim.H), (w, h), borderMode=cv2.BORDER_REPLICATE)
    khac = (cv2.GaussianBlur(cv2.absdiff(a, nen), (0, 0), 2).max(2) > 14).astype(np.uint8)
    khac = cv2.morphologyEx(khac, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    a = che(a, H, phim.cot, phim.hang, cv2.dilate(khac, np.ones((5, 5), np.uint8)))
    a[(a == 235).all(2)] = NEN[::-1]
    R, T = tu_the(H, phim.K)

    def chieu(q):
        q = (np.atleast_2d(q) @ R.T + T) @ phim.K.T
        return q[:, :2] / q[:, 2:]
    S = 2
    a = cv2.resize(a, None, fx=S, fy=S, interpolation=cv2.INTER_CUBIC)
    ve = lambda q, mau, d: cv2.polylines(a, [np.round(chieu(q) * S * 16).astype(np.int32)], False, mau, d, cv2.LINE_AA, 4)  # noqa: E731
    cap = [(j, b) for ii, j, _, b in cham_phim.ghep(that, [(i, x)])[0]]
    nhan = []
    for j, b in cap:
        v = that["khung"][i]["vat"][j]
        kieu, mau = KIEU[b["tinh_trang"]]
        for q in net(b["khoi"], b["vt"]):
            ve(q, (255, 255, 255), 6)
        for q in net(b["khoi"], b["vt"]):
            ve(q, mau, 3)
        toc = np.hypot(*b["v"][:2])
        if toc > 1.5:
            c = np.array([b["vt"][0], b["vt"][1], b["vt"][2] + 1.5])
            m = c + np.array([*b["v"][:2], 0]) * .16
            f = np.array([*b["v"][:2], 0]) / toc
            g = np.array([-f[1], f[0], 0])
            for mau2, day2 in (((255, 255, 255), 12), ((40, 40, 220), 6)):
                ve([c, m], mau2, day2), ve([m - f * .7 + g * .5, m, m - f * .7 - g * .5], mau2, day2)
        lech = np.hypot(b["vt"][0] - v["vt"][0], b["vt"][1] - v["vt"][1]) * 10
        nhan.append((v["ten"], kieu, mau[::-1], b["vt"], toc, lech))
    # khung cắt: cả tấm gỗ và phần tay phía trên
    g = chieu([(-1, -1, 0), (phim.cot + 1, -1, 0), (-1, phim.hang + 1, 0), (phim.cot + 1, phim.hang + 1, 0)]) * S
    x0, x1, y1 = g[:, 0].min(), g[:, 0].max(), g[:, 1].max()
    r = max((x1 - x0) / RONG, .1)
    M = np.float32([[1 / r, 0, -x0 / r], [0, 1 / r, CAO - 6 - y1 / r]])
    a = cv2.warpAffine(a, M, (RONG, CAO), flags=cv2.INTER_AREA, borderValue=NEN[::-1])
    print(ten, round(i / that["fps"], 2), [(n[0], n[1], np.round(n[3], 1).tolist(), round(n[4], 1), round(n[5], 2)) for n in nhan], flush=True)
    return a[..., ::-1], tua, nhan


GOI = {"lap_phuong": "hộp vuông", "hop_thap": "hộp thấp", "hop_cao": "hộp cao", "lon": "lon", "nap_chai": "nắp chai", "pin_nam": "pin"}

if __name__ == "__main__":
    ds, le, chan = [o(*c) for c in CANH], 18, 156
    cot = 2
    hang = (len(ds) + cot - 1) // cot
    A = Image.new("RGB", (cot * (RONG + le) + le, hang * (CAO + chan + le) + le), NEN)
    v = ImageDraw.Draw(A)
    for k, (a, tua, nhan) in enumerate(ds):
        x, y = le + k % cot * (RONG + le), le + k // cot * (CAO + chan + le)
        A.paste(Image.fromarray(a), (x, y))
        v.rounded_rectangle((x, y + CAO, x + RONG, y + CAO + chan), 10, fill=(240, 237, 227))
        v.text((x + 16, y + CAO + 24), f"{k + 1}. {tua}", CHU, phong(25, True), anchor="lm")
        for i, (ten, kieu, mau, vt, toc, lech) in enumerate(sorted(nhan, key=lambda n: -n[4])[:3]):
            yy = y + CAO + 60 + 34 * i
            v.rounded_rectangle((x + 16, yy - 10, x + 36, yy + 10), 4, fill=mau)
            chu = f"{GOI[ten]} ({so(vt[0])}; {so(vt[1])}" + (f"; cao {so(vt[2])}" if vt[2] > .1 else "") + f") {kieu}" + (f" {toc:.0f} cm/s" if toc > 1.5 else "") + f", lệch {so(lech)} mm" + (", chân bị che" if lech > 15 else "")
            v.text((x + 46, yy), chu, CHU, phong(20), anchor="lm")
    A.save(str(cham_phim.GOC / "docs" / "anh" / "theo_doi.jpg"), quality=88)
    print(A.size)
