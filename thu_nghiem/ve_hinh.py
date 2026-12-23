#!/usr/bin/env python3
"""Vẽ khung dây của khối tìm được lên ảnh, để nhìn bằng mắt. Mọi thứ ngoài tấm gỗ và vật bị che đi, kẻo lộ khung cảnh phòng.

    python3 thu_nghiem/ve_hinh.py 0 12 57 52 76 114      # các cảnh của bộ đề -> docs/anh/moc2_vat_ao.jpg
"""
import sys

import cv2
import numpy as np

import bo_de
import loi
import mo_phong as mp
from do_sau import tu_the

MAU = [(60, 220, 60), (60, 160, 255), (255, 120, 60), (220, 60, 220)]


def vong(p, r, z, n=40):
    a = np.linspace(0, 2 * np.pi, n)
    return np.c_[p[0] + r * np.cos(a), p[1] + r * np.sin(a), np.full(n, z)]


def elip(p, a, b, z, goc, n=40):
    t = np.linspace(0, 2 * np.pi, n)
    u, v, c, s = a * np.cos(t), b * np.sin(t), np.cos(goc), np.sin(goc)
    return np.c_[p[0] + u * c - v * s, p[1] + u * s + v * c, np.full(n, z)]


def day(ten, p):
    """Các đường gấp khúc 3D vẽ nên khối."""
    if ten in ("hộp", "nêm"):
        c, s = np.cos(p[2]), np.sin(p[2])
        g = np.array([[p[0] + i * p[3] / 2 * c - j * p[4] / 2 * s, p[1] + i * p[3] / 2 * s + j * p[4] / 2 * c] for i, j in ((-1, -1), (1, -1), (1, 1), (-1, 1), (-1, -1))])
        cao = np.array([0, p[5], p[5], 0, 0]) if ten == "nêm" else np.full(5, p[5])
        return [np.c_[g, np.zeros(5)], np.c_[g, cao]] + [np.array([[*g[i], 0], [*g[i], cao[i]]]) for i in range(4)]
    if ten in ("trụ", "cốc", "vòng", "nón"):
        r1, r2, h = (p[2], p[3], p[4]) if ten == "nón" else (p[2], p[2], p[3])
        ds = [vong(p, r1, 0), vong(p, r2, h)] + [np.array([[p[0] + r1 * np.cos(a), p[1] + r1 * np.sin(a), 0], [p[0] + r2 * np.cos(a), p[1] + r2 * np.sin(a), h]]) for a in np.arange(0, 6.2, np.pi / 4)]
        if ten in ("cốc", "vòng"):
            lo = p[2] - .3 if ten == "cốc" else p[4]
            ds += [vong(p, lo, h)] + ([vong(p, lo, 0)] if ten == "vòng" else [])
        return ds
    if ten == "trụ nằm":
        c, s, t = np.cos(p[2]), np.sin(p[2]), np.linspace(0, 2 * np.pi, 30)
        q = lambda l: np.c_[p[0] + l * c - p[4] * np.cos(t) * s, p[1] + l * s + p[4] * np.cos(t) * c, p[4] + p[4] * np.sin(t)]  # noqa: E731, E741
        a, b = q(-p[3] / 2), q(p[3] / 2)
        return [a, b] + [np.array([a[i], b[i]]) for i in range(0, 30, 5)]
    a, b, h, goc = (p[2], p[2], 2 * p[2], 0.) if ten == "cầu" else (p[3] / 2, p[4] / 2, p[5], p[2])
    ds = []
    for f in (np.linspace(0, .97, 5) if ten == "vòm" else np.linspace(-.93, .93, 7)):
        r = np.sqrt(1 - f * f)
        ds.append(elip(p, a * r, b * r, h * f if ten == "vòm" else h / 2 * (1 + f), goc))
    return ds


def ve(anh, H, K, hinh, day_net=2):
    R, T = tu_the(H, K)
    for i, h in enumerate(hinh):
        for ten, p in h["cac"]:
            for d in day(ten, p):
                q = (d @ R.T + T) @ K.T
                cv2.polylines(anh, [np.round(q[:, :2] / q[:, 2:] * 16).astype(np.int32)], False, MAU[i % 4], day_net, cv2.LINE_AA, 4)
    return anh


def che(anh, H, cot, hang, giu, le=1.):
    """Tô xám mọi chỗ ngoài tấm gỗ, trừ vùng `giu`."""
    from luoi import chieu
    m = np.zeros(anh.shape[:2], np.uint8)
    cv2.fillConvexPoly(m, np.round(chieu(H, [(-le, -le), (cot + le, -le), (cot + le, hang + le), (-le, hang + le)])).astype(np.int32), 1)
    m |= giu.astype(np.uint8)
    return np.where(m[..., None] > 0, anh, 235).astype(np.uint8)


if __name__ == "__main__":
    sys.argv, canh = ["x", "tam/do_sau", "C", "tu_tach"], [int(a) for a in sys.argv[1:]] or [0, 12, 57, 52, 76, 114]
    import so_sanh as ss
    o = []
    for i in canh:
        a, _, so, _, mt = bo_de.mo(i)
        _, zc, tho, yuv = ss.do_cao_va_mat_na(np.load(f"tam/do_sau/{i:03d}.npy"), a, so)
        nh, hs = loi.dung(yuv, ss.H, ss.K, tho, zc)
        b = ve(cv2.resize(che(a, ss.H, ss.cot, ss.hang, so > 0), None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC), np.diag([2, 2, 1.]) @ ss.H, np.diag([2, 2, 1.]) @ ss.K, hs, 3)
        ys, xs = np.nonzero(so > 0)
        cx, cy, r = xs.min() + xs.max(), ys.min() + ys.max(), max(np.ptp(xs), np.ptp(ys) * 4 / 3, 130) * 1.25
        x0, y0 = int(np.clip(cx - r, 0, max(b.shape[1] - 2 * r, 0))), int(np.clip(cy - r * .75, 0, max(b.shape[0] - 1.5 * r, 0)))
        o.append(cv2.resize(b[y0:y0 + int(1.5 * r), x0:x0 + int(2 * r)], (480, 360), interpolation=cv2.INTER_AREA))
        print(i, [m["ten"] for m in mt], [[(t, np.round(p, 1).tolist()) for t, p in h["cac"]] for h in hs])
    n = 3
    cv2.imwrite(str(mp.GOC / "docs" / "anh" / "moc2_vat_ao.jpg"), np.vstack([np.hstack(o[k:k + n]) for k in range(0, len(o), n)]), [cv2.IMWRITE_JPEG_QUALITY, 88])
