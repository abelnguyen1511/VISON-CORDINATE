"""Gọi lõi Rust (libtam_go.so) từ các bản thử nghiệm."""
import ctypes as C
import os

import numpy as np

from khoi_3d import BUOC
from mo_phong import _p, _so

_so.kh_goc.restype = C.c_void_p
_so.kh_khop.restype = C.c_int
TEN = ("hộp", "trụ", "cầu", "bầu dục", "trụ nằm", "nón", "vòm", "cốc", "vòng", "nêm")
CAI_DAT = dict(sai_mep=.35, tin_cao=1.7, sai_cao=.08, tin_he=.25, tron=.8, tin_nep=1., nep_giua=.7, que=1.5)
CAI_DAT.update((k, float(v)) for k, v in (a.split("=") for a in os.environ.get("TAM_GO_CD", "").split()))     # để dò thông số


def goc(H, K, nhan, so, cao=None):
    """Một góc nhìn của vật `so` trên ảnh nhãn (uint8, 0 là nền)."""
    H, K, nhan = np.ascontiguousarray(H, np.float64), np.ascontiguousarray(K, np.float64), np.ascontiguousarray(nhan, np.uint8)
    cao = None if cao is None else np.ascontiguousarray(cao, np.float32)
    return _so.kh_goc(_p(H), _p(K), _p(nhan), nhan.shape[1], nhan.shape[0], int(so), None if cao is None else _p(cao))


def khop(cac_goc, cd=None):
    """[(tên dáng, 6 tham số, độ lệch, hệ số độ cao, lệch bóng, lệch độ cao)], tốt nhất trước."""
    a, ra = (C.c_void_p * len(cac_goc))(*cac_goc), np.zeros((10, 11))
    c = None if cd is None else _p(np.array(cd, np.float64))
    n = _so.kh_khop(a, len(cac_goc), c, _p(ra), 10)
    return [(TEN[int(r[0])], r[1:7].copy(), *r[7:]) for r in ra[:n]]


def doc_hinh(r):
    """32 số của lõi Rust -> dict(cac=[(tên dáng, 6 tham số)], lech, he, lech_bong)."""
    return dict(cac=[(TEN[int(q[0])], q[1:7].copy()) for q in r[4:].reshape(-1, 7)[:int(r[0])]], lech=r[1], he=r[2], lech_bong=r[3])


def hinh(cac_goc, **cd):
    """Hình của một vật: một khối hoặc ghép vài khối."""
    c, r = np.array(list({**CAI_DAT, **cd}.values()), np.float64), np.zeros(32)
    _so.kh_hinh((C.c_void_p * len(cac_goc))(*cac_goc), len(cac_goc), _p(c), _p(r))
    return doc_hinh(r)


def dac_hinh(h, V):
    """Khối đặc của cả nhóm khối trên lưới ô nhỏ."""
    v = np.zeros((V.nz, V.ny, V.nx), bool)
    for ten, p in h["cac"]:
        v |= dac(ten, p, V)
    return v


def tu_do(g, V, kieu):
    """Dáng tự do: 1 lăng trụ đáy bất kỳ, 2 trường độ cao."""
    c, dinh = np.array(list(CAI_DAT.values()), np.float64), np.zeros((V.ny, V.nx), np.float32)
    _so.kh_tu_do(C.c_void_p(g), _p(c), kieu, C.c_double(V.x0), C.c_double(V.y0), C.c_double(BUOC), V.nx, V.ny, _p(dinh))
    # vật mỏng hơn một ô nhỏ vẫn phải còn một lớp
    z = ((np.arange(V.nz) + .5) * BUOC)[:, None, None]
    return (z < dinh) | ((z < BUOC) & (dinh > 0))


def dung(a_yuv, H, K, nhan, cao, toi_da=64, **cd):
    """Dựng hình mọi vật trên ảnh, tách vật che nhau: (ảnh số của vật đã đánh lại, danh sách hình)."""
    y, uv = a_yuv
    nhan, r = np.ascontiguousarray(nhan, np.uint8).copy(), np.zeros((toi_da, 32))
    H, K, cao = np.ascontiguousarray(H, np.float64), np.ascontiguousarray(K, np.float64), np.ascontiguousarray(cao, np.float32)
    n = _so.pt_dung(_p(y), _p(uv), nhan.shape[1], nhan.shape[0], _p(H), _p(K), _p(nhan), _p(cao), _p(np.array(list({**CAI_DAT, **cd}.values()), np.float64)), _p(r), toi_da)
    return nhan, [doc_hinh(x) for x in r[:n]]


def dac(ten, p, V):
    """Khối đặc trên lưới ô nhỏ của vùng V."""
    x, y, z = V.x, V.y, (np.arange(V.nz) + .5) * BUOC
    if ten in ("cốc", "vòng"):
        r = np.hypot(x - p[0], y - p[1])
        lo = p[2] - .3 if ten == "cốc" else p[4]
        return V.cot(r < p[2], np.where(r > lo, p[3], .3 if ten == "cốc" else -1.)) & ((r > lo) | (ten == "cốc"))[None]
    if ten == "trụ":
        return V.cot(np.hypot(x - p[0], y - p[1]) < p[2], p[3])
    if ten == "nón":
        r = np.hypot(x - p[0], y - p[1])
        return r[None] < p[2] + (p[3] - p[2]) * np.where(z < p[4], z / p[4], np.nan)[:, None, None]
    if ten == "cầu":
        return (r2(x - p[0], y - p[1]))[None] + (z[:, None, None] - p[2]) ** 2 < p[2] ** 2
    c, s = np.cos(p[2]), np.sin(p[2])
    u, v = (x - p[0]) * c + (y - p[1]) * s, (y - p[1]) * c - (x - p[0]) * s
    if ten == "hộp":
        return V.cot((np.abs(u) < p[3] / 2) & (np.abs(v) < p[4] / 2), p[5])
    if ten == "nêm":
        return V.cot((np.abs(u) < p[3] / 2) & (np.abs(v) < p[4] / 2), p[5] * (u / p[3] + .5))
    if ten == "vòm":
        return ((2 * u / p[3]) ** 2 + (2 * v / p[4]) ** 2)[None] + (z[:, None, None] / p[5]) ** 2 < 1
    if ten == "bầu dục":
        return ((2 * u / p[3]) ** 2 + (2 * v / p[4]) ** 2)[None] + (2 * z[:, None, None] / p[5] - 1) ** 2 < 1
    return (np.where(np.abs(u) < p[3] / 2, v ** 2, np.inf))[None] + (z[:, None, None] - p[4]) ** 2 < p[4] ** 2


def r2(a, b):
    return a * a + b * b
