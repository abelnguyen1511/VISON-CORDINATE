"""Gọi lõi Rust (libtam_go.so) từ các bản thử nghiệm."""
import ctypes as C

import numpy as np

from khoi_3d import BUOC
from mo_phong import _p, _so

_so.kh_goc.restype = C.c_void_p
_so.kh_khop.restype = C.c_int
_so.kh_hinh.restype = C.c_int
TEN = ("hộp", "trụ", "cầu", "bầu dục", "trụ nằm", "nón", "vòm", "cốc", "vòng")
DANG = {**dict(enumerate(TEN)), 10: "lăng trụ", 11: "trường cao", -1: "không"}
CAI_DAT = dict(tin_cao=.06, sai_cao=.08, sai_he=.18, tron=.012, phat_lang_tru=.035, phat_truong=.075)


def goc(H, K, nhan, so, cao=None):
    """Một góc nhìn của vật `so` trên ảnh nhãn (uint8, 0 là nền)."""
    H, K, nhan = np.ascontiguousarray(H, np.float64), np.ascontiguousarray(K, np.float64), np.ascontiguousarray(nhan, np.uint8)
    cao = None if cao is None else np.ascontiguousarray(cao, np.float32)
    return _so.kh_goc(_p(H), _p(K), _p(nhan), nhan.shape[1], nhan.shape[0], int(so), None if cao is None else _p(cao))


def khop(cac_goc, cd=None):
    """[(tên dáng, 6 tham số, độ lệch, hệ số độ cao)], tốt nhất trước."""
    a, ra = (C.c_void_p * len(cac_goc))(*cac_goc), np.zeros((9, 9))
    c = None if cd is None else _p(np.array(cd, np.float64))
    n = _so.kh_khop(a, len(cac_goc), c, _p(ra), 9)
    return [(TEN[int(r[0])], r[1:7].copy(), r[7], r[8]) for r in ra[:n]]


def hinh(cac_goc, V, kieu=-1, **cd):
    """Hình 3D cuối cùng trên lưới ô nhỏ của V: (khối đặc, tên dáng, khối cơ bản khớp nhất)."""
    a = (C.c_void_p * len(cac_goc))(*cac_goc)
    c = np.array(list({**CAI_DAT, **cd}.values()), np.float64)
    day, dinh, ts = np.zeros((V.ny, V.nx), np.float32), np.zeros((V.ny, V.nx), np.float32), np.zeros(12)
    d = _so.kh_hinh(a, len(cac_goc), _p(c), C.c_double(V.x0), C.c_double(V.y0), C.c_double(BUOC), V.nx, V.ny, kieu, _p(day), _p(dinh), _p(ts))
    z = ((np.arange(V.nz) + .5) * BUOC)[:, None, None]
    # vật mỏng hơn một ô nhỏ vẫn phải còn một lớp
    return (z > day) & ((z < dinh) | ((z < BUOC) & (dinh > 0))), DANG[d], (TEN[int(ts[0])], ts[1:7].copy(), *ts[7:])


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
    if ten == "vòm":
        return ((2 * u / p[3]) ** 2 + (2 * v / p[4]) ** 2)[None] + (z[:, None, None] / p[5]) ** 2 < 1
    if ten == "bầu dục":
        return ((2 * u / p[3]) ** 2 + (2 * v / p[4]) ** 2)[None] + (2 * z[:, None, None] / p[5] - 1) ** 2 < 1
    return (np.where(np.abs(u) < p[3] / 2, v ** 2, np.inf))[None] + (z[:, None, None] - p[4]) ** 2 < p[4] ** 2


def r2(a, b):
    return a * a + b * b
