"""Khớp khối nhẹ với đường viền trên ảnh, ra chỗ nằm của vật. Chỉ cần numpy và OpenCV.

    from khop import khop
    p = khop("but", [vien_trai, vien_phai], [cam_trai, cam_phai])     # một camera cũng được: khop("but", [vien], [cam])

vien: N x 2 điểm pixel trên đường viền kín của vật (hình đã nắn méo ống kính). None: camera này không thấy.
cam: dict K, R, t, với điểm trên hình = K (R X + t), X tính bằng mm trên tờ giấy, Z hướng lên.
"""
import ctypes
import json
import os

import cv2
import numpy as np

VAT = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "khoi_nhe.json")))
MANH = {k: [np.array(m) for m in v["manh"]] for k, v in VAT.items()}
CAO = {k: max(m[:, 2].max() for m in v) for k, v in MANH.items()}
SO_DIEM = 80                                    # mỗi đường viền chỉ cần chừng này điểm
TRUNG_MIN = .7                                  # bóng khối và vùng trong viền phải trùng ít nhất chừng này
LECH_MAX = 2.0                                  # viền lệch khối quá chừng này mm thì coi như không khớp


def _the(X, p):
    c, s = np.cos(p[2]), np.sin(p[2])
    return np.c_[X[:, 0] * c - X[:, 1] * s + p[0], X[:, 0] * s + X[:, 1] * c + p[1], X[:, 2]]


def _chieu(cam, X):
    q = (X @ cam["R"].T + cam["t"]) @ cam["K"].T
    return q[:, :2] / q[:, 2:]


try:                                            # bản C của _lech, không có thì dùng bản numpy bên dưới
    _C = ctypes.CDLL(os.path.join(os.path.dirname(os.path.abspath(__file__)), "lech.so")).lech
    _C.argtypes, _C.restype = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_double, ctypes.c_void_p], None
except OSError:
    _C = None
_GOP = {id(v): (np.ascontiguousarray(np.concatenate(v), float), np.r_[0, np.cumsum([len(m) for m in v])].astype(np.int32)) for v in MANH.values()}


def _lech(manh, p, V):
    if _C is None or id(manh) not in _GOP:
        return _lech_np(manh, p, V)
    (X, cat), p, ra = _GOP[id(manh)], np.array(p, float), []
    for q, cam, mm in V:
        if "P" not in cam:
            cam["P"] = np.ascontiguousarray(cam["K"] @ np.c_[cam["R"], np.ravel(cam["t"])], float)
        q, d = np.ascontiguousarray(q, float), np.empty(len(q))
        _C(X.ctypes.data, cat.ctypes.data, len(manh), p.ctypes.data, cam["P"].ctypes.data, q.ctypes.data, len(q), mm, d.ctypes.data)
        ra.append(d)
    return ra[0] if len(ra) == 1 else np.concatenate(ra)


def _lech_np(manh, p, V):
    """Từng điểm viền cách mép bóng của khối bao nhiêu mm, ngoài là dương."""
    ra, X, cat = [], _the(np.concatenate(manh), p), np.r_[0, np.cumsum([len(m) for m in manh])]
    for q, cam, mm in V:
        d, u = np.full(len(q), np.inf), _chieu(cam, X).astype(np.float32)
        for a, b in zip(cat[:-1], cat[1:]):
            h = cv2.convexHull(u[a:b])[:, 0].astype(float)
            e = np.roll(h, -1, 0) - h
            n = np.c_[e[:, 1], -e[:, 0]] / np.maximum(np.linalg.norm(e, axis=1), 1e-9)[:, None]
            if ((h.mean(0) - h[0]) * n[0]).sum() > 0:
                n = -n
            d = np.minimum(d, (q @ n.T - (h * n).sum(1)).max(1))
        ra.append(d * mm)
    return np.concatenate(ra)


def _to(manh, p, cam, goc, ti, co):
    """Tô bóng của khối lên một hình nhỏ."""
    M = np.zeros((co, co), np.uint8)
    for m in manh:
        cv2.fillConvexPoly(M, np.round((cv2.convexHull(_chieu(cam, _the(m, p)).astype(np.float32)) - goc) * ti).astype(np.int32), 1)
    return M


def _trung(manh, p, q, cam, co=128):
    """Bóng của khối và vùng trong viền trùng nhau bao nhiêu (0 tới 1). Nhờ vậy vật nhỏ không bị nhận nhầm là một góc của vật lớn."""
    u = _chieu(cam, _the(np.concatenate(manh), p))
    lo, hi = np.minimum(u.min(0), q.min(0)), np.maximum(u.max(0), q.max(0))
    ti = (co - 3) / (hi - lo).max()
    M = _to(manh, p, cam, lo, ti, co)
    V = np.zeros_like(M)
    cv2.fillPoly(V, [np.round((q - lo) * ti).astype(np.int32)], 1)
    return float((M & V).sum() / max((M | V).sum(), 1))


def _giai(manh, p, V, vong):
    buoc = np.array([.05, .05, .002])
    p, lam = np.array(p, float), 1e-3
    gia = lambda r: np.where(np.abs(r) < 1, r * r / 2, np.abs(r) - .5).sum()
    r = _lech(manh, p, V)
    for _ in range(vong):
        J = np.stack([(_lech(manh, p + b, V) - r) / b[i] for i, b in enumerate(np.diag(buoc))], 1)
        w = 1 / np.maximum(np.abs(r), 1)                        # điểm viền sai nhiều thì nhẹ ký
        H = (J * w[:, None]).T @ J
        for _ in range(4):
            dp = -np.linalg.solve(H + lam * np.diag(np.diag(H) + 1e-6), J.T @ (w * r))
            r2 = _lech(manh, p + dp, V)
            if gia(r2) < gia(r):
                p, r, lam = p + dp, r2, lam / 5
                break
            lam *= 8
        else:
            break
        if np.abs(dp[:2]).max() < .01 and abs(dp[2]) < 3e-4:
            break
    return gia(r) / len(r), p, r


def khop(ten, vien, cam, truoc=None):
    """Tìm vật nằm ở đâu, xoay bao nhiêu. truoc: kết quả hình trước nếu có, sẽ nhanh hơn. Không khớp thì trả về None."""
    manh, V, dau = MANH[ten], [], []
    for q, c in zip(vien, cam):
        if q is None or len(q) < 8:
            continue
        q = np.asarray(q, float).reshape(-1, 2)
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(np.r_[q, q[:1]], axis=0), axis=1))]
        g = np.linspace(0, s[-1], SO_DIEM, endpoint=False)
        k = np.r_[q, q[:1]]
        q = np.c_[np.interp(g, s, k[:, 0]), np.interp(g, s, k[:, 1])]
        tia = np.linalg.solve(c["K"], np.r_[q.mean(0), 1]) @ c["R"]
        o = -c["R"].T @ c["t"]
        X = o + tia * (CAO[ten] / 2 - o[2]) / tia[2]            # tâm viền rọi xuống mặt phẳng nửa chiều cao
        dien = cv2.contourArea(q.astype(np.float32))
        cho = [sum(cv2.contourArea(cv2.convexHull(_chieu(c, _the(m, (*X[:2], a))).astype(np.float32))) for m in manh) for a in (0, .8, 1.6, 2.4)]
        if not .45 * min(cho) < dien < 1.7 * max(cho):          # to nhỏ khác hẳn: khỏi tính
            return None
        V.append((q, c, (c["R"][2] @ X + c["t"][2]) / c["K"][0, 0]))
        dau.append(X[:2])
    if not V:
        return None
    if truoc is not None:
        gia, p, r = _giai(manh, (truoc["x"], truoc["y"], np.radians(truoc["yaw"])), V, 8)
    else:
        x, thua = np.mean(dau, 0), [(q[::5], c, mm) for q, c, mm in V]         # dò thô 12 hướng bằng ít điểm, rồi tính kỹ 4 hướng tốt nhất
        thu = sorted((_giai(manh, (*x, a), thua, 1) for a in np.arange(12) * np.pi / 6), key=lambda t: t[0])[:4]
        tot = min((_giai(manh, t[1], thua, 12) for t in thu), key=lambda t: t[0])
        gia, p, r = _giai(manh, tot[1], V, 10)
    lech = float(np.sqrt((np.minimum(np.abs(r), 5) ** 2).mean()))
    trung = min(_trung(manh, p, q, c) for q, c, _ in V)
    if lech > LECH_MAX or trung < TRUNG_MIN:
        return None
    co = VAT[ten]["co"]
    sai_doc = VAT[ten]["sai_doc"]
    if sai_doc > 5:                             # vật thon dài: viền hụt bao nhiêu thì khối có thể trượt dọc bấy nhiêu
        sai_doc = round(max(sai_doc, (1 - trung) * co[0]), 1)
    return dict(ten=ten, x=float(p[0]), y=float(p[1]), yaw=float((np.degrees(p[2]) + 180) % 360 - 180), length=co[0], width=co[1], height=co[2], z=0.0, error_mm=VAT[ten]["sai"], error_doc_mm=sai_doc, error_deg=VAT[ten]["sai_goc"], lech=lech, trung=trung)


def nhan_ten(vien, cam):
    """Không biết là vật nào: thử cả ba, lấy vật khớp nhất. Không vật nào khớp thì trả về None."""
    ra = [p for p in (khop(k, vien, cam) for k in VAT) if p]
    return min(ra, key=lambda p: p["lech"]) if ra else None
