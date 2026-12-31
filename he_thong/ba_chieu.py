"""Vật nằm đâu trong không gian: x, y, z và nghiêng bao nhiêu, kể cả khi vật được kê hay nhấc khỏi mặt bàn.

Mỗi lượt lấy một hình camera ngang và một hình camera trên, mạng mini khoanh vật trên cả hai, rồi xoay dời khối đã biết cho khớp cả hai đường khoanh (6 số).
Camera đứng ở đâu thì lấy từ hieu_chinh.json (hai tờ lưới nằm và đứng). Bộ giải không được cho biết mặt bàn ở đâu, nên z đọc được là đo thật.

    b = BaChieu(); L = b.mot_luot(hinh_ngang, hinh_tren)      # hai hình BGR; L: danh sách vật
"""
import collections
import copy
import ctypes
import functools
import json
import os
import subprocess
import sys
import time
import urllib.request

import cv2
import numpy as np

import doc_than
import duong

O = os.path.dirname(os.path.abspath(__file__))
TEP, MANG = duong.HIEU_CHINH, duong.MANG
TEN = ("camera_mount", "but", "hop_tai_nghe")   # đúng thứ tự lớp của mạng
VUNG = (185, 518, 1455, 1232) if os.environ.get("TAM_GO_TRON") == "1" else (188, 257, 1458, 971)      # phần hình của camera ngang đưa cho mạng (16:9): trọn góc nhìn thì lấy phần dưới, không thì phần giữa có hình thật; cùng cỡ 1270x714 như lúc train, lấy rộng hơn thì mặt nạ thô đi
NGUONG, CHAC, TAM = .46, .85, .6                # ngưỡng mạng; phần viền phải khớp để báo "chắc", để còn bám tiếp
YEU, RO_KIA = .12, .6                          # mạng chỉ hơi ngờ ở một camera (từ YEU) mà camera kia thấy rõ (từ RO_KIA) thì cũng thử: khối có khớp sát hay không mới là cái quyết định
NB = 100
KHOI = {k: [np.array(m, float) for m in v] for k, v in json.load(open(os.path.join(O, "khoi_6.json"))).items()}
GOP = {k: (np.ascontiguousarray(np.concatenate(v)), np.r_[0, np.cumsum([len(m) for m in v])].astype(np.int32)) for k, v in KHOI.items()}

_v, _i, _d = ctypes.c_void_p, ctypes.c_int, ctypes.c_double
_L = ctypes.CDLL(os.path.join(O, "giai6.so"))
_L.sai.argtypes, _L.sai.restype = [_v, _v, _i, _v, _v, _i, _v, _i, _i, _d, _d, _i, _i, _i, _v, _v, _v, _v, _v], _i
_L.nhieu_lm.argtypes, _L.nhieu_lm.restype = [_v, _v, _i, _v, _i, _v, _v, _i, _i, _i, _i, _i, _v, _i], None


class _Cam(ctypes.Structure):
    _fields_ = [("R", _d * 9), ("t", _d * 3), ("K", _d * 9), ("V", _v), ("nv", _i), ("sd", _v), ("w", _i), ("h", _i), ("ox", _d), ("oy", _d), ("W", _i), ("H", _i), ("day", _v)]


class Nhin:
    """Một vật trên một hình: đường khoanh và bảng khoảng cách tới đường đó. m: mặt nạ; khac: chỗ vật khác che (mép ở đó không tính)."""

    def __init__(s, m, cam, khac=None, so=140):
        s.cam, s.co = cam, m.shape
        x0, y0, w, h = cv2.boundingRect(m)
        s.o = max(x0 - 60, 0), max(y0 - 60, 0)
        z = np.ascontiguousarray(m[s.o[1]:y0 + h + 60, s.o[0]:x0 + w + 60])
        M = cv2.moments(z, True)
        s.dien, s.tam = M["m00"], np.array([M["m10"] / M["m00"] + s.o[0], M["m01"] / M["m00"] + s.o[1], 1])
        s.sd = cv2.distanceTransform(1 - z, cv2.DIST_L2, 5) - cv2.distanceTransform(z, cv2.DIST_L2, 5) + np.where(z > 0, .5, -.5).astype(np.float32)
        c, _ = cv2.findContours(cv2.resize(z, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        c = max(c, key=cv2.contourArea)[:, 0].astype(np.float32) / 2 - .25
        v = cv2.blur(np.r_[c[-3:], c, c[:3]], (1, 7))[3:-3].astype(float) + s.o
        v = v[np.unique(np.linspace(0, len(v) - 1, so).astype(int))]
        s.cham_mep = float(((v[:, 0] < 3) | (v[:, 1] < 3) | (v[:, 0] > s.co[1] - 4) | (v[:, 1] > s.co[0] - 4)).mean())
        v = v[(v[:, 0] > 2.5) & (v[:, 1] > 2.5) & (v[:, 0] < s.co[1] - 3.5) & (v[:, 1] < s.co[0] - 3.5)]
        if khac is not None:
            k = cv2.dilate(khac, np.ones((9, 9), np.uint8))
            v = v[k[v[:, 1].round().astype(int), v[:, 0].round().astype(int)] == 0]
            s.sd[(k[s.o[1]:s.o[1] + z.shape[0], s.o[0]:s.o[0] + z.shape[1]] > 0) & (s.sd > -4)] = 0
        s.vien, s.sd = np.ascontiguousarray(v), np.ascontiguousarray(s.sd, np.float32)
        s.sau = None                            # chỗ có vật khác nằm phía sau vật này
        s.day = None                            # có mảng này: coi như chân vật bị che, khối được thò xuống dưới mép mặt nạ
        s._hop = x0, y0, w, h, m

    def che_chan(s):
        """Bản sao của hình này, với giả thiết chân vật bị thứ đứng trước che mất."""
        n = copy.copy(s)
        x0, y0, w, h, m = s._hop
        l = min(4, w // 4)
        d = y0 + h - 1 - np.argmax(m[y0:y0 + h, x0 + l:x0 + w - l][::-1] > 0, 0)
        n.day = np.ascontiguousarray(np.interp(np.arange(s.co[1]), np.arange(x0 + l, x0 + w - l), d), np.float32)
        return n

    def khuat(s, ten, R, t):
        """Khối thò xuống dưới mép mặt nạ nhiều nhất mấy pixel."""
        q = s.cam["K"] @ (s.cam["R"] @ (GOP[ten][0] @ R.T + t).T + s.cam["t"][:, None])
        x, y = q[0] / q[2], q[1] / q[2]
        return float(np.percentile(y - np.interp(x, np.arange(len(s.day)), s.day), 95))

    def tia(s):
        d = np.linalg.solve(s.cam["K"], s.tam) @ s.cam["R"]
        return -s.cam["R"].T @ s.cam["t"], d / np.linalg.norm(d)

    def khop(s, ten, R, t, mm=1.5):
        """Bao nhiêu phần đường khoanh và mép khối nằm sát nhau, trong mm milimét (0 tới 1)."""
        X, cat = GOP[ten]
        T = s.cam["R"] @ t + s.cam["t"]
        P, a, b = np.ascontiguousarray(s.cam["K"] @ np.c_[s.cam["R"] @ R, T]), np.empty(len(s.vien)), np.empty(NB)
        if len(a) < 20 or not _L.sai(X.ctypes.data, cat.ctypes.data, len(cat) - 1, P.ctypes.data, s.vien.ctypes.data, len(a), s.sd.ctypes.data, s.sd.shape[1], s.sd.shape[0], float(s.o[0]), float(s.o[1]), s.co[1], s.co[0], NB, a.ctypes.data, b.ctypes.data, None, None, None if s.day is None else s.day.ctypes.data):
            return 0.0
        k = mm / (T[2] / s.cam["K"][0, 0])
        a, b = a[a < 1e5], b[b < 1e5]           # bỏ chỗ bị che
        return float(min((np.abs(a) < k).mean(), (np.abs(b) < k).mean())) if min(len(a), len(b)) > 25 else 0.0


class Tam:
    """Tâm và diện tích mặt nạ, đủ để biết vật nằm hướng nào và có vừa động đậy không. Nhẹ hơn Nhin hàng chục lần."""

    def __init__(s, m, cam):
        x, y, w, h = cv2.boundingRect(m)
        M = cv2.moments(m[y:y + h, x:x + w], True)
        s.cam, s.dien, s.tam = cam, M["m00"], np.array([M["m10"] / M["m00"] + x, M["m01"] / M["m00"] + y, 1])

    tia = Nhin.tia


def van_the(a, b):
    """Hai lần khoanh cùng một vật (mỗi lần: Tam trên từng camera, None nếu không thấy) có còn y nguyên một chỗ không."""
    return all((x is None) == (y is None) and (x is None or np.abs(x.tam - y.tam).max() < 1 and abs(x.dien / y.dien - 1) < .015) for x, y in zip(a, b))


def giao(N):
    """Chỗ hai tia qua tâm vật gần nhau nhất, và hai tia còn cách nhau bao nhiêu mm."""
    A, b, T = np.zeros((3, 3)), np.zeros(3), [n.tia() for n in N]
    for o, d in T:
        P = np.eye(3) - np.outer(d, d)
        A, b = A + P, b + P @ o
    X = np.linalg.solve(A, b)
    return X, max(float(np.linalg.norm(np.cross(X - o, d))) for o, d in T)


def lm(N, ten, R, t, dau=0, vong=25, buoc=1, nb=NB, luong=1):
    """Chỉnh nhiều chỗ đoán một lúc. dau=3: giữ hướng, chỉ chỉnh chỗ."""
    X, cat = GOP[ten]
    C = (_Cam * len(N))()
    for c, n in zip(C, N):
        c.R[:], c.t[:], c.K[:] = n.cam["R"].ravel().tolist(), n.cam["t"].tolist(), n.cam["K"].ravel().tolist()
        c.V, c.nv, c.sd, c.w, c.h, c.ox, c.oy, c.W, c.H = n.vien.ctypes.data, len(n.vien), n.sd.ctypes.data, n.sd.shape[1], n.sd.shape[0], float(n.o[0]), float(n.o[1]), n.co[1], n.co[0]
        c.day = None if n.day is None else n.day.ctypes.data
    R, t = np.array(R, float).reshape(-1, 9), np.array(t, float).reshape(-1, 3)
    g = np.empty(len(R))
    _L.nhieu_lm(X.ctypes.data, cat.ctypes.data, len(cat) - 1, C, len(N), R.ctypes.data, t.ctypes.data, len(R), dau, vong, buoc, nb, g.ctypes.data, luong)
    return g, R.reshape(-1, 3, 3), t


_VET = np.arange(-9, 9.01, .5)                 # dò mép dọc theo pháp tuyến, từ trong vật ra ngoài (pixel)


def _vien_khoi(n, ten, R, t, so, V=None):
    """Đường viền của khối trên hình: (điểm, pháp tuyến ra ngoài, cách mép mặt nạ bao nhiêu pixel). Có V: trả về khoảng cách từ các điểm V tới bóng khối."""
    X, cat = GOP[ten]
    P = np.ascontiguousarray(n.cam["K"] @ np.c_[n.cam["R"] @ R, n.cam["R"] @ t + n.cam["t"]])
    v = n.vien if V is None else np.ascontiguousarray(V, float)
    a, b, q, no = np.empty(len(v)), np.empty(so), np.empty((so, 2)), np.empty((so, 2))
    if not _L.sai(X.ctypes.data, cat.ctypes.data, len(cat) - 1, P.ctypes.data, v.ctypes.data, len(a), n.sd.ctypes.data, n.sd.shape[1], n.sd.shape[0], float(n.o[0]), float(n.o[1]), n.co[1], n.co[0], so, a.ctypes.data, b.ctypes.data, q.ctypes.data, no.ctypes.data, None if n.day is None or V is not None else n.day.ctypes.data):
        return None
    if V is not None:
        return a
    g = (q[:, 0] > 12) & (q[:, 1] > 12) & (q[:, 0] < n.co[1] - 13) & (q[:, 1] < n.co[0] - 13) & (b < 1e5)
    return q[g], no[g], b[g]


def _soi_mep(anh, q, no, tam, sau=None):
    """Từ mỗi điểm, đi dọc pháp tuyến tới chỗ sáng tối đổi mạnh nhất: (cách bao nhiêu pixel, đổi mạnh cỡ nào). sau: chỗ có vật khác nằm phía sau."""
    I, doi = anh
    tt = np.c_[-no[:, 1], no[:, 0]]
    v = 0
    for k in (-1.5, 0, 1.5):                    # trung bình dọc theo mép cho đỡ nhiễu
        p = (q + k * tt)[:, None] + _VET[None, :, None] * no[:, None]
        p = doi(p.reshape(-1, 2)).astype(np.float32).reshape(len(q), len(_VET), 2)
        v = v + cv2.remap(I, p[..., 0], p[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.float32) / 3
    d = np.zeros_like(v)
    d[:, 2:-2] = v[:, 3:-1] + v[:, 4:] - v[:, :-4] - v[:, 1:-3]
    w = np.exp(-.5 * (_VET / (tam / 1.5)) ** 2) * (np.abs(_VET) <= tam)
    c = (d * w).sum(1)
    if sau is None:
        dau = np.sign(c.mean()) or 1            # vật tối trên nền sáng hay ngược lại
    else:                                       # sau lưng chỗ mép này là vật khác chứ không phải giấy: sáng hay tối hơn nó thì tuỳ chỗ, xem theo các điểm kề bên
        ke = sau[q[:, 1].astype(int), q[:, 0].astype(int)] > 0
        gan = np.convolve(np.r_[c[-7:], c, c[:7]], np.ones(15), "valid")
        dau = np.where(ke, np.sign(gan), np.sign(c[~ke].sum()) or 1)[:, None]
    d = np.maximum(d * dau, 0) * w
    i = d[:, 1:-1].argmax(1) + 1
    h = np.arange(len(q))
    y0, y1, y2 = d[h, i - 1], d[h, i], d[h, i + 1]
    m = y0 - 2 * y1 + y2
    return _VET[i] + np.where(m < -1e-6, .25 * (y0 - y2) / np.minimum(m, -1e-6), 0), y1


def do_mep(n, anh, ten, R, t, tam, duoi=99, so=160):
    """Mép thật của vật trên ảnh xám quanh chỗ khối đang nằm: chỗ sáng tối đổi mạnh nhất trong `tam` pixel hai bên mép khối.
    anh = (ảnh xám, hàm đổi pixel đã nắn sang pixel của ảnh đó). Trả về các điểm mép (pixel đã nắn), chính xác hơn mặt nạ của mạng (mỗi ô 8 pixel).
    duoi: mép dưới (nhìn ngang) chỉ nhận nếu cách khối dưới chừng này pixel, vì bóng tối hay miếng kê dưới vật dễ bị nhầm là thân vật."""
    r = _vien_khoi(n, ten, R, t, so)
    if r is None:
        return np.empty((0, 2))
    q, no, b = r
    g = np.abs(b) < 12                          # xa hơn: chỗ đó mặt nạ nói khác hẳn (bị che)
    q, no = q[g], no[g]
    if len(q) < 25:
        return np.empty((0, 2))
    s, y = _soi_mep(anh, q, no, tam, n.sau)
    return (q + s[:, None] * no)[(y > 14) & (np.abs(s) < tam - .3) & ((no[:, 1] < .5) | (np.abs(s) < duoi))]


def so_hai_cho(N, A, ten, p1, p2, tam=3):
    """Hai chỗ đoán của cùng một vật (thường là hai chiều đầu đuôi), chỗ nào đúng hơn: chỉ xem những đoạn viền mà hai chỗ đó khác nhau, mép thật nằm cách bao xa (pixel, không thấy mép thì tính là `tam`).
    Bút thì chỉ xem camera trên: hai đầu bút nhìn ngang gần như một (thử 60 chỗ nằm: camera ngang sai 31, camera trên sai 1). Trả về (độ lệch của p1, của p2, số điểm đã xem)."""
    ra, dem = [0.0, 0.0], [0, 0]
    for n, a in list(zip(N, A))[ten == "but":]:
        for i, (p, kia) in enumerate(((p1, p2), (p2, p1))):
            r = _vien_khoi(n, ten, *p, 400)
            if r is None:
                continue
            k = _vien_khoi(n, ten, *kia, 8, r[0]) if len(r[0]) > 25 else None
            if k is None:
                continue
            s, y = _soi_mep(a, r[0], r[1], tam, n.sau)
            khac = np.abs(k) > 1.2
            ra[i] += float(np.where((y > 8) & (np.abs(s) < tam - .3), np.abs(s), tam)[khac].sum())
            dem[i] += int(khac.sum())
    return ra[0] / max(1, dem[0]), ra[1] / max(1, dem[1]), min(dem)


def tinh_chinh(N, A, ten, R, t, dau=0, dan=((8, 0, 3), (5, 0, 0), (3, 1.2, 0))):
    """Chỉnh tiếp chỗ của khối cho trùng mép thật trên cả hai ảnh. Trả về (R, t, sai lệch còn lại giữa của từng camera tính bằng mm) hoặc None nếu không đủ mép rõ."""
    R0, t0 = R, t
    for tam, duoi, giu in dan:                  # đầu tiên chỉ tin mép trên và hai bên, giữ hướng; sau cùng mới nhận mép dưới nếu nó hợp
        L = []
        for n, a in zip(N, A):
            q = do_mep(n, a, ten, R, t, tam, duoi if n is N[0] else 99)
            if len(q) < 30:
                return None
            c = copy.copy(n)
            c.vien, c.sd, c.day = np.ascontiguousarray(q), np.zeros_like(n.sd), None      # chỉ dùng các điểm mép vừa đọc
            L.append(c)
        g, Rs, ts = lm(L, ten, [R], [t], max(dau, giu), 12)
        R, t = Rs[0], ts[0]
    if np.linalg.norm(t - t0) > 6 or goc(R, R0, ten) > 6:
        return None
    e = []
    for c in L:
        X, cat = GOP[ten]
        T = c.cam["R"] @ t + c.cam["t"]
        P, a = np.ascontiguousarray(c.cam["K"] @ np.c_[c.cam["R"] @ R, T]), np.empty(len(c.vien))
        b = np.empty(NB)
        _L.sai(X.ctypes.data, cat.ctypes.data, len(cat) - 1, P.ctypes.data, c.vien.ctypes.data, len(a), c.sd.ctypes.data, c.sd.shape[1], c.sd.shape[0], float(c.o[0]), float(c.o[1]), c.co[1], c.co[0], NB, a.ctypes.data, b.ctypes.data, None, None, None)
        e.append(float(np.median(np.abs(a)) * T[2] / c.cam["K"][0, 0]))
    return R, t, e, min(len(c.vien) for c in L) / 160      # phần mép khối có mép thật nằm sát


def tinh_tren(N, A, ten, R, t, dan=(8, 5, 3)):
    """Camera ngang không đủ mép rõ (vật bị che): chỉ dùng mép thật trên hình camera trên để chỉnh x, y và hướng, giữ nguyên độ cao và độ nghiêng. Trả về như tinh_chinh, sai lệch của camera ngang để None."""
    n, R0, t0 = N[1], R, t
    dat = lambda p, R, t: (cv2.Rodrigues(np.array([0, 0, p[2] / 50]))[0] @ R, t + [p[0], p[1], 0])      # hướng tính bằng mm ở cách tâm 50 mm cho cùng cỡ với x, y
    for tam in dan:
        q = do_mep(n, A[1], ten, R, t, tam)
        if len(q) < 40:
            return None
        q = np.ascontiguousarray(q)
        for _ in range(5):
            e, *J = (_vien_khoi(n, ten, *dat(p, R, t), 8, q) for p in np.r_[np.zeros((1, 3)), np.eye(3) * .2])
            J = np.stack([(j - e) / .2 for j in J], 1)
            w = 1 / (1 + (e / max(.5, 2 * np.median(np.abs(e)))) ** 2)
            p = np.linalg.solve((J * w[:, None]).T @ J + np.eye(3) * 1e-3, -(J * w[:, None]).T @ e).clip(-3, 3)
            R, t = dat(p, R, t)
            if np.abs(p).max() < .01:
                break
    if np.linalg.norm(t - t0) > 8 or goc(R, R0, ten) > 8:
        return None
    z = (n.cam["R"] @ t + n.cam["t"])[2] / n.cam["K"][0, 0]
    return R, t, [None, float(np.median(np.abs(_vien_khoi(n, ten, R, t, 8, q))) * z)], len(q) / 160


def huong_deu(n, xoay):
    i = np.arange(n) + .5
    ph, th, ra = np.arccos(1 - 2 * i / n), np.pi * (1 + 5 ** .5) * i, []
    for z in np.c_[np.cos(th) * np.sin(ph), np.sin(th) * np.sin(ph), np.cos(ph)]:
        x = np.cross(z, np.eye(3)[np.abs(z).argmin()])
        x /= np.linalg.norm(x)
        y = np.cross(z, x)
        for a in np.arange(xoay) * 2 * np.pi / xoay:
            u = np.cos(a) * x + np.sin(a) * y
            ra.append(np.stack([u, np.cross(z, u), z], 1))
    return np.array(ra)


HUONG = {"camera_mount": huong_deu(120, 16), "hop_tai_nghe": huong_deu(100, 12)}
_z = huong_deu(400, 1)
HUONG["but"] = np.stack([_z[:, :, 2], _z[:, :, 0], _z[:, :, 1]], 2)      # bút tròn xoay: chỉ cần rải hướng của trục dọc


def goc(A, B, ten):
    c = A[:, 0] @ B[:, 0] if ten == "but" else (np.trace(A.T @ B) - 1) / 2
    return float(np.degrees(np.arccos(np.clip(c, -1, 1))))


def _loc(g, R, t, ten, n, do, mm):
    ra = []
    for i in np.argsort(g):
        if all(goc(R[i], R[j], ten) > do or np.linalg.norm(t[i] - t[j]) > mm for j in ra):
            ra.append(i)
            if len(ra) == n:
                break
    return ra


def tim(N, ten, X, luong=3, H=None):
    """Chưa biết vật xoay thế nào: thử mọi hướng rồi chỉnh kỹ dần các hướng tốt nhất. H: các hướng cần thử, không có thì thử hết trong không gian."""
    H = HUONG[ten] if H is None else H
    g, R, t = lm(N, ten, H, np.tile(X, (len(H), 1)), 3, 3, 4, 30, luong)
    i = _loc(g, R, t, ten, 24, 15, 1e9)
    g, R, t = lm(N, ten, R[i], t[i], 0, 8, 2, 50, luong)
    i = _loc(g, R, t, ten, 6, 5, 3)
    g, R, t = lm(N, ten, R[i], t[i], luong=luong)
    i = _loc(g, R, t, ten, 2, 12, 1e9)
    hon = float(g[i[1]] / max(g[i[0]], 1e-9)) if len(i) > 1 else 9.0      # hướng tốt nhì kém hơn mấy lần: gần 1 là hai hướng khó phân biệt
    return R[i[0]], t[i[0]], hon


def do_lai(kin, ten, X, A):
    """Dò chỗ nằm từ đầu, thử lần lượt: vật nằm trên bàn; mọi hướng trong không gian; và chân vật bị thứ đứng trước che. Trả về các chỗ đoán [(R, t, hơn hướng nhì mấy lần, coi như bị che chân)]."""
    do = lambda N, r: min(n.khop(ten, r[0], r[1]) for n in N)
    a = tim(kin, ten, X, H=NAM[ten])            # luôn thử trước với giả thiết thấy trọn vật
    k = do(kin, a)
    m = tinh_chinh(kin, A, ten, *a[:2]) if .5 < k < .9 else None
    if m and max(m[2]) < .16 and m[3] > .4:     # mép thật trên cả hai ảnh trùng khối: đúng chỗ rồi, chỉ là đường khoanh chưa sát, khỏi dò tiếp
        return [(m[0], m[1], a[2], False)]
    if k < .9:
        b = tim(kin, ten, X)
        if do(kin, b) > k:
            a, k = b, do(kin, b)
    ra = [(*a, False)]
    if k < .8:
        ra.append((*tim([kin[0].che_chan(), kin[1]], ten, X), True))
    return ra


class Mang:
    """Mạng mini chạy bằng TensorRT. Bộ nhớ GPU xin thẳng của CUDA, không cần PyTorch nên nhẹ hơn nhiều."""

    def __init__(s):
        import tensorrt as trt
        L = s.L = ctypes.CDLL("libcudart.so.12")
        for f, t in (("cudaMalloc", [_v, ctypes.c_size_t]), ("cudaMallocHost", [_v, ctypes.c_size_t]), ("cudaMemcpyAsync", [_v, _v, ctypes.c_size_t, _i, _v]), ("cudaStreamCreate", [_v]), ("cudaStreamSynchronize", [_v])):
            getattr(L, f).argtypes = t
        s._goi("cudaSetDevice", 0)
        with open(MANG, "rb") as f:
            s.may = trt.Runtime(trt.Logger(trt.Logger.ERROR)).deserialize_cuda_engine(f.read())
        s.c, s.B, s.luong = s.may.create_execution_context(), {}, _v()
        s._goi("cudaStreamCreate", ctypes.byref(s.luong))
        for i in range(s.may.num_io_tensors):
            n = s.may.get_tensor_name(i)
            co = tuple(s.may.get_tensor_shape(n))
            g, m, byte = _v(), _v(), int(np.prod(co)) * 4
            s._goi("cudaMalloc", ctypes.byref(g), byte)
            s._goi("cudaMallocHost", ctypes.byref(m), byte)
            s.B[n] = g.value, m.value, byte, np.ctypeslib.as_array((ctypes.c_float * (byte // 4)).from_address(m.value)).reshape(co)
            s.c.set_tensor_address(n, g.value)

    def _goi(s, f, *a):
        e = getattr(s.L, f)(*a)
        if e:
            raise RuntimeError("%s lỗi %d" % (f, e))

    def __call__(s, a, w, h, nguong=NGUONG):
        """a: hình BGR 640x360 đã nắn méo; w, h: cỡ hình gốc, mặt nạ trả về theo cỡ này. Trả về {tên: (mặt nạ uint8, điểm)}."""
        x = cv2.copyMakeBorder(a, 12, 12, 0, 0, cv2.BORDER_CONSTANT, value=(114,) * 3)
        g, m, byte, vao = s.B["images"]
        vao[:] = cv2.dnn.blobFromImage(x, 1 / 255, swapRB=True)
        s._goi("cudaMemcpyAsync", g, m, byte, 1, s.luong)
        s.c.execute_async_v3(s.luong.value)
        for n in ("vat", "mat_na"):
            g, m, byte, _ = s.B[n]
            s._goi("cudaMemcpyAsync", m, g, byte, 2, s.luong)
        s._goi("cudaStreamSynchronize", s.luong)
        d, z = s.B["vat"][3][0], s.B["mat_na"][3][0]
        sx, sy, ra = w / 640, h / 360, {}
        for k in np.argsort(-d[:, 4]):
            ten = TEN[int(d[k, 5])]
            if d[k, 4] < nguong or ten in ra:
                continue
            x0, y0, x1, y1 = max(int(d[k, 0] * sx) - 6, 0), max(int((d[k, 1] - 12) * sy) - 6, 0), min(int(d[k, 2] * sx) + 7, w), min(int((d[k, 3] - 12) * sy) + 7, h)
            if x1 - x0 < 8 or y1 - y0 < 8:
                continue
            b = (cv2.warpAffine(z[k], np.array([[4 * sx, 0, 2 * sx - .5 - x0], [0, 4 * sy, -10 * sy - .5 - y0]]), (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR, borderValue=-9) > 0).astype(np.uint8)
            n, l, st, _ = cv2.connectedComponentsWithStats(b)
            if n > 1 and st[1:, 4].max() > 60:
                m = np.zeros((h, w), np.uint8)
                m[y0:y1, x0:x1] = l == 1 + st[1:, 4].argmax()
                ra[ten] = m, float(d[k, 4])
        return ra


def _mat_tua(ten):
    """Các mặt vật có thể tựa xuống bàn: (hướng ra ngoài của mặt, tâm vật cao hơn mặt đó bao nhiêu mm). Bút tròn: tính riêng trong tua()."""
    from scipy.spatial import ConvexHull
    h, ra = ConvexHull(GOP[ten][0]), {}
    for t, e in zip(h.simplices, h.equations):
        a, b, c = h.points[t]
        k = tuple(np.round(e[:3], 1))
        n, d, s = ra.get(k, (np.zeros(3), 0, 0))
        m = np.linalg.norm(np.cross(b - a, c - a)) / 2
        ra[k] = n + e[:3] * m, d - e[3] * m, s + m
    return [(n / np.linalg.norm(n), d / s) for n, d, s in ra.values() if s > 150]


TUA = {k: _mat_tua(k) for k in KHOI if k != "but"}


def _huong_nam(ten, buoc=15):
    """Các hướng của vật khi nằm trên bàn: mỗi mặt lớn úp xuống, xoay đủ vòng. Ít hơn hẳn so với mọi hướng trong không gian, mà vật hầu như lúc nào cũng nằm như vậy."""
    ra = [np.eye(3)]
    if ten != "but":
        ra = []
        for n, _ in TUA[ten]:
            v = np.cross(n, [0, 0, -1.])
            l = np.linalg.norm(v)
            ra.append(cv2.Rodrigues(v / l * np.arccos(np.clip(-n[2], -1, 1)))[0] if l > 1e-6 else np.diag([1., np.sign(-n[2]), np.sign(-n[2])]))
    q = np.radians(np.arange(0, 360, buoc))
    return np.array([[[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1.]] @ R for R in ra for a in q])


NAM = {k: _huong_nam(k) for k in KHOI}
# nghiêng dưới chừng này độ thì không phân biệt được với nằm phẳng; cách bàn dưới chừng này mm thì coi là nằm trên bàn. Hộp bo tròn mọi phía nên đo nghiêng và cao thấp đều kém hơn
NGHIENG_NHO, SAT_BAN = dict(camera_mount=2.5, but=2.5, hop_tai_nghe=5.0), dict(camera_mount=.8, but=.8, hop_tai_nghe=1.3)


import luoi_chuan  # noqa: E402
import to_luoi  # noqa: E402


def _mat_giay():
    """Mặt giấy không phẳng tuyệt đối (chênh tới 1 mm ở góc): mặt cong bậc ba qua độ cao đã đo của các giao điểm."""
    G = to_luoi.GOC[:, 0]
    c = lambda x, y: np.stack([x ** i * y ** j for i in range(4) for j in range(4 - i)], -1)
    h = np.linalg.lstsq(c(G[:, 0] / 100, G[:, 1] / 100), G[:, 2], rcond=None)[0]
    return lambda x, y: c(np.clip(x, -95, 95) / 100, np.clip(y, -135, 135) / 100) @ h


GIAY = _mat_giay()


def cao_giay(ten, R, t):
    """Mặt giấy dưới vật cao bao nhiêu (mm), lấy trung bình dưới cả thân vật."""
    X = GOP[ten][0] @ R.T + t
    return float(np.mean(GIAY(X[:, 0], X[:, 1])))


def tua(N, ten, R, t, lai=None):
    """Vật gần như nằm phẳng: dựng cho mặt tựa song song mặt bàn rồi tính lại chỗ. Kích thước khối cho biết tâm phải cao bao nhiêu khi nằm trên bàn.
    Trả về (R, t, cách bàn đo được, có nằm trên bàn không), hoặc None nếu vật nghiêng thật."""
    if ten == "but":
        a = R[:, 0]
        n, cao = np.array([a[0], a[1], 0]) / np.hypot(a[0], a[1]), CO_BUT
        lech, x = np.degrees(np.arcsin(min(1, abs(a[2])))), np.cross(a, n)
    else:
        n = max(TUA[ten], key=lambda m: -(R @ m[0])[2])[0]
        a = R @ n
        lech, x = np.degrees(np.arccos(np.clip(-a[2], -1, 1))), np.cross(a, [0, 0, -1.])
    if lech > NGHIENG_NHO[ten]:
        return None
    R = cv2.Rodrigues(x / max(np.linalg.norm(x), 1e-9) * np.radians(lech))[0] @ R
    if ten != "but":
        cao = -float((GOP[ten][0] @ R.T)[:, 2].min())      # điểm thấp nhất của khối chạm bàn
    r = lai and lai(R, t)                       # lai: tính lại chỗ theo mép thật trên ảnh
    t = r[1] if r else lm(N, ten, [R], [t], 3, 12)[2][0]
    cao += cao_giay(ten, R, t)
    ho = float(t[2] - cao)
    nam = abs(ho) < SAT_BAN[ten]
    return R, np.array([t[0], t[1], cao]) if nam else t, ho, nam


CO_BUT = float(-GOP["but"][0][:, 2].min())


RONG_VUNG = 150 if to_luoi.CHUAN else 100       # vật nằm ngoài ±x chừng này mm thì không tính


def trong_vung(o, d):
    """Tia nhìn có đi qua khoảng không trên nền, trước tường không."""
    P = o + np.linspace(150, 700, 111)[:, None] * d
    return bool(((np.abs(P[:, 0]) < RONG_VUNG) & (P[:, 1] > -140) & (P[:, 1] < 145) & (P[:, 2] > 0) & (P[:, 2] < 115)).any())


def _meo(Ki, K, d, p):
    """Pixel đã nắn thành pixel trên hình gốc, theo mô hình méo của OpenCV. Tự tính vì cv2.projectPoints tính kèm cả đạo hàm, chậm hơn hai chục lần."""
    x, y = p[:, 0] * Ki[0, 0] + Ki[0, 2], p[:, 1] * Ki[1, 1] + Ki[1, 2]
    k1, k2, p1, p2, k3 = d
    r = x * x + y * y
    g = 1 + r * (k1 + r * (k2 + r * k3))
    return np.stack([(x * g + 2 * p1 * x * y + p2 * (r + 2 * x * x)) * K[0, 0] + K[0, 2], (y * g + p1 * (r + 2 * y * y) + 2 * p2 * x * y) * K[1, 1] + K[1, 2]], 1)


def doc_camera(c, vung=(0, 0)):
    K = np.array(c["K"], float)
    K[0, 2] -= vung[0]
    K[1, 2] -= vung[1]
    return dict(K=np.ascontiguousarray(K), R=np.array(c["R"], float), t=np.ravel(np.array(c["t"], float)))


def _xoay(K, R, t, q, X):
    """Camera phải xoay thêm bao nhiêu (rad, trong hệ của nó, chỗ đứng giữ nguyên) để các giao điểm lưới X hiện đúng ở q."""
    C, w, f = -R.T @ t, np.zeros(3), K[0, 0]
    for _ in range(5):
        Y = (X - C) @ (cv2.Rodrigues(w)[0] @ R).T
        x, y = Y[:, 0] / Y[:, 2], Y[:, 1] / Y[:, 2]
        e = q - np.c_[x * f + K[0, 2], y * K[1, 1] + K[1, 2]]
        n = np.linalg.norm(e, axis=1)
        W = 1 / np.maximum(1, n / max(.3, np.median(n)))
        J = f * np.stack([np.c_[-x * y, 1 + x * x, -y], np.c_[-1 - y * y, x * y, x]], 1)
        d = np.linalg.solve(np.einsum("nij,n,nik->jk", J, W, J), np.einsum("nij,n,ni->j", J, W, e))
        w = cv2.Rodrigues(cv2.Rodrigues(d)[0] @ cv2.Rodrigues(w)[0])[0].ravel()
    return w


def do_troi(hc, ngang, tren, hi):
    """Từ lúc cân chỉnh tới giờ hai camera trôi hướng bao nhiêu (rad). Lệch 1 pixel ở camera ngang là Z sai 0,3 mm, mà nhỏ vậy thì chưa bị coi là bị chạm. None: không đọc đủ lưới nằm."""
    if to_luoi.CHUAN:                           # lưới chuẩn: đọc nét kẻ của cả nền lẫn tường
        return [luoi_chuan.do_troi(cv2.cvtColor(a, cv2.COLOR_BGR2GRAY), {x: np.array(hc[k][x], float) for x in "KRtd"}, hc.get("lech_tuong", (0, 0, 0))) for k, a in (("ngang", ngang), ("tren", tren))]
    ra = []
    for i, k in enumerate(("ngang", "tren")):
        K, R, t, d = (np.array(hc[k][x], float) for x in "KRtd")
        t = t.ravel()
        if i == 0:
            r = to_luoi.theo(cv2.cvtColor(ngang, cv2.COLOR_BGR2GRAY), np.linalg.inv(hi))
        else:
            r = to_luoi.theo(cv2.undistort(cv2.cvtColor(tren, cv2.COLOR_BGR2GRAY), K, d), K @ np.c_[R[:, 0] * 10, R[:, 1] * 10, R @ -to_luoi.GIUA + t])
        if not r or len(r[0]) < 80:
            ra.append(None)
            continue
        ds = sorted(r[0])
        w = _xoay(K, R, t, np.array([r[0][j][0] for j in ds], float), to_luoi.GOC[ds, 0])
        ra.append(w if np.abs(w).max() * K[0, 0] < 4 else None)
    return ra


class BaChieu:
    def __init__(s, mang=None):
        s.mang, s.cu, s.hoi, s.ro, s.lat, s.luc_tep = mang or Mang(), {}, {}, {}, {}, 0
        s.nen, s.viec = None, {}                # có bộ chạy nền thì việc dò từ đầu chạy ở luồng riêng: {vật: (việc, chỗ vật lúc bắt đầu dò)}
        s.truot, s.da_tim = {}, False           # vật nào dò mọi hướng mấy lần liền không ra, ở chỗ nào; lượt này đã dò cho vật nào chưa
        s.chieu = {}                            # đã phân biệt được rõ đầu nào ra đầu nào chưa
        s.giu, s.luot = {}, 0                   # {vật: (tâm và diện tích hai mặt nạ lúc bắt đầu nằm yên, kết quả lần đo gần nhất, đã đo mấy lần liền)}
        s.doc()

    def doc(s):
        """Đọc lại hieu_chinh.json nếu vừa có bản mới."""
        l = os.path.getmtime(TEP)
        if l == s.luc_tep:
            return
        s.luc_tep, s.hc = l, json.load(open(TEP))
        s.troi = [None, None]
        s.cam = doc_camera(s.hc["ngang"], VUNG[:2]), doc_camera(s.hc["tren"])
        s.cam0 = s.cam
        k = np.array([[.5, 0, -.25], [0, .5, -.25], [0, 0, 1]]) @ s.cam[1]["K"]      # nắn méo thẳng ở cỡ mạng cần, nhanh hơn nắn hình đầy đủ
        K, d, Ki = np.array(s.hc["tren"]["K"], float), np.array(s.hc["tren"]["d"], float), np.linalg.inv(s.cam[1]["K"])
        s.doi = lambda p: p, functools.partial(_meo, Ki, K, np.r_[d.ravel(), np.zeros(5)][:5])       # pixel đã nắn -> pixel trên ảnh xám của từng camera
        s.nan, s.cu = cv2.initUndistortRectifyMap(k, np.array(s.hc["tren"]["d"], float), None, k, (640, 360), cv2.CV_16SC2), {}

    def bu_troi(s, W):
        """Nhận kết quả của do_troi: xoay lại hai camera chừng đó, trộn với lần trước cho êm."""
        for i, w in enumerate(W):
            if w is not None:
                s.troi[i] = w if s.troi[i] is None else .6 * s.troi[i] + .4 * w
        L = []
        for c, w in zip(s.cam0, s.troi):
            if w is not None:
                R = np.ascontiguousarray(cv2.Rodrigues(w)[0] @ c["R"])
                c = dict(c, R=R, t=R @ c["R"].T @ c["t"])
            L.append(c)
        s.cam = tuple(L)

    def mot_luot(s, ngang, tren):
        t0, s.da_tim = time.time(), False
        a = ngang[VUNG[1]:VUNG[3], VUNG[0]:VUNG[2]]
        co = a.shape[1::-1], (1280, 720)
        H = cv2.resize(a, (640, 360), interpolation=cv2.INTER_AREA), cv2.remap(cv2.resize(tren, (640, 360), interpolation=cv2.INTER_AREA), *s.nan, cv2.INTER_LINEAR)
        M = [s.mang(h, *c, YEU) for h, c in zip(H, co)]
        for ten in TEN:
            d = [m[ten][1] if ten in m else 0 for m in M]
            for m, minh, kia in zip(M, d, d[::-1]):
                if 0 < minh < NGUONG and kia < RO_KIA:
                    del m[ten]
        s.hinh_tren = tren
        s.xam = [(cv2.cvtColor(np.ascontiguousarray(h), cv2.COLOR_BGR2GRAY), d) for h, d in zip((a, tren), s.doi)]
        t1 = time.time()
        T = {ten: [Tam(m[ten][0], c) if ten in m else None for m, c in zip(M, s.cam)] for ten in TEN if any(ten in m for m in M)}
        xa, ra, s.luot = s.xa_gan(T), [], s.luot + 1
        for i, (ten, t) in enumerate(T.items()):      # vật nằm yên, đã đo đủ: mỗi lượt chỉ đo lại một vật, để vật vừa đổi chỗ được đo ngay
            cu = s.giu.get(ten)
            yen = cu is not None and van_the(t, cu[0])
            if yen and cu[2] >= 5 and ten not in s.viec and s.luot % len(T) != i:
                ra.append(dict(cu[1], lap=True))
                continue
            r = s.mot_vat(ten, M, xa)
            if r:
                ra.append(r)
                s.giu[ten] = (cu[0], r, cu[2] + 1) if yen else (t, r, 1)
            else:
                s.giu.pop(ten, None)
        s.giu = {k: v for k, v in s.giu.items() if k in T}
        s.cu = {k: v for k, v in s.cu.items() if any(r["ten"] == k and "x" in r for r in ra)}
        s.ms = round((t1 - t0) * 1e3, 1), round((time.time() - t1) * 1e3, 1)
        return ra

    def xa_gan(s, T):
        """Mỗi vật cách từng camera bao xa (mm), để biết hai vật kề nhau trên hình thì vật nào che vật nào."""
        ra = {}
        for ten, t in T.items():
            X, cach = giao(t) if all(t) and len(T) > 1 else (np.zeros(3), 99)
            if cach < 25 and np.isfinite(X).all():
                ra[ten] = [float(np.linalg.norm(X + c["R"].T @ c["t"])) for c in s.cam]
        return ra

    def dau_kim(s, R, t):
        """Màu dọc thân bút trên hình camera trên cho biết đầu nào là đầu kim (+x). True: đang ngược, False: đang đúng, None: không rõ (bị che, có vật sát bên)."""
        c = s.cam[1]
        d = doc_than.chinh(s.hinh_tren, dict(K=c["K"], R=c["R"], t=c["t"], d=np.array(s.hc["tren"]["d"], float)), dict(ten="but", x=t[0], y=t[1], z_than=t[2], yaw=float(np.degrees(np.arctan2(R[1, 0], R[0, 0])))))
        return bool(d[1]) if d else None

    def mot_vat(s, ten, M, xa):
        co = [ten in m for m in M]
        if ten == "but" and co[1] and M[1][ten][1] >= RO_KIA and (not co[0] or M[0][ten][1] < NGUONG):
            r = s.tu_tren(ten, M)
            if r:
                return r
        if not all(co):
            i = co.index(True)
            if not trong_vung(*Nhin(M[i][ten][0], s.cam[i]).tia()):
                return None                     # thứ gì đó ngoài bàn hay sau tờ đứng
            return dict(ten=ten, chac=False, ly_do="chỉ camera %s thấy" % ("ngang" if co[0] else "trên"))
        N = []
        for m, c in zip(M, s.cam):
            i = len(N)                          # vật khác nằm xa camera hơn thì không che được vật này: mép giáp nó vẫn dùng
            khac = [[v[0] for k, v in m.items() if k != ten and (k in xa and ten in xa and xa[k][i] > xa[ten][i] + 5) == sau] for sau in (False, True)]
            truoc, sau = ((np.any(v, 0) & (m[ten][0] == 0)).astype(np.uint8) if v else None for v in khac)
            N.append(Nhin(m[ten][0], c, truoc))
            N[i].sau = None if sau is None else cv2.dilate(sau, np.ones((13, 13), np.uint8))
        X, cach = giao(N)
        if cach > 25 or not np.isfinite(X).all():
            return dict(ten=ten, chac=False, ly_do="hai camera khoanh hai chỗ khác nhau")
        if min(len(n.vien) for n in N) < 40:
            return dict(ten=ten, chac=False, ly_do="vật bị che hoặc ra ngoài hình")
        p, k, hon, cu = None, 0, 9.0, s.cu.get(ten)
        kin = N
        if cu and cu[4]:
            N = [N[0].che_chan(), N[1]]
        if cu:
            g, R, t = lm(N, ten, [cu[0]] * 2, [cu[1], cu[1] + X - cu[2]], 0, 12)
            i = int(g.argmin())
            p, hon = (R[i], t[i]), cu[3]
            k = min(n.khop(ten, *p) for n in N)
        ro = s.ro.get(ten, 0) > time.time() - 1 and k > .65       # lượt trước khối trùng mép thật trên ảnh: mặt nạ có dính bóng tối cũng không phải dò lại
        cho_cu, lan = s.truot.get(ten, (X, 0))
        if np.linalg.norm(cho_cu - X) > 5:      # vật sang chỗ khác: thử lại từ đầu
            lan = 0
        moi, v = None, s.viec.get(ten)
        if v and v[0].done():
            s.viec.pop(ten)
            moi = v[0].result() if np.linalg.norm(v[1] - X) < 5 else None      # trong lúc dò mà vật đã đi chỗ khác thì bỏ
        elif not ro and (k < .8 or N[0].day is not None) and not s.viec and not s.da_tim and time.time() - s.hoi.get(ten, 0) > (.7 * 2 ** min(3, lan) if k < .8 else 2):
            s.da_tim = True                     # dò từ đầu rất nặng: mỗi lúc chỉ dò cho một vật, vật dò mãi không ra thì thưa dần
            if s.nen:
                s.viec[ten] = s.nen.submit(do_lai, kin, ten, X, s.xam), X
            else:
                moi = do_lai(kin, ten, X, s.xam)
        for R, t, h, che in moi or ():
            M2 = [kin[0].che_chan(), kin[1]] if che else kin
            k2 = min(n.khop(ten, R, t) for n in M2)
            if (k2 > max(k, .8) and M2[0].khuat(ten, R, t) > 3) if che else (p is None or k2 > max(k, .8) or N[0].day is None and k2 > k):
                p, k, hon, N = (R, t), k2, h, M2
        if moi is not None:
            s.hoi[ten], s.truot[ten] = time.time(), (X, 0 if k >= .8 else lan + 1)
        if not ro and p is not None and N[0].day is None and .7 < k < .93:        # khớp tạm được: có khi chỉ vì chân vật bị che chút ít, kéo khối cao lên
            che = [kin[0].che_chan(), kin[1]]
            g, R, t = lm(che, ten, [p[0]] * 2, [p[1], p[1] - [0, 0, 3]], 0, 15)
            i = int(g.argmin())
            k2 = min(n.khop(ten, R[i], t[i]) for n in che)
            if k2 > k + .04 and che[0].khuat(ten, R[i], t[i]) > 3:
                p, k, N = (R[i], t[i]), k2, che
        if p is None or k < TAM:
            return dict(ten=ten, chac=False, ly_do="khối chưa khớp với hình")
        if ten == "hop_tai_nghe" and p[0][2, 2] < 0:      # hộp úp hay ngửa thì vỏ ngoài như nhau: lấy chiều mặt trên quay lên, điểm gắp tính theo chiều đó
            _, R, t = lm(N, ten, [p[0] @ np.diag([1., -1, -1])], [p[1]])
            k2 = min(n.khop(ten, R[0], t[0]) for n in N)
            if k2 > k - .1:
                p, k = (R[0], t[0]), k2
        s.cu[ten] = p[0], p[1], X, hon, N[0].day is not None
        R, t = p
        chinh = lambda R, t: tinh_chinh(N, s.xam, ten, R, t) or tinh_tren(N, s.xam, ten, R, t)
        me = chinh(R, t) if k > .65 else None
        if k > .65 and time.time() - s.lat.get(ten, 0) > 1.5:         # vật gần giống nhau khi quay nửa vòng: mặt nạ khó phân biệt, mép thật thì rõ
            s.lat[ten] = time.time()
            nguoc = s.dau_kim(R, t) if ten == "but" else None      # bút thì hỏi màu dọc thân trước, không rõ mới so mép
            s.chieu[ten] = nguoc is not None
            if nguoc is not False:
                q = np.diag([-1., -1, 1])
                _, R2, t2 = lm(N, ten, [p[0] @ q if ten == "but" else q @ p[0]], [p[1]])
                m2 = chinh(R2[0], t2[0])
                if nguoc is None and me and m2:
                    d1, d2, dem = so_hai_cho(N, s.xam, ten, me[:2], m2[:2])
                    s.chieu[ten] = dem > 12 and min(d1, d2) < .8 * max(d1, d2)
                    nguoc = dem > 12 and d2 < d1 * .8
                elif nguoc is None:
                    nguoc = bool(m2 and not me)
                if nguoc:
                    me, p = m2, (R2[0], t2[0])
                    R, t = p
                    k = min(n.khop(ten, R, t) for n in N)
                    s.cu[ten] = R, t, X, hon, N[0].day is not None
        ro = bool(me and max(e or 0 for e in me[2]) < .16 and me[3] > .4)
        if ro and me[2][0] is not None:
            s.ro[ten] = time.time()
        return s.ket(ten, N, R, t, k, me, ro)

    def tu_tren(s, ten, M):
        """Bút chĩa gần thẳng vào camera ngang thì mạng không nhận ra trên hình đó. Coi như bút nằm trên bàn, dựng chỗ nằm từ hình camera trên, rồi chỉ nhận nếu trên hình camera ngang
        có mép thật ở đúng chỗ khối phải hiện ra. Bút được kê cao hay nhấc lên thì mép không trùng, nên không nhận nhầm."""
        khac = [[v[0] for k, v in m.items() if k != ten] for m in M]
        khac = [np.any(k, 0).astype(np.uint8) if k else None for k in khac]
        n1 = Nhin(M[1][ten][0], s.cam[1], None if khac[1] is None else khac[1] & (M[1][ten][0] == 0))
        if len(n1.vien) < 40:
            return None
        o, d = -n1.cam["R"].T @ n1.cam["t"], np.linalg.solve(n1.cam["K"], np.c_[n1.vien, np.ones(len(n1.vien))].T).T @ n1.cam["R"]
        q = (o + d * ((CO_BUT - o[2]) / d[:, 2])[:, None])[:, :2]
        (x, y), co, a = cv2.minAreaRect(q.astype(np.float32))
        if not 90 < max(co) < 150 or min(co) > 30:      # khuất bớt thì không dựng được
            return None
        a, tot, ung = np.radians(a + (90 if co[1] > co[0] else 0)), None, []
        for h in (a, a + np.pi):
            R, t = np.array([[np.cos(h), -np.sin(h), 0], [np.sin(h), np.cos(h), 0], [0, 0, 1.]]), np.array([x, y, CO_BUT + float(GIAY(np.array([x]), np.array([y]))[0])])
            t = lm([n1], ten, [R], [t], 3, 8)[2][0] * [1, 1, 0] + [0, 0, t[2]]
            n0 = s.dung(ten, R, t, khac[0])
            m = n0 and tinh_chinh([n0, n1], s.xam, ten, R, t)
            if m:
                ung.append((m, n0))
        if not ung:
            return None
        nguoc, tot = s.dau_kim(*ung[0][0][:2]), ung[0]
        s.chieu[ten] = nguoc is not None
        if len(ung) > 1:
            if nguoc is None:
                d1, d2, _ = so_hai_cho([ung[1][1], n1], s.xam, ten, ung[0][0][:2], ung[1][0][:2])
                s.chieu[ten], nguoc = min(d1, d2) < .8 * max(d1, d2), d2 < d1
            tot = ung[nguoc]
        elif nguoc:                             # chỉ dựng được một chiều mà màu lại nói ngược
            return None
        me, n0 = tot
        ro = max(me[2]) < .2 and me[3] > .4
        k = n1.khop(ten, *me[:2])
        return s.ket(ten, [n0, n1], me[0], me[1], k, me, ro, True) if ro and k > .65 else None

    def dung(s, ten, R, t, khac, i=0):
        """Bóng của khối trên một camera (0 ngang, 1 trên), dùng thay mặt nạ của mạng."""
        c, (h, w) = s.cam[i], (720, 1280) if i else (VUNG[3] - VUNG[1], VUNG[2] - VUNG[0])
        m = np.zeros((h, w), np.uint8)
        for X in KHOI[ten]:
            q = (X @ R.T + t) @ c["R"].T + c["t"]
            if q[:, 2].min() < 20:
                return None
            q = q @ c["K"].T
            cv2.fillConvexPoly(m, np.round(cv2.convexHull((q[:, :2] / q[:, 2:]).astype(np.float32)) * 16).astype(np.int32), 1, cv2.LINE_8, 4)
        if m.sum() < 60:
            return None
        n = Nhin(m, c, None if khac is None else khac & (m == 0))
        return n if len(n.vien) >= 40 else None

    def ket(s, ten, N, R, t, k, me, ro, bat_buoc=False):
        """Từ khối đã khớp ra kết quả của một vật. bat_buoc: chỗ này dựng từ giả thiết vật nằm trên bàn, nên phải ra đúng là nằm trên bàn mới nhận."""
        if me:
            R, t = me[:2]
        tren = me and me[2][0] is None          # chỉ chỉnh được theo camera trên
        kq = tua(N, ten, R, t, me and ((lambda R, t: tinh_tren(N, s.xam, ten, R, t, (3,))) if tren else (lambda R, t: tinh_chinh(N, s.xam, ten, R, t, 3, ((5, 0, 3), (3, 1.2, 3))))))
        if tren:
            ro = ro and bool(kq and kq[3])      # độ cao chưa có mép nào xác nhận: chỉ tin khi vật nằm trên bàn
            if ro:                              # biết chắc độ cao rồi thì chỉnh lại x, y theo đúng độ cao đó
                r = tinh_tren(N, s.xam, ten, kq[0], kq[1], (3,))
                kq = (*r[:2], *kq[2:]) if r else kq
        if bat_buoc and not (kq and kq[3]):
            return None
        if kq:
            R, t = kq[:2]
        if ten == "but" and abs(R[2, 0]) < .9:  # bút tròn, xoay quanh trục thì hình không đổi: lấy cách xoay có mặt trên quay lên, điểm gắp tính theo đó
            y = np.cross([0, 0, 1.], R[:, 0])
            y /= np.linalg.norm(y)
            R = np.stack([R[:, 0], y, np.cross(R[:, 0], y)], 1)
        Y = GOP[ten][0] @ R.T + t
        truc = R[:, 0]
        ng = abs(np.degrees(np.arcsin(np.clip(truc[2], -1, 1)))) if ten == "but" else np.degrees(np.arccos(np.clip(abs(R[2, 2]), -1, 1)))
        m = sorted(n.cham_mep for n in N)       # một camera thấy trọn vật, camera kia hụt một góc mà vẫn khớp sát thì số vẫn tin được
        che = m[0] > .03 or m[1] > (.25 if k >= .95 else .03)
        ho = kq[2] if kq else float(Y[:, 2].min()) - cao_giay(ten, R, t)
        chim = ho < -1.2                        # thấp hơn mặt giấy là chuyện không thể có: khớp nhầm hướng, hay cân chỉnh đã lệch
        tot = bool((k >= CHAC or ro) and not che and not chim)
        return dict(ten=ten, chac=tot, ly_do="" if tot else "đo ra thấp hơn mặt bàn, chưa tin được" if chim and not che else "vật ra ngoài mép hình" if che else "khớp chưa sát (bị che hoặc khoanh hỏng)", x=float(t[0]), y=float(t[1]), z=float(t[2]), day=float(Y[:, 2].min()), dinh=float(Y[:, 2].max()),
                    yaw=float(np.degrees(np.arctan2(truc[1], truc[0]))), nghieng=float(ng), khop=round(k, 2), khuat=N[0].day is not None, ro=bool(ro), chieu=bool(s.chieu.get(ten)), mep=[None if e is None else round(e, 2) for e in me[2]] + [round(me[3], 2)] if me else None, do_ho=ho, nam=bool(kq and kq[3]), R=R, t=t)


def ve(p, cam, d=None, vung=(0, 0)):
    """Mép khối trên một hình: danh sách đa giác (pixel)."""
    ra = []
    for m in KHOI[p["ten"]]:
        q = cv2.projectPoints(m @ p["R"].T + p["t"], cv2.Rodrigues(cam["R"])[0], cam["t"], cam["K"], None if d is None else np.array(d, float))[0].astype(np.float32)
        ra.append((cv2.convexHull(q)[:, 0] + vung).round(1).tolist())
    return ra


def lech_cho(hc, hi, tren):
    """Camera nào đã bị xê dịch từ lúc cân chỉnh: tờ lưới nằm trên hình lúc này lệch bao nhiêu pixel so với lúc đó."""
    ra, g = [], np.array([[4, 8, 1], [15, 8, 1], [4, 15, 1], [15, 15, 1], [9.5, 20, 1]], float)       # giao điểm trên tờ giấy: so bằng pixel, vì nhìn ngang thì 1 pixel ở chỗ xa đã là cả cm trên mặt bàn
    a, b = (q[:, :2] / q[:, 2:] for q in (g @ np.linalg.inv(np.array(h, float).reshape(3, 3)).T for h in (hc["hi"], hi)))
    if np.abs(a - b).max() > 1.5:
        ra.append("camera ngang")
    if tren and hc.get("san_cu"):
        X = np.array([[-90, -130, 0], [90, -130, 0], [90, 130, 0], [-90, 130, 0]], float)
        a, b = (X @ np.array(c["R"]).T + np.ravel(c["t"]) for c in (hc["san_cu"], tren))
        if np.abs(a[:, :2] / a[:, 2:] - b[:, :2] / b[:, 2:]).max() * 460 > 1.5:
            ra.append("camera trên")
    return ra


def chay(nguon, usb, dung):
    """Tiến trình riêng: mỗi lượt in một dòng JSON ra stdout cho truc_tiep.py đọc."""
    from concurrent.futures import ThreadPoolExecutor

    cv2.setNumThreads(1)
    ra, sys.stdout = sys.stdout, sys.stderr
    while not os.path.exists(TEP):
        ra.write(json.dumps(dict(luc=0, vat=[], ly_do="chưa cân chỉnh camera")) + "\n")
        ra.flush()
        time.sleep(1)
    lenh = ["can_chinh.py", "--cho"] if to_luoi.CHUAN else ["hieu_chinh.py", "--dinh-vi"]
    hut, luc_soat, luc_mu = [0, 0], 0, None      # lưới chuẩn: mỗi camera mấy lần liền không thấy nét kẻ đúng chỗ; lần soát được gần nhất; vien mất dấu tờ nền từ lúc nào
    b, ex, nho, cho, luc_cho = BaChieu(), ThreadPoolExecutor(4), collections.defaultdict(list), None, 0
    b.nen = ThreadPoolExecutor(1)
    dv, hi_cu, yen, lan, xong = None, None, 0, 0, 0       # tự định vị lại: tiến trình đang chạy, tờ lưới lần trước, yên từ lúc nào, mấy lần hỏng, lần trước xong lúc nào
    tr, luc_tr = None, 0                        # đang đo độ trôi của camera
    lay = lambda u: urllib.request.urlopen(u, timeout=4).read()
    hinh = lambda u: cv2.imdecode(np.frombuffer(lay(u), np.uint8), 1)
    while True:
        t = time.time()
        try:
            b.doc()
            j = json.loads(lay(nguon + "/vien.json"))
            i, c = next(((i, c) for i, c in enumerate(j["cam"]) if i in dung and not c.get("loi") and c.get("hi")), (None, None))
            mu = i is None                      # tờ lưới nằm bị vật che: chỗ đứng camera đã biết nên vẫn đo, chỉ là lúc này không biết camera có bị chạm không
            if mu:
                i, c = next(((i, c) for i, c in enumerate(j["cam"]) if i in dung and not c.get("loi")), (None, None))
                if i is None:
                    raise OSError("camera ngang chưa có hình")
            if t - luc_cho > 2:
                cho, luc_cho = json.loads(lay(usb)), t
            hi = np.array(b.hc["hi"] if mu else c["hi"], float).reshape(3, 3)
            doi = lech_cho(b.hc, hi, cho)
            if to_luoi.CHUAN:                   # camera nào mấy lần liền không thấy nét kẻ ở đúng chỗ thì coi là đã bị chạm (hoặc bị che kín), phải đo lại
                doi = [k for k, h in zip(("camera ngang", "camera trên"), hut) if h > 2 or k in doi]
                if mu and luc_mu is None:
                    luc_mu, luc_tr = t, 0       # soát ngay
                luc_mu = luc_mu if mu else None
            if not mu and (hi_cu is None or np.abs(hi / hi[2, 2] - hi_cu / hi_cu[2, 2]).max() > 2e-2):
                hi_cu, yen, lan = hi, t, 0
            if dv and dv.poll() is not None:
                lan, dv, xong = 0 if dv.returncode == 0 else lan + 1, None, t
            if doi and (not mu or to_luoi.CHUAN) and not dv and t - yen > 1.5 and t - xong > (3 if not lan else min(60, 10 * lan)):
                dv = subprocess.Popen([sys.executable, "-B", "-W", "ignore", os.path.join(O, lenh[0]), lenh[1]], stdout=sys.stderr, stderr=subprocess.STDOUT, env=dict(os.environ, NGUON=nguon, USB=usb))
            f = [ex.submit(hinh, u) for u in (nguon + "/anh%d.jpg" % i, usb.replace("usb.json", "usb.jpg"))]
            f = [x.result() for x in f]
            if tr and tr[0].done():
                if tr[1] == b.luc_tep and not doi:
                    b.bu_troi(tr[0].result())
                if to_luoi.CHUAN:
                    hut = [0 if w is not None else h + 1 for w, h in zip(tr[0].result(), hut)] if tr[1] == b.luc_tep else [0, 0]
                    luc_soat = luc_tr if not any(hut) else luc_soat
                tr = None
            if not tr and (to_luoi.CHUAN or not doi and not mu) and t - luc_tr > (1.5 if not any(hut) else .5):
                tr, luc_tr = (ex.submit(do_troi, b.hc, *f, hi), b.luc_tep), t
            L, V = b.mot_luot(*f), []
            nghi = to_luoi.CHUAN and (any(hut) or luc_mu is not None and luc_soat < luc_mu)      # chưa chắc camera còn đứng yên: chưa cho dùng số
            for p in L:
                v = dict(ten=p["ten"], chac=p["chac"] and not doi and not nghi, ly_do=p["ly_do"] or ("camera vừa bị chạm" if doi else "đang soát lại chỗ đứng của camera" if nghi else ""))
                if "x" in p:
                    q = nho[p["ten"]]           # nằm yên thì lấy số giữa của vài lượt gần nhất cho đỡ rung
                    if q and (np.linalg.norm(q[-1]["t"] - p["t"]) > 3 or goc(q[-1]["R"], p["R"], p["ten"]) > 5):
                        q.clear()
                        b.lat[p["ten"]] = 0      # vừa sang chỗ mới: so lại hai hướng ngay, trước khi báo là yên
                    if not p.get("lap"):
                        q.append(dict(p, luc=t))
                    del q[:-9]
                    v.update({k: round(float(np.median([v[k] for v in q])), 1) for k in ("x", "y", "z", "day", "dinh", "nghieng", "do_ho")}, nam=p["nam"], khuat=p["khuat"], ro=p["ro"], chieu=p["chieu"], mep=p["mep"], yaw=round(p["yaw"], 1), khop=p["khop"], yen=len(q) >= 3 and t - q[0]["luc"] > .4, R=np.round(p["R"], 4).tolist(), t=np.round(p["t"], 2).tolist(),
                             px=[ve(p, b.cam[1], b.hc["tren"]["d"]), ve(p, b.cam[0], None, VUNG[:2])])
                V.append(v)
            for k in set(nho) - {v["ten"] for v in V if "x" in v}:
                nho.pop(k)
            r = dict(luc=time.time(), mu=mu, troi=[None if w is None else (w * c["K"][0, 0]).round(2).tolist() for w, c in zip(b.troi, b.cam)], vat=V, ms=b.ms, kiem=b.hc["kiem"], tuong=b.hc["tuong"], ly_do="%s vừa bị chạm, %s" % (" và ".join(doi), "chưa tự định vị lại được: xem tờ lưới đứng có bị che không" if lan > 1 else "đang tự định vị lại, số 3D lúc này chưa dùng được") if doi else None)
        except Exception as e:
            r = dict(luc=0, vat=[], ly_do=str(e) or type(e).__name__)
            time.sleep(1)
        ra.write(json.dumps(r) + "\n")
        ra.flush()
        time.sleep(max(.002, .05 - (time.time() - t)))


if __name__ == "__main__":
    os.nice(3)
    chay(sys.argv[1], sys.argv[2], [int(i) for i in sys.argv[3].split(",")])
