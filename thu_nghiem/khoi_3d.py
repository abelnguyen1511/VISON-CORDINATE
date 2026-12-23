"""Các cách dựng khối 3D của một vật từ mặt nạ trên ảnh của MỘT camera. Mỗi cách trả về khối ô nhỏ (z, y, x) trên cùng một vùng.

Mặt nạ đúng chỉ cho biết vật nằm trong hình nón nhìn từ camera. Muốn ra khối 3D phải thêm một thông tin nữa; các cách dưới đây khác nhau
ở chỗ lấy thông tin đó từ đâu: dáng mặt nạ, khối cơ bản, cạnh trong ảnh, mạng đo độ sâu, hay nhiều góc nhìn.
"""
import cv2
import numpy as np
from scipy.ndimage import binary_erosion, binary_fill_holes, distance_transform_edt, map_coordinates
from scipy.optimize import minimize

from do_sau import tu_the

BUOC = .1                                                           # cạnh ô nhỏ (ô), tức 1 mm


class Goc:
    """Một góc nhìn: camera và tấm gỗ."""

    def __init__(self, H, K):
        self.H, self.K = H, K
        self.R, self.T = tu_the(H, K)
        self.C = -self.R.T @ self.T

    def h(self, z):
        """Mặt phẳng ở độ cao z -> ảnh."""
        return self.K @ np.c_[self.R[:, 0], self.R[:, 1], self.R[:, 2] * z + self.T]

    def chieu(self, X):
        """Điểm 3D (..., 3) -> (u, v, độ sâu)"""
        q = X @ self.R.T + self.T
        return np.stack([self.K[0, 0] * q[..., 0] / q[..., 2] + self.K[0, 2], self.K[1, 1] * q[..., 1] / q[..., 2] + self.K[1, 2], q[..., 2]], -1)

    def tia(self, u, v):
        return np.stack([(u - self.K[0, 2]) / self.K[0, 0], (v - self.K[1, 2]) / self.K[1, 1], np.ones_like(u, float)], -1) @ self.R

    def len_cao(self, u, v, z):
        """Điểm trên tia qua pixel (u, v) ở độ cao z."""
        d = self.tia(u, v)
        t = (z - self.C[2]) / d[..., 2]
        return self.C + d * t[..., None]


def tach(H, xy):
    p = np.asarray(xy, float) @ H[:, :2].T + H[:, 2]
    return p[..., :2] / p[..., 2:]


class Vung:
    """Vùng làm việc quanh một vật trên mặt gỗ, chia ô nhỏ cạnh BUOC."""

    def __init__(self, g, m, cao=13., le=.4):
        ys, xs = np.nonzero(m)
        b = cv2.convexHull(np.c_[xs, ys].astype(np.float32))[:, 0]
        p = np.concatenate([g.len_cao(b[:, 0], b[:, 1], 0.)[:, :2], g.len_cao(b[:, 0], b[:, 1], min(cao, g.C[2] * .8))[:, :2]])
        near = g.len_cao(b[:, 0], b[:, 1], 0.)[:, :2]
        self.x0, self.y0 = np.floor((np.minimum(p.min(0), near.min(0)) - le) / BUOC) * BUOC
        x1, y1 = near.max(0) + le
        self.nx, self.ny, self.nz = int((x1 - self.x0) / BUOC) + 1, int((y1 - self.y0) / BUOC) + 1, int(cao / BUOC)
        self.x, self.y = np.meshgrid(self.x0 + (np.arange(self.nx) + .5) * BUOC, self.y0 + (np.arange(self.ny) + .5) * BUOC)

    def lay(self, a, H):
        """Giá trị ảnh a tại chỗ mỗi ô nhỏ chiếu lên qua H."""
        p = tach(H, np.stack([self.x, self.y], -1)).astype(np.float32)
        return cv2.remap(a, p[..., 0], p[..., 1], cv2.INTER_LINEAR, borderValue=0)

    def cot(self, chan, dinh):
        """Khối đứng: đáy `chan`, cao `dinh` (số hoặc bản đồ)."""
        z = (np.arange(self.nz) + .5) * BUOC
        return (z[:, None, None] < np.broadcast_to(np.maximum(dinh, BUOC * .6), chan.shape)[None]) & chan[None]


# ---------------------------------------------------------------- 1. bản 2D hiện tại, kéo thẳng lên theo chiều cao nó đoán
def p1_cu(g, m, V, **_):
    from vat import chan_vat
    v = max(cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=len)[:, 0].astype(float)
    d = chan_vat(tach(np.linalg.inv(g.H), v), g.C)
    c = np.zeros((V.ny, V.nx), np.uint8)
    cv2.fillPoly(c, [np.round((d["chan"] - [V.x0, V.y0]) / BUOC - .5).astype(np.int32)], 1)
    return V.cot(c > 0, d["cao"] or d["rong"])


# ---------------------------------------------------------------- 2. hai mặt phẳng: đáy = phần chung của mặt nạ chiếu lên z=0 và z=h
def chan_theo_cao(V, g, mf, h):
    return (V.lay(mf, g.H) > .5) & (V.lay(mf, g.h(h)) > .5)


def _phu(V, g, mf, chan, h):
    """Bóng của khối đứng (chan, h) che được bao nhiêu phần mặt nạ."""
    if not chan.any():
        return 0.
    s, c = np.zeros(mf.shape, np.uint8), chan.astype(np.uint8)
    ds = [v[:, 0].astype(float) for v in cv2.findContours(c, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]]
    for v in ds:
        xy = np.c_[V.x0 + (v[:, 0] + .5) * BUOC, V.y0 + (v[:, 1] + .5) * BUOC]
        for z in np.linspace(0, h, max(int(h / .4), 1) + 1):
            cv2.fillPoly(s, [np.round(tach(g.h(z), xy)).astype(np.int32)], 1)
    return float((s & (mf > .5)).sum() / max((mf > .5).sum(), 1))


def p2_hai_mat(g, m, V, **_):
    mf = m.astype(np.float32)
    hs = np.concatenate([np.arange(.1, 1, .1), np.arange(1, 13, .25)])
    f = np.array([_phu(V, g, mf, chan_theo_cao(V, g, mf, h), h) for h in hs])
    ok = np.nonzero(f > f.max() - .012)[0]
    h = hs[ok[-1]]
    return V.cot(chan_theo_cao(V, g, mf, h), h)


# ---------------------------------------------------------------- 3, 4, 7. khớp khối cơ bản: hộp, trụ đứng, cầu, trụ nằm
def _diem_hop(p):
    x, y, a, l, w, h = p
    c, s = np.cos(a), np.sin(a)
    q = np.array([[i * l / 2, j * w / 2] for i, j in ((-1, -1), (1, -1), (1, 1), (-1, 1))]) @ np.array([[c, s], [-s, c]]) + [x, y]
    return np.concatenate([np.c_[q, np.zeros(4)], np.c_[q, np.full(4, h)]])


_T = np.linspace(0, 2 * np.pi, 33)[:-1]
_HT = np.c_[np.cos(_T), np.sin(_T)]
_K = [(np.cos(a) * np.cos(b), np.sin(a) * np.cos(b), np.sin(b)) for b in np.radians(np.arange(-75, 90, 15)) for a in _T[::2]] + [(0, 0, 1), (0, 0, -1)]
_K = np.array(_K)


def diem_khoi(loai, p):
    """Các điểm mà bao lồi của hình chiếu chính là bóng của khối."""
    if loai == "hop":
        return _diem_hop(p)
    if loai == "tru":
        x, y, r, h = p
        q = _HT * r + [x, y]
        return np.concatenate([np.c_[q, np.zeros(len(q))], np.c_[q, np.full(len(q), h)]])
    if loai == "cau":
        x, y, r = p
        return _K * r + [x, y, r]
    x, y, a, l, r = p                                               # trụ nằm
    t = np.array([np.cos(a), np.sin(a), 0])
    n = np.array([-np.sin(a), np.cos(a), 0])
    q = _HT[:, :1] * r * n + _HT[:, 1:] * r * np.array([0, 0, 1]) + [x, y, r]
    return np.concatenate([q - t * l / 2, q + t * l / 2])


def dac(loai, p, V):
    """Khối đặc trên lưới ô nhỏ."""
    z = (np.arange(V.nz) + .5) * BUOC
    if loai == "hop":
        x, y, a, l, w, h = p
        dx, dy = V.x - x, V.y - y
        return V.cot((np.abs(dx * np.cos(a) + dy * np.sin(a)) < l / 2) & (np.abs(dy * np.cos(a) - dx * np.sin(a)) < w / 2), h)
    if loai == "tru":
        return V.cot(np.hypot(V.x - p[0], V.y - p[1]) < p[2], p[3])
    if loai == "cau":
        return ((V.x - p[0]) ** 2 + (V.y - p[1]) ** 2)[None] + (z[:, None, None] - p[2]) ** 2 < p[2] ** 2
    x, y, a, l, r = p
    dx, dy = V.x - x, V.y - y
    return ((dy * np.cos(a) - dx * np.sin(a)) ** 2)[None] + (z[:, None, None] - r) ** 2 < np.where(np.abs(dx * np.cos(a) + dy * np.sin(a)) < l / 2, r * r, -1)[None]


def _mat_tren(loai, p, g, P):
    """Độ cao mặt nhìn thấy của khối theo từng tia (P: hướng tia). nan nếu tia trượt."""
    o = g.C
    with np.errstate(all="ignore"):
        if loai == "hop":
            x, y, a, l, w, h = p
            Q = np.array([[np.cos(a), np.sin(a), 0], [-np.sin(a), np.cos(a), 0], [0, 0, 1.]])
            e, f, nua = P @ Q.T, Q @ (o - [x, y, h / 2]), np.array([l / 2, w / 2, h / 2])
            A, B = (-nua - f) / e, (nua - f) / e
            t0, t1 = np.minimum(A, B).max(-1), np.maximum(A, B).min(-1)
            return np.where(t0 < t1, o[2] + t0 * P[..., 2], np.nan)
        if loai == "cau":
            c = o - [p[0], p[1], p[2]]
            a, b, d = (P * P).sum(-1), P @ c, c @ c - p[2] ** 2
            s = b * b - a * d
            return np.where(s > 0, o[2] + (-b - np.sqrt(s)) / a * P[..., 2], np.nan)
        if loai == "tru":
            x, y, r, h = p
            c = o[:2] - [x, y]
            a, b, d = (P[..., :2] ** 2).sum(-1), P[..., :2] @ c, c @ c - r * r
            s = b * b - a * d
            t = (-b - np.sqrt(s)) / a
            z = o[2] + t * P[..., 2]
            t2 = (h - o[2]) / P[..., 2]
            tren = ((c + t2[..., None] * P[..., :2]) ** 2).sum(-1) < r * r
            return np.where((s > 0) & (z < h), np.maximum(z, 0), np.where(tren, h, np.nan))
        x, y, a, l, r = p
        n, t = np.array([-np.sin(a), np.cos(a)]), np.array([np.cos(a), np.sin(a)])
        c = np.array([(o[:2] - [x, y]) @ n, o[2] - r])
        D = np.stack([P[..., :2] @ n, P[..., 2]], -1)
        A, b, d = (D * D).sum(-1), D @ c, c @ c - r * r
        s = b * b - A * d
        k = (-b - np.sqrt(s)) / A
        trong = np.abs((o[:2] - [x, y]) @ t + k * (P[..., :2] @ t)) < l / 2
        # đầu tròn phẳng của trụ nằm: lấy gần đúng bằng mặt cong
        return np.where(s > 0, o[2] + k * P[..., 2], np.nan) * np.where(trong, 1, 1)


class KhopKhoi:
    """Tìm khối cơ bản có bóng trùng mặt nạ nhất; có thêm độ cao từng điểm ảnh (zd) thì bắt mặt nhìn thấy phải khớp luôn."""

    def __init__(self, g, m, V, zd=None, tin=1., canh=None):
        ys, xs = np.nonzero(m)
        x, y, w, h = xs.min(), ys.min(), np.ptp(xs) + 1, np.ptp(ys) + 1
        le = int(max(w, h) * .25) + 4
        self.o = np.array([x - le, y - le])
        self.s = min(1., 90 / max(w, h))                            # thu nhỏ cho nhanh, vẽ có khử răng cưa nên vẫn mịn
        self.co = (int((w + 2 * le) * self.s) + 1, int((h + 2 * le) * self.s) + 1)
        A = np.array([[self.s, 0, -self.o[0] * self.s], [0, self.s, -self.o[1] * self.s]])
        lay = lambda a, co: cv2.warpAffine(a, A, self.co, flags=co)  # noqa: E731
        self.m = np.clip(lay(cv2.GaussianBlur(m.astype(np.float32), (0, 0), max(.5 / self.s, .3)), cv2.INTER_LINEAR), 0, 1)
        self.g, self.V, self.m0 = g, V, m
        self.dt = self.m.sum()
        self.zd = None
        if zd is not None:
            u, v = np.meshgrid(np.arange(self.co[0]) / self.s + self.o[0], np.arange(self.co[1]) / self.s + self.o[1])
            self.P = g.tia(u, v)
            self.zd = lay(zd.astype(np.float32), cv2.INTER_LINEAR)
            self.trong = cv2.erode((self.m > .95).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
            self.thang = max(.12 * float(np.percentile(zd[m], 95)), .12)      # mạng lệch cỡ 12% chiều cao
            self.tin = tin
        self.canh = None if canh is None else lay(canh.astype(np.float32), cv2.INTER_LINEAR)

    def bong(self, X):
        p = self.g.chieu(X)[:, :2]
        q = cv2.convexHull(((p - self.o) * self.s).astype(np.float32))[:, 0]
        a = np.zeros(self.co[::-1], np.uint8)
        cv2.fillConvexPoly(a, np.round(np.clip(q, -500, 1500) * 16).astype(np.int32), 255, cv2.LINE_AA, 4)
        return a.astype(np.float32) / 255

    def phat(self, loai, p):
        a = self.bong(diem_khoi(loai, p))
        chung = np.minimum(a, self.m).sum()
        e = 1 - chung / max(a.sum() + self.dt - chung, 1e-6)
        if self.zd is not None:
            z = _mat_tren(loai, p, self.g, self.P)
            t = self.trong & np.isfinite(z)
            if t.sum() > 5:
                r = np.abs(z[t] - self.zd[t]) / self.thang
                e += self.tin * .06 * float(np.minimum(r, 4).mean())
        if self.canh is not None and loai == "hop":
            X = self.g.chieu(_diem_hop(p))[:, :2]
            X = (X - self.o) * self.s
            d = []
            for i, j in ((4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7), (0, 1), (1, 2), (2, 3), (3, 0)):
                t = np.linspace(0, 1, 12)[:, None]
                q = X[i] * (1 - t) + X[j] * t
                d.append(map_coordinates(self.canh, [q[:, 1], q[:, 0]], order=1, mode="constant").mean())
            e -= .08 * float(np.sort(d)[-7:].mean())                # 9 cạnh nhìn thấy được, 7 cạnh rõ nhất
        return e

    def khop(self, loais=("hop", "tru", "cau", "nam")):
        g, V, mf = self.g, self.V, self.m0.astype(np.float32)
        ds = []
        if self.zd is not None:
            hs = [max(float(np.percentile(self.zd[self.trong] if self.trong.any() else self.zd[self.m > .5], 92)), .1)]
        else:
            hs = [.3, 1., 2., 4., 8.]
        for h in hs:
            c = chan_theo_cao(V, g, mf, h)
            if c.sum() < 4:
                continue
            pts = np.c_[V.x[c], V.y[c]].astype(np.float32)
            (cx, cy), (l, w), a = cv2.minAreaRect(pts)
            l, w = max(l, .15), max(w, .15)
            S = c.sum() * BUOC ** 2
            r = np.sqrt(S / np.pi)
            if "hop" in loais:
                ds += [("hop", [cx, cy, np.radians(a), l, w, h]), ("hop", [cx, cy, np.radians(a + 25), l * .9, w * .9, h])]
            if "tru" in loais:
                ds.append(("tru", [cx, cy, r, h]))
            if "nam" in loais:
                aa, L, W = (a, l, w) if l > w else (a + 90, w, l)
                ds.append(("nam", [cx, cy, np.radians(aa), L, min(W, h) / 2]))
        if "cau" in loais:
            ys, xs = np.nonzero(self.m0)
            rong = np.ptp(xs) + 1
            u, v = xs.mean(), ys.mean()
            r = 1.
            for _ in range(6):                                      # bán kính sao cho bề ngang trên ảnh khớp
                X = g.len_cao(np.array(u), np.array(v), r)
                r = rong / 2 * g.chieu(X)[2] / g.K[0, 0]
            ds.append(("cau", [X[0], X[1], r]))
        kq = []
        for loai, p in ds:
            p = np.array(p, float)
            f = lambda q: self.phat(loai, self._hop_le(loai, q))  # noqa: E731, B023
            buoc = {"hop": [.3, .3, .25, .4, .4], "tru": [.3, .3, .2 * p[2] + .05], "cau": [.2, .2], "nam": [.3, .3, .2, .4]}[loai] + [.2 * p[-1] + .08]
            sim = np.concatenate([p[None], p + np.diag(buoc)])
            s = minimize(f, p, method="Nelder-Mead", options=dict(initial_simplex=sim, maxiter=260, xatol=.004, fatol=2e-4))
            kq.append((s.fun + {"hop": .012, "tru": .004, "cau": 0, "nam": .006}[loai], loai, self._hop_le(loai, s.x)))
        return min(kq, key=lambda t: t[0])

    @staticmethod
    def _hop_le(loai, p):
        q = np.array(p, float)
        i = {"hop": [3, 4, 5], "tru": [2, 3], "cau": [2], "nam": [3, 4]}[loai]
        q[i] = np.maximum(np.abs(q[i]), .06)
        return q


def p3_khoi(g, m, V, **_):
    _, loai, p = KhopKhoi(g, m, V).khop()
    return dac(loai, p, V)


def p4_khoi_canh(g, m, V, anh=None, **_):
    x = cv2.GaussianBlur(anh, (0, 0), 1.2).astype(np.float32)
    d = np.sqrt(sum(cv2.Sobel(x[..., c], cv2.CV_32F, 1, 0) ** 2 + cv2.Sobel(x[..., c], cv2.CV_32F, 0, 1) ** 2 for c in range(3)))
    s = np.percentile(d[m], 95) + 1e-3
    _, loai, p = KhopKhoi(g, m, V, canh=np.minimum(d / s, 1)).khop()
    return dac(loai, p, V)


def p7_khoi_sau(g, m, V, zd=None, **_):
    _, loai, p = KhopKhoi(g, m, V, zd=sach_mep(zd, m)).khop()
    return dac(loai, p, V)


# ---------------------------------------------------------------- 5, 6, 8, 9. dựa vào độ cao mạng đo được
def sach_mep(zd, m, k=2):
    """Độ cao sát mép vật bị trộn với nền: bỏ k điểm ảnh sát mép, lấy lại từ điểm bên trong gần nhất."""
    e = cv2.erode(m.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1,) * 2), borderValue=0) > 0
    if e.sum() < max(.2 * m.sum(), 8):
        return np.where(m, zd, 0) if k <= 1 else sach_mep(zd, m, k - 1)
    i = distance_transform_edt(~e, return_distances=False, return_indices=True)
    return zd[i[0], i[1]]


def ban_do_cao(g, m, V, zd, day=True):
    """Đưa điểm nhìn thấy về đúng chỗ trên mặt gỗ rồi ghi độ cao: bản đồ độ cao nhìn từ trên xuống. nan là chỗ không thấy."""
    s = 2                                                           # lấy dày gấp đôi để khỏi thủng
    ys, xs = np.nonzero(cv2.resize(m.astype(np.uint8), None, fx=s, fy=s, interpolation=cv2.INTER_NEAREST))
    u, v = (xs + .5) / s - .5, (ys + .5) / s - .5
    z = np.maximum(map_coordinates(zd, [v, u], order=1, mode="nearest"), .03)
    X = g.len_cao(u, v, z)
    i, j = np.floor((X[:, 0] - V.x0) / BUOC).astype(int), np.floor((X[:, 1] - V.y0) / BUOC).astype(int)
    ok = (i >= 0) & (i < V.nx) & (j >= 0) & (j < V.ny)
    t = np.full((V.ny, V.nx), -1.)
    np.maximum.at(t, (j[ok], i[ok]), z[ok])
    if day:                                                         # lấp khe giữa các điểm
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        t = cv2.morphologyEx(t.astype(np.float32), cv2.MORPH_CLOSE, k)
    return np.where(t > 0, t, np.nan)


def p5_cao(g, m, V, zd=None, **_):
    zd = sach_mep(zd, m)
    t = ban_do_cao(g, m, V, zd)
    c = binary_fill_holes(np.isfinite(t))
    return V.cot(c, np.nan_to_num(t, nan=float(np.nanmedian(t))))


def dinh_vat(zd, m):
    e = cv2.erode(m.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    return max(float(np.percentile(zd[e if e.sum() > 20 else m], 90)), .08)


def p6_cao_bong(g, m, V, zd=None, **_):
    h = dinh_vat(sach_mep(zd, m), m)
    return V.cot(chan_theo_cao(V, g, m.astype(np.float32), h), h)


def p8_khac(g, m, V, zd=None, dung=.35, **_):
    """Gọt: ô nhỏ còn lại nếu chiếu vào trong mặt nạ và nằm sau mặt nhìn thấy; phía khuất thì lấy theo cột thẳng đứng dưới mặt nhìn thấy."""
    mf, zd = m.astype(np.float32), sach_mep(zd, m)
    t = ban_do_cao(g, m, V, zd)
    h = dinh_vat(zd, m)
    c = binary_fill_holes(np.isfinite(t)) & (V.lay(mf, g.H) > .5)
    t = np.nan_to_num(t, nan=h)
    v = V.cot(c, np.minimum(t, h * 1.15))
    for k in range(0, V.nz):
        z = (k + .5) * BUOC
        if z > h * 1.2:
            v[k] = False
            continue
        if v[k].any():
            v[k] &= V.lay(mf, g.h(z)) > .5
    return v


def mat_lang_tru(g, V, chan, h, u, v, n=26):
    """Độ cao điểm nhìn thấy của khối đứng (chan, h) trên từng tia: đi từ trên xuống, gặp đáy ở độ cao nào trước."""
    z = np.linspace(h, 0, n)
    d = g.tia(u, v)
    kq = np.full(u.shape, np.nan)
    con = np.ones(u.shape, bool)
    for t in z:
        X = g.C + d * ((t - g.C[2]) / d[..., 2])[..., None]
        i, j = ((X[..., 0] - V.x0) / BUOC).astype(int), ((X[..., 1] - V.y0) / BUOC).astype(int)
        ok = con & (i >= 0) & (i < V.nx) & (j >= 0) & (j < V.ny)
        ok[ok] = chan[j[ok], i[ok]]
        kq[ok] = t
        con &= ~ok
    return kq


def do_h(g, m, V, zd, hs):
    """Chi phí của từng chiều cao: phần mặt nạ không giải thích được + lệch với độ cao mạng đo."""
    ys, xs = np.nonzero(m)
    k = max(len(ys) // 1500, 1)
    u, v = xs[::k].astype(float), ys[::k].astype(float)
    do, mf = zd[ys[::k], xs[::k]], m.astype(np.float32)
    ra = []
    for h in hs:
        c = chan_theo_cao(V, g, mf, h)
        z = mat_lang_tru(g, V, c, h, u, v)
        t = np.isfinite(z)
        r = np.where(t, np.abs(np.nan_to_num(z) - do) / (.1 + .12 * h), 3.)
        ra.append(np.minimum(r, 3).mean() + 1.5 * (~t).mean())
    return np.array(ra)


def p9_lang_tru(g, m, V, zd=None, **_):
    z = sach_mep(zd, m)
    h0 = dinh_vat(z, m)
    hs = np.unique(np.clip(h0 * np.linspace(.6, 1.45, 18), .08, 14))
    e = do_h(g, m, V, z, hs)
    i = int(e.argmin())
    hs = np.linspace(hs[max(i - 1, 0)], hs[min(i + 1, len(hs) - 1)], 9)
    h = float(hs[do_h(g, m, V, z, hs).argmin()])
    return V.cot(chan_theo_cao(V, g, m.astype(np.float32), h), h)


CACH = {"1 bản 2D kéo lên": p1_cu, "2 hai mặt phẳng": p2_hai_mat, "3 khối theo bóng": p3_khoi, "4 khối + cạnh ảnh": p4_khoi_canh, "5 độ cao thẳng": p5_cao, "6 độ cao + bóng": p6_cao_bong,
        "7 khối + bóng + độ cao": p7_khoi_sau, "8 gọt theo độ cao": p8_khac, "9 lăng trụ bóng + độ cao": p9_lang_tru}


def cham(V, v, that):
    """So khối dựng được với đáp án: IoU 3D, IoU đáy (nhìn thẳng từ trên xuống), lệch tâm đáy, lệch chiều cao, tỉ lệ thể tích."""
    n = min(len(v), len(that))
    a, b = v[:n], that[:n]
    ca, cb = a.any(0), b.any(0)
    iou = lambda p, q: float((p & q).sum() / max((p | q).sum(), 1))  # noqa: E731
    tam = lambda c: np.array([V.x[c].mean(), V.y[c].mean()]) if c.any() else np.array([np.nan, np.nan])  # noqa: E731
    cao = lambda w: float((np.nonzero(w.any((1, 2)))[0].max() + 1) * BUOC) if w.any() else 0.  # noqa: E731
    # khoảng cách trung bình giữa hai bề mặt (ô): công bằng với vật mỏng hơn IoU
    def mat(w):
        return w & ~binary_erosion(w)
    def xa(p, q):
        return float(distance_transform_edt(~q)[p].mean()) * BUOC
    j, i = np.nonzero(ca | cb)
    k = np.nonzero((a | b).any((1, 2)))[0].max() + 3 if len(j) else 1
    if a.any() and b.any():
        s = np.s_[:k, max(j.min() - 2, 0):j.max() + 3, max(i.min() - 2, 0):i.max() + 3]
        ma, mb = (mat(np.pad(w[s], 1))[1:-1, 1:-1, 1:-1] for w in (a, b))
        be_mat = (xa(ma, mb) + xa(mb, ma)) / 2
    else:
        be_mat = 9.
    return dict(be_mat=be_mat, iou3=iou(a, b), iou_day=iou(ca, cb), lech=float(np.hypot(*(tam(ca) - tam(cb)))), cao=cao(a) - cao(b), cao_that=cao(b), tt=float(a.sum() / max(b.sum(), 1)))
