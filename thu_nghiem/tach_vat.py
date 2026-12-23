#!/usr/bin/env python3
"""So các cách tách vật khỏi mặt gỗ trên bộ đề: mặt nạ trùng bao nhiêu, mép lệch ra ngoài hay vào trong mấy điểm ảnh, có vật ma không."""
import ctypes as C
import sys
import time

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt

import bo_de
import mo_phong as mp
from luoi import chieu, vi_tri_camera
from vat import TimVat

NUA = np.array([[.5, 0, -.25], [0, .5, -.25], [0, 0, 1.]])


def yuv(bgr):
    """B, G, R -> Y, U, V dải hẹp, float32 (như camera gửi ra)."""
    b, g, r = [bgr[..., i].astype(np.float32) for i in range(3)]
    return np.dstack([16 + .257 * r + .504 * g + .098 * b, 128 - .148 * r - .291 * g + .439 * b, 128 + .439 * r - .368 * g - .071 * b])


def nv12(a):
    """Màu của camera chỉ có một nửa độ phân giải."""
    c = cv2.resize(a[..., 1:], None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA)
    return np.dstack([a[..., 0], cv2.resize(c, a.shape[1::-1], interpolation=cv2.INTER_LINEAR)])


def vung_go(H, co, cot, hang, le=.35):
    m = np.zeros(co, np.uint8)
    q = chieu(H, [(-le, -le), (cot + le, -le), (cot + le, hang + le), (-le, hang + le)])
    cv2.fillConvexPoly(m, np.round(q * 16).astype(np.int32), 1, cv2.LINE_8, 4)
    return m


class Cu:
    """Bản 2D đang chạy: chỉ dựa vào màu gỗ, làm trên ảnh thu nhỏ một nửa."""

    def __init__(self, nen, H, K, cot, hang):
        n = self.nho(nen)
        self.t = TimVat(NUA @ H, vi_tri_camera(H, K), cot, hang, n)

    @staticmethod
    def nho(a):
        return cv2.resize(a, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA)

    def __call__(self, a):
        m = self.t.khac_go(self.nho(a))[0] & self.t.mat
        return cv2.resize(m, a.shape[1::-1], interpolation=cv2.INTER_NEAREST)


class Mau:
    """So với ảnh mặt gỗ lúc trống. Bóng đổ nhân đều cả ba lớp Y, U, V với cùng một số nên không bị coi là vật."""
    T_MAU, T_NET, SANG, TOI = 7.0, 5.5, 1.30, .42

    def __init__(self, nen, H, K, cot, hang, lam_min=True):
        self.b, self.vung, self.lam_min = nen - [16, 128, 128], vung_go(H, nen.shape[:2], cot, hang), lam_min
        self.b = self.b.astype(np.float32)

    def diem(self, a):
        """Mức khác gỗ của từng điểm ảnh: >= 1 là vật. Kèm hệ số sáng cục bộ."""
        b, a = self.b, a - np.float32([16, 128, 128])
        # hệ số sáng cục bộ: trung vị thô rồi làm mượt, chỉ lấy ở chỗ còn giống gỗ
        w = np.float32([1, 2.2, 2.2])                               # sai một nấc màu nặng hơn sai một nấc sáng
        ba, bb = ((a * b * w ** 2).sum(-1)), ((b * b * w ** 2).sum(-1)) + 1
        g = np.clip(ba / bb, .2, 2.5)
        e = a - g[..., None] * b
        mau = np.sqrt((e[..., 1] ** 2 + e[..., 2] ** 2) * w[1] ** 2 + e[..., 0] ** 2 * .15)
        # nét: đường kẻ, vân gỗ phải còn đúng chỗ. So phần chi tiết sau khi trừ nền mờ
        k = (9, 9)
        ga = cv2.blur(a[..., 0], k) / np.maximum(cv2.blur(b[..., 0], k), 4)
        net = cv2.blur(np.abs(a[..., 0] - ga * b[..., 0]), (3, 3))
        return mau, net, g, ga

    def __call__(self, a):
        mau, net, g, ga = self.diem(a)
        g0 = float(np.median(g[self.vung > 0]))
        r = g / g0
        # nhiễu màu tính theo độ sáng: chỗ tối nhiễu ít hơn
        d = np.maximum(np.maximum(mau / self.T_MAU, net / self.T_NET), np.where(r > 1, (r - 1) / (self.SANG - 1), (1 - r) / (1 - self.TOI)))
        chac = cv2.morphologyEx((d > 1.25).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        yeu = (d > .8).astype(np.uint8)
        n, nh = cv2.connectedComponents(yeu, connectivity=8)
        co = np.zeros(n, bool)
        co[np.unique(nh[chac > 0])] = True
        co[0] = False
        m = co[nh].astype(np.uint8)
        e = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        m = cv2.morphologyEx(cv2.morphologyEx(m, cv2.MORPH_CLOSE, e), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        m = self.lap_lo(m)
        if self.lam_min:
            m = self.mep(a, m, g0)
        return m & self.vung

    @staticmethod
    def lap_lo(m, to=.02):
        """Lấp lỗ nhỏ bên trong vật (lỗ to là lỗ thật, như cuộn băng dính)."""
        n, nh, st, _ = cv2.connectedComponentsWithStats(1 - m, connectivity=4)
        for i in range(1, n):
            if st[i, 4] < 60:
                m[nh == i] = 1
        return m

    def mep(self, a, m, g0):
        """Đặt lại mép: điểm ảnh ở mép là màu vật trộn màu gỗ, chỗ trộn nửa nửa mới là mép thật."""
        a = a - np.float32([16, 128, 128])
        k = np.ones((3, 3), np.uint8)
        trong = cv2.erode(m, k, iterations=3)
        ngoai = 1 - cv2.dilate(m, k, iterations=4)
        dai = (cv2.dilate(m, k, iterations=3) > 0) & (cv2.erode(m, k, iterations=2) == 0)
        if not trong.any():
            return m
        i = distance_transform_edt(trong == 0, return_distances=False, return_indices=True)
        j = distance_transform_edt(ngoai == 0, return_distances=False, return_indices=True)
        O = cv2.blur(a, (3, 3))[i[0], i[1]]
        gs = np.clip(cv2.blur(a[..., 0], (5, 5)) / np.maximum(cv2.blur(self.b[..., 0], (5, 5)), 4), .2, 2)[j[0], j[1]]
        W = self.b * gs[..., None]
        w2 = np.float32([1, 4, 4])
        d = O - W
        al = ((a - W) * d * w2).sum(-1) / np.maximum((d * d * w2).sum(-1), 60)
        r = m.copy()
        r[dai] = (al > .5)[dai]
        return cv2.morphologyEx(r, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))


class Rust:
    """Bản Rust: tìm thô bằng màu, độ sáng và nét so với ảnh mặt gỗ, rồi kéo đường viền về đúng mép bằng quy hoạch động."""

    def __init__(self, nen, H, K, cot, hang, nguong=None):
        self.c, self.nguong = self.tach(nen), None if nguong is None else np.float32(nguong)
        self.vung = cv2.resize(vung_go(H, nen.shape[:2], cot, hang), None, fx=.5, fy=.5, interpolation=cv2.INTER_NEAREST)
        self.ms = []

    @staticmethod
    def tach(a):
        a = np.clip(a + .5, 0, 255)
        return np.ascontiguousarray(a[..., 0].astype(np.uint8)), np.ascontiguousarray(cv2.resize(a[..., 1:], None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA).astype(np.uint8))

    def __call__(self, a):
        y, uv = self.tach(a)
        h, w = y.shape
        ra, ms, p = np.empty((h, w), np.uint8), C.c_double(), mp._p
        mp._so.ta_tim(p(y), p(uv), p(self.c[0]), p(self.c[1]), p(self.vung), w, h, 30, None if self.nguong is None else p(self.nguong), p(ra), C.byref(ms))
        self.ms.append(ms.value)
        return ra


class RustSau(Rust):
    """Như trên, thêm bản đồ độ sâu để nối phần vật cao thò khỏi mép xa của tấm gỗ (chỗ đó không có mặt gỗ để so)."""
    KHUNG = (150, 0, 924, 692)

    def __init__(self, nen, H, K, cot, hang):
        super().__init__(nen, H, K, cot, hang)
        self.hinh = [np.ascontiguousarray(x, np.float64) for x in (H, K)], float(cot), float(hang)

    def chay(self, a, q, nhan=None):
        """(ảnh số của vật, độ cao từng điểm ảnh của vật). Có sẵn `nhan` thì chỉ tính độ cao."""
        y, uv = self.tach(a)
        h, w = y.shape
        ra, cao, ms, p = np.zeros((h, w), np.uint8) if nhan is None else np.ascontiguousarray(nhan, np.uint8).copy(), np.empty((h, w), np.float32), C.c_double(), mp._p
        (H, K), cot, hang = self.hinh
        q, kh = np.ascontiguousarray(q, np.float32), np.float64(self.KHUNG)
        mp._so.ta_tim_sau(p(y), p(uv), p(self.c[0]), p(self.c[1]), p(self.vung), w, h, 30, p(H), p(K), C.c_double(cot), C.c_double(hang),
                          p(q), q.shape[1], q.shape[0], p(kh), int(nhan is not None), p(ra), p(cao), C.byref(ms))
        self.ms.append(ms.value)
        return ra, cao


def bien_doi(a, rng):
    """Đổi sáng, đổi màu đèn, sáng không đều: như ngoài đời giữa hai lần chụp."""
    h, w = a.shape[:2]
    x, y = np.meshgrid(np.linspace(-1, 1, w, dtype=np.float32), np.linspace(-1, 1, h, dtype=np.float32))
    g = rng.uniform(.75, 1.15) * (1 + rng.uniform(-.08, .08) * x + rng.uniform(-.08, .08) * y)
    return np.clip(a * g[..., None] * rng.uniform(.97, 1.03, 3).astype(np.float32), 0, 255).astype(np.float32)


def do(cach, canh, thay_doi=True):
    nen, H, K, cot, hang, n = bo_de.chung()
    rng = np.random.default_rng(5)
    # ảnh chuẩn không bao giờ trùng khít ảnh lúc này: lệch 0,25 điểm ảnh và có nhiễu riêng
    lech = cv2.warpAffine(nen, np.float32([[1, 0, .25], [0, 1, -.2]]), nen.shape[1::-1], borderMode=cv2.BORDER_REPLICATE)
    chuan = nv12(yuv(np.clip(lech + rng.normal(0, .8, nen.shape), 0, 255)))
    f = cach(chuan, H, K, cot, hang)
    vung = vung_go(H, nen.shape[:2], cot, hang) > 0
    kq, ma, tt = [], 0, []
    if cach is RustSau:
        vung[:] = True                                              # chấm cả phần thò ra ngoài tấm gỗ
    for i in range(0, n, canh):
        a, _, so, _, mt = bo_de.mo(i)
        x = nv12(yuv(bien_doi(a.astype(np.float32), rng) if thay_doi else a))
        t = time.perf_counter()
        m = (f.chay(x, np.load(bo_de.RA.parent / "do_sau" / f"{i:03d}.npy"))[0] if cach is RustSau else f(x)) > 0
        m &= vung
        tt.append(time.perf_counter() - t)
        nh = cv2.connectedComponents(m.astype(np.uint8), connectivity=8)[1]
        that = so > 0
        for k in np.unique(nh[m]):
            ma += not (that & (nh == k)).any()
        for o in mt:
            b = (so == o["so"]) & vung
            if b.sum() < 60:
                continue
            c = m & cv2.dilate(b.astype(np.uint8), np.ones((25, 25), np.uint8)).astype(bool) & ~(that & (so != o["so"]))
            iou = (b & c).sum() / max((b | c).sum(), 1)
            # mép: dương là phình ra ngoài
            chu_vi = max(cv2.arcLength(max(cv2.findContours(b.astype(np.uint8), 0, 1)[0], key=len), True), 1)
            kq.append((o["ten"], iou, ((c & ~b).sum() - (b & ~c).sum()) / chu_vi, ((c & ~b).sum() + (b & ~c).sum()) / chu_vi))
    return kq, ma, np.median(tt)


def in_ra(ten, kq, ma, giay):
    v = np.array([k[1:] for k in kq])
    print(f"{ten:32s} IoU giữa {np.median(v[:, 0]):.3f}  xấu20% {np.percentile(v[:, 0], 20):.3f}  xấu5% {np.percentile(v[:, 0], 5):.3f} | mép lệch {np.median(v[:, 1]):+.2f} px, |lệch| {np.median(v[:, 2]):.2f} px | vật ma {ma} | {1e3 * giay:.0f} ms", flush=True)


if __name__ == "__main__":
    canh = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    for td in (False, True):
        print("đổi đèn:" if td else "đèn như lúc chụp ảnh chuẩn:")
        for ten, c in (("cũ: màu gỗ, ảnh nửa", Cu), ("so ảnh mặt gỗ, chưa làm mịn", lambda *a: Mau(*a, lam_min=False)), ("so ảnh mặt gỗ + đặt lại mép", Mau), ("Rust: màu + nét + kéo mép", Rust), ("Rust + độ sâu, chấm cả vật", RustSau)):
            if len(sys.argv) > 2 and sys.argv[2][0] != "-" and c.__name__ != sys.argv[2]:
                continue
            r = do(c, canh, td)
            in_ra(ten, *r)
            if "-v" in sys.argv:
                T = sorted({k[0] for k in r[0]})
                print("    ", "  ".join(f"{t} {np.median([k[1] for k in r[0] if k[0] == t]):.2f}/{np.median([k[2] for k in r[0] if k[0] == t]):+.1f}" for t in T))
