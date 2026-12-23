#!/usr/bin/env python3
"""Sinh phim giả lập có đáp án từng khung hình: vật bị đẩy, xoay, nhấc lên, bị tay che, tấm gỗ bị xê dịch. Dùng để chấm phần theo dõi.

    python3 thu_nghiem/phim.py                 # mọi cảnh, ghi vào tam/phim/<tên>/
    python3 thu_nghiem/phim.py day xoay        # vài cảnh
    python3 thu_nghiem/phim.py --tho day       # hình thô như camera ra (1640x1232, còn méo) để thử cả khâu khử méo và tìm lưới

Mỗi thư mục có hinh.nv12, mo_ta.json (cho `tam-go --tep`) và that.json (đáp án). Chấm bằng cham_phim.py.
"""
import json
import sys
import time

import cv2
import numpy as np

import mo_phong as mp

RA = mp.GOC / "tam" / "phim"
FPS = 30
DA = (.18, .29, .52)
nen, H, K, cot, hang = mp.nen_that()
cao, rong = nen.shape[0] & ~1, nen.shape[1] & ~1
nen = nen[:cao, :rong].copy()


class Duong:
    """Đi qua các mốc (giây, toạ độ...); giữa hai mốc tăng tốc rồi giảm tốc êm như tay người (giật tối thiểu)."""

    def __init__(self, *moc):
        self.t, self.p = np.array([m[0] for m in moc], float), np.array([m[1:] for m in moc], float)

    def __call__(self, t):
        i = int(np.clip(np.searchsorted(self.t, t) - 1, 0, len(self.t) - 2))
        s = np.clip((t - self.t[i]) / (self.t[i + 1] - self.t[i]), 0, 1)
        return self.p[i] + (self.p[i + 1] - self.p[i]) * (10 * s**3 - 15 * s**4 + 6 * s**5)


def theo(u):
    """Ma trận xoay đưa trục z của khối về hướng u."""
    u = np.array(u, float) / np.linalg.norm(u)
    a = np.cross([0, 0, 1], u) if abs(u[2]) < .99 else np.array([1., 0, 0])
    a /= np.linalg.norm(a)
    return np.column_stack([a, np.cross(u, a), u])


def tay(dau, huong=(.86, -.25, .45), so=99):
    """Bàn tay chỉ một ngón: đầu ngón ở `dau`, cánh tay đi về phía `huong` ra khỏi tấm gỗ."""
    u, R = np.array(huong, float) / np.linalg.norm(huong), theo(huong)
    doan = lambda a, b, r: mp.khoi(mp.NHONG, ((b - a) / 2, r), np.array(dau) + u * (a + b) / 2, R, mau=DA, phep=mp.MUOT, bo=.8, bong=.05)  # noqa: E731
    ds = [doan(.7, 6, .7), mp.khoi(mp.BAU, (2.6, 3.6, 4.2), np.array(dau) + u * 9, R, mau=DA, phep=mp.MUOT, bo=1.), doan(10, 26, 2.3)]
    ds[0]["phep"] = ds[2]["phep"] = mp.CONG
    return [dict(k, vat=so - i // 2) for i, k in enumerate(ds)]    # cẳng tay để riêng: mỗi phần có quả cầu bao nhỏ nên dựng nhanh hơn


def kep(x, y, z, ho, goc, so=99):
    """Tay kẹp robot từ trên xuống: hai ngón cách nhau `ho`, đầu ngón ở độ cao z."""
    R, ds = mp.xoay(goc), []
    for d in (-1, 1):
        ds.append(mp.khoi(mp.HOP, (.35, .8, 3), R @ [d * (ho / 2 + .35), 0, 0] + [x, y, z + 3], R, mau=(.06, .06, .06), bo=.05, bong=.4))
    ds += [mp.khoi(mp.HOP, (4.2, 1.6, 1.2), (x, y, z + 7), R, mau=(.55, .55, .55), bo=.2, bong=.3), mp.khoi(mp.TRU, (1.6, 9), (x, y, z + 16.5), mau=(.07, .07, .07), bo=.1, bong=.3)]
    return [dict(k, vat=so) for k in ds]


NGOAI = (30, 3, 9)                                                  # chỗ tay chờ, ngoài khung hình


def canh_yen(t):
    return [("hop_cao", 5, 7, 0, 25, "đỏ"), ("lon", 13, 16, 0, 0, "xanh dương"), ("pin_nam", 7, 19, 0, -40, "vàng")], [], None


def canh_tu_do(t, v=1.0):
    """Vật tự chạy, không có gì che: đo riêng phần theo dõi. Vòng tròn 10 cm/s kèm xoay, và đi về thẳng."""
    a = 2.5 * v * max(t - 1, 0)
    q = Duong((0, 4, 19, 0), (1.5, 4, 19, 0), (2.5, 15, 21, 90), (3, 15, 21, 90), (4, 4, 19, 0), (4.6, 4, 19, 0), (5.2, 15, 21, 120), (9, 15, 21, 120))(t)
    return [("lon", 9.5 + 4 * np.cos(a), 7.5 + 4 * np.sin(a), 0, 0, "xanh lá"), ("hop_cao", q[0], q[1], 0, q[2], "đỏ")], [], None


def canh_nhanh(t):
    """Vụt nhanh: đỉnh 37 đến 75 cm/s, dừng ngắn giữa hai lần."""
    p = Duong((0, 4, 6), (1.2, 4, 6), (1.7, 14, 6), (2.2, 14, 6), (2.6, 14, 18), (3.2, 14, 18), (3.5, 4, 14), (4.1, 4, 14), (4.35, 13, 8), (9, 13, 8))(t)
    q = Duong((0, 5, 20, 0), (1.5, 5, 20, 0), (2, 5, 20, 180), (3, 5, 20, 180), (3.3, 5, 20, 0), (9, 5, 20, 0))(t)
    return [("lap_phuong", *p, 0, 20, "cam"), ("hop_thap", q[0], q[1], 0, q[2], "xanh dương")], [], None


def canh_day(t):
    """Ngón tay đẩy hộp sang trái rồi lại đẩy ra xa. Tay luôn dính vào vật khi đẩy."""
    d = Duong((0, 13, 8), (2, 13, 8), (3, 7, 8), (4.8, 7, 8), (5.6, 7, 16), (9, 7, 16))(t)
    g = Duong((0, *NGOAI), (1, *NGOAI), (1.8, 15.3, 8, 1.6), (2, 15.3, 8, 1.6), (3, 9.3, 8, 1.6), (3.3, 9.3, 8, 1.6), (3.8, 16, 3, 5), (4.5, 7.4, 5.7, 1.6), (4.8, 7.4, 5.7, 1.6), (5.6, 7.4, 13.7, 1.6), (6, 7.4, 13.7, 1.6), (6.8, *NGOAI),
              (9, *NGOAI))(t)
    return [("lap_phuong", *d, 0, 0, "xanh dương"), ("lon", 14, 20, 0, 0, "đỏ")], tay(g), None


def canh_nhac(t):
    """Tay kẹp gắp hộp lên cao 6 cm, đưa sang chỗ khác rồi đặt xuống."""
    d = Duong((0, 5, 9, 0, 0), (2.2, 5, 9, 0, 0), (3, 5, 9, 6, 0), (4.2, 13, 14, 6, 45), (5, 13, 14, 0, 45), (9, 13, 14, 0, 45))(t)
    k = Duong((0, 5, 9, 34, 0, 5), (1, 5, 9, 34, 0, 5), (1.8, 5, 9, 1, 0, 5), (2.2, 5, 9, 1, 0, 3), (3, 5, 9, 7, 0, 3), (4.2, 13, 14, 7, 45, 3), (5, 13, 14, 1, 45, 3), (5.3, 13, 14, 1, 45, 5), (6.2, 13, 14, 34, 45, 5), (9, 13, 14, 34, 45, 5))(t)
    return [("lap_phuong", *d, "vàng"), ("lon", 14, 5, 0, 0, "xanh lá")], kep(k[0], k[1], k[2], k[4], k[3]), None


def canh_che(t):
    """Tay đưa qua lại trước các vật mà không đụng vào."""
    g = Duong((0, *NGOAI), (1, *NGOAI), (2, 9, 6, 6), (2.6, 9, 6, 6), (3.4, 8, 15, 7), (4, 8, 15, 7), (4.8, 3, 4, 5), (5.4, 3, 4, 5), (6.2, *NGOAI), (9, *NGOAI))(t)
    return [("hop_cao", 6, 9, 0, 30, "đỏ"), ("lon", 13, 14, 0, 0, "xám"), ("nap_chai", 5, 20, 0, 0, "vàng")], tay(g), None


def canh_dat_lay(t):
    """Tay kẹp đặt một vật mới xuống, lấy đi một vật cũ."""
    d = Duong((0, 12, 12, 34, 20), (1, 12, 12, 34, 20), (2, 12, 12, 0, 20), (9, 12, 12, 0, 20))(t)
    e = Duong((0, 5, 18, 0, 0), (4.6, 5, 18, 0, 0), (5.4, 5, 18, 34, 0), (9, 5, 18, 34, 0))(t)
    k = Duong((0, 12, 12, 35, 20, 3.1), (1, 12, 12, 35, 20, 3.1), (2, 12, 12, 1, 20, 3.1), (2.2, 12, 12, 1, 20, 5.2), (2.9, 12, 12, 30, 20, 5.2), (3.5, 5, 18, 30, 0, 5.6), (4.2, 5, 18, 1.2, 0, 5.6), (4.6, 5, 18, 1.2, 0, 5.2),
              (5.4, 5, 18, 35.2, 0, 5.2), (9, 5, 18, 35.2, 0, 5.2))(t)
    return [("lap_phuong", *d, "cam"), ("lon", *e, "xanh dương")], kep(k[0], k[1], k[2], k[4], k[3]), None


def canh_xe_go(t):
    """Tấm gỗ bị đẩy lệch, xoay 6 độ rồi nằm yên lại; vật đi theo."""
    g = Duong((0, 0, 0, 0), (2, 0, 0, 0), (2.8, 1.2, -.8, 6), (5, 1.2, -.8, 6), (5.5, -.6, .4, -3), (9, -.6, .4, -3))(t)
    return [("hop_cao", 6, 9, 0, 30, "xanh lá"), ("lon", 13, 15, 0, 0, "đỏ")], [], g


# tên: (hàm cảnh, số giây, nhiễu Y, giây phơi sáng)
CANH = {"yen": (canh_yen, 5, 2.2, 1 / 30), "tu_do": (canh_tu_do, 7, 1.5, 1 / 60), "nhanh": (canh_nhanh, 6, 1.5, 1 / 60), "day": (canh_day, 8.5, 1.5, 1 / 60), "day_toi": (canh_day, 8.5, 2.6, 1 / 30), "nhac": (canh_nhac, 8, 1.5, 1 / 60),
        "che": (canh_che, 8, 1.5, 1 / 60), "dat_lay": (canh_dat_lay, 8, 1.5, 1 / 60), "xe_go": (canh_xe_go, 8, 1.5, 1 / 60)}


def khung_anh(Hk, ds):
    """Phần ảnh mà các vật và bóng đổ của chúng có thể đụng tới."""
    x0, y0, x1, y1 = rong, cao, 0, 0
    tt = mp.camera_tt(Hk, K)
    for k in ds:
        r = {mp.HOP: np.linalg.norm(k["p"][:3]), mp.TRU: np.hypot(k["p"][0], k["p"][1]), mp.CAU: k["p"][0], mp.NHONG: k["p"][0] + k["p"][1]}.get(k["loai"], max(k["p"][:3]) + .5) + .3
        g = [k["tam"] + r * np.array([a, b, c]) for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)]
        g += [[p[0] + .6 * a * max(p[2], 0), p[1] + .6 * b * max(p[2], 0), 0] for p in g for a in (-1, 0, 1) for b in (-1, 0, 1)]
        q = np.array(g) @ tt[0].T + tt[1]
        q = q[q[:, 2] > 1] @ K.T
        if len(q):
            u, v = q[:, 0] / q[:, 2], q[:, 1] / q[:, 2]
            x0, y0, x1, y1 = min(x0, u.min()), min(y0, v.min()), max(x1, u.max()), max(y1, v.max())
    f = lambda v, h: int(np.clip(v, 0, h)) & ~1  # noqa: E731
    return f(x0 - 6, rong), f(y0 - 6, cao), f(x1 + 8, rong), f(y1 + 8, cao)


def dung(Hk, nen_k, ds, n):
    """Dựng một thời điểm, chỉ tính phần ảnh có vật."""
    x0, y0, x1, y1 = khung_anh(Hk, ds)
    a = nen_k.copy()
    if x1 - x0 > 8 and y1 - y0 > 8:
        T = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1.]])
        a[y0:y1, x0:x1] = mp.ve(nen_k[y0:y1, x0:x1], T @ Hk, T @ K, ds, mp.den((-.3, .4, 1), .6, .35), mau_phu=n, nhieu=0, thua=4)[0]
    return a


class May:
    """Biến ảnh dựng thành khung hình như camera ra: nhiễu mịn hai điểm ảnh (đo trên camera thật), NV12, và méo ống kính nếu cần."""

    def __init__(self, nhieu, tho, hat=1):
        self.rng, self.tho = np.random.default_rng(hat), tho
        w, h = (mp.camera.W, mp.camera.H) if tho else (rong, cao)
        n = [cv2.GaussianBlur(self.rng.standard_normal((h + 64, w + 64), np.float32), (0, 0), .72) for _ in range(6)]
        self.nhieu = [a / a.std() * nhieu for a in n]
        self.co = (w, h)
        if tho:
            k, d = mp.camera.thong_so(1)
            self.K = k
            self.goc = (int(round(k[0, 2] - K[0, 2])), int(round(k[1, 2] - K[1, 2])))
            g = np.stack(np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32)), -1).reshape(-1, 1, 2)
            m = cv2.undistortPoints(g, k, d, P=k).reshape(h, w, 2).astype(np.float32) - self.goc
            self.bd = m[..., 0].astype(np.float32), m[..., 1].astype(np.float32)

    def __call__(self, a):
        if self.tho:
            a = cv2.remap(a, *self.bd, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(120, 120, 120))
        w, h = self.co
        yuv = cv2.cvtColor(a, cv2.COLOR_BGR2YUV_I420).reshape(-1)
        y, uv = yuv[:w * h].reshape(h, w), yuv[w * h:].reshape(2, h // 2, w // 2)
        lay = lambda hh, ww, s: (lambda n, i, j: n[i:i + hh, j:j + ww] * s)(self.nhieu[self.rng.integers(6)], *self.rng.integers(0, 64, 2))  # noqa: E731
        y = np.clip(y + lay(h, w, 1.) + .5, 0, 255).astype(np.uint8)
        uv = [np.clip(c + lay(h // 2, w // 2, .5) + .5, 0, 255).astype(np.uint8) for c in uv]
        return np.concatenate([y.ravel(), np.dstack(uv).ravel()])


def boc(t, ham):
    """(danh sách khối, chỗ đứng các vật, H) tại lúc t."""
    vat, them, go = ham(t)
    ds = []
    for i, (ten, x, y, z, goc, mau) in enumerate(vat, 1):
        ds += [dict(k, tam=k["tam"] + [0, 0, z]) for k in mp.dat(ten, x, y, goc, mau, i)] if z < 30 else []
    Hk = H
    if go is not None:                                              # gỗ trượt trên bàn: điểm (x, y) của gỗ nay nằm ở chỗ khác
        c, s = np.cos(np.radians(go[2])), np.sin(np.radians(go[2]))
        m = np.array([cot / 2, hang / 2])
        R = np.array([[c, -s], [s, c]])
        Hk = H @ np.block([[R, (m - R @ m + go[:2])[:, None]], [np.zeros((1, 2)), np.ones((1, 1))]])
    return ds + [k for k in them if k["tam"][2] < 60], vat, Hk


def khung_hinh(t, ham, phoi, nho={}):
    """Ảnh sạch lúc t, trung bình qua thời gian phơi sáng. Cảnh không đổi thì dùng lại ảnh lần trước."""
    dau, _, H0 = boc(t - phoi / 2, ham)
    cuoi, _, H1 = boc(t + phoi / 2, ham)
    khoa = repr([(k["loai"], k["vat"], np.round(k["tam"], 5).tolist(), np.round(k["R"], 5).tolist()) for k in dau + cuoi]) + repr(np.round([H0, H1], 6).tolist())
    if nho.get("khoa") != khoa:
        di = max([np.abs(a["tam"] - b["tam"]).max() + 2 * np.abs(a["R"] - b["R"]).max() for a, b in zip(dau, cuoi)] + [np.abs(mp.luoi.chieu(H0, [[9, 9.]]) - mp.luoi.chieu(H1, [[9, 9.]])).max() / 30])
        n = 1 if di < .01 else int(np.clip(np.ceil(di * 30 / 3), 2, 4))
        tong = 0
        for i in range(n):
            ds, _, Hk = boc(t + ((i + .5) / n - .5) * phoi, ham)
            nk = nen if np.allclose(Hk, H) else cv2.warpPerspective(nen, Hk @ np.linalg.inv(H), (rong, cao), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
            tong = tong + dung(Hk, nk, ds, 2 if n == 1 else 1).astype(np.float32)
        nho.update(khoa=khoa, anh=(tong / n + .5).astype(np.uint8))
    return nho["anh"]


def sinh(ten, tho=False):
    ham, dai, nhieu, phoi = CANH[ten]
    ra, t0 = RA / (ten + ("_tho" if tho else "")), time.time()
    ra.mkdir(parents=True, exist_ok=True)
    may, that = May(nhieu, tho), []
    with open(ra / "hinh.nv12", "wb") as f:
        for i in range(int(dai * FPS)):
            t = i / FPS
            f.write(may(khung_hinh(t, ham, phoi)).tobytes())
            _, vat, Hk = boc(t, ham)
            that.append(dict(H=(Hk / Hk[2, 2]).tolist(), vat=[dict(ten=v[0], vt=[float(a) for a in v[1:5]]) for v in vat]))
    d = dict(rong=may.co[0], cao=may.co[1], fps=FPS)
    if not tho:
        d.update(H=H.tolist(), K=K.tolist(), cot=cot, hang=hang)
    (ra / "mo_ta.json").write_text(json.dumps(d))
    (ra / "that.json").write_text(json.dumps(dict(fps=FPS, H=H.tolist(), goc=may.goc if tho else [0, 0], khung=that)))
    print(f"{ra.name}: {len(that)} khung trong {time.time() - t0:.0f} giây", flush=True)


if __name__ == "__main__":
    chon = [a for a in sys.argv[1:] if not a.startswith("--")] or list(CANH)
    for a in chon:
        sinh(a, "--tho" in sys.argv)
