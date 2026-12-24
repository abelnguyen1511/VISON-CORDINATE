#!/usr/bin/env python3
"""Vẽ khối 3D do vài cách dựng ra, đặt cạnh khối thật, nhìn từ bên hông (camera không nhìn thấy phía đó nên chỗ sai lộ ra hết).

    python3 thu_nghiem/ve_so_cach.py 69 78 56 53      # các cảnh một vật của bộ đề -> docs/anh/so_cach_3d.jpg

Xanh: trùng khối thật. Đỏ: lố ra ngoài khối thật. Nét đen: viền của khối thật.
"""
import sys

CANH = [int(a) for a in sys.argv[1:]] or [69, 78, 56, 53]
sys.argv = ["x", "tam/do_sau", "1EC", "tu_tach"]
import cv2  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402
from scipy.ndimage import distance_transform_edt, gaussian_filter, map_coordinates  # noqa: E402

import bo_de  # noqa: E402
import khoi_3d as k3  # noqa: E402
import loi  # noqa: E402
import mo_phong as mp  # noqa: E402
import nhieu_goc as ng  # noqa: E402
import so_sanh as ss  # noqa: E402
from ve_hinh import che  # noqa: E402

RONG, CAO, THUA = 330, 280, 2
NEN, GO, KE, CHU, PHU = (250, 249, 245), np.float32([214, 184, 146]), np.float32([150, 118, 82]), (27, 26, 23), (94, 90, 80)
XANH, DO = np.float32([70, 128, 196]), np.float32([222, 62, 40])
TEN = {"chuot": "Chuột máy tính", "cuon_bang": "Cuộn băng keo", "nem": "Khối nêm", "tai_nghe": "Tai nghe (cảnh khó)", "coc_quai": "Cốc có quai (cảnh khó)", "chu_L": "Khối chữ L",
       "pin_nam": "Pin nằm", "non": "Nón cụt", "hop_thap": "Hộp thấp", "lon": "Lon nước", "nap_chai": "Nắp chai", "dien_thoai": "Điện thoại", "bi": "Viên bi"}
phong = lambda co, dam=False: ImageFont.truetype(f"/usr/share/fonts/truetype/dejavu/DejaVuSans{'-Bold' if dam else ''}.ttf", co)  # noqa: E731


class Nhin:
    """Mắt ảo đứng chếch bên phải tấm gỗ, nhìn song song vào tâm vật."""

    def __init__(self, tam, tam_nhin, V, goc=52., cao=33.):
        a, b = np.radians(goc), np.radians(cao)
        self.d = -np.array([np.sin(a) * np.cos(b), -np.cos(a) * np.cos(b), np.sin(b)])      # hướng nhìn, từ mắt vào vật
        self.r = np.array([np.cos(a), np.sin(a), 0.])
        self.u = np.cross(self.r, self.d)
        self.V, s = V, RONG * THUA / tam_nhin
        i, j = np.meshgrid(np.arange(RONG * THUA) + .5 - RONG * THUA / 2, np.arange(CAO * THUA) + .5 - CAO * THUA / 2)
        self.p = (np.asarray(tam) + i[..., None] * self.r / s - j[..., None] * self.u / s - 40 * self.d).reshape(-1, 3)
        self.den = np.array([-.55, -.5, 1.1]) / np.linalg.norm([-.55, -.5, 1.1])            # hướng tới ngọn đèn

    def o(self, q):
        """Toạ độ tấm gỗ -> chỉ số (z, y, x) trong khối ô nhỏ."""
        return np.stack([q[..., 2] / k3.BUOC - .5, (q[..., 1] - self.V.y0) / k3.BUOC - .5, (q[..., 0] - self.V.x0) / k3.BUOC - .5])

    def cham(self, f, p, d, xa=80.):
        """Tia nào chạm khối f ở đâu: (chỉ số các tia chạm, khoảng cách)."""
        co = np.array([self.V.nx, self.V.ny, self.V.nz]) * k3.BUOC
        a = (np.array([self.V.x0, self.V.y0, 0.]) - p) / d
        b = a + co / d
        vao, ra = np.maximum(np.minimum(a, b).max(1), 0), np.minimum(np.maximum(a, b).min(1), xa)
        con, t, kq = np.flatnonzero(vao < ra), None, np.full(len(p), np.inf)
        t = vao[con].copy()
        buoc = .5 * k3.BUOC
        g = np.pad(f, 1)
        while len(con):
            i = np.clip(np.round(self.o(p[con] + t[:, None] * d)).astype(int) + 1, 0, np.array(g.shape)[:, None] - 1)
            tr = g[i[0], i[1], i[2]] > .5
            kq[con[tr]] = t[tr]
            t = t + buoc
            giu = ~tr & (t < ra[con])
            con, t = con[giu], t[giu]
        c = np.flatnonzero(np.isfinite(kq))
        lo, hi = kq[c] - buoc, kq[c] + buoc
        for _ in range(6):                                                                  # tìm sát mặt khối cho đường nét mịn
            m = (lo + hi) / 2
            tr = map_coordinates(f, self.o(p[c] + m[:, None] * d), order=1) > .5
            hi, lo = np.where(tr, m, hi), np.where(tr, lo, m)
        return c, hi

    def ve(self, v, that=None):
        """(ảnh, chỗ nào là vật). that: khối thật, để tô đỏ chỗ lố."""
        n, V = len(self.p), self.V
        f = gaussian_filter(v.astype(np.float32), .8)
        f = f / max(f.max(), 1e-6) if v.any() and f.max() < .7 else f                       # vật mỏng một, hai ô nhỏ bị làm nhoè mất
        anh = np.tile(np.float32(NEN), (n, 1))
        # mặt gỗ và đường kẻ
        t = -self.p[:, 2] / self.d[2]
        q = self.p + t[:, None] * self.d
        go = (q[:, 0] > -1) & (q[:, 0] < ss.cot + 1) & (q[:, 1] > -1) & (q[:, 1] < ss.hang + 1)
        luoi = (q[:, 0] > -.03) & (q[:, 0] < ss.cot + .03) & (q[:, 1] > -.03) & (q[:, 1] < ss.hang + .03)
        ke = luoi & ((np.abs(q[:, 0] - np.round(q[:, 0])) < .035) | (np.abs(q[:, 1] - np.round(q[:, 1])) < .035))
        anh[go], anh[ke] = GO, KE
        la = np.zeros(n, bool)
        if v.any():
            g = np.flatnonzero(go)
            bong, _ = self.cham(f, q[g] + [0, 0, .02], self.den)
            anh[g[bong]] *= .62
            c, s = self.cham(f, self.p, self.d)
            x = self.p[c] + s[:, None] * self.d
            o = self.o(x)
            if that is None:
                mau = np.tile(XANH, (len(c), 1))
            else:
                lo = map_coordinates(distance_transform_edt(~that).astype(np.float32) * k3.BUOC, o, order=1, mode="nearest")
                k = np.clip((lo - .1) / .2, 0, 1)[:, None]
                mau = XANH * (1 - k) + DO * k
            h = gaussian_filter(v.astype(np.float32), 1.4)
            phap = -np.stack([map_coordinates(a, o, order=1, mode="nearest") for a in np.gradient(h)[::-1]], -1)
            phap /= np.maximum(np.linalg.norm(phap, axis=1, keepdims=True), 1e-6)
            sang = .5 + .55 * np.clip(phap @ self.den, 0, 1) + .12 * np.clip(phap @ -self.d, 0, 1)
            anh[c], la[c] = np.clip(mau * sang[:, None], 0, 255), True
        a = anh.reshape(CAO * THUA, RONG * THUA, 3)
        return cv2.resize(a, (RONG, CAO), interpolation=cv2.INTER_AREA).astype(np.uint8), la.reshape(CAO * THUA, RONG * THUA).astype(np.uint8)


def mot_canh(i):
    a, _, so, ds, mo_ta = bo_de.mo(i)
    g, m0 = k3.Goc(ss.H, ss.K), so > 0
    V = k3.Vung(g, m0)
    dap = ss.that(V, ds, 1)
    m, zc, tho, yuv = ss.do_cao_va_mat_na(np.load(f"tam/do_sau/{i:03d}.npy"), a, so)
    zd = np.where(m == 1, zc, 0).astype(np.float32)
    dung = {t[0]: f(V=V, g=g, m=m == 1, zd=zd, anh=a, nhan=m, so=1) for t, f in ss.CACH.items() if t[0] in "1E"}
    nhan, hinh = loi.dung(yuv, ss.H, ss.K, tho, zc)
    d = np.bincount(nhan[m0], minlength=2)
    d[0] = 0
    dung["C"] = loi.dac_hinh(hinh[int(d.argmax()) - 1], V)
    rng = np.random.default_rng(i)
    cac = [(h, *ng.nhin(h, ds, 1, rng)) for h in (ss.H, ng.xoay_go(90))]
    assert all(not (c[1][0].any() or c[1][-1].any() or c[1][:, 0].any() or c[1][:, -1].any()) for c in cac), f"cảnh {i}: xoay 90° thì vật ra ngoài hình"
    dung["X"] = loi.dac_hinh(loi.hinh([loi.goc(h, ss.K, mm, 1, z) for h, mm, z in cac]), V)
    z, y, x = np.nonzero(dap)
    tam = [V.x0 + (x.mean() + .5) * k3.BUOC, V.y0 + (y.mean() + .5) * k3.BUOC, (z.max() + 1) * k3.BUOC * .4]
    ban = max(np.ptp(x), np.ptp(y), np.ptp(z) * 1.1) * k3.BUOC
    nhin = Nhin(tam, max(ban * 2.1, 4.5), V)
    anh_that, la = nhin.ve(dap)
    vien = cv2.findContours(la, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)[0]
    o = []
    for k in "1ECX":
        b = nhin.ve(dung[k], dap)[0]
        cv2.polylines(b, [np.round(c.astype(np.float32) / THUA * 16).astype(np.int32) for c in vien], True, CHU, 1, cv2.LINE_AA, 4)
        o.append((b, k3.cham(V, dung[k], dap)["iou3"]))
    # ảnh camera: cắt quanh vật, che mọi thứ ngoài tấm gỗ
    ys, xs = np.nonzero(m0)
    r = max(np.ptp(xs), np.ptp(ys) * RONG / CAO, 90) * .8
    cx, cy = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2
    r = min(r, a.shape[1] / 2 - 1, (a.shape[0] / 2 - 1) * RONG / CAO)
    cx, cy = np.clip(cx, r, a.shape[1] - r), np.clip(cy, r * CAO / RONG, a.shape[0] - r * CAO / RONG)
    M = np.float32([[RONG / 2 / r, 0, RONG / 2 - cx * RONG / 2 / r], [0, RONG / 2 / r, CAO / 2 - cy * RONG / 2 / r]])
    chup = cv2.warpAffine(che(a, ss.H, ss.cot, ss.hang, m0), M, (RONG, CAO), flags=cv2.INTER_CUBIC)[..., ::-1]
    print(i, mo_ta[0]["ten"], [round(float(x[1]), 2) for x in o], flush=True)
    return TEN.get(mo_ta[0]["ten"], mo_ta[0]["ten"]), chup, o, anh_that


if __name__ == "__main__":
    hang, le, dau, chan = [mot_canh(i) for i in CANH], 14, 92, 46
    cot = ["Camera thấy", "Bản 2D kéo lên", "Độ cao từ mạng", "ĐANG DÙNG", "Thêm xoay gỗ 90°", "Khối thật"]
    phu = ["", "cột mốc 1", "dáng tự do tốt nhất", "một góc, ghép khối", "hai góc, ghép khối", ""]
    W, Hh = len(cot) * (RONG + le) + le, dau + len(hang) * (CAO + chan + le)
    A = Image.new("RGB", (W, Hh), NEN)
    v = ImageDraw.Draw(A)
    x = lambda c: le + c * (RONG + le)  # noqa: E731
    v.rounded_rectangle((x(3) - 7, 6, x(3) + RONG + 7, Hh - 8), 14, fill=(217, 119, 87))
    for c, (t, p) in enumerate(zip(cot, phu)):
        v.text((x(c) + RONG / 2, 34), t, CHU, phong(25, True), anchor="mm")
        v.text((x(c) + RONG / 2, 68), p, CHU if c == 3 else PHU, phong(19), anchor="mm")
    for r, (ten, chup, o, that) in enumerate(hang):
        y = dau + r * (CAO + chan + le)
        for c, b in enumerate([chup] + [b for b, _ in o] + [that]):
            A.paste(Image.fromarray(b), (x(c), y))
            chu = ten if c == 0 else f"trùng {100 * o[c - 1][1]:.0f}%" if c < 5 else "100%"
            v.text((x(c) + RONG / 2, y + CAO + chan / 2), chu, CHU, phong(21, c > 0), anchor="mm")
    A.save(mp.GOC / "docs" / "anh" / "so_cach_3d.jpg", quality=90)
    print(A.size)
