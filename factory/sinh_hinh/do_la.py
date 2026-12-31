"""Đồ lạ trên bàn, không gắn nhãn: đồ văn phòng, dụng cụ, và những thứ cố ý giống ba vật đích (que, bút khác, hộp trắng bo tròn, gá xám).

Mỗi hàm trả về (mảnh lưới, khối va chạm) trong hệ riêng của món đồ: đáy ở z = 0, tâm ở gốc, mm. Khối va chạm theo kiểu của vat_ly.San.
"""
import cv2
import numpy as np

import hinh as h
import van
from vat_dich import lin
from ve import KIM_LOAI, TRONG, vat_lieu

I3 = np.eye(3)
DUNG = h.quay(0, 90, 0)                                          # đưa trục X thành trục đứng (-Z)


def mau_do(g, dam=.75):
    """Màu nhựa, vải hay gặp: đen, trắng, xám nhiều hơn màu tươi."""
    k = g.random()
    if k < .30:
        c = np.full(3, g.uniform(.08, .30)) + g.uniform(-.02, .02, 3)
    elif k < .48:
        c = np.full(3, g.uniform(.78, .95)) + g.uniform(-.03, .03, 3)
    elif k < .62:
        c = np.full(3, g.uniform(.35, .7)) + g.uniform(-.03, .03, 3)
    else:
        hsv = np.uint8([[[g.uniform(0, 180), g.uniform(70, 255 * dam + 30), g.uniform(80, 235)]]])
        c = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)[0, 0] / 255
    return lin(np.clip(c, .02, .97))


def nhua(g, mau=None, **k):
    return vat_lieu(mau_do(g) if mau is None else mau, nham=k.pop("nham", g.uniform(.12, .6)), bong=k.pop("bong", g.uniform(.6, 1.3)), **k)


def thep(g):
    return vat_lieu(np.full(3, g.uniform(.45, .8)) * (1 + g.uniform(-.04, .04, 3)), KIM_LOAI, nham=g.uniform(.12, .45))


def _nam(m):
    """Khối tròn xoay quanh X nằm trên bàn: nâng lên cho chạm bàn."""
    z = min(q.V[..., 2].min() for q in m)
    return [q.dat(t=(0, 0, -z)) for q in m], -z


# ---------------- thứ giống bút ----------------
def but_khac(g):
    """Bút bi, bút dạ, bút chì, đũa, que, tua vít: dài và tròn như bút đích nhưng màu, cỡ, đầu khác hẳn."""
    k = g.choice(["bi", "da", "chi", "que", "tua_vit", "kim_loai"], p=[.24, .18, .2, .16, .14, .08])
    if k == "chi":
        L, r = g.uniform(90, 178), g.uniform(3.4, 4)
        c = lin([(.95, .72, .12), (.1, .3, .2), (.75, .12, .1), (.1, .2, .5), (.9, .9, .88), (.15, .15, .15)][int(g.integers(6))])
        a = np.arange(6) * np.pi / 3
        m = [h.dun(np.c_[r * np.cos(a), r * np.sin(a)], L - 22, nhua(g, c, nham=.3)).dat(h.quay(0, 90, 0), (0, 0, 0)),
             h.tien([L - 22, L - 5], [r * .97, 1.1], 12, vat_lieu(lin([.86, .68, .46]), nham=.6)), h.tien([L - 5, L], [1.1, .2], 10, vat_lieu((.03, .03, .03), nham=.4))]
        if g.random() < .7:
            m += [h.tien([-9, 0], [r, r], 14, thep(g)), h.tien([-17, -16, -9], [0, r * .95, r * .95], 14, vat_lieu(lin([.9, .5, .5]), nham=.7))]
        r_, x0, x1 = r, -17, L
    elif k == "que":
        L, r = g.uniform(70, 230), g.uniform(1.6, 6)
        c = lin(np.array([.83, .68, .47]) * g.uniform(.6, 1.1)) if g.random() < .6 else mau_do(g)
        m = [h.ong(np.c_[np.linspace(0, L, 6), np.zeros((6, 2))], np.linspace(r, r * g.uniform(.5, 1), 6), 14, vat_lieu(c, nham=g.uniform(.3, .7), bong=g.uniform(.2, 1)))]
        r_, x0, x1 = r, 0, L
    elif k == "tua_vit":
        c, r, L = mau_do(g, 1), g.uniform(8, 15), g.uniform(60, 105)
        l2, r2 = g.uniform(50, 130), g.uniform(1.6, 3.4)
        q = np.linspace(0, 1, 16)
        R = r * (.62 + .38 * np.sin(np.clip(q * 1.25 + .1, 0, 1) * np.pi) ** .5 + .10 * np.sin(q * np.pi * 3))
        vl = vat_lieu(c, nham=.25, bong=1.2)
        m = [h.tien(np.r_[0, q * L, L], np.r_[0, R, 0], 22, vl, 60), h.tien([L, L + l2, L + l2 + 5], [r2, r2, r2 * .35], 14, thep(g))]
        if g.random() < .6:
            m.append(h.tien([L * .12, L * .12, L * .3, L * .3], [0, R.max() * 1.03, R.max() * 1.03, 0], 22, nhua(g)))
        r_, x0, x1 = R.max(), 0, L
    else:
        L = g.uniform(115, 150)
        r = {"bi": g.uniform(3.6, 5.2), "da": g.uniform(7, 10), "kim_loai": g.uniform(3.5, 5.5)}[k]
        while True:                                              # tránh thân đen cỡ như bút đích
            c = mau_do(g, 1)
            if c.max() > .06 or k == "da":
                break
        vl = thep(g) if k == "kim_loai" else nhua(g, c, nham=g.uniform(.1, .4))
        c2 = nhua(g, c if g.random() < .5 else None, nham=.3)
        dau = g.uniform(.2, .45) * L
        m = [h.tien([0, 0, dau], [0, r * 1.06, r * 1.06], 24, c2), h.tien([dau, L * .88, L * .97, L * .97], [r, r, r * .45, 0], 24, vl)]
        if k != "da":
            m += [h.tien([L * .97, L], [r * .4, .4], 12, thep(g)), h.tien([-g.uniform(4, 9), 0], [r * .5, r * .5], 14, c2)]
        elif g.random() < .5:                                    # bút dạ còn nắp: hai đầu tù
            m += [h.tien([L * .9, L * .9, L * 1.03, L * 1.03], [0, r * 1.05, r * .95, 0], 24, c2)]
        if g.random() < .7:                                      # kẹp cài
            m.append(h.hop(dau * .8, 2.6, 1.3, .3, 1, c2).dat(t=(dau * .45, 0, r * 1.06 + .6)).dat(h.quay(g.uniform(-100, 100))))
        r_, x0, x1 = r * 1.06, 0, L * .97
    m = [q.dat(t=(-(x0 + x1) / 2, 0, 0)) for q in m]
    m, z = _nam(m)
    return m, [("nang", (r_, max((x1 - x0) / 2 - r_, 1)), (0, 0, z), I3)]


# ---------------- thứ giống hộp tai nghe ----------------
def hop_trang(g):
    """Củ sạc, hộp nhỏ bo tròn, chuột: trắng, ngà, xám, đen."""
    k = g.random()
    c = lin(np.full(3, g.uniform(.82, .96)) + g.uniform([-.0, -.02, -.10], [.0, .01, .03])) if g.random() < .7 else mau_do(g)
    vl = nhua(g, c, nham=g.uniform(.15, .5))
    if k < .4:                                                   # củ sạc
        d = np.array([g.uniform(38, 62), g.uniform(28, 48), g.uniform(24, 30)])
        m = [h.hop(*d, g.uniform(1.5, 6), 3, vl)]
        x = d[0] / 2
        if g.random() < .7:
            t = thep(g)
            m += [h.hop(16, 1.6 if g.random() < .5 else 4, 6 if g.random() < .5 else 4, .4, 1, t).dat(t=(x + 7.5, s, d[2] / 2 - 3)) for s in (-6.5, 6.5)]
        m += [h.hop(.4, 9, 4, 0, 1, vat_lieu((.02, .02, .02), nham=.4)).dat(t=(-x, 0, d[2] / 2 - 2))]
        return m, [("hop", d / 2, (0, 0, d[2] / 2), I3)]
    if k < .7:                                                   # hộp nhựa hai nửa, cạnh sắc hơn hộp tai nghe
        d = np.array([g.uniform(30, 95), g.uniform(24, 70), g.uniform(10, 45)])
        r = g.uniform(.5, 4)
        z = d[2] * g.uniform(.55, .85)
        m = [h.hop(d[0], d[1], z - .25, r, 2, vl), h.hop(d[0], d[1], d[2] - z - .25, min(r, (d[2] - z) / 2.2), 2, vl if g.random() < .7 else nhua(g)).dat(t=(0, 0, z + .25)), h.hop(d[0] - 1.5, d[1] - 1.5, d[2] - 1, 0, 1, vl).dat(t=(0, 0, .5))]
        return m, [("hop", d / 2, (0, 0, d[2] / 2), I3)]
    a, b, c_ = g.uniform(27, 33), g.uniform(48, 60), g.uniform(16, 21)     # chuột
    q = h.cau((0, 0, 0), 1, 28, vl)
    V = q.V * [b, a, 1]
    z = q.V[..., 2]
    V[..., 2] = np.where(z > 0, z * c_ * 1.9, z * 6) + 6
    N = q.N / [b, a, c_ * 1.9]
    N /= np.linalg.norm(N, axis=2, keepdims=True)
    m = [h.Manh(V, N, q.UV, vl), h.hop(14, 5, 5, 2.2, 2, nhua(g, lin([.12, .12, .12]))).dat(t=(b * .52, 0, 6 + c_ * 1.45))]
    return m, [("hop", (b * .85, a * .85, c_), (0, 0, c_), I3)]


# ---------------- thứ giống camera_mount ----------------
def ga_xam(g):
    """Gá, ke góc, nẹp máng, tấm có gờ: nhựa in hoặc kim loại xám, dáng khác mount."""
    c = np.full(3, g.uniform(.05, .35)) * (1 + g.uniform(-.06, .06, 3))
    vl = nhua(g, c, nham=g.uniform(.3, .6)) if g.random() < .75 else thep(g)
    if g.random() < .25:
        vl = nhua(g)
    k = int(g.integers(4))
    L, W, t = g.uniform(30, 105), g.uniform(18, 45), g.uniform(1.6, 5)
    if k == 0:                                                   # ke góc chữ L
        H = g.uniform(15, 50)
        m, cc = [h.hop(L, W, t, .4, 1, vl), h.hop(L, t, H, .4, 1, vl).dat(t=(0, W / 2 - t / 2, 0))], [("hop", (L / 2, W / 2, t / 2), (0, 0, t / 2), I3), ("hop", (L / 2, t / 2, H / 2), (0, W / 2 - t / 2, H / 2), I3)]
    elif k == 1:                                                 # máng chữ U
        H = g.uniform(8, 26)
        m = [h.hop(L, W, t, .4, 1, vl)] + [h.hop(L, t, H, .4, 1, vl).dat(t=(0, s * (W - t) / 2, 0)) for s in (-1, 1)]
        cc = [("hop", (L / 2, W / 2, t / 2), (0, 0, t / 2), I3)] + [("hop", (L / 2, t / 2, H / 2), (0, s * (W - t) / 2, H / 2), I3) for s in (-1, 1)]
    elif k == 2:                                                 # tấm có trụ và lỗ
        m, cc = [h.hop(L, W, t, .4, 1, vl)], [("hop", (L / 2, W / 2, t / 2), (0, 0, t / 2), I3)]
        for sx in (-1, 1):
            for sy in (-1, 1):
                H, r = g.uniform(4, 14), g.uniform(2, 4)
                p = (sx * (L / 2 - 6), sy * (W / 2 - 6), t)
                m += [h.tien([0, H, H], [r, r, 0], 16, vl).dat(h.quay(0, -90, 0), p), h.tien([0, .1], [r * .5, 0], 12, vat_lieu((.01, .01, .01))).dat(h.quay(0, -90, 0), (p[0], p[1], t + H))]
                cc.append(("tru", (r, H / 2), (p[0], p[1], t + H / 2), h.quay(0, -90, 0)))
    else:                                                        # khối có rãnh
        H = g.uniform(12, 35)
        m, cc = [], []
        n = int(g.integers(2, 5))
        for i in range(n):
            x = (i - (n - 1) / 2) * L / n
            hh = H if i % 2 == 0 else H * g.uniform(.3, .6)
            m.append(h.hop(L / n * 1.001, W, hh, .3, 1, vl).dat(t=(x, 0, 0))); cc.append(("hop", (L / n / 2, W / 2, hh / 2), (x, 0, hh / 2), I3))
    return m, cc


# ---------------- đồ văn phòng, dụng cụ ----------------
def ban_phim(g):
    n, hg, p = int(g.choice([12, 15, 17])), int(g.choice([4, 5, 6])), 19.05
    W, D, cao = n * p + 9, hg * p + 9, g.uniform(7, 17)
    toi = g.random() < .75
    c = g.uniform(.006, .04) if toi else g.uniform(.55, .8)
    than = h.hop(W, D, cao, 3, 2, nhua(g, np.full(3, c), nham=.5))
    s, dz = g.uniform(15, 16.6), g.uniform(3.5, 9)
    a = s / 2
    q = h.dun(np.array([(-a, -a), (a, -a), (a, a), (-a, a)]), dz, vat=g.uniform(.6, 2))
    tren = q.N[:, 0, 2] > .9
    x, y = np.meshgrid(np.arange(n), np.arange(hg), indexing="ij")
    x, y = x.ravel(), y.ravel()
    o = np.c_[(x - (n - 1) / 2) * p, ((hg - 1) / 2 - y) * p, np.full(len(x), cao - .5)]
    V = (q.V[None] + o[:, None, None]).reshape(-1, 3, 3)
    uv = np.where(tren[:, None, None], np.stack([q.UV[..., 0], 1 - q.UV[..., 1]], -1), .04)
    UV = ((uv[None] + np.c_[x % 16, y % 6][:, None, None]) / [16, 6]).reshape(-1, 3, 2)
    vp = van.phim(g)
    if not toi:
        vp = 255 - vp
    m = [than, h.Manh(V, np.tile(q.N, (len(x), 1, 1)), UV, vat_lieu((1, 1, 1), nham=g.uniform(.3, .6), van=(vp, False)))]
    H = cao + dz - .5
    return m, [("hop", (W / 2, D / 2, H / 2), (0, 0, H / 2), I3)]


def dien_thoai(g):
    a, b, t = g.uniform(138, 164), g.uniform(66, 78), g.uniform(7.4, 11)
    than = h.hop(a, b, t, g.uniform(1.5, t / 2), 3, nhua(g, nham=.2))
    m = [than]
    if g.random() < .7:                                          # ngửa màn hình
        k = g.random()
        if k < .7:
            vl = vat_lieu((.012, .012, .014), nham=.04, bong=1.2)
        else:
            vl = vat_lieu((.8, .8, .8), nham=.05, bong=1.1, van=(van.chu(g, 480, 240, 3.2, nen=g.uniform(10, 245, 3), muc=g.uniform(10, 245, 3)), False))
        m.append(h.tam(a - 5, b - 5, t + .05, vl))
    else:
        m.append(h.hop(24, 24, 1.8, .8, 1, vat_lieu((.02, .02, .02), nham=.1)).dat(t=(a / 2 - 20, b / 2 - 19, t - .1)))
    return m, [("hop", (a / 2, b / 2, t / 2), (0, 0, t / 2), I3)]


def hop_giay(g):
    """Hộp các-tông, hộp giấy màu, sách, sổ."""
    k = g.random()
    if k < .5:
        d = np.array([g.uniform(60, 240), g.uniform(45, 170), g.uniform(18, 120)])
        vl = vat_lieu((1, 1, 1), nham=.8, bong=.25, van=van.bia(g, 420, 420, 3.0))
        m = [h.uv_hop(h.hop(*d, .8, 1, vl), 140, g.uniform(0, 1, 2))]
    elif k < .75:
        d = np.array([g.uniform(40, 160), g.uniform(30, 110), g.uniform(12, 70)])
        c = van.chu(g, 420, 420, 3.0, nen=g.uniform(30, 250, 3), muc=g.uniform(0, 255, 3), cao=g.uniform(3, 8))
        m = [h.uv_hop(h.hop(*d, .5, 1, vat_lieu((1, 1, 1), nham=g.uniform(.15, .5), van=c)), 140, g.uniform(0, 1, 2))]
    else:                                                        # sách, sổ
        d = np.array([g.uniform(140, 215), g.uniform(100, 155), g.uniform(5, 28)])
        m = [h.hop(d[0], d[1], d[2], .3, 1, nhua(g, nham=.4)), h.hop(d[0] - 2, d[1] - 2, d[2] - 2.5, 0, 1, vat_lieu((.75, .74, .7), nham=.8)).dat(t=(1.6, 0, 1.2))]
    return m, [("hop", d / 2, (0, 0, d[2] / 2), I3)]


def day_cap(g, dai=None, z0=0.0):
    """Dây cáp bò trên bàn, có đầu cắm. Hệ riêng bắt đầu ở gốc, chạy theo +X."""
    r = g.uniform(1.1, 3.4)
    n = int(g.integers(24, 46))
    a = np.cumsum(cv2.GaussianBlur(g.normal(0, 1, (n, 1)).astype(np.float32), (1, 0), .01, sigmaY=2.2)[:, 0]) * g.uniform(.15, .75)
    b = g.uniform(8, 13)
    P = np.r_[[[0, 0]], np.cumsum(np.c_[np.cos(a), np.sin(a)] * b, 0)]
    P -= P[len(P) // 2]
    z = np.full(len(P), r + z0)
    if g.random() < .3:                                          # có chỗ vồng lên
        i = g.uniform(0, len(P))
        z += g.uniform(3, 26) * np.exp(-((np.arange(len(P)) - i) / g.uniform(2, 4)) ** 2)
    Q = np.c_[P, z]
    # uốn mượt
    t = np.linspace(0, len(Q) - 1, len(Q) * 2)
    Q = np.stack([np.interp(t, np.arange(len(Q)), Q[:, i]) for i in range(3)], 1)
    Q = np.pad(Q, ((2, 2), (0, 0)), "edge")
    Q = sum(Q[i:len(Q) - 4 + i] * w for i, w in enumerate((.1, .22, .36, .22, .1)))
    vl = nhua(g, np.full(3, g.uniform(.004, .03)) if g.random() < .6 else None, nham=g.uniform(.25, .6))
    m = [h.ong(Q, r, 10, vl)]
    cc = []
    for i in range(0, len(Q) - 3, 3):
        d = Q[i + 3] - Q[i]
        cc.append(("nang", (r, np.linalg.norm(d) / 2), (Q[i] + Q[i + 3]) / 2, h.huong_toi(d)))
    if g.random() < .75:                                         # đầu cắm
        d = Q[0] - Q[3]; d[2] = 0
        R = h.huong_toi(d)
        w, l, t = g.uniform(8, 17), g.uniform(15, 32), g.uniform(4.5, 9)
        z = max(Q[0, 2] - t / 2, 0)
        p = np.array([Q[0, 0], Q[0, 1], z])
        m += [h.hop(l, w, t, 1.4, 2, vl).dat(R, p + R[:, 0] * l / 2), h.hop(12, w * .72, t * .55, .3, 1, thep(g)).dat(R, p + R[:, 0] * (l + 5.5) + [0, 0, t * .22])]
        cc.append(("hop", (l / 2 + 6, w / 2, t / 2), p + R[:, 0] * (l / 2 + 6) + [0, 0, t / 2], R))
    return m, cc


def kim(g):
    """Kìm: hai cán bọc nhựa, hàm thép."""
    vl, t = nhua(g, mau_do(g, 1), nham=.35), thep(g)
    k, mo = g.uniform(.8, 1.15), g.uniform(.6, 1.6)
    m, cc = [], []
    for s in (-1, 1):
        P = np.array([[-95, s * 17 * mo, 7], [-70, s * 21 * mo, 7], [-40, s * 15 * mo, 7], [-14, s * 5, 7], [0, 0, 7]]) * [k, k, 1]
        q = np.linspace(0, 1, 14)
        P = np.stack([np.interp(q, np.linspace(0, 1, 5), P[:, i]) for i in range(3)], 1)
        m.append(h.ong(P, np.interp(q, [0, .1, .8, 1], [5.5, 6.5, 6, 4.5]), 12, vl))
        m.append(h.dun(np.array([(-12, s * 1), (-8, s * 9), (6, s * 9.5), (24, s * 7), (44, s * 2.8), (44, s * .25), (8, s * .25)]) * k, 8.5, t, .8).dat(t=(0, 0, 2.6)))
        for i in range(0, 12, 4):
            d = P[i + 3] - P[i] if i + 3 < len(P) else P[-1] - P[i]
            cc.append(("nang", (6, np.linalg.norm(d) / 2), P[i] + d / 2, h.huong_toi(d)))
    m.append(h.tien([0, 12, 12], [5.5 * k, 5.5 * k, 0], 20, t).dat(h.quay(0, -90, 0), (0, 0, 1.2)))
    cc.append(("hop", (28 * k, 8 * k, 5.5), (17 * k, 0, 5.8), I3))
    return m, cc


def keo(g):
    """Kéo."""
    vl, t = nhua(g, mau_do(g, 1), nham=.35), thep(g)
    k, mo = g.uniform(.8, 1.2), g.uniform(2, 16)
    m = []
    for s in (-1, 1):
        R = h.quay(0, 0, s * mo)
        a = np.linspace(0, 2 * np.pi, 20)
        m.append(h.ong(np.c_[-62 + 21 * np.cos(a), s * 11 + 12 * np.sin(a), np.full(20, 4.6)] * [k, k, 1], 3.6, 10, vl, False).dat(R))
        m.append(h.dun(np.array([(-44, s * 7), (-40, s * 1), (0, -s * 4), (70, -s * .4), (72, s * .2), (20, s * 5), (0, s * 5.5)]) * k, 1.6, t).dat(R, (0, 0, 3.0 + s * .9)))
    m.append(h.tien([0, 3, 3], [4, 4, 0], 16, t).dat(h.quay(0, -90, 0), (0, 0, 2.6)))
    return m, [("hop", (42 * k, 26 * k, 4), (-48 * k, 0, 4), I3), ("hop", (40 * k, 10 * k, 2.6), (34 * k, 0, 2.6), I3)]


def co_le(g):
    """Cờ lê, thước thép, lưỡi dao rọc."""
    k = g.random()
    if k < .5:
        L, r = g.uniform(70, 150), g.uniform(8, 14)
        a = np.linspace(np.pi * .8, -np.pi * .8, 16)
        dau = h.dun(np.r_[[(-L / 2 - r * .2, -r * .5), (-L / 2 - r * .2, r * .5)], np.c_[-L / 2 + r * np.cos(a), r * np.sin(a)]], 4.5, thep(g), .5)
        t = dau.vl
        m = [dau, h.dun(np.array([(-L / 2 + r * .7, -r * .45), (L / 2, -r * .4), (L / 2, r * .4), (-L / 2 + r * .7, r * .45)]), 3.4, t, .4).dat(t=(0, 0, .5)),
             h.tien([0, 4.5, 4.5, 0], [r * .85, r * .85, r * .5, r * .5], 24, t).dat(h.quay(0, -90, 0), (L / 2 + r * .4, 0, 0))]
        return m, [("hop", (L / 2 + r, r * .8, 2.2), (0, 0, 2.2), I3)]
    if k < .75:
        L, w = g.uniform(100, 210), g.uniform(14, 30)
        a = np.full((60, 600, 3), 1.0) * g.uniform(140, 235)
        for i in range(0, 600, 6):
            a[:(24 if i % 60 == 0 else 16 if i % 30 == 0 else 11), i:i + 2] = 25
        vl = vat_lieu((1, 1, 1), nham=.3, van=(a.astype(np.uint8), False)) if g.random() < .6 else thep(g)
        return [h.tam(L, w, 1.0, vl), h.hop(L, w, .95, 0, 1, thep(g))], [("hop", (L / 2, w / 2, .5), (0, 0, .5), I3)]
    c = nhua(g, mau_do(g, 1), nham=.3)                             # dao rọc giấy
    return [h.hop(98, 17, 11, 2.5, 2, c), h.hop(70, 7, 1.2, .3, 1, nhua(g)).dat(t=(6, 0, 10.6)), h.hop(24, 9, .7, 0, 1, thep(g)).dat(t=(58, 0, 5))], [("hop", (49, 8.5, 5.5), (0, 0, 5.5), I3)]


def tai_nghe(g):
    """Vài chiếc tai nghe không dây."""
    c = lin(np.array([.92, .88, .80]) * g.uniform(.9, 1.04)) if g.random() < .5 else mau_do(g)
    vl, m, cc = nhua(g, c, nham=.18), [], []
    for i in range(int(g.integers(1, 3))):
        R, p = h.quay(g.uniform(0, 360), g.uniform(-20, 20), g.uniform(0, 360)), np.array([i * g.uniform(24, 38), g.uniform(-8, 8), 0])
        q = [h.cau((0, 0, 0), (9.5, 8, 7.5), 18, vl), h.ong([(4, 0, -2), (14, 0, -6), (28, 0, -8)], (4.4, 3.6, 3.2), 12, vl), h.ong([(-5, 0, 3), (-9.5, 0, 6)], (4.2, 5.2), 12, vat_lieu((.03, .03, .03), nham=.6))]
        q = [a.dat(R) for a in q]
        z = min(a.V[..., 2].min() for a in q)
        m += [a.dat(t=p - [0, 0, z]) for a in q]
        cc.append(("nang", (6.5, 12), p + R @ [8, 0, -3] - [0, 0, z], R))
    return m, cc


def oc_vit(g):
    """Ốc, vít, đai ốc, đồng xu, ghim."""
    m, cc, t = [], [], thep(g)
    for i in range(int(g.integers(1, 7))):
        p, a = np.array([*g.normal(0, 17, 2), 0]), g.uniform(0, 360)
        k = g.random()
        if k < .55:
            r, L = g.uniform(1.2, 2.6), g.uniform(6, 24)
            x = np.linspace(0, L, int(L / 1.1))
            q = [h.tien(np.r_[-r * 1.3, -r * 1.3, 0, 0], np.r_[0, r * 1.75, r * 1.9, 0], 16, t), h.tien(x, r * (1 + .12 * (np.arange(len(x)) % 2)), 12, t)]
            q, z = _nam(q)
            m += [b.dat(h.quay(0, 0, a), p) for b in q]
            cc.append(("nang", (r, L / 2), p + h.quay(0, 0, a) @ [L / 2, 0, r * 1.5], h.quay(0, 0, a)))
        elif k < .8:
            r, H = g.uniform(8, 13), g.uniform(1.4, 2.2)
            m.append(h.tien([0, 0, H, H], [0, r, r, 0], 28, vat_lieu([(.75, .62, .3), (.6, .6, .62), (.7, .4, .25)][int(g.integers(3))], KIM_LOAI, nham=.35)).dat(h.quay(0, -90, 0), p))
            cc.append(("tru", (r, H / 2), p + [0, 0, H / 2], h.quay(0, -90, 0)))
        else:
            r, H = g.uniform(3, 7), g.uniform(2.4, 5)
            b = np.arange(6) * np.pi / 3
            m += [h.dun(np.c_[r * np.cos(b), r * np.sin(b)], H, t, .3).dat(h.quay(0, 0, a), p), h.tien([0, .05], [r * .52, 0], 16, vat_lieu((.01, .01, .01))).dat(h.quay(0, -90, 0), p + [0, 0, H])]
            cc.append(("tru", (r, H / 2), p + [0, 0, H / 2], h.quay(0, -90, 0)))
    return m, cc


def cau_dau(g):
    """Cầu đấu dây, công tắc nhỏ, giắc cắm."""
    c = lin([(.10, .62, .25), (.12, .35, .75), (.05, .05, .05), (.9, .55, .08)][int(g.choice(4, p=[.55, .15, .2, .1]))])
    n, vl = int(g.integers(2, 6)), nhua(g, c, nham=.3)
    d = (n * 5.0, g.uniform(7, 11), g.uniform(8, 13))
    m = [h.hop(*d, .4, 1, vl)]
    for i in range(n):
        x = (i - (n - 1) / 2) * 5
        m += [h.tien([0, .1], [1.7, 0], 12, thep(g)).dat(h.quay(0, -90, 0), (x, 1, d[2])), h.hop(2.8, .3, 3, 0, 1, vat_lieu((.01, .01, .01))).dat(t=(x, -d[1] / 2, 2))]
    if g.random() < .5:
        m.append(h.hop(d[0] * .9, d[1] * .9, 6, .5, 1, nhua(g, lin([.09, .09, .09]))).dat(t=(0, d[1] * .9, 0)))
    return m, [("hop", (d[0] / 2, d[1] / 2, d[2] / 2), (0, 0, d[2] / 2), I3)]


def mach_dien(g):
    a, b = g.uniform(35, 105), g.uniform(25, 75)
    c = lin([(.05, .35, .16), (.06, .15, .42), (.04, .04, .05), (.45, .06, .08), (.85, .85, .85)][int(g.choice(5, p=[.45, .2, .2, .1, .05]))])
    m = [h.hop(a, b, 1.6, 0, 1, nhua(g, c, nham=.3)).dat(t=(0, 0, 1.2))]
    den, tr = vat_lieu((.015, .015, .016), nham=.45), thep(g)
    for _ in range(int(g.integers(5, 20))):
        d = g.uniform([2, 2, .7], [17, 13, 4])
        if g.random() < .25:
            d = g.uniform([6, 5, 3], [16, 14, 13])
        p = g.uniform([-a / 2 + 8, -b / 2 + 6], [a / 2 - 8, b / 2 - 6])
        m.append(h.hop(*d, 0, 1, den if g.random() < .65 else tr if g.random() < .6 else nhua(g)).dat(h.quay(0, 0, 90 * int(g.integers(4))), (*p, 2.8)))
    return m, [("hop", (a / 2, b / 2, 3.5), (0, 0, 3.5), I3)]


def cuon_bang(g):
    """Cuộn băng dính nằm hoặc đứng."""
    r, w = g.uniform(20, 48), g.uniform(10, 26)
    r2 = r * g.uniform(.55, .85)
    m = [h.tien([0, 0, w, w, 0], [r2, r, r, r2, r2], 40, nhua(g, nham=.25)), h.tien([.2, w - .2], [r2 - .05, r2 - .05], 40, nhua(g, lin(np.array([.75, .6, .42]) * g.uniform(.7, 1.2)), nham=.7))]
    m[1] = h.Manh(m[1].V[:, ::-1], -m[1].N[:, ::-1], m[1].UV[:, ::-1], m[1].vl)
    if g.random() < .8:
        return [q.dat(h.quay(0, -90, 0)) for q in m], [("tru", (r, w / 2), (0, 0, w / 2), h.quay(0, -90, 0))]
    return [q.dat(t=(-w / 2, 0, r)) for q in m], [("tru", (r, w / 2), (0, 0, r), I3)]


def coc_lon(g):
    """Cốc, lon, chai, hũ: đồ đứng cao, thường ở phía xa."""
    k, r = g.random(), g.uniform(24, 42)
    if k < .45:
        H = g.uniform(65, 110)
        m = [h.tien([0, 0, H, H, 6, 6], [0, r * .92, r, r - 3.5, r * .92 - 3.5, 0], 40, nhua(g, nham=.15))]
        a = np.linspace(-1.35, 1.35, 12)
        m.append(h.ong(np.c_[H * .5 + H * .28 * np.sin(a), np.zeros(12), r * .93 + 20 * np.cos(a)], 4.6, 10, m[0].vl, False))
    elif k < .75:
        H, r = g.uniform(90, 150), g.uniform(26, 34)
        c = van.chu(g, 512, 256, 3, nen=g.uniform(20, 240, 3), muc=g.uniform(0, 255, 3), cao=8)
        m = [h.tien([4, H - 8], [r, r], 40, vat_lieu((1, 1, 1), nham=.2, bong=1.2, van=(c, True))), h.tien([0, 0, 4], [0, r * .8, r], 40, thep(g)), h.tien([H - 8, H, H - 2, H - 2], [r, r * .82, r * .76, 0], 40, thep(g))]
    else:
        H = g.uniform(35, 90)
        vl = vat_lieu(loai=TRONG, n=1.5, hut=np.array([.004, .002, .003]) * g.uniform(.5, 6)) if g.random() < .5 else nhua(g)
        m = [h.tien([0, 0, H * .8, H * .8], [0, r, r, 0], 40, vl), h.tien([H * .8, H * .8, H, H], [0, r * .9, r * .9, 0], 40, nhua(g))]
    z = max(q.V[..., 0].max() for q in m)
    return [q.dat(h.quay(0, -90, 0)) for q in m], [("tru", (r, z / 2), (0, 0, z / 2), h.quay(0, -90, 0))]


# ---------------- thứ dẹt ----------------
def to_giay(g):
    a, b = [(210, 297), (148, 210), (90, 55), (76, 76), (210, 100)][int(g.choice(5, p=[.35, .2, .15, .2, .1]))]
    m = 700 / max(a, b)
    mau = np.full(3, g.uniform(228, 250)) if a != 76 else np.array([(250, 235, 120), (250, 180, 200), (170, 220, 250), (190, 240, 160)][int(g.integers(4))], float)
    return [h.tam(a, b, 0, vat_lieu((1, 1, 1), nham=.6, bong=.6, van=(van.chu(g, int(a * m), int(b * m), m, nen=mau, cao=g.uniform(2.2, 4)), False)))], []


def nhan_ma(g):
    s = g.uniform(14, 34)
    return [h.tam(s, s, 0, vat_lieu((1, 1, 1), nham=.4, van=(van.ma_vuong(g), False)))], []


def _mat_cao(g, X, Y, cao):
    n = van.nhieu(g, *X.shape, X.shape[0] / g.uniform(3, 7), tang=3)
    return cao * np.clip(.5 + .3 * n, 0, 1.4)


def tui_bac(g, a=None, b=None, nen=None):
    """Túi chống tĩnh điện (màng bạc nhăn), túi ni lông, khăn, tờ giấy nhàu. nen(X, Y): độ cao tối thiểu để phủ lên vật có sẵn."""
    a, b = a or g.uniform(60, 130), b or g.uniform(50, 100)
    n = 64
    X, Y = np.meshgrid(np.linspace(-a / 2, a / 2, n), np.linspace(-b / 2, b / 2, int(n * b / a)), indexing="ij")
    k = g.random()
    Z = _mat_cao(g, X, Y, g.uniform(1.5, 6)) + .4
    e = np.minimum(np.minimum(a / 2 - abs(X), b / 2 - abs(Y)) / 9, 1)          # mép ép sát bàn
    Z = .3 + (Z - .3) * (.15 + .85 * e)
    if nen is not None:
        Z = np.maximum(Z, 0) * .5 + nen(X, Y)
    if k < .6:
        v = g.uniform(.38, .62)
        vl = vat_lieu((v, v * 1.01, v * 1.03), KIM_LOAI, nham=g.uniform(.10, .30), duc=g.uniform(.75, 1))
    elif k < .8:                                                 # khăn, giấy lau
        vl = vat_lieu((1, 1, 1), nham=.9, bong=.1, van=van.vai(g, 400, 400, 3))
    else:
        vl = vat_lieu(np.full(3, g.uniform(.6, .85)), nham=.6, bong=.5)
    if vl["duc"] < 1:
        vl["cho"] = 0                                            # màng gần đục: coi là che
    z = float(np.percentile(Z, 88))                              # vật khác đặt lên thì nằm trên các nếp cao
    return [h.mat_song(X, Y, Z, vl, (a / 130, b / 130))], [] if nen is not None else [("hop", (a * .47, b * .47, z / 2), (0, 0, z / 2), I3)]


# tên -> (hàm, trọng số thường, trọng số bàn bừa, có phải đồ dẹt, đồ to để phía xa)
KHO = dict(but_khac=(but_khac, .17, .20, 0, 0), hop_trang=(hop_trang, .11, .12, 0, 0), ga_xam=(ga_xam, .07, .10, 0, 0), ban_phim=(ban_phim, .05, .05, 0, 1), dien_thoai=(dien_thoai, .06, .04, 0, 0),
           hop_giay=(hop_giay, .07, .06, 0, 1), day_cap=(day_cap, .14, .15, 0, 0), kim=(kim, .04, .05, 0, 0), keo=(keo, .03, .04, 0, 0), co_le=(co_le, .03, .04, 0, 0), tai_nghe=(tai_nghe, .04, .03, 0, 0),
           oc_vit=(oc_vit, .05, .06, 0, 0), cau_dau=(cau_dau, .05, .04, 0, 0), mach_dien=(mach_dien, .04, .05, 0, 0), cuon_bang=(cuon_bang, .03, .04, 0, 0), coc_lon=(coc_lon, .04, .04, 0, 1),
           to_giay=(to_giay, .06, .05, 1, 0), nhan_ma=(nhan_ma, .04, .03, 1, 0), tui_bac=(tui_bac, .05, .04, 0, 0))
