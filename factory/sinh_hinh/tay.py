"""Bàn tay nặn từ các khúc tròn nối mềm (trường khoảng cách), và tay kẹp hai ngón của robot. Dùng để cầm vật hoặc che vật.

Hệ của tay: cổ tay ở gốc, ngón chỉ theo +X, mu bàn tay +Z, ngón cái +Y (tay phải; tay trái thì lật Y). Kho tay dựng một lần, cất ở tam/tay.npz.
Mỗi tay có hàm khoảng cách riêng (sdf) để kiểm tra không ăn vào vật.
"""
from pathlib import Path

import numpy as np

import hinh as h
import van
from vat_dich import lin
from ve import KHO, vat_lieu

TEP = KHO / "tay.npz"
SO = 72                                                           # số thế tay trong kho


def _khuc(P, a, b, r0, r1):
    d = b - a
    t = np.clip((P - a) @ d / max(d @ d, 1e-9), 0, 1)
    return np.linalg.norm(P - a - t[:, None] * d, axis=1) - (r0 + (r1 - r0) * t)


def _mem(a, b, k):
    """Hợp mềm hai trường."""
    q = np.maximum(k - np.abs(a - b), 0) / k
    return np.minimum(a, b) - q * q * k * .25


def sdf(khuc, P):
    """khuc (n, 9): a, b, r0, r1, nhóm (0: lòng bàn tay và cẳng tay, 1..5: các ngón)."""
    P = np.asarray(P, float)
    nhom = khuc[:, 8].astype(int)
    d = {}
    for q, n in zip(khuc, nhom):
        x = _khuc(P, q[:3], q[3:6], q[6], q[7])
        d[n] = x if n not in d else _mem(d[n], x, 12 if n == 0 else 4)
    ra = d[0]
    for n in range(1, 6):
        ra = np.minimum(ra, _mem(d[0], d[n], 9))
    return ra


GOC_NGON = np.array([[88, 25, 1], [92, 5, 3], [86, -15, 1], [76, -33, -4]], float)      # khớp bàn-ngón: trỏ, giữa, áp út, út
DAI = np.array([[44, 26, 21], [48, 30, 22], [44, 28, 22], [34, 21, 19]], float)
BK = np.array([[9.4, 8.6, 7.8, 6.6], [9.6, 8.8, 7.9, 6.7], [9.1, 8.3, 7.5, 6.4], [8.1, 7.2, 6.6, 5.6]])


def _ngon(i, gap, xoe=0.0):
    """Các khớp của ngón i khi gập các góc gap (độ); xoe: xoè ngang."""
    P, a = [GOC_NGON[i]], 0.0
    c, s = np.cos(np.radians(xoe)), np.sin(np.radians(xoe))
    for L, g in zip(DAI[i], gap):
        a += np.radians(g)
        P.append(P[-1] + L * np.array([np.cos(a) * c, np.cos(a) * s, -np.sin(a)]))
    return np.array(P), np.array([-np.sin(a) * c, -np.sin(a) * s, -np.cos(a)])      # khớp, và hướng lòng ngón ở đốt cuối


def _cai(T):
    """Ngón cái có tâm đốt cuối ở T: trả về các khớp, hoặc None nếu với không tới."""
    B = np.array([22, 22, -10.0])
    L1, L2 = 45.0, 47.0
    d = T - B
    D = np.linalg.norm(d)
    if not 30 < D < L1 + L2 - 2:
        return None
    d /= D
    e = np.array([-.35, 1, -.15]); e -= d * (e @ d); e /= np.linalg.norm(e)
    x = (L1 ** 2 - L2 ** 2 + D * D) / (2 * D)
    y = np.sqrt(max(L1 ** 2 - x * x, 0))
    M = B + d * x + e * y
    q = T - M
    u = q / np.linalg.norm(q)
    I = M + q * .62 + e * 2.5
    return np.array([B, M, I, T + u * 11])


def _the_tay(g, kieu, w):
    """Một thế tay: (khúc, tâm chỗ kẹp, trục kẹp, bề rộng kẹp, móng)."""
    for _ in range(200):
        xoe = np.array([g.uniform(0, 6), g.uniform(-2, 2), g.uniform(-6, 0), g.uniform(-13, -3)])
        if kieu == "kep":
            k = np.clip(1 - w / 70, .2, 1)
            tro = np.array([g.uniform(38, 60), g.uniform(38, 62), g.uniform(8, 28)]) * (.55 + .45 * k)
            hai = g.random() < .6                                # ngón giữa cùng kẹp
            con = g.choice(2)
            gap = [tro, tro + g.uniform(-3, 5, 3) if hai else None] + [None] * 2
            for i in range(4):
                if gap[i] is None:
                    gap[i] = np.array([g.uniform(48, 72), g.uniform(60, 95), g.uniform(25, 50)]) if con else np.array([g.uniform(12, 38), g.uniform(18, 46), g.uniform(6, 22)])
        elif kieu == "mo":
            gap = [np.array([g.uniform(-4, 22), g.uniform(4, 26), g.uniform(2, 14)]) for _ in range(4)]
            xoe *= g.uniform(.6, 2)
        elif kieu == "chi":
            gap = [np.array([g.uniform(5, 28), g.uniform(4, 24), g.uniform(2, 10)])] + [np.array([g.uniform(60, 78), g.uniform(78, 98), g.uniform(35, 55)]) for _ in range(3)]
        else:                                                    # nắm hờ
            gap = [np.array([g.uniform(45, 75), g.uniform(60, 95), g.uniform(20, 50)]) for _ in range(4)]
        P = [_ngon(i, gap[i], xoe[i]) for i in range(4)]
        J, n = P[0]
        if kieu == "kep":
            r = BK[0, 2] * .55 + BK[0, 3] * .45
            cho = J[2] + (J[3] - J[2]) * .6 + n * (r + w / 2)
            T = cho + n * (w / 2 + 8.4)
        else:
            cho = J[3] * .5 + P[1][0][3] * .5
            T = {"mo": np.array([g.uniform(70, 92), g.uniform(52, 72), g.uniform(-24, -8)]), "chi": np.array([g.uniform(66, 82), g.uniform(12, 26), g.uniform(-44, -34)]), "nam": np.array([g.uniform(70, 88), g.uniform(18, 34), g.uniform(-46, -36)])}[kieu]
        C = _cai(T)
        if C is None:
            continue
        K = [([-210, 11, 0], [-12, 13, -1], 31, 19, 0), ([-210, -11, 0], [-12, -11, -1], 31, 18, 0), ([-12, 13, -1], [82, 23, -4], 18, 13.5, 0), ([-12, 0, 0], [86, 4, -2], 17, 14.5, 0),
             ([-12, -8, 0], [80, -14, -3], 17, 13.5, 0), ([-12, -12, -1], [70, -30, -7], 16, 12, 0), ([8, 14, -9], C[0] * .45 + C[1] * .55, 15, 13, 0)]
        for i in range(4):
            Q = P[i][0]
            K += [(Q[j], Q[j + 1], BK[i, j], BK[i, j + 1], i + 1) for j in range(3)]
        K += [(C[0], C[1], 14, 11, 5), (C[1], C[2], 10.6, 9.6, 5), (C[2], C[3], 9.6, 7.4, 5)]
        khuc = np.array([[*a, *b, r0, r1, m] for a, b, r0, r1, m in K], float)
        # móng: đốt cuối của năm ngón, phía mu
        mong = []
        for i in range(4):
            Q, l = P[i]
            u = Q[3] - Q[2]; u /= np.linalg.norm(u)
            mong.append(np.r_[Q[3] - u * 3 - l * (BK[i, 3] * .80), u, -l, BK[i, 3]])
        u = C[3] - C[2]; u /= np.linalg.norm(u)
        l = (cho - T); l -= u * (l @ u); l /= max(np.linalg.norm(l), 1e-6)
        mong.append(np.r_[C[3] - u * 3 - l * 5.9, u, -l, 7.4])
        # ngón không được lún sâu vào nhau quá: đầu ngón cái so với các ngón khác
        if kieu == "kep":
            a = khuc.copy(); a = a[a[:, 8] != 5]
            if sdf(np.r_[a, khuc[-1:]], C[3][None])[0] < -30:
                continue
        return khuc, cho, n, w, np.array(mong)
    raise RuntimeError("không nặn được tay")


def chuan_bi():
    if TEP.exists() and TEP.stat().st_mtime > Path(__file__).stat().st_mtime:
        return
    KHO.mkdir(exist_ok=True)
    r, g = {}, np.random.default_rng(20261229)
    loai = [("kep", w) for w in (2, 3, 3, 5, 10, 10, 10, 10, 10, 10, 24, 24, 24, 24, 48, 48)] * 3 + [("mo", 0)] * 10 + [("chi", 0)] * 7 + [("nam", 0)] * 7
    for i, (kieu, w) in enumerate(loai[:SO]):
        khuc, cho, n, w, mong = _the_tay(g, kieu, w)
        co = np.r_[khuc[:, :3] - khuc[:, 6:7], khuc[:, 3:6] - khuc[:, 7:8], khuc[:, :3] + khuc[:, 6:7], khuc[:, 3:6] + khuc[:, 7:8]]
        V, F, N = h.da_tri(lambda P: sdf(khuc, P), np.maximum(co.min(0) - 4, [-190, -99, -99]), co.max(0) + 4, 3.1)
        r.update({f"{i}_khuc": khuc, f"{i}_cho": cho, f"{i}_n": n, f"{i}_w": w, f"{i}_V": V.astype(np.float32), f"{i}_F": F.astype(np.int32), f"{i}_N": N.astype(np.float32), f"{i}_mong": mong, f"{i}_kieu": kieu})
    r["so"] = min(SO, len(loai))
    np.savez(TEP.with_suffix(".moi.npz"), **r)
    TEP.with_suffix(".moi.npz").replace(TEP)


class Tay:
    """manh: mảnh lưới; sdf(P); cho: tâm chỗ kẹp; n: trục kẹp; w: bề rộng kẹp; toi: hướng từ cổ tay tới chỗ kẹp; than: các đoạn trục (để tránh camera và mặt bàn)."""

    def __init__(s, manh, sdf_, cho, n, w, than, ten):
        s.manh, s.sdf, s.cho, s.n, s.w, s.than, s.ten = manh, sdf_, np.asarray(cho, float), np.asarray(n, float), w, np.asarray(than, float), ten


DA = [(.93, .78, .67), (.88, .70, .57), (.83, .64, .50), (.76, .57, .43), (.66, .47, .34), (.52, .36, .26), (.38, .26, .19)]


class Kho:
    def __init__(s):
        chuan_bi()
        z = np.load(TEP)
        s.T = [{k: z[f"{i}_{k}"] for k in ("khuc", "cho", "n", "w", "V", "F", "N", "mong", "kieu")} for i in range(int(z["so"]))]

    def nguoi(s, g, w=None, kieu=("mo", "chi", "nam", "kep")):
        """Một bàn tay người. w: bề rộng cần kẹp (mm) hoặc None."""
        if w is None:
            L = [t for t in s.T if str(t["kieu"]) in kieu]
        else:
            L = [t for t in s.T if str(t["kieu"]) == "kep" and abs(float(t["w"]) - w) < 1.2]
        t = L[int(g.integers(len(L)))]
        lat = np.array([1, -1, 1.0]) if g.random() < .4 else np.ones(3)
        co = g.uniform(.88, 1.1) if w is None else 1.0
        doi = lat * co
        V, N = t["V"] * doi, t["N"] * lat
        F = t["F"] if lat[1] > 0 else t["F"][:, ::-1]
        gang = g.random() < .13
        if gang:
            c = lin([(.25, .45, .82), (.9, .9, .9), (.1, .1, .11), (.55, .75, .9), (.95, .6, .2)][int(g.integers(5))])
            vl = vat_lieu(c, nham=g.uniform(.3, .6), bong=.9)
        else:
            i = g.uniform(0, len(DA) - 1.01) if g.random() < .45 else g.uniform(.6, 3.6)
            c = lin(np.array(DA[int(i)]) * (1 - i % 1) + np.array(DA[int(i) + 1]) * (i % 1)) * g.uniform(.9, 1.1)
            a = 236 + van.nhieu(g, 128, 128, 26)[..., None] * [3, 6, 6] + van.nhieu(g, 128, 128, 5)[..., None] * [2, 4, 4]
            vl = vat_lieu(c / lin(.925), nham=g.uniform(.42, .6), bong=.75, van=np.clip(a, 0, 255).astype(np.uint8))
        m = [h.uv_hop(h.Manh(V[F], N[F], None, vl), 50.0)]
        if not gang:
            vm = vat_lieu(np.minimum(c * [1.12, 1.18, 1.2] + .03, .9), nham=.25, bong=1.0)
            for q in t["mong"]:
                u, d = q[3:6] * lat, q[6:9] * lat
                R = np.stack([u, np.cross(d, u), d], 1)
                m.append(h.cau((0, 0, 0), np.array([q[9] * .92, q[9] * .72, 2.0]) * co, 14, vm).dat(R, q[:3] * doi))
        # cẳng tay nối dài, thường có ống tay áo
        dai = -g.uniform(420, 620)
        m.append(h.ong(np.array([(-178, 0, 0), (-260, 0, 0), (dai, 0, 0)], float), (31, 36, 42), 26, vl))
        k = g.random()
        if k < .72:
            x0 = -g.uniform(18, 95) if g.random() < .8 else -g.uniform(95, 175)
            x = np.linspace(x0, dai, 34)
            r = np.interp(x, [-600, -100, -20], [54, 43, 37]) * (1 + .035 * np.sin(np.cumsum(g.uniform(.4, 1.9, 34))) + g.normal(0, .012, 34))
            ao = vat_lieu((1, 1, 1), nham=.95, bong=.1, van=van.vai(g, 320, 320, 2.2)) if g.random() < .45 else vat_lieu(lin(np.clip(g.uniform(.05, .9) + g.uniform(-.12, .12, 3), .03, .95)), nham=.95, bong=.1)
            o = h.ong(np.c_[x, np.zeros((34, 2))], r, 28, ao, False)
            o.UV = o.UV * [4, 2]
            m += [o, h.tien([x0, x0], [r[0], 28], 28, ao)]
        khuc = t["khuc"]
        return Tay(m, lambda P: sdf(khuc, np.asarray(P) / doi) * co, t["cho"] * doi, t["n"] * lat, float(t["w"]), [(-150, 0, 0), (dai, 0, 0)], ("gang" if gang else "tay") + "_" + str(t["kieu"]))

    @staticmethod
    def robot(g, w=None):
        """Tay kẹp hai ngón song song; hướng thò tới là +X, kẹp theo Y."""
        w = g.uniform(5, 60) if w is None else w
        c = [np.full(3, .02), np.full(3, .7), np.full(3, .25), np.array([.75, .32, .03]), np.array([.05, .12, .4])][int(g.choice(5, p=[.35, .25, .2, .1, .1]))]
        vl, vc, vd = vat_lieu(c, nham=.35), vat_lieu(np.full(3, g.uniform(.01, .5)), nham=.4), vat_lieu(np.full(3, g.uniform(.01, .06)), nham=.8, bong=.2)
        r, d, l = g.uniform(8, 20), g.uniform(6, 12), g.uniform(32, 62)
        nam = lambda dx, dy, dz, x, y, v, bo=1.0: h.hop(dx, dy, dz, bo, 1, v).dat(t=(x, y, -dz / 2))
        hop_, m = [], []

        def them(dx, dy, dz, x, y, v, bo=1.0):
            m.append(nam(dx, dy, dz, x, y, v, bo)); hop_.append((np.array([x, y, 0.]), np.array([dx, dy, dz]) / 2))
        for s in (-1, 1):
            them(l, d, r, -l / 2 + 7, s * (w / 2 + 2 + d / 2), vc)
            them(17, 2, r * .92, -1.5, s * (w / 2 + 1), vd, .3)
        B = max(w + 2 * d + 14, g.uniform(60, 95))
        them(g.uniform(28, 60), B, g.uniform(26, 46), -l - 14, 0, vl, 3)
        x0 = -l - 40
        R = g.uniform(20, 34)
        m += [h.tien([x0 - 70, x0 - 70, x0 + 14, x0 + 14], [0, R, R, 0], 32, vl), h.tien([x0 - 78, x0 - 70], [R * 1.05, R * 1.05], 32, vc), h.tien([-560, -560, x0 - 78, x0 - 78], [0, R * 1.25, R * 1.25, 0], 32, vl if g.random() < .5 else vc)]

        def kc(P):
            P = np.asarray(P, float)
            ra = np.hypot(P[:, 1], P[:, 2]) - R * 1.25
            ra = np.maximum(ra, P[:, 0] - x0 - 14)
            for t, n in hop_:
                q = np.abs(P - t) - n
                ra = np.minimum(ra, np.linalg.norm(np.maximum(q, 0), axis=1) + np.minimum(q.max(1), 0))
            return ra
        return Tay(m, kc, (0, 0, 0), (0, 1, 0), w, [(-60, 0, 0), (-560, 0, 0)], "robot")
