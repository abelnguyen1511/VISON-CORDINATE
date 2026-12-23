#!/usr/bin/env python3
"""So các cách ước lượng vận tốc và đoán trước chỗ đứng, trên nhật ký theo dõi của phim giả lập (chạy cham_phim.py trước).

AI đọc input muộn hơn lúc chụp vài chục mili giây, nên cái cần đúng là chỗ đứng lúc AI đọc chứ không phải lúc chụp.

    python3 thu_nghiem/so_loc.py                  # chỗ đứng x, y
    python3 thu_nghiem/so_loc.py --goc            # góc xoay (các số mm đọc thành độ)
    python3 thu_nghiem/so_loc.py --cao            # độ cao z lúc bị nhấc
"""
import sys

import numpy as np

import cham_phim
import phim

TAM = (0., .035, .07, .12)                                         # đoán trước bao xa (giây)


class Khong:
    """Chỗ đứng đo được lần cuối, vận tốc 0."""

    def __init__(self, *_):
        self.p = None

    def them(self, t, p):
        self.p, self.t = p, t

    def doan(self, t):
        return self.p, 0 * self.p


class HoiQuy(Khong):
    """Đường thẳng (bac=1) hay parabol (bac=2) qua các lần đo trong `cua` giây gần nhất. neo: đi tiếp từ lần đo cuối thay vì từ đường khớp."""

    def __init__(self, cua, bac=1, neo=False):
        self.cua, self.bac, self.neo, self.ds = cua, bac, neo, []

    def them(self, t, p):
        self.ds = [a for a in self.ds if t - a[0] <= self.cua + 1e-6] + [(t, p)]

    def doan(self, t):
        a = np.array([d[0] for d in self.ds])
        p, c = np.array([d[1] for d in self.ds]), a[-1]
        n = min(self.bac, len(a) - 1)
        if n < 1:
            return p[-1], 0 * p[-1]
        h = np.polyfit(a - c, p, n)
        x = t - c
        gt = lambda x: sum(h[n - k] * x**k for k in range(n + 1))  # noqa: E731
        v = sum(k * h[n - k] * x**(k - 1) for k in range(1, n + 1))
        return (p[-1] + gt(x) - gt(0) if self.neo else gt(x)), v


class AlphaBeta(Khong):
    def __init__(self, a, b):
        super().__init__()
        self.a, self.b = a, b

    def them(self, t, p):
        if self.p is None:
            self.p, self.v, self.t = p, 0 * p, t
            return
        dt = t - self.t
        q = self.p + self.v * dt
        e = p - q
        self.p, self.v, self.t = q + self.a * e, self.v + self.b * e / dt, t

    def doan(self, t):
        return self.p + self.v * (t - self.t), self.v


class Kalman(Khong):
    """Bậc 2: vận tốc gần như không đổi (nhiễu gia tốc q). Bậc 3: thêm gia tốc. r: nhiễu đo."""

    def __init__(self, q, r=.03, bac=2, tat=0.):
        super().__init__()
        self.q, self.r, self.n, self.tat = q, r, bac, tat

    def _F(self, dt):
        F = np.array([[1, dt], [0, 1]]) if self.n == 2 else np.array([[1, dt, dt * dt / 2], [0, 1, dt], [0, 0, np.exp(-self.tat * dt)]])
        g = np.array([dt * dt / 2, dt]) if self.n == 2 else np.array([dt**3 / 6, dt * dt / 2, dt])
        return F, np.outer(g, g) * self.q**2

    def them(self, t, p):
        if self.p is None:
            self.p, self.t = p, t
            self.x = np.zeros((self.n, len(p)))
            self.x[0], self.P = p, np.diag([self.r**2, 100., 1e4][:self.n])
            return
        F, Q = self._F(t - self.t)
        self.x, P = F @ self.x, F @ self.P @ F.T + Q
        k = P[:, 0] / (P[0, 0] + self.r**2)
        self.x = self.x + np.outer(k, p - self.x[0])
        self.P, self.t = P - np.outer(k, P[0]), t

    def doan(self, t):
        x = self._F(t - self.t)[0] @ self.x
        return x[0], x[1]


class MotEuro(Khong):
    """One-Euro: lọc thông thấp, tần số cắt tăng theo tốc độ."""

    def __init__(self, f0, beta, fd=5.):
        super().__init__()
        self.f0, self.beta, self.fd = f0, beta, fd

    def them(self, t, p):
        if self.p is None:
            self.p, self.v, self.t = p, 0 * p, t
            return
        dt = t - self.t
        a = lambda f: 1 / (1 + 1 / (2 * np.pi * f * dt))  # noqa: E731
        self.v = self.v + a(self.fd) * ((p - self.tho) / dt - self.v) if hasattr(self, "tho") else (p - self.p) / dt
        self.tho = p
        self.p, self.t = self.p + a(self.f0 + self.beta * np.linalg.norm(self.v)) * (p - self.p), t

    def doan(self, t):
        return self.p + self.v * (t - self.t), self.v


def chuoi(ten, truc="xy"):
    """Các đoạn đo liền mạch của từng vật: danh sách (giây[], đo[x, y] hay [góc] hay [z], thật(t))."""
    that, nk = cham_phim.doc(ten)
    cap, _, _ = cham_phim.ghep(that, nk)
    ham, ra = phim.CANH[ten][0], []
    for j in range(len(that["khung"][0]["vat"])):
        v = that["khung"][0]["vat"][j]
        dx = cham_phim.DOI_XUNG[v["ten"]]
        if truc == "goc" and not dx:
            continue
        # góc: đổi ra độ / 10 để các chỗ in "mm" bên dưới đọc thành độ
        lay = {"xy": lambda b: b["vt"][:2], "goc": lambda b: [np.degrees(b["vt"][3]) / 10], "cao": lambda b: b["vt"][2:3]}[truc]
        ds = [(i / that["fps"], np.array(lay(b), float), b["tinh_trang"], b["ban"]) for i, jj, _, b in cap if jj == j]
        doan = []
        for d in ds:
            if doan and (d[0] - doan[-1][0] > .15 or d[3] != doan[-1][3] or d[2] == 3):
                ra.append((ten, j, doan))
                doan = []
            if d[2] != 3:
                doan.append(d)
        ra.append((ten, j, doan))
    kq = []
    for _, j, dn in ra:
        if len(dn) <= 12:
            continue
        t, p = np.array([d[0] for d in dn]), np.array([d[1] for d in dn])
        ham2 = {"xy": lambda t, j=j: np.array(ham(t)[0][j][1:3], float), "goc": lambda t, j=j: np.array([ham(t)[0][j][4] / 10], float), "cao": lambda t, j=j: np.array(ham(t)[0][j][3:4], float)}[truc]
        if truc == "goc":
            ky = cham_phim.DOI_XUNG[that["khung"][0]["vat"][j]["ten"]] / 10
            p = np.unwrap(p[:, 0], period=ky)[:, None]
            p -= np.round(np.median(p[:, 0] - [ham2(a)[0] for a in t]) / ky) * ky
        kq.append((t, p, ham2))
    return kq


def cham(tao, ds):
    """Sai số chỗ đứng (mm) ở từng độ đoán trước khi vật đang chạy, sai số vận tốc (cm/s), và chênh khi vật vừa dừng (mm)."""
    e, ev, ed = [[] for _ in TAM], [], []
    for t, p, that in ds:
        f = tao()
        lech = np.median(p - np.array([that(a) for a in t]), 0)     # lệch cố định do dáng dựng chưa chuẩn: không phải lỗi của bộ lọc
        for a, b in zip(t, p):
            f.them(a, b)
            v = (that(a + .005) - that(a - .005)) / .01
            truoc = (that(a - .1) - that(a - .11)) / .01
            for k, h in enumerate(TAM):
                q, w = f.doan(a + h)
                sai = np.linalg.norm(q - lech - that(a + h)) * 10
                if np.linalg.norm(v) > 1:
                    e[k].append(sai)
                    if k == 0:
                        ev.append(np.linalg.norm(w - v))
                elif np.linalg.norm(v) < .1 and np.linalg.norm(truoc) > 1 and k == 2:
                    ed.append(sai)
    r = lambda a: float(np.sqrt(np.mean(np.square(a)))) if a else float("nan")  # noqa: E731
    return [r(a) for a in e] + [r(ev), r(ed)]


CACH = {"không đoán": [lambda: Khong()], "hiệu hai lần đo": [lambda: HoiQuy(.034, 1, True)]}
CACH["đường thẳng"] = [lambda c=c, n=n: HoiQuy(c, 1, n) for c in (.07, .1, .14, .17, .22, .3) for n in (False, True)]
CACH["parabol"] = [lambda c=c: HoiQuy(c, 2) for c in (.1, .14, .17, .22, .3)]
CACH["alpha-beta"] = [lambda a=a, b=b: AlphaBeta(a, b) for a in (.4, .6, .8, .95) for b in (.1, .2, .4, .6, .8) if b < a]
CACH["Kalman vận tốc"] = [lambda q=q, r=r: Kalman(q, r) for q in (50, 100, 200, 400, 800, 1600) for r in (.02, .04)]
CACH["hồi quy 0,22 s"] = [lambda: HoiQuy(.22, 1, True)]
CACH["Kalman gia tốc"] = [lambda q=q, k=k: Kalman(q, .03, 3, k) for q in (1e3, 3e3, 1e4, 3e4) for k in (0, 5, 15)]
CACH["One-Euro"] = [lambda f=f, b=b, d=d: MotEuro(f, b, d) for f in (2., 5.) for b in (.2, 1.) for d in (3., 6., 12.)]


def main(truc="xy", chinh=("tu_do", "nhanh"), thu=("day", "day_toi", "nhac")):
    if truc == "cao":
        chinh = thu = ("nhac",)
    a, b = [sum((chuoi(t, truc) for t in ds), []) for ds in (chinh, thu)]
    print(f"Chỉnh trên {', '.join(chinh)}; chấm trên {', '.join(thu)}. RMS khi vật đang chạy, đoán trước {', '.join(str(int(h * 1e3)) for h in TAM)} ms (mm); vận tốc (cm/s); vừa dừng, đoán trước 70 ms (mm)")
    for ten, ds in CACH.items():
        # chọn thông số theo sai số ở 35 và 70 ms, cộng phần vượt quá khi dừng
        d = [cham(f, a) for f in ds]
        i = int(np.argmin([x[1] + x[2] + x[5] for x in d]))
        f = ds[i]
        print(f"{ten:16s} {str(f.__defaults__ or ''):18s} chỉnh " + " ".join(f"{x:6.2f}" for x in d[i]) + "  | chấm " + " ".join(f"{x:6.2f}" for x in cham(f, b)))


if __name__ == "__main__":
    main("goc" if "--goc" in sys.argv else "cao" if "--cao" in sys.argv else "xy")
