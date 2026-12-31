"""Ánh sáng: một căn phòng giả (tường, trần, đèn trần, cửa sổ) vẽ thành bản đồ trời, thêm đèn bàn gần nếu có.

Độ sáng chuẩn hoá: giấy trắng nằm trên bàn, không bị gì che, có độ chói khoảng 1. Phơi sáng để máy ảnh (may_anh.py) lo.
"""
import numpy as np

W, H = 256, 128


def _huong(ss=2):
    x, y = np.meshgrid((np.arange(W * ss) + .5) / (W * ss), (np.arange(H * ss) + .5) / (H * ss))
    a, t = (x - .5) * 2 * np.pi, y * np.pi
    return np.stack([np.sin(t) * np.cos(a), np.sin(t) * np.sin(a), np.cos(t)], -1)


_D = _huong()


def _thu(a, ss=2):
    return a.reshape(H, ss, W, ss, -1).mean((1, 3))


def mau_den(K):
    """Màu đèn theo nhiệt độ màu (K), tuyến tính RGB, kênh lục = 1."""
    t = K / 100
    r = 255 if t <= 66 else 329.7 * (t - 60) ** -.1332
    g = 99.47 * np.log(t) - 161.12 if t <= 66 else 288.12 * (t - 60) ** -.0755
    b = 255 if t >= 66 else (0 if t <= 19 else 138.52 * np.log(t - 10) - 305.04)
    c = (np.clip([r, g, b], 1, 255) / 255) ** 2.2
    return c / c[1]


def roi_ngang(E):
    """Độ chói của giấy trắng nằm ngang dưới bản đồ trời E."""
    t = (np.arange(H) + .5) / H * np.pi
    w = np.sin(t) * np.clip(np.cos(t), 0, None) * (np.pi / H) * (2 * np.pi / W)
    return (E * w[:, None, None]).sum((0, 1)) / np.pi


def lech_dung(E, tam):
    """Mặt đứng sáng nhất (trong 12 hướng) sáng gấp mấy lần mặt nằm ngang; chỉ tính ánh sáng từ trên mặt bàn."""
    D = _thu(_D)[:H // 2]
    w = np.sin((np.arange(H // 2) + .5) / H * np.pi)[:, None] * (np.pi / H) * (2 * np.pi / W)
    L = E[:H // 2].mean(-1) * w / np.pi
    a = np.arange(12) * np.pi / 6
    n = np.c_[np.cos(a), np.sin(a), 0 * a]
    dung, ngang = (np.maximum(D @ n.T, 0) * L[..., None]).sum((0, 1)), (np.maximum(D[..., 2], 0) * L).sum()
    for c, u, v, l in tam:
        s, q = np.cross(u, v), np.linalg.norm(c)
        k = np.mean(l) * 4 * max(-(s @ c) / q, 0) / (np.pi * q * q)
        dung, ngang = dung + k * np.maximum(n @ c / q, 0), ngang + k * c[2] / q
    return dung.max(), ngang


GIOI_HAN = {"xien": 2.8, "den_ban": 2.3}                         # nắng, đèn bàn thì được gắt; còn lại dưới 1,7 lần


def phong(g, kieu):
    """kieu: 'tran' đèn trần, 'cua_so' cửa sổ, 'deu' sáng đều, 'den_ban' đèn bàn gần, 'xien' nguồn nhỏ chiếu xiên, 'toi' thiếu sáng.
    Trả về dict(troi, tam, p_troi, kieu, huong): bản đồ trời, các tấm đèn gần, xác suất hỏi trời."""
    D = _D
    hop = np.array([[-g.uniform(1500, 4500), g.uniform(1500, 4500)], [-g.uniform(1200, 4500), g.uniform(700, 4500)], [-750, g.uniform(1500, 2400)]])
    with np.errstate(divide="ignore", invalid="ignore"):
        T = np.where(D > 0, hop[:, 1] / D, hop[:, 0] / D)
    T = np.where(np.isfinite(T), T, 1e9)
    k = T.argmin(-1)
    P = D * T.min(-1)[..., None]
    mat = k * 2 + (np.take_along_axis(D, k[..., None], -1)[..., 0] > 0)          # 0,1 tường x; 2,3 tường y; 4 sàn; 5 trần
    tuong = g.uniform(.35, .85) * (1 + g.uniform(-.12, .12, 3))
    alb = np.array([tuong * g.uniform(.6, 1), tuong * g.uniform(.6, 1), tuong * g.uniform(.6, 1), tuong * g.uniform(.6, 1), g.uniform(.08, .45) * (1 + g.uniform(-.2, .2, 3)), g.uniform(.6, .9) * np.ones(3)])
    E = alb[mat]
    # loang sáng tối lớn trên tường
    p = P / 1000
    f = g.normal(0, 1, (4, 3)); ph = g.uniform(0, 6.28, 4)
    E = E * (1 + .16 * sum(np.sin(p @ f[i] + ph[i]) for i in range(4)))[..., None]
    # đồ đạc tối ở phần thấp của tường
    for _ in range(int(g.integers(2, 9))):
        q = int(g.integers(4)); truc = 1 if q < 2 else 0
        c, r, z0, z1 = g.uniform(*hop[truc]), g.uniform(150, 900), g.uniform(-750, -100), g.uniform(100, 1300)
        m = (mat == q) & (np.abs(P[..., truc] - c) < r) & (P[..., 2] > z0) & (P[..., 2] < z1)
        E[m] = g.uniform(.02, .5) * (1 + g.uniform(-.3, .3, 3))
    E = E * {"xien": g.uniform(.02, .10), "toi": 1.0, "den_ban": g.uniform(.10, .5), "deu": 1.0}.get(kieu, g.uniform(.10, .30))
    den = np.zeros_like(E)
    tam, huong = [], None
    Kd = g.uniform(3000, 7500)
    if kieu in ("tran", "deu", "toi") or (kieu == "den_ban" and g.random() < .5) or (kieu == "cua_so" and g.random() < .4):
        nx, ny = int(g.integers(1, 4)), int(g.integers(1, 4))
        a, b = [(300, 300), (150, 600), (600, 150), (100, 600), (300, 600)][int(g.integers(5))]
        bx, by, dx, dy = g.uniform(1100, 2400), g.uniform(1100, 2400), g.uniform(-900, 900), g.uniform(-900, 900)
        s = mau_den(Kd) * (1.0 if kieu in ("tran", "deu") else g.uniform(.2, 1))
        for i in range(nx):
            for j in range(ny):
                cx, cy = dx + (i - (nx - 1) / 2) * bx, dy + (j - (ny - 1) / 2) * by
                m = (mat == 5) & (np.abs(P[..., 0] - cx) < a) & (np.abs(P[..., 1] - cy) < b)
                den[m] = s * g.uniform(.8, 1.1)
    if kieu == "cua_so" or (kieu in ("tran", "deu", "toi") and g.random() < .25):
        s = mau_den(g.uniform(5200, 9000)) * (1.0 if kieu == "cua_so" else g.uniform(.1, .5))
        for _ in range(int(g.integers(1, 3))):
            q = int(g.choice([0, 1, 3], p=[.4, .4, .2])); truc = 1 if q < 2 else 0
            c, r, z0 = g.uniform(*hop[truc]) * .6, g.uniform(350, 1100), g.uniform(50, 500)
            z1 = z0 + g.uniform(600, 1400)
            m = (mat == q) & (np.abs(P[..., truc] - c) < r) & (P[..., 2] > z0) & (P[..., 2] < z1)
            m &= np.abs((P[..., truc] - c) % (r / g.integers(1, 3)) - 30) > 30                  # khung cửa
            den[m] = s * np.clip(g.uniform(.6, 1) + (P[..., 2:3][m] - z0) / 2500, 0, 2)
    E, den = _thu(E), _thu(den)
    r0 = roi_ngang(E).mean()
    r1 = roi_ngang(den).mean()
    if kieu == "deu":
        E = E / max(r0, 1e-6) + den * g.uniform(.0, .4) / max(r1, 1e-6)
    elif r1 > 1e-6:
        E = E / max(r0, 1e-6) * g.uniform(.15, .55) + den / r1 * (1.0 if kieu != "den_ban" else g.uniform(.2, .6))
    else:
        E = E / max(r0, 1e-6) * (g.uniform(.04, .16) if kieu == "xien" else g.uniform(.3, .8))
    if kieu == "xien":                                           # nắng hoặc đèn nhỏ ở xa: bóng gắt
        cao, ph = np.radians(g.uniform(14, 46)), g.uniform(0, 2 * np.pi)
        huong = np.array([np.cos(cao) * np.cos(ph), np.cos(cao) * np.sin(ph), np.sin(cao)])
        s = np.exp(np.clip((_huong(1) @ huong - 1) / (1 - np.cos(np.radians(g.uniform(1.0, 3.2)))), -40, 0))[..., None] * mau_den(g.uniform(2800, 6500))
        E = E + s * g.uniform(.7, 1.3) / roi_ngang(s).mean()
    p_troi = 1.0
    if kieu == "den_ban":                                        # đèn bàn: tấm sáng nhỏ, gần, chiếu vào giữa bàn
        ph, d, z = g.uniform(0, 2 * np.pi), g.uniform(120, 480), g.uniform(230, 520)
        c = np.array([d * np.cos(ph), d * np.sin(ph), z])
        n = np.array([g.uniform(-60, 60), g.uniform(-60, 60), 0]) - c
        kc = np.linalg.norm(n); n /= kc
        u = np.cross(n, [0, 0, 1.0]); u /= np.linalg.norm(u); v = np.cross(n, u)
        a, b = g.uniform(10, 45), g.uniform(10, 90)
        u, v = u * a, v * b
        if np.cross(u, v) @ n < 0:
            u = -u
        L = np.pi * kc ** 2 / (4 * a * b * max(-n[2], .2)) * g.uniform(.6, 1.6) * mau_den(g.uniform(2700, 6500))
        tam, p_troi, huong = [(c, u, v, L)], .45, -n
    d, n = lech_dung(E, tam)                                      # nguồn sáng thấp quá thì thêm sáng nền cho mặt đứng khỏi cháy
    gh = GIOI_HAN.get(kieu, 1.7) * g.uniform(.8, 1.0)
    if d > gh * n:
        c = (d - gh * n) / (gh - .5)
        E = (E + c) / (n + c)
        tam = [(a, u, v, l / (n + c)) for a, u, v, l in tam]
    if kieu == "toi":
        E = E * g.uniform(.05, .4)
    return dict(troi=np.maximum(E, 1e-4).astype(np.float32), tam=tam, p_troi=p_troi, kieu=kieu, huong=None if huong is None else np.round(huong, 3).tolist())


def mau_giay(d):
    """Màu ánh sáng rọi xuống giữa bàn (RGB): để máy ảnh cân trắng."""
    r = roi_ngang(d["troi"]).astype(float)
    for c, u, v, L in d["tam"]:
        n = np.cross(u, v)
        s = 4 * np.linalg.norm(n)
        n = n / np.linalg.norm(n)
        q = np.linalg.norm(c)
        r = r + np.asarray(L) * s * max(-(n @ c) / q, 0) * max(c[2] / q, 0) / (np.pi * q * q)
    return r
