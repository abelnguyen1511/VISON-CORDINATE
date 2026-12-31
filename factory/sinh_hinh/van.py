"""Vân bề mặt sinh bằng công thức (không lấy hình trên mạng, không cắt từ hình chụp). Ảnh RGB uint8, sRGB. m: số điểm ảnh mỗi mm."""
import cv2
import numpy as np


def nhieu(g, h, w, o, ty=(1, 1), tang=3):
    """Nhiễu mịn nhiều tầng, độ lệch chuẩn khoảng 1. o: cỡ hạt (điểm ảnh); ty: kéo dài theo (dọc, ngang)."""
    a, s = np.zeros((h, w), np.float32), 0.
    for k in range(tang):
        c = .5 ** k
        nh, nw = max(3, min(h, int(np.ceil(h / (o * c * ty[0]))) + 2)), max(3, min(w, int(np.ceil(w / (o * c * ty[1]))) + 2))
        n = g.standard_normal((nh, nw)).astype(np.float32)
        a += c * cv2.resize(n, (w, h), interpolation=cv2.INTER_CUBIC)
        s += c * c
    return a / np.float32(np.sqrt(s) * .75)


def _u8(a):
    return np.clip(a + .5, 0, 255).astype(np.uint8)


def _mau(g, L, lech=10):
    return np.array(L[int(g.integers(len(L)))], np.float32) * g.uniform(.93, 1.05) + g.uniform(-lech, lech, 3).astype(np.float32) * .5


GO_SANG = [(214, 203, 180), (232, 218, 192), (208, 194, 170), (222, 208, 184), (222, 200, 168), (205, 172, 128), (196, 162, 122), (228, 200, 152), (208, 190, 166), (188, 152, 112), (216, 184, 146)]      # bốn màu đầu: ván nhạt như bàn thật
GO_TOI = [(74, 48, 34), (52, 38, 31), (96, 62, 42), (40, 35, 33), (62, 50, 44), (84, 44, 34)]


def go(g, w, h, m, toi=False):
    """Mặt gỗ hoặc ván phủ: vòng năm, thớ dọc, lỗ nhỏ, có khi ghép thanh. Thớ chạy theo chiều ngang của ảnh."""
    mau = _mau(g, GO_TOI if toi else GO_SANG)
    y, x = np.mgrid[0:h, 0:w].astype(np.float32) / m
    kieu = g.random()
    thanh = np.zeros((h, w), np.int32)
    if kieu < .4:                                                # ghép thanh
        b = g.uniform(55, 190)
        thanh = (y / b).astype(np.int32)
        if g.random() < .5:
            dai = g.uniform(350, 900)
            d = g.uniform(0, dai, thanh.max() + 1).astype(np.float32)
            thanh = thanh * 16 + ((x + d[thanh]) / dai).astype(np.int32)
    n = int(thanh.max()) + 1
    y0, z0, doc = g.uniform(-60, 60, n).astype(np.float32), g.uniform(15, 160, n).astype(np.float32), g.normal(0, .05, n).astype(np.float32)
    yy = y - h / m / 2 + nhieu(g, h, w, 160 * m, (1, 3), 2) * g.uniform(3, 16)
    r = np.hypot(yy + y0[thanh], z0[thanh] + doc[thanh] * (x - w / m / 2)) + nhieu(g, h, w, 30 * m, (.5, 6), 2) * g.uniform(.4, 1.8)
    p = r / g.uniform(3.5, 13)
    p = p - np.floor(p)
    q = np.linspace(0, 1, 4096, dtype=np.float32)
    vong = (np.where(q < .8, q / .8, (1 - q) / .2) ** g.uniform(1.2, 3)).astype(np.float32)[(p * 4095 + .5).astype(np.int32)]
    a = vong * g.uniform(.02, .17) + nhieu(g, h, w, .8 * m, (1, 45)) * g.uniform(.010, .035) + nhieu(g, h, w, 3.5 * m, (1, 60), 2) * g.uniform(.006, .03) + nhieu(g, h, w, 260 * m, tang=1) * .02
    if g.random() < .6:                                          # lỗ gỗ: gạch ngắn sậm
        q = nhieu(g, h, w, .5 * m, (1, 9), 1)
        a += np.clip(q - g.uniform(1.6, 2.3), 0, 1) * g.uniform(.05, .22)
    lech = g.normal(0, g.uniform(.01, .07), n).astype(np.float32)
    a = 1 - a + lech[thanh]
    toi_ = np.float32(1 + .55 * (1 - mau / mau.max()))           # chỗ sậm ngả về nâu
    bang = mau * np.power(np.linspace(.05, 1.3, 8192, dtype=np.float32)[:, None], toi_)                  # tra bảng thay cho luỹ thừa từng điểm
    a = bang[((np.clip(a, .05, 1.3) - .05) * (8191 / 1.25) + .5).astype(np.int32)]
    if n > 1 and g.random() < .8:
        e = np.zeros((h, w), bool)
        e[1:] |= thanh[1:] != thanh[:-1]; e[:, 1:] |= thanh[:, 1:] != thanh[:, :-1]
        a[e] *= g.uniform(.35, .8)
    return _u8(a)


def tron(g, w, h, m, mau, loang=2.0, hat=1.5, xuoc=0):
    """Mặt sơn hay nhựa gần như một màu: loang nhẹ, hạt li ti, vết xước, vết bẩn."""
    a = np.asarray(mau, np.float32) + (nhieu(g, h, w, g.uniform(60, 250) * m, tang=2) * loang + nhieu(g, h, w, 1.0 * m, tang=2) * hat)[..., None]
    for _ in range(int(xuoc)):
        p = g.uniform(0, [w, h]); q = p + g.normal(0, 45 * m, 2)
        cv2.line(a, p.astype(int).tolist(), q.astype(int).tolist(), (np.asarray(mau) + g.uniform(-26, 34)).tolist(), 1, cv2.LINE_AA)
    if g.random() < .35:                                         # vết bẩn mờ
        a -= (np.clip(nhieu(g, h, w, 18 * m) - 1.4, 0, 2) * g.uniform(4, 22))[..., None]
    return _u8(a)


def ban_toi(g, w, h, m):
    k = g.random()
    if k < .45:
        return go(g, w, h, m, True)
    v = g.uniform(18, 74)
    a = tron(g, w, h, m, v + g.uniform(-9, 9, 3), g.uniform(.5, 3), g.uniform(.6, 4), g.integers(0, 14)).astype(np.float32)
    if k < .7:                                                   # giả da
        n = nhieu(g, h, w, g.uniform(1.2, 2.6) * m, tang=2)
        a += (np.abs(n) * g.uniform(3, 9))[..., None]
    return _u8(a)


def ban_trang(g, w, h, m):
    return tron(g, w, h, m, g.uniform(214, 247) + g.uniform([-5, -4, -12], [5, 4, 8]), g.uniform(.5, 3), g.uniform(.3, 2.2), g.integers(0, 10))


def kim_loai(g, w, h, m):
    """(ảnh, có phải kim loại trần không)."""
    k = g.random()
    v = g.uniform(120, 200)
    if k < .5:                                                   # inox, nhôm xước dọc
        a = np.float32(v) + nhieu(g, h, w, .7 * m, (1, 120)) * g.uniform(5, 15) + nhieu(g, h, w, 4 * m, (1, 80), 2) * g.uniform(2, 8) + nhieu(g, h, w, 200 * m, tang=1) * 6
        a = a[..., None] * (1 + g.uniform(-.03, .03, 3).astype(np.float32))
    elif k < .62:                                                # tôn mạ kẽm: mảng tinh thể
        q = int(w * h / (m * m) / g.uniform(60, 260))
        P = np.c_[g.uniform(0, w, q), g.uniform(0, h, q)].astype(np.float32)
        z = np.full((h // 2 + 1, w // 2 + 1), 1, np.uint8)
        z[np.clip(P[:, 1] / 2, 0, h // 2).astype(int), np.clip(P[:, 0] / 2, 0, w // 2).astype(int)] = 0
        _, nh = cv2.distanceTransformWithLabels(z, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
        s = g.normal(0, g.uniform(6, 14), nh.max() + 1).astype(np.float32)
        a = cv2.resize(np.float32(v) + s[nh], (w, h), interpolation=cv2.INTER_LINEAR)[..., None].repeat(3, 2)
    else:                                                        # bàn thợ sơn xám, thảm chống tĩnh điện
        c = np.array([(132, 136, 140), (98, 106, 112), (150, 152, 150), (112, 126, 138), (120, 132, 126)][int(g.integers(5))], np.float32) * g.uniform(.75, 1.15)
        return tron(g, w, h, m, c, g.uniform(1, 5), g.uniform(1, 5), g.integers(4, 60)), False
    a = a.astype(np.float32)
    for _ in range(int(g.integers(3, 50))):
        p = g.uniform(0, [w, h]); q = p + g.normal(0, 40 * m, 2)
        cv2.line(a, p.astype(int).tolist(), q.astype(int).tolist(), (float(v + g.uniform(-30, 45)),) * 3, 1, cv2.LINE_AA)
    return _u8(a), True


def _mau_vai(g):
    """Bộ 2-4 màu dịu, có đậm nhạt, giống vải thường gặp."""
    nen = g.random()
    hs = np.array([[g.uniform(0, 180), g.uniform(20, 170), g.uniform(60, 235)] for _ in range(4)], np.float32)
    if nen < .5:
        hs[0] = [g.uniform(0, 180), g.uniform(0, 45), g.uniform(170, 240)]
    if g.random() < .4:
        hs[1:, 0] = hs[1, 0] + g.uniform(-12, 12, 3)
    return cv2.cvtColor(np.clip(hs, 0, [179, 255, 255]).astype(np.uint8)[None], cv2.COLOR_HSV2RGB)[0].astype(np.float32)


def vai(g, w, h, m):
    """Vải: sọc, ca-rô, tartan, chấm, hoa, hình học; có sợi dệt."""
    c, y, x = _mau_vai(g), *np.mgrid[0:h, 0:w].astype(np.float32) / m
    k, p = int(g.integers(7)), g.uniform(8, 48)
    if k == 0:                                                   # sọc
        a = np.zeros((h, w, 3), np.float32) + c[0]
        u = (y if g.random() < .5 else x) % p
        q = 0.
        for i in range(1, int(g.integers(2, 4))):
            r = g.uniform(.1, .45) * p
            a[(u > q) & (u < q + r)] = c[i]
            q += r + g.uniform(.05, .25) * p
    elif k == 1:                                                 # ca-rô nhạt (gingham)
        s = ((x % p) < p / 2).astype(np.float32) + ((y % p) < p / 2)
        a = c[0] + (c[1] - c[0]) * (s / 2)[..., None]
    elif k == 2:                                                 # tartan
        a = np.zeros((h, w, 3), np.float32) + c[0]
        for i in range(1, 4):
            q, r, d = g.uniform(0, 1, 2) * p, g.uniform(.05, .3, 2) * p, g.uniform(.3, .6)
            for u, j in ((x, 0), (y, 1)):
                t = ((u - q[j]) % p) < r[j]
                a[t] = a[t] * (1 - d) + c[i] * d
    elif k == 3:                                                 # chấm bi
        r = p * g.uniform(.12, .36)
        so = (y / p).astype(np.int32) % 2 * p / 2 * (g.random() < .6)
        t = ((x + so) % p - p / 2) ** 2 + (y % p - p / 2) ** 2 < r * r
        a = np.where(t[..., None], c[1], c[0])
    elif k == 4:                                                 # hoa rải rác
        a = np.zeros((h, w, 3), np.float32) + c[0]
        for _ in range(int(w * h / m / m / g.uniform(500, 2500))):
            o, r, n, t0 = g.uniform(0, [w, h]), g.uniform(4, 17) * m, int(g.integers(4, 8)), g.uniform(0, 6)
            i = int(g.integers(1, 4))
            for j in range(n):
                t = t0 + j * 2 * np.pi / n
                cv2.ellipse(a, (int(o[0] + r * .55 * np.cos(t)), int(o[1] + r * .55 * np.sin(t))), (max(1, int(r * .5)), max(1, int(r * .27))), float(np.degrees(t)), 0, 360, c[i].tolist(), -1, cv2.LINE_AA)
            cv2.circle(a, (int(o[0]), int(o[1])), max(1, int(r * .2)), (c[1 + i % 3] * .8).tolist(), -1, cv2.LINE_AA)
    elif k == 5:                                                 # hình thoi, zíc zắc
        t = np.abs((x % p) - p / 2) * 2 / p + np.abs((y % (p * 1.6)) - p * .8) / (p * .8)
        a = np.where((np.floor(t * g.integers(2, 6)) % 2)[..., None] > 0, c[1], c[0])
    else:                                                        # vải thô một màu
        a = np.zeros((h, w, 3), np.float32) + c[1]
    a = cv2.GaussianBlur(a.astype(np.float32), (0, 0), .25 * m)
    f = g.uniform(.45, 1.0) * m                                  # sợi dệt
    s = np.sin(np.arange(w, dtype=np.float32) * np.pi / f)[None] * np.sin(np.arange(h, dtype=np.float32) * np.pi / f)[:, None]
    a *= (1 + s * g.uniform(.03, .10) + nhieu(g, h, w, 1.2 * m, (1, 5), 1) * .025 + nhieu(g, h, w, 1.2 * m, (5, 1), 1) * .025 + nhieu(g, h, w, 70 * m, tang=2) * g.uniform(.01, .05))[..., None]
    return _u8(a)


def tham_cat(g, w, h, m):
    """Thảm cắt giấy (chỉ dùng cho val): xanh sậm, lưới 1 cm, vạch đậm 5 cm, vết dao."""
    c = np.array([(38, 92, 62), (30, 78, 70), (52, 104, 58), (28, 70, 88)][int(g.integers(4))], np.float32) * g.uniform(.8, 1.3)
    a = np.zeros((h, w, 3), np.float32) + c + (nhieu(g, h, w, 80 * m, tang=2) * 3 + nhieu(g, h, w, .8 * m, tang=1) * 2.5)[..., None]
    v = c + (np.array([225, 225, 170]) - c) * g.uniform(.35, .85)
    for i, (n, d) in enumerate(((w, 0), (h, 1))):
        for k in range(int(n / m / 10) + 1):
            q, t = int((k * 10 + 5) * m), (2 if k % 5 == 0 else 1) + int(m > 2.5)
            cv2.line(a, (q, 0) if d == 0 else (0, q), (q, h) if d == 0 else (w, q), (v if k % 5 == 0 else c + (v - c) * .55).tolist(), t, cv2.LINE_AA)
            if k % 5 == 0:
                cv2.putText(a, str(k), (q + 3, int(14 * m)) if d == 0 else (int(4 * m), q - 3), 0, .30 * m, v.tolist(), 1, cv2.LINE_AA)
    if g.random() < .6:
        t = np.radians(g.choice([30, 45, 60]))
        for k in range(-2, 4):
            o = np.array([w / 2 + k * w / 4, h / 2]); e = np.array([np.cos(t), np.sin(t)]) * (w + h)
            cv2.line(a, (o - e).astype(int).tolist(), (o + e).astype(int).tolist(), (c + (v - c) * .6).tolist(), 1, cv2.LINE_AA)
    for _ in range(int(g.integers(0, 60))):
        p = g.uniform(0, [w, h]); q = p + g.normal(0, 40 * m, 2)
        cv2.line(a, p.astype(int).tolist(), q.astype(int).tolist(), (c * g.uniform(.6, 1.35)).tolist(), 1, cv2.LINE_AA)
    return _u8(a)


def da(g, w, h, m):
    """Mặt đá (chỉ dùng cho test): cẩm thạch có gân, granit lốm đốm, đá mài."""
    k = g.random()
    nen = np.array([(228, 226, 222), (205, 200, 194), (120, 122, 124), (62, 62, 66), (190, 176, 160)][int(g.integers(5))], np.float32) * g.uniform(.85, 1.05)
    if k < .4:                                                   # gân
        a = nhieu(g, h, w, 120 * m) + .0
        v = np.exp(-np.abs(nhieu(g, h, w, g.uniform(60, 150) * m, tang=3) + a * .3) * g.uniform(9, 22)) * g.uniform(.5, 1) + np.exp(-np.abs(nhieu(g, h, w, 45 * m, tang=3)) * 26) * .4
        c = nen * (.45 if nen.mean() > 110 else 1.0) + (110 if nen.mean() <= 110 else 0)
        r = nen + (nhieu(g, h, w, 60 * m) * 7)[..., None]
        a = r + (c - r) * np.clip(v, 0, 1)[..., None]
    elif k < .8:                                                 # lốm đốm
        a = np.zeros((h, w, 3), np.float32) + nen
        for s, d in ((2.4, .8), (1.3, .6), (3.6, 1.2)):
            q = nhieu(g, h, w, g.uniform(.7, 1.3) * s * m, tang=1)
            c = nen * g.uniform(.25, 1.35) + g.uniform(-14, 14, 3)
            a += (np.clip((q - d) * 3, 0, 1) * g.uniform(.4, .95))[..., None] * (c - a)
    else:                                                        # đá mài: mảnh đa giác
        a = np.zeros((h, w, 3), np.float32) + nen
        for _ in range(int(w * h / m / m / g.uniform(60, 200))):
            o, r, n = g.uniform(0, [w, h]), g.uniform(1.2, 6) * m, int(g.integers(4, 7))
            t = np.sort(g.uniform(0, 2 * np.pi, n))
            cv2.fillPoly(a, [np.c_[o[0] + r * np.cos(t) * g.uniform(.6, 1.2, n), o[1] + r * np.sin(t) * g.uniform(.6, 1.2, n)].astype(np.int32)], (nen * g.uniform(.35, 1.3) + g.uniform(-25, 25, 3)).tolist(), cv2.LINE_AA)
    return _u8(a + (nhieu(g, h, w, .8 * m, tang=1) * 1.5)[..., None])


def giay_ke(g, m=4.0, o=None):
    """Tờ A4 kẻ ô bằng tay: 19 x 27 ô khoảng 10 mm, nét chì hoặc mực mảnh, mỗi nét lệch và đậm nhạt một kiểu."""
    w, h = int(210 * m), int(297 * m)
    a = np.full((h, w), g.uniform(238, 251), np.float32) + nhieu(g, h, w, 40 * m, tang=2) * 1.2
    o = o or (10.0 if g.random() < .7 else g.uniform(5, 12))
    nc, nh = int(190 / o), int(270 / o)
    x0, y0 = (210 - nc * o) / 2, (297 - nh * o) / 2
    dam, day = g.uniform(45, 175), g.uniform(.16, .42)
    B = np.zeros((h, w), np.float32)
    for n, L0, L1, doc in ((nc, y0, 297 - y0, 1), (nh, x0, 210 - x0, 0)):
        for i in range(n + 1):
            q = (x0 if doc else y0) + i * o + g.normal(0, .18, 2)
            c0, c1 = L0 + g.normal(0, .6), L1 + g.normal(0, .6)
            p0, p1 = ((q[0], c0), (q[1], c1)) if doc else ((c0, q[0]), (c1, q[1]))
            cv2.line(B, (int(p0[0] * m * 16), int(p0[1] * m * 16)), (int(p1[0] * m * 16), int(p1[1] * m * 16)), float(g.uniform(.75, 1.0)), max(1, int(round(day * m))), cv2.LINE_AA, 4)
    B = cv2.GaussianBlur(B, (0, 0), .35 * m * day + .3) * np.clip(1 + nhieu(g, h, w, 25 * m, tang=2) * .12, .4, 1.3)
    a = a - (a - dam) * np.clip(B, 0, 1)
    a = a[..., None] * np.array([1, 1, g.uniform(.965, 1.0)], np.float32)
    if g.random() < .25:                                         # vài chữ, vạch viết tay
        for _ in range(int(g.integers(1, 5))):
            p = g.uniform([15, 20], [170, 280]) * m
            cv2.putText(a, "".join(g.choice(list("ABCxyz0123456789+-="), int(g.integers(1, 7)))), p.astype(int).tolist(), int(g.integers(0, 8)), g.uniform(.2, .45) * m, (float(g.uniform(30, 120)),) * 3, max(1, int(m * .3)), cv2.LINE_AA)
    return _u8(a)


def chu(g, w, h, m, nen=None, muc=None, cao=2.6):
    """Tờ in: dòng chữ, tiêu đề, khung hình. Dùng cho giấy tờ, nhãn hộp, màn hình."""
    nen = np.full(3, g.uniform(225, 250)) if nen is None else np.asarray(nen, float)
    muc = np.full(3, g.uniform(15, 90)) if muc is None else np.asarray(muc, float)
    a = np.zeros((h, w, 3), np.float32) + nen.astype(np.float32)
    y, le = g.uniform(.05, .12) * h, g.uniform(.05, .12) * w
    abc = list("aeiounhtgmcdlsrk   ")
    while y < h * .95:
        k = g.random()
        if k < .12:
            r = g.uniform(.08, .22) * h
            c = nen + (g.uniform(20, 230, 3) - nen) * g.uniform(.3, 1)
            cv2.rectangle(a, (int(le), int(y)), (int(le + g.uniform(.3, .9) * (w - 2 * le)), int(min(y + r, h - 2))), c.tolist(), -1)
            y += r + cao * m
            continue
        s = cao * m * (g.uniform(1.6, 3) if k < .25 else 1)
        cv2.putText(a, "".join(g.choice(abc, 160)), (int(le), int(y + s)), 0, s / 22, muc.tolist(), max(1, int(s / 11)), cv2.LINE_AA)
        a[int(y):int(y + s * 1.5), int(w - le * g.uniform(1, 4)):] = nen
        y += s * 1.75
    return _u8(a)


def ma_vuong(g, n=25, k=5):
    """Nhãn mã vuông (QR giả)."""
    a = np.full((n + 6, n + 6), 240, np.uint8)
    b = np.where(g.random((n, n)) < .5, 22, 240).astype(np.uint8)
    for y, x in ((0, 0), (0, n - 7), (n - 7, 0)):
        b[y:y + 7, x:x + 7] = 22; b[y + 1:y + 6, x + 1:x + 6] = 240; b[y + 2:y + 5, x + 2:x + 5] = 22
    a[3:-3, 3:-3] = b
    return np.repeat(cv2.resize(a, None, fx=k, fy=k, interpolation=cv2.INTER_NEAREST)[..., None], 3, 2)


def bia(g, w, h, m):
    """Bìa các-tông: nâu, sóng mờ, sợi giấy, có khi in chữ."""
    c = np.array([176, 140, 102], np.float32) * g.uniform(.72, 1.15)
    s = np.sin(np.arange(w, dtype=np.float32) / m * 2 * np.pi / g.uniform(5, 8))[None, :, None] * g.uniform(0, 4)
    a = c + s + (nhieu(g, h, w, .8 * m, (1, 4), 2) * 4 + nhieu(g, h, w, 60 * m, tang=2) * 4)[..., None]
    if g.random() < .5:
        for _ in range(int(g.integers(1, 5))):
            cv2.putText(a, "".join(g.choice(list("ABCDEFGHKLMNPRSTUV0123456789 "), int(g.integers(3, 14)))), (int(g.uniform(0, .6) * w), int(g.uniform(.1, .95) * h)), int(g.integers(0, 4)), g.uniform(.12, .5) * m, (c * .35).tolist(), max(1, int(.4 * m)), cv2.LINE_AA)
    return _u8(a)


def phim(g, chu_=True):
    """Mặt bàn phím 15 x 5 ô phím: mỗi ô một chữ. Dùng làm vân cho cả dàn phím."""
    n, k = (6, 16), 32
    c = g.uniform(14, 52)
    a = np.zeros((n[0] * k, n[1] * k, 3), np.float32) + c + g.uniform(-3, 3, 3)
    if chu_:
        for i in range(n[0]):
            for j in range(n[1]):
                cv2.putText(a, str(g.choice(list("QWERTYUIOPASDFGHJKLZXCVBNM1234567890"))), (j * k + 7, i * k + 17), 0, .42, (float(g.uniform(150, 225)),) * 3, 1, cv2.LINE_AA)
    return _u8(a)


def tuong(g, w, h):
    """Phông xa sau bàn: tường và đồ đạc mờ (ống kính không lấy nét tới đó)."""
    diu = lambda: float(g.choice([.03, .10, .28], p=[.62, .28, .10]))         # đồ trong phòng phần lớn trắng, xám, đen, gỗ; màu tươi thì hiếm
    a = np.zeros((h, w, 3), np.float32) + (g.uniform(70, 225) * (1 + diu() * g.uniform(-1, 1, 3))).astype(np.float32)
    a += (nhieu(g, h, w, w / 4, tang=2) * g.uniform(2, 12))[..., None]
    for _ in range(int(g.integers(2, 16))):                      # kệ, màn hình, ghế, thùng, dây
        x, y, r, s = g.uniform(0, w), g.uniform(.1, 1.05) * h, g.uniform(.02, .22) * w, g.uniform(.03, .5) * h
        c = g.uniform(8, 235) * (1 + diu() * g.uniform(-1, 1, 3))
        p = np.array([[x - r, y - s], [x + r, y - s], [x + r, y + s], [x - r, y + s]]) + g.normal(0, .01 * w, (4, 2))
        cv2.fillPoly(a, [p.astype(np.int32)], c.tolist(), cv2.LINE_AA)
        if g.random() < .5:                                      # mảng bên trong: màn hình, ngăn kệ, chữ
            q = p.mean(0) + (p - p.mean(0)) * g.uniform(.6, .93)
            cv2.fillPoly(a, [q.astype(np.int32)], (g.uniform(8, 250) * (1 + diu() * g.uniform(-1, 1, 3))).tolist(), cv2.LINE_AA)
    return _u8(cv2.GaussianBlur(a, (0, 0), g.uniform(1.0, 7)))
