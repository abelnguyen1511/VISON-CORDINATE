"""
Tìm lưới ô vuông in trên tấm gỗ và gắn hệ toạ độ cho nó, chỉ từ một ảnh.

Mọi ảnh ở đây đã khử méo ống kính, nên đường kẻ thẳng ngoài đời thì thẳng trong ảnh.
Toạ độ tính bằng ô, trục đặt theo hình camera: (0, 0) là góc lưới dưới bên trái, x sang phải, y ra xa. H (3x3) đổi toạ độ ô sang pixel.
"""
import cv2
import numpy as np

COT, HANG = 26, 19                                                  # lưới in trên tấm gỗ có 26 x 19 ô, mỗi ô 1 cm


# ================================================================ ĐỔI TOẠ ĐỘ
def chieu(H, xy):
    """Nx2 qua phép phối cảnh H."""
    xy = np.asarray(xy, float).reshape(-1, 2)
    q = xy @ H[:, :2].T + H[:, 2]
    return q[:, :2] / q[:, 2:]


def dao_ham(H, xy):
    """Pixel và ma trận đạo hàm 2x2 (pixel theo ô) tại từng điểm lưới."""
    xy = np.asarray(xy, float).reshape(-1, 2)
    q = xy @ H[:, :2].T + H[:, 2]
    p = q[:, :2] / q[:, 2:]
    J = (H[None, :2, :2] - p[:, :, None] * H[None, 2:3, :2]) / q[:, 2, None, None]
    return p, J


# ================================================================ BƯỚC 1: TÌM THÔ TỪ CÁC ĐOẠN THẲNG
def _doan_thang(anh, ngan=8.0):
    d = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD, 1.0).detect(anh)[0]
    if d is None:
        return np.empty((0, 4))
    d = d[:, 0].astype(float)
    return d[np.hypot(d[:, 2] - d[:, 0], d[:, 3] - d[:, 1]) > ngan]


def _co_so(n):
    """Hai vectơ đơn vị vuông góc nhau, nằm trong mặt phẳng có pháp tuyến n. n: ...x3"""
    k = np.where(np.abs(n[..., :1]) < 0.7, np.array([1.0, 0, 0]), np.array([0, 1.0, 0]))
    a = np.cross(k, n)
    a /= np.linalg.norm(a, axis=-1, keepdims=True)
    return a, np.cross(n, a)


def _cham_huong(N, r1, r2, m, w, rong=2):
    """Với từng pháp tuyến: nhìn thẳng góc vào mặt phẳng thì có bao nhiêu đoạn thẳng xếp thành 2 họ vuông góc?

    Trả về (điểm, góc của họ thứ nhất). Lấy họ yếu hơn làm điểm: nhìn quá xiên thì mọi đoạn dồn về một hướng.
    """
    a, b = _co_so(N)
    thay = (N @ r1.T > 0.02) & (N @ r2.T > 0.02)
    # hướng của đoạn trong mặt phẳng là N x m; tích hỗn tạp: (N x m).a = m.(a x N) = -m.b ; (N x m).b = m.a
    goc = np.degrees(np.arctan2(m @ a.T, -(m @ b.T))).T % 180
    o = np.minimum((goc).astype(int), 179) + 180 * np.arange(len(N))[:, None]
    h = np.bincount(o.ravel(), (w * thay).ravel(), 180 * len(N)).reshape(-1, 180)
    h = sum(np.roll(h, k, 1) for k in range(-rong, rong + 1))
    diem = np.minimum(h, np.roll(h, -90, 1))[:, :90]
    k = diem.argmax(1)
    return diem[np.arange(len(N)), k], k + 0.5


def _cac_huong(buoc, tam=None, rong=None):
    """Các pháp tuyến cách đều nhau `buoc` độ: cả nửa cầu phía trước, hoặc quanh `tam` trong `rong` độ."""
    if tam is None:
        kq = []
        for t in np.arange(0, 106, buoc):
            n = max(int(round(360 * np.sin(np.radians(t)) / buoc)), 1)
            a = 2 * np.pi * np.arange(n) / n
            s, c = np.sin(np.radians(t)), np.cos(np.radians(t))
            kq.append(np.stack([s * np.cos(a), s * np.sin(a), np.full(n, c)], -1))
        return np.concatenate(kq)
    a, b = _co_so(tam)
    g = np.tan(np.radians(np.arange(-rong, rong + buoc / 2, buoc)))
    x, y = (v.reshape(-1, 1) for v in np.meshgrid(g, g))
    n = tam + x * a + y * b
    return n / np.linalg.norm(n, axis=1, keepdims=True)


def _luoc(q, w, f):
    """Độ khớp của các vị trí q với những răng lược cách đều 1/f, và pha của lược."""
    z = np.exp(2j * np.pi * np.outer(f, q)) @ w / max(w.sum(), 1e-9)
    return np.abs(z), np.angle(z) / (2 * np.pi)


def _tim_buoc(qa, wa, qb, wb, f):
    """Bước lưới chung cho cả 2 họ (ô vuông). Lược dày gấp đôi, gấp ba cũng khớp nên lấy bước thưa nhất còn khớp tốt."""
    d = _luoc(qa, wa, f)[0] * _luoc(qb, wb, f)[0]
    k = int(d.argmax())
    for chia in (4, 3, 2):
        g = np.abs(f - f[k] / chia) < 0.02 * f[k] / chia
        if g.any() and d[g].max() > 0.55 * d[k]:
            k = int(np.nonzero(g)[0][d[g].argmax()])
            break
    return f[k], d[k]


NHIEU = 1200


def tim_tho(anh, K, so_huong=4):
    """Tìm lưới từ đầu, không cần biết camera đặt ở đâu.

    Trả về danh sách (điểm, H, mảng lưới rõ nhất), tốt nhất trước. H ở bước này chưa biết ô nào là ô (0, 0): chỉ đúng tới một
    phép dời nguyên ô và xoay 90 độ.
    """
    d = _doan_thang(anh)
    if len(d) < 60:
        return []
    if len(d) > NHIEU:                                              # lưới phủ kín hình thì có cả vạn đoạn: lấy bớt ngẫu nhiên, đủ để biết hướng và cỡ ô
        d = d[np.random.default_rng(1).permutation(len(d))[:NHIEU]]
    Ki = np.linalg.inv(K)
    r1, r2 = (np.c_[d[:, i:i + 2], np.ones(len(d))] @ Ki.T for i in (0, 2))
    m = np.cross(r1, r2)
    m /= np.linalg.norm(m, axis=1, keepdims=True)
    dai = np.hypot(d[:, 2] - d[:, 0], d[:, 3] - d[:, 1])
    w = np.minimum(dai, 30.0)                                       # cạnh ô thường ngắn; đừng để vài đoạn dài của đồ vật khác lấn át

    N = _cac_huong(4.0)
    chinh = np.random.default_rng(0).permutation(len(d))[:900]      # quét cả nửa cầu thì một phần các đoạn là đủ
    diem = np.concatenate([_cham_huong(x, *(a[chinh].astype(np.float32) for a in (r1, r2, m, w)))[0]
                           for x in np.array_split(N.astype(np.float32), max(len(N) // 256, 1))])
    ung = []
    for k in np.argsort(-diem):                                     # vài hướng tốt nhất, cách nhau ít nhất 12 độ
        if all(N[k] @ n < np.cos(np.radians(12)) for n in ung):
            ung.append(N[k])
        if len(ung) == so_huong:
            break
    kq = []
    for n in ung:
        for buoc, rong, r in ((1.0, 4.0, 2), (0.3, 1.2, 1)):
            M = _cac_huong(buoc, n, rong)
            s, g = _cham_huong(M, r1, r2, m, w, r)
            n, goc = M[s.argmax()], g[s.argmax()]
        kq += _khop_luoc(n, goc, r1, r2, m, w, K)
    return sorted(kq, key=lambda x: -x[0])


def _khop_luoc(n, goc, r1, r2, m, w, K):
    a, b = _co_so(n)
    t = np.radians(goc)
    ea = np.cos(t) * a + np.sin(t) * b                              # hướng của họ thứ nhất
    eb = np.cross(n, ea)
    r = (r1 + r2) / 2
    thay = (r1 @ n > 0.02) & (r2 @ n > 0.02)
    h = np.cross(n, m)
    h /= np.linalg.norm(h, axis=1, keepdims=True) + 1e-12
    A, B = (thay & (np.abs(h @ e) > np.cos(np.radians(3.5))) for e in (ea, eb))
    if min(A.sum(), B.sum()) < 25:
        return []
    P = r / np.maximum(r @ n, 1e-6)[:, None]
    qa, qb = P[A] @ eb, P[B] @ ea                                   # họ dọc theo ea nằm cách đều nhau theo phương eb
    ga, gb = P[A] @ ea, P[B] @ eb
    # chỗ có nhiều đoạn nhất thường là giữa lưới: khớp quanh đó trước, vì pháp tuyến lệch chút xíu thì ra xa sẽ lệch pha
    c = np.array([np.median(np.r_[ga, qb]), np.median(np.r_[qa, gb])])
    f = np.arange(6.0, 130.0, 0.05)
    ban_kinh = np.median(np.hypot(np.r_[ga, qb] - c[0], np.r_[qa, gb] - c[1]))
    kq = []
    for he in (0.8, 1.6):
        ka, kb = (np.hypot(x - c[0], y - c[1]) < he * ban_kinh for x, y in ((ga, qa), (qb, gb)))
        if min(ka.sum(), kb.sum()) < 20:
            continue
        fr, diem = _tim_buoc(qa[ka], w[A][ka], qb[kb], w[B][kb], f)
        if diem < 0.12:
            continue
        pa, pb = (_luoc(q, v, np.array([fr]))[1][0] for q, v in ((qa[ka], w[A][ka]), (qb[kb], w[B][kb])))
        s, x0, y0 = 1 / fr, -(-pb) / fr, -(-pa) / fr
        H = K @ np.stack([s * ea, s * eb, x0 * ea + y0 * eb + n], 1)
        # mảng 5x5 ô có nhiều cạnh ô nằm đúng vị trí nhất: nơi bắt đầu dò kỹ
        g = np.r_[np.c_[(ga - x0) / s, (qa - y0) / s], np.c_[(qb - x0) / s, (gb - y0) / s]]
        le = np.r_[g[:len(ga), 1], g[len(ga):, 0]]
        o = np.floor(g[np.abs(le - np.round(le)) < 0.15]).astype(int)
        o = o[np.abs(o).max(1) < 150]
        if len(o) < 20:
            continue
        d = np.zeros((301, 301), np.float32)
        np.add.at(d, (o[:, 1] + 150, o[:, 0] + 150), 1)
        d = cv2.blur(np.minimum(d, 4), (5, 5), borderType=cv2.BORDER_CONSTANT)
        y, x = np.unravel_index(int(d.argmax()), d.shape)
        kq.append((diem * min(ka.sum(), kb.sum()), H, (x - 152, x - 147, y - 152, y - 147)))
    return kq


# ================================================================ BƯỚC 2: ĐO ĐƯỜNG KẺ DƯỚI MỘT PIXEL
def _canh_o(x0, x1, y0, y1):
    """Mọi cạnh ô trong vùng [x0, x1] x [y0, y1]: (điểm giữa, hướng: 0 = cạnh song song trục x, 1 = trục y)."""
    x, y = np.meshgrid(np.arange(x0, x1) + 0.5, np.arange(y0, y1 + 1))
    u, v = np.meshgrid(np.arange(x0, x1 + 1), np.arange(y0, y1) + 0.5)
    g = np.concatenate([np.stack([x, y], -1).reshape(-1, 2), np.stack([u, v], -1).reshape(-1, 2)])
    return g, np.r_[np.zeros(x.size, int), np.ones(u.size, int)]


def do_canh(anh, H, vung, mau=7, xa=4.0):
    """Đo vị trí thật của đường kẻ ở từng cạnh ô, so với chỗ H dự đoán.

    Mỗi cạnh lấy `mau` lát cắt ngang (tránh 2 đầu, nơi có đường kẻ khác cắt qua), tìm chỗ tối nhất tới phần lẻ của pixel.
    Trả về dict: g (điểm giữa, theo ô), huong, p (pixel dự đoán), nu (pháp tuyến), e (lệch, pixel), sau (độ tối so với nền),
    tot (cạnh đọc được).
    """
    g, huong = _canh_o(*vung)
    p, J = dao_ham(H, g)
    t = np.take_along_axis(J, huong[:, None, None], 2)[:, :, 0]             # 1 ô dọc theo cạnh, tính bằng pixel
    ngang = np.take_along_axis(J, 1 - huong[:, None, None], 2)[:, :, 0]     # 1 ô sang đường kẻ kế bên
    dai = np.linalg.norm(t, axis=1)
    nu = np.stack([-t[:, 1], t[:, 0]], 1) / np.maximum(dai, 1e-9)[:, None]
    nu *= np.sign((nu * ngang).sum(1, keepdims=True) + 1e-12)
    cach = np.abs((nu * ngang).sum(1))                                      # khoảng cách tới đường kế bên, pixel
    ban = np.minimum(xa, 0.42 * cach)
    s = np.linspace(-1, 1, 17)
    le = np.linspace(-0.33, 0.33, mau)
    huong_v = np.eye(2)[huong]
    q = chieu(H, (g[:, None] + le[None, :, None] * huong_v[:, None]).reshape(-1, 2)).reshape(len(g), mau, 2)
    d = q[:, :, None] + (ban[:, None] * s)[:, None, :, None] * nu[:, None, None]
    v = cv2.remap(anh, d[..., 0].reshape(len(g), -1).astype(np.float32), d[..., 1].reshape(len(g), -1).astype(np.float32),
                  cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=-1000).reshape(len(g), mau, len(s)).astype(float)
    trong = v.min((1, 2)) >= 0
    c = np.median(v, 1)                                                     # lát cắt trung vị: vết bẩn, bụi không ảnh hưởng
    nen = np.minimum(np.median(c[:, :4], 1), np.median(c[:, -4:], 1))
    sang2 = np.abs(np.median(c[:, :4], 1) - np.median(c[:, -4:], 1))
    toi = np.maximum(nen[:, None] - c, 0)
    k = np.clip(toi[:, 2:-2].argmax(1) + 2, 2, len(s) - 3)
    sau = np.take_along_axis(toi, k[:, None], 1)[:, 0]
    # trọng tâm của phần tối hơn nửa độ sâu, quanh chỗ tối nhất
    gan = np.abs(np.arange(len(s)) - k[:, None]) <= np.maximum(1.6 / np.maximum(ban[:, None] / 8, 1e-9), 2)
    tr = np.maximum(toi - 0.35 * sau[:, None], 0) * gan
    e = (tr * s).sum(1) / np.maximum(tr.sum(1), 1e-9) * ban
    # đường kẻ phải tối suốt chiều dài cạnh: lát nào cũng thấy
    lat = np.take_along_axis(v, np.repeat(k[:, None, None], mau, 1), 2)[:, :, 0]
    deu = ((nen[:, None] - lat) > 0.4 * sau[:, None]).mean(1)
    tot = trong & (sau > 2.5) & (sang2 < 0.6 * sau + 3) & (deu > 0.8) & (np.abs(e) < 0.8 * ban) & (cach > 4) & (dai > 5)
    return dict(g=g, huong=huong, p=p, nu=nu, e=e, sau=sau, tot=tot, px=dai, cach=cach)


def _jac_H(H, g):
    """Đạo hàm của pixel theo 8 hệ số đầu của H (H[2, 2] giữ nguyên)."""
    q = g @ H[:, :2].T + H[:, 2]
    w = 1 / q[:, 2]
    p = q[:, :2] * w[:, None]
    X = np.c_[g, np.ones(len(g))] * w[:, None]
    J = np.zeros((len(g), 2, 8))
    J[:, 0, 0:3], J[:, 1, 3:6] = X, X
    J[:, 0, 6:8], J[:, 1, 6:8] = -p[:, :1] * X[:, :2], -p[:, 1:] * X[:, :2]
    return p, J


def khop_H(H, m, tot, vong=6, cat=2.5):
    """Bình phương tối thiểu có loại điểm lạc: chỉnh H cho mọi đường kẻ đi qua đúng chỗ đo được. Trả về (H, lệch, điểm giữ)."""
    H = H / H[2, 2]
    dich = m["p"] + m["nu"] * m["e"][:, None]
    giu = tot.copy()
    for _ in range(vong):
        p, J = _jac_H(H, m["g"])
        e = ((dich - p) * m["nu"]).sum(1)
        s = max(1.4826 * np.median(np.abs(e[tot])), 0.03)
        w = np.where(tot, np.maximum(1 - (e / (cat * 1.8 * s)) ** 2, 0) ** 2, 0)          # Tukey
        A = np.einsum("nk,nkj->nj", m["nu"], J)
        co = np.linalg.norm(A * np.sqrt(w)[:, None], axis=0) + 1e-12
        B = A / co
        dx = np.linalg.solve(B.T @ (B * w[:, None]) + 1e-9 * np.eye(8), B.T @ (w * e)) / co
        H = H + np.append(dx, 0).reshape(3, 3)
        giu = tot & (np.abs(e) < cat * s)
    p = chieu(H, m["g"])
    return H, ((dich - p) * m["nu"]).sum(1), giu


# ================================================================ BƯỚC 3: LƯỚI NẰM TỪ ĐÂU TỚI ĐÂU
def lan_ra(anh, H, vung0, lan=30, toi_da=45):
    """Từ một mảng lưới đã khớp, lan dần ra tới khi hết đường kẻ. Trả về (H, vùng [x0, x1, y0, y1], số đo) hoặc None."""
    v = list(vung0)
    for i in range(lan):
        m = do_canh(anh, H, (v[0], v[1], v[2], v[3]))
        if m["tot"].sum() < 25:
            return None
        H, e, giu = khop_H(H, m, m["tot"])
        if giu.sum() < 20:
            return None
        them = False
        for c, (dx, dy) in enumerate(((-1, 0), (1, 0), (0, -1), (0, 1))):
            if v[1] - v[0] >= toi_da and c < 2 or v[3] - v[2] >= toi_da and c >= 2:
                continue
            # dải mới gồm đường kẻ kế tiếp và các cạnh ngắn nối tới nó
            d = {0: (v[0] - 1, v[0], v[2], v[3]), 1: (v[1], v[1] + 1, v[2], v[3]), 2: (v[0], v[1], v[2] - 1, v[2]), 3: (v[0], v[1], v[3], v[3] + 1)}[c]
            k = do_canh(anh, H, d)
            bien = {0: (k["g"][:, 0] == v[0] - 1), 1: (k["g"][:, 0] == v[1] + 1), 2: (k["g"][:, 1] == v[2] - 1), 3: (k["g"][:, 1] == v[3] + 1)}[c]
            ok = k["tot"] & (np.abs(k["e"]) < 1.5 + 0.12 * k["cach"])
            if ok[bien].mean() > 0.35 and ok[~bien].mean() > 0.35:
                v[c] += (-1, 1, -1, 1)[c]
                them = True
        if not them:
            break
    return H, v, do_canh(anh, H, v)


# ================================================================ BƯỚC 4: GẮN TRỤC
def gan_truc(H, v):
    """Gốc ở góc lưới dưới bên trái của hình, x sang phải, y ra xa. v: lưới nằm từ đâu tới đâu. Trả về (H, số cột, số hàng)."""
    x0, x1, y0, y1 = v
    kq = None
    for gx, gy, sx, sy in ((x0, y0, 1, 1), (x1, y0, -1, 1), (x1, y1, -1, -1), (x0, y1, 1, -1)):
        for A, c, h in ((np.array([[sx, 0, gx], [0, sy, gy], [0, 0, 1.0]]), x1 - x0, y1 - y0), (np.array([[0, sx, gx], [sy, 0, gy], [0, 0, 1.0]]), y1 - y0, x1 - x0)):
            M = H @ A
            J = dao_ham(M, [[c / 2, h / 2]])[1][0]
            phai = J[0, 0] / np.hypot(*J[:, 0])
            if np.linalg.det(J) < 0 and (kq is None or phai > kq[0]):       # nhìn từ mặt trên thì không thể lật gương
                kq = phai, M / M[2, 2], int(c), int(h)
    return kq[1:]


def _tron_luoi(anh, H, v0):
    """Lan từ mảng v0 ra hết lưới. Chỉ nhận khi đếm đủ 26 x 19 ô: nhờ vậy biết chắc góc lưới ở đâu, không lệch đi một ô."""
    r = lan_ra(anh, H, v0)
    if r is None or sorted((r[1][1] - r[1][0], r[1][3] - r[1][2])) != sorted((COT, HANG)):
        return None
    H, e, giu = khop_H(r[0], r[2], r[2]["tot"])
    if r[2]["tot"].mean() < 0.5 or np.sqrt(np.mean(e[giu] ** 2)) > 0.6:
        return None
    return gan_truc(H, r[1])


def tim(anh, K):
    """Tìm lưới từ đầu. anh: ảnh xám float32 (0..255) đã khử méo. Trả về (H, số cột, số hàng) hoặc None."""
    for _, H, v0 in tim_tho(np.clip(anh, 0, 255).astype(np.uint8), K):
        r = _tron_luoi(anh, H, v0)
        if r:
            return r
    return None


def tim_lai(anh, H, cot, hang):
    """Tấm gỗ vừa bị xê dịch: camera và mặt bàn vẫn thế, nên chỉ cần thử xoay và dời lưới cũ ngay trên mặt bàn. Nhanh hơn tim."""
    c = np.array([cot // 2, hang // 2])
    v0 = (c[0] - 3, c[0] + 3, c[1] - 3, c[1] + 3)
    for goc in sorted(range(-45, 46, 3), key=abs):
        s, k = np.sin(np.radians(goc)), np.cos(np.radians(goc))
        for dx, dy in ((0, 0), (0.5, 0), (0, 0.5), (0.5, 0.5)):
            M = H @ np.array([[k, -s, c[0] + dx - k * c[0] + s * c[1]], [s, k, c[1] + dy - s * c[0] - k * c[1]], [0, 0, 1.0]])
            m = do_canh(anh, M, v0, xa=99.0)
            if m["tot"].mean() > 0.5:
                r = _tron_luoi(anh, khop_H(M, m, m["tot"])[0], v0)
                if r:
                    return r
    return None


def bam(anh, H, cot, hang):
    """Chỉnh nhẹ H theo ảnh mới. Trả về (H, dời bao nhiêu pixel ở góc lưới) hoặc None nếu không còn thấy lưới ở chỗ cũ."""
    m = do_canh(anh, H, (0, cot, 0, hang))
    if m["tot"].mean() < 0.3:
        return None
    M, e, giu = khop_H(H, m, m["tot"])
    if giu.mean() < 0.25 or np.sqrt(np.mean(e[giu] ** 2)) > 0.6:
        return None
    g = [[0, 0], [cot, 0], [0, hang], [cot, hang]]
    return M, float(np.abs(chieu(M, g) - chieu(H, g)).max())


def vi_tri_camera(H, K):
    """Camera đứng ở đâu so với tấm gỗ: (x, y, cao), tính bằng ô."""
    M = np.linalg.inv(K) @ H
    M /= np.sqrt(np.linalg.norm(M[:, 0]) * np.linalg.norm(M[:, 1])) * np.sign(M[2, 2])
    U, _, V = np.linalg.svd(np.c_[M[:, 0], M[:, 1]], full_matrices=False)
    R = U @ V
    C = -np.c_[R, np.cross(R[:, 0], R[:, 1])].T @ M[:, 2]
    return np.array([C[0], C[1], abs(C[2])])
