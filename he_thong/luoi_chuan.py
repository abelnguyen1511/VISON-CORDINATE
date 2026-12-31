"""Tìm và đo nền lưới và tường lưới CHUẨN (kẻ bằng máy, ô đúng 10 mm). Tường dựng đứng, chân tường nằm trên một đường kẻ của nền.

Từ một hình của mỗi camera, không cần ai báo trước camera đứng ở đâu:
    tim(anh, K)      camera đứng đâu so với nền và tường, tìm từ đầu
    chinh(H)         chỉnh chung hai camera: chỗ đứng, tiêu cự, tâm ảnh, méo, và tường lệch bao nhiêu so với chỗ đúng

Lưới phủ kín tầm nhìn thì ô nào cũng giống ô nào. Biết ô nào là ô nào nhờ hai dấu mốc: chân tường (y = 150) và một đường kẻ đậm chạy trên nền rồi lên tường (x = 0).
Lưới rộng bao nhiêu cũng được, miễn hai camera cùng thấy hai dấu mốc đó.
Trục (mm): x sang phải, y đi về phía tường, z lên. Mọi bội số của 10 là một đường kẻ.
"""
import os
import sys

import cv2
import numpy as np

O = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(O, ".."))
import luoi

OC = 10.0                                       # cạnh ô, mm
Y0 = 150.0                                      # chân tường nằm trên đường kẻ này của nền
NEN, TUONG = (-100, 100, -130, 150), (-150, 150, 0, 200)          # phần lưới dùng để nhận ra chỗ đứng: x, y trên nền; x, z trên tường. Lưới in ra nên phủ được chừng này
NEN_RONG, TUONG_RONG = (-300, 300, -450, 150), (-300, 300, 0, 290)      # phần lưới dùng để đo: tới hết tầm nhìn, chỗ nào không có nét thì tự bỏ
NET, NET_DAM = .5, 1.5                          # bề rộng nét kẻ, và của đường x = 0, mm
SAI_IN = .08                                    # nét in ra lệch chừng này mm là thường


# ---------- mô hình: các điểm trên đường kẻ
def _to(a0, a1, b0, b1, dung):
    """Các điểm trên đường kẻ của một mặt, tránh chỗ hai đường cắt nhau. Trả về X, hướng nét, hướng sang nét bên cạnh, số thứ tự đường (âm: đường ở chân tường, không dùng để đo
    vì nửa nét nằm trên nền, nửa nét nằm trên tường)."""
    X, T, N, S = [], [], [], []
    A, B = np.arange(a0, a1 + 1, OC), np.arange(b0, b1 + 1, OC)
    giua = lambda L: (L[:-1, None] + np.array([2.5, 5, 7.5])).ravel()
    for i, a in enumerate(A):
        q = giua(B)
        X.append(np.c_[np.full(len(q), a), q]); T.append(np.tile([0, 1.], (len(q), 1))); N.append(np.tile([1., 0], (len(q), 1))); S.append(np.full(len(q), i))
    for j, b in enumerate(B):
        q = giua(A)
        X.append(np.c_[q, np.full(len(q), b)]); T.append(np.tile([1., 0], (len(q), 1))); N.append(np.tile([0, 1.], (len(q), 1))); S.append(np.full(len(q), -99999 if b == (0 if dung else Y0) else 1000 + j))
    X, T, N, S = map(np.concatenate, (X, T, N, S))
    if dung:
        f = lambda V, y: np.c_[V[:, 0], np.full(len(V), y), V[:, 1]]
        return f(X, Y0), f(T, 0), f(N, 0), S + 10000
    f = lambda V: np.c_[V, np.zeros(len(V))]
    return f(X), f(T), f(N), S


LOI, LUOI = ([np.concatenate(v) for v in zip(_to(*a, False), _to(*b, True))] for a, b in ((NEN, TUONG), (NEN_RONG, TUONG_RONG)))
THUA, THUA_RONG = [v[1::3] for v in LOI], [v[1::3] for v in LUOI]          # chỉ điểm giữa mỗi cạnh ô


def be_net(L):
    """Bề rộng (mm) của nét tại từng điểm trong L."""
    return np.where((np.abs(L[0][:, 0]) < .1) & (np.abs(L[2][:, 0]) > .5), NET_DAM, NET)


def dat_tuong(X, w):
    """Dời tường theo ba số đo được: ra xa bao nhiêu mm, xoay quanh trục đứng, ngả ra sau (rad)."""
    X = np.array(X, float)
    g = X[:, 1] > Y0 - 1e-6
    X[g, 1] += w[0] + w[1] * X[g, 0] + w[2] * X[g, 2]
    return X


# ---------- đọc nét kẻ trên hình
def chieu(M, X):
    """M: dict K, R, t, d. Pixel và khoảng cách tới camera."""
    z = X @ M["R"][2] + M["t"][2]
    return cv2.projectPoints(np.asarray(X, float).reshape(-1, 1, 3), cv2.Rodrigues(M["R"])[0], np.asarray(M["t"], float), M["K"], M["d"])[0][:, 0], z


def trong_goc(M, X, co):
    """Điểm có thật sự nằm trước ống kính không. Công thức méo gập ngược lại khi ra quá xa, nên thử bằng góc nhìn chưa méo."""
    q = X @ M["R"].T + M["t"]
    f = M["K"][0, 0]
    return (q[:, 2] > 20) & (np.abs(q[:, 0] / np.maximum(q[:, 2], 1)) < .75 * co[0] / f) & (np.abs(q[:, 1] / np.maximum(q[:, 2], 1)) < .85 * co[1] / f)


def doc_net(anh, M, L=LUOI, tam=8.0, thua=5.0, w=(0, 0, 0)):
    """Quanh chỗ dự đoán của từng điểm trên đường kẻ, nét thật nằm lệch bao nhiêu pixel theo phương vuông góc với nét?
    tam: dò xa mấy pixel (không quá 0,4 khoảng cách tới nét bên cạnh); thua: hai nét gần nhau hơn chừng này pixel thì bỏ.
    Trả về (số thứ tự điểm trong L, pixel dự đoán, phương vuông góc, độ lệch, độ rõ, pixel mỗi mm theo phương đó, có thấy nét không)."""
    X, T, N, S = L
    X = dat_tuong(X, w)
    co = anh.shape[1::-1]
    g = np.nonzero(trong_goc(M, X, co) & (S >= 0))[0]
    if not len(g):
        return g, np.zeros((0, 2)), np.zeros((0, 2)), np.zeros(0), np.zeros(0), np.zeros(0), np.zeros(0, bool)
    p, _ = chieu(M, X[g])
    pt, _ = chieu(M, X[g] + T[g])
    pn, _ = chieu(M, X[g] + N[g] * OC)
    t = pt - p
    l = np.linalg.norm(t, axis=1)
    t /= np.maximum(l, 1e-9)[:, None]
    n = np.c_[-t[:, 1], t[:, 0]]
    kc = np.abs(((pn - p) * n).sum(1))          # cách nét bên cạnh mấy pixel
    m = tam + 6
    ok = (kc > thua) & (l > .15) & (p[:, 0] > m) & (p[:, 1] > m) & (p[:, 0] < co[0] - 1 - m) & (p[:, 1] < co[1] - 1 - m)
    g, p, t, n, kc = g[ok], p[ok], t[ok], n[ok], kc[ok]
    if not len(g):
        return g, p, n, np.zeros(0), np.zeros(0), kc / OC, np.zeros(0, bool)
    rong = np.clip(be_net([v[g] for v in L]) * kc / OC, 1.2, 14)     # nét rộng mấy pixel trên hình
    xa = np.minimum(np.clip(.12 * kc, tam, 12), .4 * kc)      # nét thưa thì dò xa hơn: không sợ nhầm sang nét bên cạnh
    le = np.ceil(xa.max() + rong.max() / 2 + 4)
    B = np.arange(-le, le + .01, .5)
    v = 0
    for k in (-1.2, 0, 1.2):
        q = (p + k * t)[:, None] + B[None, :, None] * n[:, None]
        v = v + cv2.remap(anh, q[..., 0].astype(np.float32), q[..., 1].astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) / 3
    # nét = chỗ tối hơn cả hai bên. Hai bên lấy cách tâm nét (rộng / 2 + 2) pixel
    C = np.cumsum(np.c_[np.zeros(len(v)), v], 1) * .5
    tich = lambda a: np.take_along_axis(C, np.clip(np.floor((a - B[0]) / .5 + .5).astype(int), 0, len(B)), 1)
    h = rong[:, None] / 2 + .5
    tb = lambda a, b: (tich(b) - tich(a)) / np.maximum((np.clip(np.floor((b - B[0]) / .5 + .5), 0, len(B)) - np.clip(np.floor((a - B[0]) / .5 + .5), 0, len(B))) * .5, .25)
    b = np.broadcast_to(B, v.shape)
    giua, tr, ph = tb(b - h, b + h), tb(b - h - 2.5, b - h - .5), tb(b + h + .5, b + h + 2.5)
    s = np.minimum(tr, ph) - giua
    s[np.abs(b) > xa[:, None]] = -1e9
    i = s.argmax(1)
    j = np.arange(len(i))
    # tâm nét: trọng tâm của phần tối, chính xác hơn chỗ tối nhất
    e, nen = B[i].copy(), np.minimum(tr, ph)[j, i]
    for _ in range(3):
        k = np.maximum(nen[:, None] - v, 0) * np.clip((rong[:, None] / 2 + 2.2) - np.abs(b - e[:, None]), 0, 1)
        e = (k * b).sum(1) / np.maximum(k.sum(1), 1e-6)
    ro = s[j, i] / np.maximum(nen, 20)          # tối hơn giấy mấy phần
    can = np.clip(.16 * rong / (rong + 2.0), .03, .1)     # nét mảnh bị nhoè nên nhạt: đòi ít hơn
    thay = (ro > can) & (np.abs(e) <= xa) & (np.abs(tr[j, i] - ph[j, i]) < .3 * nen)
    return g, p, n, e, ro, kc / OC, thay


def diem_khop(anh, M, w=(0, 0, 0), L=THUA):
    """Mô hình trùng với hình tới đâu. Trả về (điểm, phần nét thấy đúng chỗ của nền, của tường). Vật đứng trên bàn che bớt nét nên phần thấy được không tới 1.
    Phải thấy cả nền lẫn tường: chỉ nền thôi thì lưới lệch đi một ô vẫn trùng như thường."""
    r = doc_net(anh, M, L, 3.0, w=w)
    dung, tuong = r[6] & (np.abs(r[3]) < 1.6), L[0][r[0], 1] > Y0 - 1e-6
    a = [float(dung[g].mean()) if g.sum() > 20 else None for g in (~tuong, tuong)]
    return (-1.0 if None in a else float(np.mean(a))), *a


def do_dam(anh, p, t, n, kc):
    """Tại các điểm p nằm trên nét (hướng nét t, vuông góc n, cách nét bên kc pixel): phần tối gom lại rộng bằng mấy phần khoảng cách hai nét. Hình nhoè hay nét thì tổng này vẫn vậy."""
    B = np.linspace(-.32, .32, 25)              # tính theo khoảng cách hai nét
    q = p[:, None] + (B[None, :] * kc[:, None])[..., None] * n[:, None]
    v = sum(cv2.remap(anh, (q + k * t[:, None])[..., 0].astype(np.float32), (q + k * t[:, None])[..., 1].astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) for k in (-1.5, 0, 1.5)) / 3
    nen = np.minimum(v[:, :3].mean(1), v[:, -3:].mean(1))
    return np.maximum(nen[:, None] - v, 0).sum(1) * (B[1] - B[0]) / np.maximum(nen, 20)


def tim_dam(dam, so):
    """dam: độ đậm đo tại từng điểm, so: điểm đó thuộc nét số mấy. Trả về nét đậm x = 0, None nếu không thấy. Hầu hết là nét thường nên biết ngay nét đậm phải đậm cỡ nào;
    nét nào có nhiều chỗ đậm đúng cỡ đó, hơn hẳn mọi nét khác, thì là nó. Bị vật che tới ba phần tư vẫn nhận ra."""
    t = np.median(dam) * NET_DAM / NET
    k, n = np.unique(so, return_counts=True)
    m = np.array([((so == i) & (dam > .72 * t) & (dam < 1.7 * t)).sum() for i in k])
    o = np.argsort(-m)
    return int(k[o[0]]) if len(k) > 3 and m[o[0]] >= max(8, .22 * n[o[0]]) and m[o[0]] > 2 * m[o[1]] else None


# ---------- tìm từ đầu
RO, RO_IT = .55, .15                            # mặt thấy rõ hơn (nền hay tường) phải thấy chừng này phần nét ở đúng chỗ, mặt kia ít nhất chừng này
NGHIENG_NGANG, NGHIENG_TREN = .64, .77          # sin góc nhìn chúc: camera ngang không quá 40 độ, camera trên ít nhất 50 độ


def _dua_ve(H, K):
    """Phép phối cảnh (mặt phẳng -> hình) thành chỗ đứng của camera."""
    A = np.linalg.solve(K, H)
    A /= (np.linalg.norm(A[:, 0]) + np.linalg.norm(A[:, 1])) / 2
    if A[2, 2] < 0:
        A = -A
    R = np.c_[A[:, 0], A[:, 1], np.cross(A[:, 0], A[:, 1])]
    u, _, v = np.linalg.svd(R)
    return u @ v, A[:, 2]


DOC = [v[np.abs(THUA[2][:, 0]) > .5] for v in THUA]                         # các nét có x không đổi


def net_dam(anh, M, w=(0, 0, 0)):
    """Theo chỗ đứng M thì nét đậm nhất đang nằm ở đường kẻ x bằng mấy ô: 0 là đúng, None là không thấy nét nào đậm hẳn (đang bị che)."""
    X, co = dat_tuong(DOC[0], w), anh.shape[1::-1]
    g = np.nonzero(trong_goc(M, X, co))[0]
    if len(g) < 20:
        return None
    p, a, b = (chieu(M, X[g] + q)[0] for q in (0, DOC[1][g], DOC[2][g] * OC))
    t = (a - p) / np.maximum(np.linalg.norm(a - p, axis=1), 1e-9)[:, None]
    n = np.c_[-t[:, 1], t[:, 0]]
    kc = np.abs(((b - p) * n).sum(1))
    o = (kc > 8) & (p > 4).all(1) & (p < np.array(co) - 5).all(1)
    return tim_dam(do_dam(anh, p[o], t[o], n[o], kc[o]), np.round(X[g[o], 0] / OC).astype(int)) if o.sum() > 20 else None


def dung_phia(R, ngang):
    """Nền và tường đều là lưới ô vuông: lật cảnh cho tường thành nền thì mọi nét vẫn trùng. Biết mặt nào là nền nhờ camera ngang nhìn ngang, camera trên nhìn chúc xuống."""
    return abs(R[2, 2]) < NGHIENG_NGANG if ngang else R[2, 2] < -NGHIENG_TREN


# Ống kính được phép lệch số danh định chừng này: tiêu cự (phần), tâm ảnh (pixel), k1, k2. Tường: ra xa (mm), xoay, ngả (rad)
TIEN = np.array([.006, 4, 4, .03, .03])
TIEN_TUONG = np.array([1.5, .01, .01])


def giai(Q, M, w=(0, 0, 0), tuong=False, giu_kinh=False, vong=4, ban=2.5):
    """Chỉnh các camera (và tường) cho các nét kẻ trùng khít. Q: mỗi camera một bộ (X trên tờ lưới, pixel của nét thật, phương vuông góc, pixel mỗi mm).
    M: chỗ bắt đầu; M["K0"] là ống kính danh định. ban: nét lệch quá mấy lần sai số thì bớt tin. Trả về (M mới, tường mới, độ lệch còn lại của từng camera tính bằng pixel)."""
    M, w, n = [dict(m) for m in M], np.array(w, float), 11 * len(M) + 3
    for _ in range(vong):
        A, b, L = np.zeros((n, n)), np.zeros(n), []
        for i, (m, (X, q, v, pm)) in enumerate(zip(M, Q)):
            Y = dat_tuong(X, w)
            rv = cv2.Rodrigues(m["R"])[0].ravel()
            u, J = cv2.projectPoints(Y[:, None], rv, m["t"], m["K"], m["d"])
            r = ((u[:, 0] - q) * v).sum(1)
            J = (J.reshape(-1, 2, J.shape[1]) * v[:, :, None]).sum(1)
            f = m["K"][0, 0]
            Jc = np.c_[J[:, :6], (J[:, 6] + J[:, 7]) * f * TIEN[0], J[:, 8] * TIEN[1], J[:, 9] * TIEN[2], J[:, 10] * TIEN[3], J[:, 11] * TIEN[4]]
            g = (X[:, 1] > Y0 - 1)[:, None] * np.c_[np.ones(len(X)), X[:, 0], X[:, 2]] * (J[:, 3:6] @ m["R"][:, 1])[:, None] * TIEN_TUONG
            s = np.hypot(.07, SAI_IN * pm)
            k = np.maximum(ban, 1.5 * np.median(np.abs(r / s)))
            W = (1 / (1 + (r / s / k) ** 2) / s) ** 2
            h = slice(11 * i, 11 * i + 11)
            A[h, h] += (Jc * W[:, None]).T @ Jc
            A[h, -3:] += (Jc * W[:, None]).T @ g
            A[-3:, h] = A[h, -3:].T
            A[-3:, -3:] += (g * W[:, None]).T @ g
            b[h] += (Jc * W[:, None]).T @ r
            b[-3:] += (g * W[:, None]).T @ r
            le = np.array([f / m["K0"][0, 0] - 1, m["K"][0, 2] - m["K0"][0, 2], m["K"][1, 2] - m["K0"][1, 2], m["d"][0], m["d"][1]]) / TIEN
            c = np.arange(11 * i + 6, 11 * i + 11)
            A[c, c] += 1e12 if giu_kinh else 1
            b[c] += 0 if giu_kinh else le
            L.append(r)
        c = np.arange(n - 3, n)
        A[c, c] += 1 if tuong else 1e12
        b[c] += w / TIEN_TUONG if tuong else 0
        A[np.arange(n), np.arange(n)] += 1e-9
        x = -np.linalg.solve(A, b)
        for i, m in enumerate(M):
            d = x[11 * i:11 * i + 11]
            K, k = m["K"].copy(), m["d"].copy()
            K[[0, 1], [0, 1]] *= 1 + d[6] * TIEN[0]
            K[0, 2] += d[7] * TIEN[1]
            K[1, 2] += d[8] * TIEN[2]
            k[0] += d[9] * TIEN[3]
            k[1] += d[10] * TIEN[4]
            m.update(K=K, d=k, R=cv2.Rodrigues(cv2.Rodrigues(m["R"])[0].ravel() + d[:3])[0], t=m["t"] + d[3:6])
        w = w + x[-3:] * TIEN_TUONG
    return M, w, L


def _do(anh, m, L, tam, thua, w=(0, 0, 0)):
    """Đọc nét kẻ quanh chỗ dự đoán, chỉ giữ chỗ thấy rõ. Trả về bộ số cho giai() kèm số thứ tự điểm."""
    g, p, n, e, ro, pm, thay = doc_net(anh, m, L, tam, thua, w)
    return (L[0][g[thay]], (p + e[:, None] * n)[thay], n[thay], pm[thay]), g[thay]


def _chinh_mot(anh, K, R, t, L=THUA, giu_kinh=False, lan=((8, 14), (6, 8), (4, 6), (3, 4.5)), d=None, K0=None):
    """Chỉnh một camera, từ nét thưa (dễ, được lệch nhiều) tới nét dày. K: bắt đầu từ đây, K0: số danh định (không có thì chính là K)."""
    m = dict(K=np.array(K, float), K0=np.array(K if K0 is None else K0, float), d=np.zeros(5) if d is None else d, R=R, t=np.asarray(t, float))
    for i, (tam, thua) in enumerate(lan):
        q, _ = _do(anh, m, L, tam, thua)
        if len(q[0]) < 60:
            return None
        (m,), _, _ = giai([q], [m], giu_kinh=giu_kinh or i < len(lan) - 2, ban=(20, 10, 5, 3)[i - len(lan)])      # đầu tiên tin mọi nét, sau mới bỏ dần nét lạ
    return m


PHANG = [v[1::3] for v in _to(-300, 300, -300, 300, False)]                 # một mặt phẳng lưới bất kỳ có nét đậm x = 0, chưa biết là nền hay tường


COT = [v[1::3] for v in _to(-300, 300, -600, 600, False)]
COT = [v[COT[3] < 1000] for v in COT]           # chỉ các nét x = const, mỗi ô một điểm


def _chan_tuong(anh, m):
    """Một mặt phẳng lưới đã chỉnh trùng hình (m). Kéo dài các nét dọc của nó ra: tới hàng nào thì nét thật hết đi theo? Đó là chân tường, vì từ đó lưới gập sang mặt kia.
    Trả về cho phía dưới và phía trên của mảng: (hàng mấy, rõ cỡ nào), hàng None là phía đó chạy ra khỏi hình mà chưa gặp chân tường."""
    g, _, _, e, _, _, thay = doc_net(anh, m, COT, 3.0, 4.5)
    r = np.floor(COT[0][g, 1] / OC).astype(int) + 60                 # điểm nằm giữa hàng r và r + 1
    v = np.where(thay & (np.abs(e) < 1.2), .4, -.6)                  # đi theo thì được điểm, không thì mất điểm; vật che bớt cũng không sao
    d = np.bincount(r, v, 120)
    ra = []
    for d, doi in ((d[59::-1], lambda k: -k), (d[60:], lambda k: k)):
        c = np.r_[0, np.cumsum(d)]
        k = int(c.argmax())
        sau = float(c[k] - c[k:].min())
        ra.append((doi(k), min(sau, float(c[k]))) if sau > 8 and k > 2 else (None, 0.0))
    return ra


def _cho(anh, ds, px, K, ngang):
    """Mảng lưới đã đọc được (ds: chỉ số nguyên, px: pixel) có thể nằm ở những chỗ nào trên nền hay trên tường. Nét đậm x = 0 cho biết ngay cột nào là cột nào; chỉnh cho mảng
    trùng khít hình rồi kéo dài nét của nó tới chân tường thì biết hàng nào là hàng nào. Còn lại: mảng này là nền hay tường, xuôi hay ngược. Trả về [(rõ cỡ nào, chỗ đứng của camera)]."""
    M = cv2.findHomography(ds.astype(float), px, 0)[0]
    t = np.r_[ds.mean(0), 1]
    if np.linalg.det(M) / (M[2] @ t) ** 3 > 0:  # lưới bị lật gương: nhìn từ mặt trước thì không thể thế
        ds = ds * [-1, 1]
        M = cv2.findHomography(ds.astype(float), px, 0)[0]
    D, so = [], []                              # đo độ đậm của mọi nét, theo cả hai chiều
    co = set(map(tuple, ds.tolist()))
    for c in (0, 1):
        e = np.eye(2)[1 - c]                    # đi dọc nét thì chỉ số này đổi
        g = np.array([d for d in ds if tuple(int(v) for v in d + e) in co]).reshape(-1, 2)
        for s in (.35, .5, .65):
            if len(g):
                a, b, k = (luoi.chieu(M, g + s * e + q) for q in (np.zeros(2), .1 * e, np.eye(2)[c]))
                t = (b - a) / np.maximum(np.linalg.norm(b - a, axis=1), 1e-9)[:, None]
                n = np.c_[-t[:, 1], t[:, 0]]
                kc = np.abs(((k - a) * n).sum(1))
                o = (kc > 8) & (a > 4).all(1) & (a < np.array(anh.shape[1::-1]) - 5).all(1)
                D.append(do_dam(anh, a[o], t[o], n[o], kc[o])); so.append(g[o, c] + 1000 * c)
    k = tim_dam(np.concatenate(D), np.concatenate(so)) if D else None
    if k is None:
        return []
    c, k = (1, k - 1000) if k > 500 else (0, k)
    q = ds - np.eye(2, dtype=int)[c] * k        # nét đậm thành số 0
    q = np.c_[q[:, 1], -q[:, 0]] if c else q    # và thành trục x = 0
    q = q - [0, int(round(q[:, 1].mean()))]
    m = _chinh_mot(anh, K, *_dua_ve(cv2.findHomography(q * OC, px, 0)[0], K), L=PHANG)
    if m is None:
        return []
    ra, chan = [], _chan_tuong(anh, m)
    n = dict(zip("Rt", _dua_ve(m["K"] @ np.c_[m["R"][:, :2], m["t"]], K)), K=K, d=np.zeros(5))      # chỉ một mặt phẳng thì tiêu cự đo không chắc: thử cả chỗ đứng tính theo ống kính danh định
    for dau in (1, -1):
        for X in (np.diag([dau, dau, 1.]), np.array([[dau, 0, 0], [0, 0, dau], [0, -1., 0]])):      # toạ độ thật -> toạ độ trên mảng: coi là nền, coi là tường
            R, tuong = m["R"] @ X, X[2, 1] != 0
            k, ro = chan[(dau > 0) != tuong]    # nền thì chân tường ở phía y lớn, tường thì ở phía z nhỏ
            if k is None or not dung_phia(R, ngang):
                continue
            L = [dict(M, R=M["R"] @ X, t=M["t"] - M["R"] @ X @ ([0, Y0, -dau * k * OC] if tuong else [0, Y0 - dau * k * OC, 0])) for M in (n, m)]
            C = -R.T @ L[1]["t"]
            if C[2] > 5 and C[1] < Y0 - 5 and np.linalg.norm(C) < 3000:
                ra.append((ro, L))
    return sorted(ra, key=lambda x: -x[0])


def tim(anh, K, ngang, doan=None, noi=None):
    """anh: hình xám đã nắn méo bằng số danh định, K: ống kính danh định, ngang: đây là camera nhìn ngang (không thì là camera nhìn từ trên). Trả về dict K, d (đã chỉnh theo hình; d: phần méo còn sót), R, t, diem, hon: hơn cách đặt tốt nhì
    bao nhiêu. ValueError nếu không tìm được hay không chắc. doan: chỗ đứng lần trước (R, t), thử trước cho nhanh."""
    anh, ung = np.asarray(anh, np.float32), []

    def thu(*L, giu=False, lan=((8, 14), (5, 8), (3, 4.5))):
        """Chỉnh kỹ một cách đặt, bắt đầu từ vài chỗ gần nhau (L), giữ kết quả khớp nhất."""
        tot = None
        for M in L:
            m = _chinh_mot(anh, M["K"], M["R"], M["t"], giu_kinh=giu, lan=lan, d=M["d"], K0=M["K"] if giu else K)
            if m is None or not dung_phia(m["R"], ngang) or np.abs(np.array([m["K"][0, 0] / K[0, 0] - 1, m["K"][0, 2] - K[0, 2], m["K"][1, 2] - K[1, 2]]) / TIEN[:3]).max() > 8:
                continue                        # đòi ống kính khác hẳn số danh định: không phải cách đặt này
            s, a, b = diem_khop(anh, m)
            if tot is None or s > tot["diem"]:
                tot = dict(m, K0=np.array(K, float), diem=s, nen=a, tuong=b)
        if tot and all(np.linalg.norm(u["R"].T @ u["t"] - tot["R"].T @ tot["t"]) > 3 or np.trace(u["R"].T @ tot["R"]) < 2.999 for u in ung):
            ung.append(tot)

    ro = lambda u: max(u["nen"] or 0, u["tuong"] or 0) if min(u["nen"] or 0, u["tuong"] or 0) > RO_IT else 0
    if doan is not None:
        thu(dict(R=doan[0], t=doan[1], K=K, d=np.zeros(5)), lan=((8, 14), (6, 8), (4, 6), (3, 4.5)))
    thay = 0
    if not ung or ro(ung[0]) < RO:
        import to_luoi
        ung.clear()
        cu = []
        for _, H, v in luoi.tim_tho(anh.clip(0, 255).astype(np.uint8), K, 3)[:6]:
            ds, px = to_luoi.lan(anh, H, v)
            if ds is None or len(ds) < 40:
                continue
            thay += 1
            dau = np.r_[len(ds), px.min(0), px.max(0)]
            if any(np.abs(dau - c).max() < 12 for c in cu):        # vẫn là mảng lưới vừa xét
                continue
            cu.append(dau)
            L = _cho(anh, ds, px, K, ngang)
            if noi:
                noi("  mảng %d giao điểm, chân tường ở %d chỗ, rõ %s" % (len(ds), len(L), [round(x[0]) for x in L]))
            for _, M in L:
                thu(*M)
            d = sorted((u["diem"] for u in ung), reverse=True)
            if d and max(map(ro, ung)) > .75 and (len(d) < 2 or d[0] > d[1] + .1):      # đã có một cách hơn hẳn
                break
        if not ung:
            raise ValueError("không thấy lưới nào" if not thay else "thấy lưới nhưng không thấy đường kẻ đậm x = 0")
    # so với các cách đặt lệch một ô, cùng một ống kính, kể cả khi đoán theo chỗ cũ
    u = max(ung, key=lambda u: u["diem"])
    k = net_dam(anh, u)
    if k:                                       # camera bị dời đúng chừng một ô thì lưới vẫn trùng, chỉ nét đậm nằm sai chỗ
        u = dict(u, t=u["t"] + u["R"] @ [k * OC, 0, 0])
        k = net_dam(anh, u)
    if k != 0:
        raise ValueError("không thấy rõ đường kẻ đậm x = 0")
    ung = [u]
    for y in (-OC, OC):
        thu(dict(u, t=u["t"] + u["R"] @ [0, y, 0]), giu=True, lan=((4, 8), (3, 4.5)))
    ung.sort(key=lambda u: -u["diem"])
    u = dict(ung[0], hon=ung[0]["diem"] - (ung[1]["diem"] if len(ung) > 1 else 0))
    if noi:
        noi("  điểm %.2f, hơn cách nhì %.2f, thấy nét nền %s, nét tường %s" % (u["diem"], u["hon"], u["nen"], u["tuong"]))
    if ro(u) < RO:
        raise ValueError("thấy lưới nhưng không khớp với nền và tường chuẩn (khớp %.0f %%)" % (100 * ro(u)))
    if u["hon"] < .06:
        raise ValueError("không phân biệt được chân tường nằm ở đường kẻ nào")
    return u


# ---------- cân chỉnh chung hai camera
def _giao_diem():
    """Mỗi giao điểm của nền và tường: toạ độ, và số thứ tự (trong LUOI) của các điểm nét sát nó: hai điểm trên đường này, hai điểm trên đường kia (-1: không có)."""
    X, L, goc = [], [], 0
    for (a0, a1, b0, b1), dung in ((NEN_RONG, False), (TUONG_RONG, True)):
        n, m = round((a1 - a0) / OC), round((b1 - b0) / OC)
        for i in range(n + 1):
            for j in range(m + 1):
                a, b = a0 + i * OC, b0 + j * OC
                X.append([a, Y0, b] if dung else [a, b, 0])
                p, q = goc + i * 3 * m + 3 * j, goc + (n + 1) * 3 * m + j * 3 * n + 3 * i
                L.append([p - 1 if j else -1, p if j < m else -1, q - 1 if i else -1, q if i < n else -1])
        goc += (n + 1) * 3 * m + (m + 1) * 3 * n
    return np.array(X, float), np.array(L)


NUT, NUT_NET = _giao_diem()


def doc_nut(anh, m, w):
    """Giao điểm nằm ở pixel nào, tính từ các đoạn nét sát quanh nó. Trả về (pixel, có đọc được không) cho mọi giao điểm trong NUT."""
    g, p, n, e, _, _, thay = doc_net(anh, m, LUOI, 3.0, 4.5, w)
    E, V = np.full(len(LUOI[0]), np.nan), np.zeros((len(LUOI[0]), 2))
    E[g[thay]], V[g] = e[thay], n
    d = lambda k: (np.where(NUT_NET[:, k] >= 0, E[NUT_NET[:, k]], np.nan), V[NUT_NET[:, k]])
    r, v = [], []
    for a, b in ((0, 1), (2, 3)):
        (ea, va), (eb, vb) = d(a), d(b)
        co = np.isfinite(np.c_[ea, eb])
        r.append(np.where(co.any(1), np.nansum(np.c_[ea, eb], 1) / np.maximum(co.sum(1), 1), np.nan))
        v.append(np.where(co[:, :1], va, vb))
    D = v[0][:, 0] * v[1][:, 1] - v[0][:, 1] * v[1][:, 0]
    ok = np.isfinite(r[0]) & np.isfinite(r[1]) & (np.abs(D) > .1)
    q = chieu(m, dat_tuong(NUT, w))[0]
    D = np.where(ok, D, 1)
    dx, dy = (r[0] * v[1][:, 1] - r[1] * v[0][:, 1]) / D, (r[1] * v[0][:, 0] - r[0] * v[1][:, 0]) / D
    return q + np.where(ok[:, None], np.c_[dx, dy], 0), ok


def tia(m, q):
    n = cv2.undistortPointsIter(np.asarray(q, float).reshape(-1, 1, 2), m["K"], m["d"], None, None, (3, 30, 1e-9))[:, 0]
    v = np.c_[n, np.ones(len(n))] @ m["R"]
    return -m["R"].T @ m["t"], v / np.linalg.norm(v, axis=1)[:, None]


def giao(A, B, pa, pb):
    """Điểm gần nhất giữa hai tia nhìn của hai camera."""
    (oa, va), (ob, vb) = tia(A, pa), tia(B, pb)
    n, w = np.cross(va, vb), ob - oa
    l = np.maximum((n ** 2).sum(1), 1e-12)
    return (oa + va * ((np.cross(w, vb) * n).sum(1) / l)[:, None] + ob + vb * ((np.cross(w, va) * n).sum(1) / l)[:, None]) / 2


def chinh(anh, M, giu_kinh=False, noi=None):
    """Chỉnh chung hai camera. anh, M: hai phần tử (hình đã nắn méo bằng số danh định, kết quả của tim()). Trả về (M, tường, kiểm).
    kiểm: đo lại các giao điểm bằng cả hai camera rồi so với chỗ đúng của chúng trên tờ lưới, chỉ chấm ở nửa tờ KHÔNG dùng để chỉnh."""
    anh, w = [np.asarray(a, np.float32) for a in anh], np.zeros(3)
    for tam, thua, ban in ((4, 7, 10), (3, 4.5, 4), (3, 4.5, 2.5)):
        Q = [_do(a, m, LUOI if ban < 3 else THUA_RONG, tam, thua, w) for a, m in zip(anh, M)]
        M, w, r = giai([q for q, _ in Q], M, w, True, giu_kinh, ban=ban)
    nut = [doc_nut(a, m, w) for a, m in zip(anh, M)]
    ca_hai = nut[0][1] & nut[1][1]
    sai = []
    for trai in (True, False):                  # chỉnh bằng nửa trái, chấm nửa phải, rồi đổi lại
        nua = [tuple(v[(q[0][:, 0] < 0) == trai] for v in q) for q, _ in Q]
        Mn, wn, _ = giai(nua, M, w, True, giu_kinh)
        g = ca_hai & ((NUT[:, 0] > 0) == trai)
        if g.sum() > 5:
            sai.append(np.linalg.norm(giao(*Mn, nut[0][0][g], nut[1][0][g]) - dat_tuong(NUT[g], wn), axis=1))
    sai = np.concatenate(sai) if sai else np.array([99.0])
    lech = [float(np.median(np.abs(((chieu(m, dat_tuong(q[0], w))[0] - q[1]) * q[2]).sum(1)) / q[3])) for m, (q, _) in zip(M, Q)]
    k = dict(giao_diem=int(ca_hai.sum()), sai=round(float(np.median(sai)), 3), sai_90=round(float(np.percentile(sai, 90)), 3), net_ngang=len(Q[0][0][0]), net_tren=len(Q[1][0][0]),
             lech_ngang=round(lech[0], 3), lech_tren=round(lech[1], 3), tuong=[round(w[0], 2), round(np.degrees(w[1]), 3), round(np.degrees(w[2]), 3)])
    if noi:
        noi("  đo lại %(giao_diem)d giao điểm bằng hai camera: sai giữa %(sai).3f mm, 90 %% dưới %(sai_90).3f mm; nét kẻ lệch %(lech_ngang).3f và %(lech_tren).3f mm; tường %(tuong)s" % k)
    return M, w, k


def gop_kinh(m, K0, D0, co):
    """Hình đã nắn bằng (K0, D0) mà vẫn còn sót méo (m): gộp lại thành một ống kính duy nhất cho hình gốc. Trả về (K, D, lệch nhiều nhất bao nhiêu pixel)."""
    x, y = np.meshgrid(np.linspace(0, co[0] - 1, 33), np.linspace(0, co[1] - 1, 25))
    X = cv2.undistortPointsIter(np.c_[x.ravel(), y.ravel()].reshape(-1, 1, 2), m["K"], m["d"], None, None, (3, 50, 1e-10))[:, 0]
    X = np.c_[X, np.ones(len(X))]
    q = cv2.projectPoints(np.c_[(np.c_[x.ravel(), y.ravel(), np.ones(x.size)] @ np.linalg.inv(K0).T)[:, :2], np.ones(x.size)], np.zeros(3), np.zeros(3), K0, D0)[0][:, 0]
    trong = (q > -20).all(1) & (q < np.array(co) + 20).all(1)
    X, q = X[trong], q[trong]
    K, D = m["K"].copy(), np.r_[np.ravel(D0), np.zeros(5)][:5].astype(float)
    for _ in range(30):
        u, J = cv2.projectPoints(X[:, None], np.zeros(3), np.zeros(3), K, D)
        J = J.reshape(-1, 2, J.shape[1])
        J = np.c_[(J[:, :, 6] + J[:, :, 7]).reshape(-1, 1), J[:, :, 8:14].reshape(-1, 6)]          # tiêu cự chung, tâm ảnh, k1 k2 p1 p2
        s = np.array([1, 1, 1, 1e-3, 1e-3, 1e-3, 1e-3])
        d = np.linalg.lstsq(np.r_[J * s, 1e-6 * np.eye(7)], np.r_[(q - u[:, 0]).ravel(), np.zeros(7)], rcond=None)[0] * s
        K[[0, 1], [0, 1]] += d[0]
        K[0, 2] += d[1]
        K[1, 2] += d[2]
        D[:4] += d[3:]
    u = cv2.projectPoints(X[:, None], np.zeros(3), np.zeros(3), K, D)[0][:, 0]
    return K, D, float(np.linalg.norm(u - q, axis=1).max())


# ---------- lúc đang chạy: camera còn đứng yên không
def do_troi(anh, m, w):
    """Từ lúc cân chỉnh tới giờ camera xoay đi bao nhiêu (rad, trong hệ của nó). None: không thấy đủ nét ở đúng chỗ, tức là camera đã bị dời xa hoặc đang bị che.
    anh: hình xám khớp với ống kính trong m (camera trên: hình gốc). Vật che một phần cũng được vì có cả nét trên tường."""
    g, p, n, e, _, pm, thay = doc_net(np.asarray(anh, np.float32), m, THUA, 4.0, 5.0, w)
    if thay.sum() < 120 or net_dam(np.asarray(anh, np.float32), m, w):      # đủ nét mà nét đậm lại nằm chỗ khác: camera đã dời đúng một ô
        return None
    Y, v, f = dat_tuong(THUA[0][g[thay]], w) @ m["R"].T + m["t"], n[thay], m["K"][0, 0]
    x, y, e = Y[:, 0] / Y[:, 2], Y[:, 1] / Y[:, 2], e[thay]
    # xoay camera thêm góc nhỏ thì nét dời bao nhiêu
    J = f * (np.c_[-x * y, 1 + x * x, -y] * v[:, :1] + np.c_[-1 - y * y, x * y, x] * v[:, 1:])
    r, a = e, np.zeros(3)
    for _ in range(6):
        W = 1 / (1 + ((r - J @ a) / max(.4, 1.5 * np.median(np.abs(r - J @ a)))) ** 2) ** 2
        a = np.linalg.solve((J * W[:, None]).T @ J + 1e-6 * np.eye(3), (J * W[:, None]).T @ r)
    dung = (np.abs(e - J @ a) < 1).sum() / len(thay)
    return a if dung > .15 and np.abs(a).max() * f < 4 else None
