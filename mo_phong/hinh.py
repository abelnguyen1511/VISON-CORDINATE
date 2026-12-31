"""Các khối hình cơ bản (mm). Mỗi mảnh lưới giữ sẵn toạ độ, pháp tuyến và toạ độ vân theo từng góc tam giác, xếp (n, 3, ...)."""
import numpy as np


class Manh:
    """V (n,3,3) đỉnh, N (n,3,3) pháp tuyến, UV (n,3,2), vl vật liệu, ma số hiệu nhãn (0: không gắn nhãn)."""
    __slots__ = ("V", "N", "UV", "vl", "ma")

    def __init__(s, V, N, UV=None, vl=None, ma=0):
        s.V, s.N = np.asarray(V, np.float32), np.asarray(N, np.float32)
        s.UV = np.zeros((len(s.V), 3, 2), np.float32) if UV is None else np.asarray(UV, np.float32)
        s.vl, s.ma = vl, ma

    def dat(s, R=None, t=(0, 0, 0), ma=None, vl=None):
        R = np.eye(3) if R is None else np.asarray(R)
        return Manh(s.V @ R.T.astype(np.float32) + np.asarray(t, np.float32), s.N @ R.T.astype(np.float32), s.UV, vl or s.vl, s.ma if ma is None else ma)


def quay(x=0, y=0, z=0):
    """Ma trận quay: quanh X, rồi Y, rồi Z (độ)."""
    a, b, c = np.radians([x, y, z])
    ca, sa, cb, sb, cc, sc = np.cos(a), np.sin(a), np.cos(b), np.sin(b), np.cos(c), np.sin(c)
    return np.array([[cc, -sc, 0], [sc, cc, 0], [0, 0, 1]]) @ np.array([[cb, 0, sb], [0, 1, 0], [-sb, 0, cb]]) @ np.array([[1, 0, 0], [0, ca, -sa], [0, sa, ca]])


def huong_toi(z, len_=(0, 0, 1)):
    """Ma trận có cột 0 là hướng z cho trước (trục X của vật quay về hướng đó)."""
    x = np.asarray(z, float) / np.linalg.norm(z)
    y = np.cross(len_, x)
    y = np.cross((0, 1, 0), x) if np.linalg.norm(y) < 1e-3 else y
    y /= np.linalg.norm(y)
    return np.stack([x, y, np.cross(x, y)], 1)


def phap_mat(V):
    n = np.cross(V[:, 1] - V[:, 0], V[:, 2] - V[:, 0])
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


def phap_goc(V, F, goc=40):
    """Pháp tuyến từng góc tam giác, làm trơn giữa các mặt lệch nhau dưới `goc` độ, giữ cạnh sắc."""
    T = V[F]
    a = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    n = a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12)
    _, u = np.unique(np.round(V, 4), axis=0, return_inverse=True)
    g = u.ravel()[F].ravel()                                     # đỉnh trùng chỗ coi là một
    th = np.argsort(g, kind="stable")
    s, dau, dem = np.unique(g[th], return_index=True, return_counts=True)
    mat = th // 3
    # ghép từng cặp (góc, mặt cùng đỉnh)
    k = np.repeat(np.arange(len(s)), dem)
    lap = dem[k]
    i = np.repeat(np.arange(len(th)), lap)
    j = np.concatenate([np.arange(d, d + c) for d, c in zip(np.repeat(dau, dem), lap)]) if len(th) < 4e5 else i
    ok = (n[mat[i]] * n[mat[j]]).sum(1) > np.cos(np.radians(goc))
    N = np.zeros((len(th), 3))
    np.add.at(N, th[i[ok]], a[mat[j[ok]]])
    N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)
    return N.reshape(-1, 3, 3)


def tu_luoi(V, F, goc=40, uv=None, vl=None):
    V, F = np.asarray(V, float), np.asarray(F)
    return Manh(V[F], phap_goc(V, F, goc), uv, vl)


def uv_hop(M, co=100.0, dich=(0, 0)):
    """Dán vân theo ba hướng: mỗi tam giác lấy hướng nó quay về nhiều nhất. co: số mm ứng với một lần vân."""
    n = np.abs(phap_mat(M.V)).argmax(1)
    a = np.array([[1, 2], [0, 2], [0, 1]])[n]
    M.UV = (np.take_along_axis(M.V, np.repeat(a[:, None], 3, 1), 2) / co + dich).astype(np.float32)
    return M


def _luoi(P, N, U, vong=False):
    """Lưới chữ nhật các điểm (a, b, 3) thành tam giác, mặt ngoài theo hướng N."""
    a, b = P.shape[:2]
    i, j = np.meshgrid(np.arange(a - 1), np.arange(b if vong else b - 1), indexing="ij")
    i, j = i.ravel(), j.ravel()
    j1 = (j + 1) % b
    F = np.concatenate([np.stack([i * b + j, (i + 1) * b + j, (i + 1) * b + j1], 1), np.stack([i * b + j, (i + 1) * b + j1, i * b + j1], 1)])
    P, N = P.reshape(-1, 3), N.reshape(-1, 3)
    V = P[F]
    UV = U.reshape(-1, 2)[F].copy()
    if vong:                                                     # chỗ khép vòng: vân chạy tiếp, không quay ngược
        d = UV[..., 1].max(1) - UV[..., 1].min(1) > .5
        w = UV[d, :, 1]
        UV[d, :, 1] = np.where(w < .5, w + 1, w)
    ng = np.cross(V[:, 1] - V[:, 0], V[:, 2] - V[:, 0])
    dt = np.linalg.norm(ng, axis=1)
    dao = (ng * N[F].mean(1)).sum(1) < 0
    F[dao] = F[dao][:, [0, 2, 1]]
    UV[dao] = UV[dao][:, [0, 2, 1]]
    giu = dt > 1e-8
    return P[F[giu]], N[F[giu]], UV[giu]


def hop(dx, dy, dz, r=0.0, n=3, vl=None):
    """Hộp dx x dy x dz, đáy ở z = 0, tâm đáy ở gốc, cạnh bo bán kính r."""
    h = np.array([dx, dy, dz]) / 2
    r = min(r, h.min() * .999)
    V, N, UV = [], [], []
    for k in range(3):
        a, b = [(1, 2), (2, 0), (0, 1)][k]
        for s in (-1, 1):
            if r > 0:
                g = r * np.tan(np.linspace(0, np.pi / 4, n + 1))  # chia đều theo góc, mỗi mặt ôm nửa góc bo
                qa = np.concatenate([-(h[a] - r) - g[::-1], h[a] - r + g])
                qb = np.concatenate([-(h[b] - r) - g[::-1], h[b] - r + g])
            else:
                qa, qb = np.array([-h[a], h[a]]), np.array([-h[b], h[b]])
            A, B = np.meshgrid(qa, qb, indexing="ij")
            P = np.zeros(A.shape + (3,))
            P[..., a], P[..., b], P[..., k] = A, B, s * h[k]
            if r > 0:
                T = np.clip(P, -(h - r), h - r)
                D = P - T
                D /= np.maximum(np.linalg.norm(D, axis=2, keepdims=True), 1e-9)
                P, M = T + r * D, D
            else:
                M = np.zeros_like(P); M[..., k] = s
            U = np.stack([(A + h[a]) / (2 * h[a]), (B + h[b]) / (2 * h[b])], -1)
            v, m, u = _luoi(P, M, U)
            V.append(v); N.append(m); UV.append(u)
    V = np.concatenate(V)
    V[..., 2] += h[2]
    return Manh(V, np.concatenate(N), np.concatenate(UV), vl)


def tien(x, r, n=32, vl=None, goc=35):
    """Khối tròn xoay quanh trục X: bán kính r[i] tại x[i]. Cạnh gãy hơn `goc` độ thì giữ sắc. UV: u dọc trục 0..1, v vòng quanh 0..1."""
    x, r = np.asarray(x, float), np.asarray(r, float)
    d = np.stack([np.diff(x), np.diff(r)], 1)
    giu = np.linalg.norm(d, axis=1) > 1e-9
    a = np.arange(n) * 2 * np.pi / n
    ca, sa = np.cos(a), np.sin(a)
    n2 = np.stack([-d[:, 1], d[:, 0]], 1) / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)     # pháp tuyến 2D của từng đoạn
    s = 1.0 if (np.diff(x) * (r[1:] + r[:-1])).sum() >= 0 else -1.0
    n2 *= s
    V, N, UV = [], [], []
    L = max(np.ptp(x), 1e-6)
    for i in np.nonzero(giu)[0]:
        m0 = n2[i] + (n2[i - 1] if i > 0 and giu[i - 1] and n2[i] @ n2[i - 1] > np.cos(np.radians(goc)) else 0)
        m1 = n2[i] + (n2[i + 1] if i + 1 < len(n2) and giu[i + 1] and n2[i] @ n2[i + 1] > np.cos(np.radians(goc)) else 0)
        P = np.stack([np.stack([np.full(n, x[k]), r[k] * ca, r[k] * sa], 1) for k in (i, i + 1)])
        M = np.stack([np.stack([np.full(n, m[0]), m[1] * ca, m[1] * sa], 1) / np.linalg.norm(m) for m in (m0, m1)])
        U = np.stack([np.stack([np.full(n, (x[k] - x.min()) / L), a / (2 * np.pi)], 1) for k in (i, i + 1)])
        v, m, u = _luoi(P, M, U, True)
        V.append(v); N.append(m); UV.append(u)
    return Manh(np.concatenate(V), np.concatenate(N), np.concatenate(UV), vl)


def ong(P, r, n=12, vl=None, bit=True):
    """Ống dọc theo các điểm P, bán kính r (một số, hoặc mỗi điểm một số), hai đầu bo tròn."""
    P = np.asarray(P, float)
    r = np.broadcast_to(np.asarray(r, float), len(P)).copy()
    T = np.gradient(P, axis=0)
    T /= np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-9)
    if bit:
        g = np.linspace(0, np.pi / 2, 4)[:-1]
        P0 = [P[0] - T[0] * r[0] * np.cos(q) for q in g]
        P1 = [P[-1] + T[-1] * r[-1] * np.cos(q) for q in g[::-1]]
        r = np.concatenate([np.maximum(r[0] * np.sin(g), 1e-3), r, np.maximum(r[-1] * np.sin(g[::-1]), 1e-3)])
        P = np.concatenate([P0, P, P1])
        T = np.concatenate([np.repeat(T[:1], 3, 0), T, np.repeat(T[-1:], 3, 0)])
    e = np.cross(T[0], [0, 0, 1.0] if abs(T[0][2]) < .9 else [1.0, 0, 0])
    E = []
    for t in T:                                                  # khung mang theo dọc ống, không xoắn
        e = e - t * (e @ t)
        e /= np.linalg.norm(e)
        E.append(e)
    E = np.array(E)
    B = np.cross(T, E)
    a = np.arange(n) * 2 * np.pi / n
    D = np.cos(a)[None, :, None] * E[:, None] + np.sin(a)[None, :, None] * B[:, None]
    X = P[:, None] + r[:, None, None] * D
    dr = np.gradient(r) / np.maximum(np.linalg.norm(np.gradient(P, axis=0), axis=1), 1e-9)
    N = D - T[:, None] * np.clip(dr, -5, 5)[:, None, None]
    N /= np.linalg.norm(N, axis=2, keepdims=True)
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    U = np.stack([np.repeat(s[:, None] / max(s[-1], 1e-6), n, 1), np.repeat(a[None] / (2 * np.pi), len(P), 0)], -1)
    return Manh(*_luoi(X, N, U, True), vl)


def cau(c, r, n=16, vl=None):
    """Khối cầu hoặc bầu dục, tâm c, bán kính r (một hoặc ba số)."""
    t, a = np.linspace(0, np.pi, n // 2 + 1), np.arange(n) * 2 * np.pi / n
    D = np.stack([np.sin(t)[:, None] * np.cos(a), np.sin(t)[:, None] * np.sin(a), np.repeat(np.cos(t)[:, None], n, 1)], -1)
    r = np.broadcast_to(np.asarray(r, float), 3)
    N = D / r
    N /= np.linalg.norm(N, axis=2, keepdims=True)
    U = np.stack([np.repeat(t[:, None] / np.pi, n, 1), np.repeat(a[None] / (2 * np.pi), len(t), 0)], -1)
    return Manh(*_luoi(D * r + c, N, U, True), vl)


def tam(rong, cao, z=0.0, vl=None, lap=(1, 1)):
    """Tấm phẳng nằm ngang, mặt hướng lên; UV 0..lap."""
    a, b = rong / 2, cao / 2
    V = np.array([[-a, -b, z], [a, -b, z], [a, b, z], [-a, b, z]])
    U = np.array([[0, lap[1]], [lap[0], lap[1]], [lap[0], 0], [0, 0]], float)
    F = np.array([[0, 1, 2], [0, 2, 3]])
    return Manh(V[F], np.tile([0, 0, 1.0], (2, 3, 1)), U[F], vl)


def mat_song(X, Y, Z, vl=None, lap=(1, 1)):
    """Mặt cong z = Z(x, y) trên lưới X, Y (a, b)."""
    P = np.stack([X, Y, Z], -1)
    N = np.cross(np.gradient(P, axis=0), np.gradient(P, axis=1))
    N /= np.maximum(np.linalg.norm(N, axis=2, keepdims=True), 1e-12)
    N *= np.sign(N[..., 2:3].mean() or 1)
    a, b = X.shape
    U = np.stack(np.meshgrid(np.linspace(0, lap[0], a), np.linspace(0, lap[1], b), indexing="ij"), -1)
    return Manh(*_luoi(P, N, U), vl)


def _tai_cat(P):
    """Cắt tai: đa giác đơn (ngược chiều kim đồng hồ) thành tam giác."""
    i, F = list(range(len(P))), []
    k = 0
    while len(i) > 3 and k < 4000:
        k += 1
        for j in range(len(i)):
            a, b, c = i[j - 1], i[j], i[(j + 1) % len(i)]
            u, v = P[b] - P[a], P[c] - P[b]
            if u[0] * v[1] - u[1] * v[0] <= 1e-9:
                continue
            T = np.array([P[a], P[b], P[c]])
            o = [q for q in i if q not in (a, b, c)]
            if o:
                Q = P[o]
                d = [(T[(m + 1) % 3, 0] - T[m, 0]) * (Q[:, 1] - T[m, 1]) - (T[(m + 1) % 3, 1] - T[m, 1]) * (Q[:, 0] - T[m, 0]) for m in range(3)]
                if ((d[0] >= -1e-9) & (d[1] >= -1e-9) & (d[2] >= -1e-9)).any():
                    continue
            F.append((a, b, c)); i.pop(j)
            break
        else:
            break
    if len(i) >= 3:
        F += [(i[0], i[m], i[m + 1]) for m in range(1, len(i) - 1)]
    return np.array(F)


def dun(P, dz, vl=None, vat=0.0):
    """Đùn đa giác P (n, 2) lên cao dz, đáy z = 0; vat: vát cạnh trên (mm)."""
    P = np.asarray(P, float)
    if (np.roll(P[:, 0], -1) * P[:, 1] - P[:, 0] * np.roll(P[:, 1], -1)).sum() > 0:
        P = P[::-1]
    F, n = _tai_cat(P), len(P)
    c, co = P.mean(0), np.ptp(P, 0).max()
    uv = lambda Q: (Q - c) / co + .5
    q = P
    if vat > 0:                                                  # thu nhỏ theo pháp tuyến cạnh
        e = np.roll(P, -1, 0) - P
        m = np.stack([e[:, 1], -e[:, 0]], 1) / np.maximum(np.linalg.norm(e, axis=1, keepdims=True), 1e-9)
        k = m + np.roll(m, 1, 0)
        q = P - k / np.maximum((k * k).sum(1, keepdims=True), .3) * 2 * vat
    V = [np.dstack([q[F], np.full(F.shape, dz)]), np.dstack([P[F], np.zeros(F.shape)])[:, [0, 2, 1]]]
    U = [uv(q[F]), uv(P[F])[:, [0, 2, 1]]]
    tang = [(P, 0, P, dz - vat)] + ([(P, dz - vat, q, dz)] if vat > 0 else [])
    for a, za, b, zb in tang:
        i, j = np.arange(n), (np.arange(n) + 1) % n
        A0, A1, B0, B1 = np.c_[a[i], np.full(n, za)], np.c_[a[j], np.full(n, za)], np.c_[b[i], np.full(n, zb)], np.c_[b[j], np.full(n, zb)]
        V += [np.stack([A0, A1, B1], 1), np.stack([A0, B1, B0], 1)]
        t = np.linspace(0, 1, n + 1)
        u = lambda s, z: np.stack([s, np.full(n, z / max(dz, 1e-6))], 1)
        U += [np.stack([u(t[:-1], za), u(t[1:], za), u(t[1:], zb)], 1), np.stack([u(t[:-1], za), u(t[1:], zb), u(t[:-1], zb)], 1)]
    V = np.concatenate(V)
    return Manh(V, np.repeat(phap_mat(V)[:, None], 3, 1), np.concatenate(U), vl)


def gop(L, vl=None, ma=None):
    """Nhiều mảnh cùng vật liệu thành một."""
    return Manh(np.concatenate([m.V for m in L]), np.concatenate([m.N for m in L]), np.concatenate([m.UV for m in L]), vl or L[0].vl, L[0].ma if ma is None else ma)


def da_tri(f, lo, hi, buoc):
    """Mặt f = 0 của trường khoảng cách f(P) (âm ở trong) thành lưới trơn (surface nets). Dùng để nặn bàn tay."""
    ax = [np.arange(a, b + buoc, buoc) for a, b in zip(lo, hi)]
    sh = tuple(len(a) for a in ax)
    G = np.stack(np.meshgrid(*ax, indexing="ij"), -1)
    D = f(G.reshape(-1, 3)).reshape(sh)
    t = D < 0
    o = np.zeros(tuple(s - 1 for s in sh), np.int8)
    for i in (0, 1):
        for j in (0, 1):
            for k in (0, 1):
                o += t[i:sh[0] - 1 + i, j:sh[1] - 1 + j, k:sh[2] - 1 + k]
    I = np.argwhere((o > 0) & (o < 8))
    so = -np.ones(o.shape, np.int64)
    so[tuple(I.T)] = np.arange(len(I))
    tong, dem = np.zeros((len(I), 3)), np.zeros(len(I))
    for k in range(3):                                           # điểm cắt trên 12 cạnh của từng ô, lấy trung bình
        a, b = [q for q in range(3) if q != k]
        for i in (0, 1):
            for j in (0, 1):
                p = I.copy(); p[:, a] += i; p[:, b] += j
                q = p.copy(); q[:, k] += 1
                d0, d1 = D[tuple(p.T)], D[tuple(q.T)]
                c = (d0 < 0) != (d1 < 0)
                s = np.where(c, d0 / np.where(c, d0 - d1, 1), 0)
                X = p.astype(float); X[:, k] += s
                tong += X * c[:, None]; dem += c
    V = tong / np.maximum(dem, 1)[:, None] * buoc + np.asarray(lo)
    F = []
    for k in range(3):
        a, b = (k + 1) % 3, (k + 2) % 3
        s0 = [slice(None)] * 3; s1 = [slice(None)] * 3
        s0[k], s1[k] = slice(0, -1), slice(1, None)
        E = np.argwhere(t[tuple(s0)] != t[tuple(s1)])
        E = E[(E[:, a] > 0) & (E[:, b] > 0) & (E[:, a] < sh[a] - 1) & (E[:, b] < sh[b] - 1)]
        trong = t[tuple(E.T)]
        q = []
        for da, db in ((-1, -1), (0, -1), (0, 0), (-1, 0)):
            c = E.copy(); c[:, a] += da; c[:, b] += db
            q.append(so[tuple(c.T)])
        q = np.stack(q, 1)
        q[~trong] = q[~trong][:, ::-1]
        F += [q[:, [0, 1, 2]], q[:, [0, 2, 3]]]
    F = np.concatenate(F)
    e = buoc * .5
    N = np.stack([f(V + d) - f(V - d) for d in np.eye(3) * e], 1)
    N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-9)
    return V, F, N


def de_nhau(p, q):
    """Hai đa giác lồi (N, 2) có đè lên nhau không; chỉ chạm mép thì không tính. Không dùng cv2.intersectConvexConvex: đa giác nhiều cạnh thì hàm ấy ghi tràn bộ nhớ, sập cả chương trình."""
    p, q = np.asarray(p, float).reshape(-1, 2), np.asarray(q, float).reshape(-1, 2)
    if (p.max(0) <= q.min(0)).any() or (q.max(0) <= p.min(0)).any(): return False
    for a in (p, q):
        e = np.roll(a, -1, 0) - a; e = e[np.hypot(*e.T) > 1e-6]; n = np.stack([e[:, 1], -e[:, 0]]) / np.hypot(*e.T); u, v = p @ n, q @ n
        if ((u.max(0) <= v.min(0)) | (v.max(0) <= u.min(0))).any(): return False
    return True
