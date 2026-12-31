"""Ba vật của cảnh mô phỏng: giá camera (nhựa in xám), bút gel, hộp tai nghe (nhựa ngà).

Lưới lấy từ bản thiết kế và bản quét (vat_goc.npz), chi tiết hơn khối gọn mà hệ thống dùng để khớp. Màu là màu trơn, không dán ảnh chụp.
Gốc của mỗi vật ở tâm hộp bao, trục x dọc theo chiều dài: cùng quy ước với khối của hệ thống nên so được hai bên với nhau.
"""
from pathlib import Path

import numpy as np

import hinh as h

O = Path(__file__).resolve().parent
TEN = ("camera_mount", "but", "hop_tai_nghe")
KICH = {"camera_mount": (100., 46., 24.), "but": (122., 9.7, 9.7), "hop_tai_nghe": (61.04, 47.72, 24.19)}      # dài, rộng, cao của hộp bao


def cat_lat(V, N, buoc, truc=(0, 1, 2)):
    """Cắt tam giác theo các mặt phẳng cách nhau `buoc` mm, để sáng tối trên mặt lớn không bị kéo thành một dải."""
    for t in truc:
        for c in np.arange(np.ceil(V[..., t].min() / buoc) * buoc, V[..., t].max(), buoc) + 1e-3:
            d = V[..., t] - c; p = d > 0; m = p.any(1) & ~p.all(1)
            if not m.any():
                continue
            le = np.where(p[m].sum(1) == 1, p[m].argmax(1), (~p[m]).argmax(1)); r = np.arange(m.sum()); ra = []      # đỉnh đứng một mình bên kia mặt cắt
            D = np.stack([d[m][r, (le + i) % 3] for i in range(3)], 1); k1, k2 = (D[:, :1] / (D[:, :1] - D[:, i:i + 1]) for i in (1, 2))
            for A in (V, N):
                T = np.stack([A[m][r, (le + i) % 3] for i in range(3)], 1); x, y = T[:, 0] + (T[:, 1] - T[:, 0]) * k1, T[:, 0] + (T[:, 2] - T[:, 0]) * k2
                ra.append(np.concatenate([A[~m], np.stack([T[:, 0], x, y], 1), np.stack([x, T[:, 1], T[:, 2]], 1), np.stack([x, T[:, 2], y], 1)]))
            V, N = ra
    return V, N


def _luoi(ten, goc):
    z = np.load(O / "vat_goc.npz"); V, F = z[ten + "_V"].astype(float), z[ten + "_F"]
    V = V - (V.min(0) + V.max(0)) / 2; return V[F], h.phap_goc(V, F, goc)


DUONG_SINH = [(0, 0), (0, .4), (2, 1.8), (4, 2.3), (6, 2.9), (8, 3.5), (10, 4.2), (12, 4.55), (16, 4.7), (41, 4.8), (41, 5), (109, 5), (109, 4.55), (114, 4.3), (118, 3.8), (120.5, 3), (122, 1), (122, 0)]


def _but():
    """Bút theo đường sinh đo trên bút thật (cách đầu ngòi, bán kính; mm). Trả về các mảnh (V, N, màu, vật liệu)."""
    X = lambda P: (61 - np.array(P[::-1], float)[:, 0], np.array(P[::-1], float)[:, 1] * .97); L = []      # thân to nhất 9,7 mm; đầu ngòi ở +x, như khối của hệ thống
    s = lambda V: 61 - V[..., 0]; goc = lambda V: np.degrees(np.arctan2(V[..., 2], V[..., 1])) % 360

    def them(a, b, mau, vl, buoc=2.):                             # đoạn từ a tới b của đường sinh, chia nhỏ cho mịn
        P, D = [], DUONG_SINH
        for (x0, r0), (x1, r1) in zip(D[:-1], D[1:]):
            if x0 >= a and x1 <= b:
                n = max(1, int(np.ceil((x1 - x0) / buoc))); P += [(x0 + (x1 - x0) * k / n, r0 + (r1 - r0) * k / n) for k in range(n)] + [(x1, r1)]
        P = [q for k, q in enumerate(P) if not k or q != P[k - 1]]
        m = h.tien(*X(P), 32); L.append((m.V.astype(float), m.N.astype(float), np.broadcast_to(np.asarray(mau(m.V) if callable(mau) else mau, float), m.V.shape), vl))

    def than(V):                                                  # thân đen, một dải nhãn trắng có vạch
        q, a = s(V), goc(V); nhan = (q > 72) & (q < 105) & (a > 22) & (a < 100); vach = nhan & (q > 80) & (((q * .5).astype(int) % 2) == 0) & (a > 40) & (a < 85)
        return np.where(vach[..., None], .05, np.where(nhan[..., None], .62, .035)) * np.array([1, 1, .97])

    them(0, 4, (.42, .42, .44), 3)
    them(4, 12, .03, 1)
    them(12, 41, lambda V: (.13 + .07 * (np.round(s(V) / 1.25).astype(int) % 2))[..., None] * np.array([1, 1, 1.03]), 2, 1.25)
    them(41, 109, than, 1)
    them(109, 122, (.30, .30, .31), 2)
    return L


# vật liệu: độ nhám, độ bóng
VL = [dict(nham=.50, bong=1.0), dict(nham=.30, bong=1.3), dict(nham=.16, bong=1.4), dict(nham=.28, bong=2.5), dict(nham=.24, bong=1.1)]


def dung(ten):
    """(V, N, màu tuyến tính, số hiệu vật liệu) của từng góc tam giác."""
    if ten == "but":
        M = _but(); return tuple(np.concatenate([np.full(len(q[0]), q[3]) if i == 3 else q[i] for q in M]) for i in range(4))
    if ten == "camera_mount":
        V, N = cat_lat(*_luoi(ten, 25), 8.); mau, k = (.125, .127, .132), 0
    else:
        V, N = _luoi(ten, 40); mau, k = (.80, .735, .60), 4
    return V, N, np.broadcast_to(np.asarray(mau, float), V.shape), np.full(len(V), k)
