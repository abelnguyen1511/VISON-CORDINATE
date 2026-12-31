"""Vật đích: mỗi vật một thư mục factory/vat/<tên>. Danh sách vật của lần sinh này lấy từ biến môi trường VAT (thứ tự là số lớp).

Vật thường: vat.json kê các phần (tệp lưới, màu, chất liệu), xem Dich.thuong. Ba vật đầu tiên có vật liệu viết riêng, đã so với hình thật ở đúng thế đứng:

- camera_mount: lưới thiết kế, nhựa in 3D xám.
- hop_tai_nghe: lưới đo được, màu và chữ in lấy từ khoi_mau.ply sau khi bỏ phần sáng tối còn dính trong hình.
- but: đúng đường sinh của khoi.obj, nhưng tách thành từng phần thật: kim thép, côn đen, ống trong có ruột khía, thân đen có chữ, nút trong rỗng.
"""
import json
import os
import sys
import types
from pathlib import Path

import cv2
import numpy as np

import hinh as h
from ve import KIM_LOAI, NHUA, TRONG, vat_lieu

KHOI = Path(__file__).resolve().parents[1] / "vat"
KHO = Path(__file__).resolve().parent / "tam"
GOC_BA = ("camera_mount", "but", "hop_tai_nghe")                 # ba vật có vật liệu viết riêng
TEN = tuple(os.environ.get("VAT", " ".join(GOC_BA)).split())
LA_BA = TEN == GOC_BA                                            # đúng bộ gốc: giữ nguyên từng con số ngẫu nhiên để ra lại đúng hình cũ
CHAT = {"nhua": NHUA, "kim_loai": KIM_LOAI, "trong": TRONG}


def lin(c):
    """sRGB 0..1 -> tuyến tính."""
    c = np.asarray(c, float)
    return np.where(c <= .04045, c / 12.92, ((np.maximum(c, 0) + .055) / 1.055) ** 2.4)


def srgb(c):
    c = np.clip(c, 0, None)
    return np.where(c <= .0031308, 12.92 * c, 1.055 * c ** (1 / 2.4) - .055)


def _o3d():
    """Open3D mà không cần plotly và dash (hai thứ đó chỉ để vẽ trong sổ tay Jupyter)."""
    if "open3d" not in sys.modules:
        t = types.ModuleType("open3d.visualization.draw_plotly")
        t.get_plotly_fig = t.draw_plotly = t.draw_plotly_server = None
        sys.modules["open3d.visualization.draw_plotly"] = t
    import open3d
    return open3d


def ta(ten):
    """vat.json của một vật, điền sẵn chỗ thiếu."""
    d = KHOI / ten
    if not d.is_dir():
        raise SystemExit(f"chưa có vật '{ten}': tạo thư mục {d} với khoi.obj và vat.json")
    j = json.loads((d / "vat.json").read_text()) if (d / "vat.json").exists() else {}
    phan = j.get("phan") or [{k: v for k, v in dict(tep=next((t for t in ("khoi.obj", "khoi.stl", "khoi.ply") if (d / t).exists()), "khoi.obj"), **j).items() if k != "phan"}]
    for p in phan:
        if not (d / p["tep"]).exists():
            raise SystemExit(f"vật '{ten}': không thấy tệp {d / p['tep']}")
        if p.get("chat", "nhua") not in CHAT:
            raise SystemExit(f"vật '{ten}': chat phải là một trong {', '.join(CHAT)}")
    return dict(nang_g=j.get("nang_g"), phan=phan)


def _luoi_tep(tep):
    m = _o3d().io.read_triangle_mesh(str(tep))
    m.remove_duplicated_vertices()
    return np.asarray(m.vertices).copy(), np.asarray(m.triangles).copy()


def _doc(ten):
    if ten in GOC_BA:
        return _luoi_tep(KHOI / ten / "khoi.obj")
    P = [_luoi_tep(KHOI / ten / p["tep"]) for p in ta(ten)["phan"]]
    n = np.cumsum([0] + [len(V) for V, _ in P])
    V, F = np.concatenate([V for V, _ in P]), np.concatenate([F + k for (_, F), k in zip(P, n)])
    if not len(F):
        raise SystemExit(f"vật '{ten}': lưới rỗng")
    c = np.ptp(V, 0)
    if not 8 <= c.max() <= 400:
        raise SystemExit(f"vật '{ten}' dài {c.max():.3g} mm: khối phải tính bằng mm, cạnh dài nhất từ 8 tới 400 mm")
    return V, F


def _tam_khoi(V, F):
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    v = np.einsum("ij,ij->i", a, np.cross(b, c))
    return v.sum() / 6, ((a + b + c) / 4 * v[:, None]).sum(0) / v.sum()


def mat_vung(V, F, le=1.0, nho=60.0, tam=None):
    """Các mặt vật nằm vững: mặt của bao lồi có trọng tâm rọi vào trong, cách mép ít nhất le mm. Trả về [(pháp tuyến hướng xuống bàn, diện tích, độ vững)]."""
    from scipy.spatial import ConvexHull
    tam = _tam_khoi(V, F)[1] if tam is None else tam
    hl = ConvexHull(V)
    con = list(range(len(hl.equations)))
    ra = []
    while con:                                                   # gom các mặt gần như cùng hướng (dưới 3 độ)
        e = hl.equations[con[0]]
        cung = [i for i in con if hl.equations[i][:3] @ e[:3] > np.cos(np.radians(3)) and abs(hl.equations[i][3] - e[3]) < .8]
        con = [i for i in con if i not in cung]
        n = e[:3]
        idx = np.unique(hl.simplices[cung])
        x = np.cross(n, [.3, .5, .8]); x /= np.linalg.norm(x); y = np.cross(n, x)
        p = cv2.convexHull(np.c_[V[idx] @ x, V[idx] @ y].astype(np.float32))
        d = cv2.pointPolygonTest(p, (float(tam @ x), float(tam @ y)), True)
        s = cv2.contourArea(p)
        if s > nho and d > le and not any(n @ q[0] > .985 for q in ra):
            ra.append((n, s, d))
    return sorted(ra, key=lambda t: -t[1] * t[2])


def _tam_chac(V, F):
    """Trọng tâm; lưới hở hay lộn mặt thì tính trên bao lồi."""
    from scipy.spatial import ConvexHull
    hl = ConvexHull(V)
    v, tam = _tam_khoi(V, F)
    if .02 * hl.volume < abs(v) < 1.02 * hl.volume and (hl.equations[:, :3] @ tam + hl.equations[:, 3]).max() < 0:
        return tam, abs(v)
    a = V[hl.simplices]
    g = V[hl.vertices].mean(0)
    w = np.abs(np.einsum("ij,ij->i", a[:, 0] - g, np.cross(a[:, 1] - g, a[:, 2] - g)))
    return ((a.sum(1) + g) / 4 * w[:, None]).sum(0) / w.sum(), hl.volume


def _cho_kep(V, F, tam, n=1500):
    """Những chỗ hai mặt đối nhau mà ngón tay kẹp được: (tâm, trục, bề rộng) x n. Chỉ để đặt tay trong hình cho hợp lý."""
    o3d = _o3d()
    g = np.random.default_rng(3)
    T = V[F]
    N = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    s = np.linalg.norm(N, axis=1)
    T, N, s = T[s > 1e-9], (N / np.maximum(s, 1e-12)[:, None])[s > 1e-9], s[s > 1e-9]
    i = g.choice(len(T), n, p=s / s.sum())
    r = g.random((n, 2)); r[r.sum(1) > 1] = 1 - r[r.sum(1) > 1]
    P = T[i, 0] + (T[i, 1] - T[i, 0]) * r[:, :1] + (T[i, 2] - T[i, 0]) * r[:, 1:]
    q = o3d.t.geometry.RaycastingScene()
    q.add_triangles(o3d.core.Tensor(V.astype(np.float32)), o3d.core.Tensor(F.astype(np.uint32)))
    ra = []
    for dau in (-1, 1):                                          # lưới có thể lộn mặt: bắn cả hai phía, chỉ nhận tia đi trong lòng vật
        D = N[i] * dau
        k = q.cast_rays(o3d.core.Tensor(np.c_[P + D * .02, D].astype(np.float32)))
        t, m = k["t_hit"].numpy(), k["primitive_normals"].numpy()
        ok = np.isfinite(t) & (t > 1.5) & (t < 58) & (np.abs((m * D).sum(1)) > .94)
        giua = P + D * (np.where(np.isfinite(t), t, 0) / 2)[:, None]
        ok[ok] &= q.compute_occupancy(o3d.core.Tensor(giua[ok].astype(np.float32))).numpy() > .5 if ok.any() else True
        ra.append(np.c_[giua, D, t][ok])
    return np.concatenate(ra)[:600]


def _nung_hop():
    """Vân cho hộp tai nghe: sáu mặt chiếu vuông góc xếp vào một ảnh, 8 điểm ảnh mỗi mm, giá trị là màu so với nền ngà quanh nó."""
    from scipy.spatial import cKDTree
    o3d = _o3d()
    V, F = _doc("hop_tai_nghe")
    q = o3d.io.read_triangle_mesh(str(KHOI / "hop_tai_nghe/khoi_mau.ply"))
    q.compute_vertex_normals()
    P, C, N = np.asarray(q.vertices), np.asarray(q.vertex_colors), np.asarray(q.vertex_normals)
    s = o3d.t.geometry.RaycastingScene()
    s.add_triangles(o3d.core.Tensor(V.astype(np.float32)), o3d.core.Tensor(F.astype(np.uint32)))
    lo, hi, m = V.min(0) - .5, V.max(0) + .5, 8
    A, y0, o = np.full((1200, 1000, 3), .5, np.float32), 0, {}
    for k in range(3):
        a, b = [(1, 2), (0, 2), (0, 1)][k]
        for d in (-1, 1):
            w, c = int((hi[a] - lo[a]) * m), int((hi[b] - lo[b]) * m)
            X, Y = np.meshgrid(lo[a] + (np.arange(w) + .5) / m, lo[b] + (np.arange(c) + .5) / m)
            G = np.zeros(X.shape + (3,)); G[..., a], G[..., b], G[..., k] = X, Y, d * 100
            D = np.zeros_like(G); D[..., k] = -d
            t = s.cast_rays(o3d.core.Tensor(np.concatenate([G, D], -1).astype(np.float32)))["t_hit"].numpy()
            co = np.isfinite(t)
            Q = G + D * np.where(co, t, 0)[..., None]
            gan = N[:, k] * d > .15
            r, j = cKDTree(P[gan]).query(Q[co], k=4)
            w4 = 1 / np.maximum(r, .02) ** 2
            mau = np.zeros(X.shape + (3,), np.float32)
            mau[co] = (lin(C[gan][j]) * w4[..., None]).sum(1) / w4.sum(1)[:, None]
            # nền ngà quanh từng chỗ: số giữa trong cửa sổ rộng, để chữ và khe không kéo xuống
            z = np.clip(srgb(np.where(co[..., None], mau, np.median(mau[co], 0))) * 255, 0, 255).astype(np.uint8)
            nen = cv2.GaussianBlur(cv2.medianBlur(z, 71).astype(np.float32) / 255, (0, 0), 10)
            ti = np.clip(srgb(mau) / nen, 0, 1.06)
            ti[~co] = 1
            x0 = 0 if d < 0 else 500
            A[y0:y0 + c, x0:x0 + w] = ti / 1.06
            o[k, d] = (x0, y0, a, b)
        y0 += c + 4
    n = h.phap_mat(V[F])
    k = np.abs(n).argmax(1)
    d = np.where(n[np.arange(len(n)), k] >= 0, 1, -1)
    UV = np.zeros((len(F), 3, 2), np.float32)
    for (kk, dd), (x0, yy, a, b) in o.items():
        j = (k == kk) & (d == dd)
        T = V[F[j]]
        UV[j] = np.stack([(x0 + (T[..., a] - lo[a]) * m) / 1000, (yy + (T[..., b] - lo[b]) * m) / 1200], -1)
    return (A * 255 + .5).astype(np.uint8), UV


def chuan_bi():
    """Tính một lần các thứ nặng, mỗi vật cất một tệp ở tam/vat/."""
    (KHO / "vat").mkdir(parents=True, exist_ok=True)
    for ten in TEN:
        moc = max(p.stat().st_mtime for p in [Path(__file__), *(KHOI / ten).glob("*")]) if (KHOI / ten).is_dir() else ta(ten)
        f = KHO / "vat" / f"{ten}.npz"
        if f.exists() and f.stat().st_mtime > moc:
            continue
        r = _nau(ten)
        np.savez(f.with_suffix(".moi.npz"), **r)
        f.with_suffix(".moi.npz").replace(f)


def _nau(ten):
    r = {}
    V, F = _doc(ten)
    if ten not in GOC_BA:
        j = ta(ten)
        tam, tt = _tam_chac(V, F)
        c = np.ptp(V, 0)
        k = int(c.argmax())
        dai = np.eye(3)[k] if c[k] > 2.6 * np.sort(c)[1] else np.zeros(3)      # vật thuôn dài như bút: được chĩa về camera nhiều hơn, vì đó là thế khó
        m = mat_vung(V, F, .6, max(15.0, .01 * c.prod() ** (2 / 3)), tam)
        r.update({ten + "_V": V, ten + "_F": F, ten + "_tam": tam, ten + "_dai": dai, ten + "_nang": float(j["nang_g"] or np.clip(tt / 1000 * .8, 3, 400)),
                  ten + "_mat": np.array([[*n, s, d] for n, s, d in m]).reshape(-1, 5), ten + "_kep": _cho_kep(V, F, tam)})
        for i, p in enumerate(j["phan"]):
            v, f = _luoi_tep(KHOI / ten / p["tep"])
            r[f"{ten}_{i}_V"], r[f"{ten}_{i}_F"], r[f"{ten}_{i}_N"] = v, f, h.phap_goc(v, f, float(p.get("goc_sac", 35)))
        return r
    r[ten + "_V"], r[ten + "_F"], r[ten + "_N"] = V, F, h.phap_goc(V, F, 50 if ten == "hop_tai_nghe" else 35)
    if ten != "but":
        m = mat_vung(V, F, *((1.0, 60.0) if ten == "camera_mount" else (1.0, 30.0)))
        r[ten + "_mat"] = np.array([[*n, s, d] for n, s, d in m])
    r[ten + "_tam"] = _tam_khoi(V, F)[1]
    if ten == "hop_tai_nghe":
        r["hop_van"], r["hop_uv"] = _nung_hop()
    return r


def _duong_sinh(P):
    """[(s, bán kính)] cách đầu kim -> (x, r) với x tăng dần."""
    P = np.array(P[::-1], float)
    return 61.5 - P[:, 0], P[:, 1]


# ---- chữ in trên thân bút ----
def _nhan_but(g):
    """Vân thân đen, s = 42..110 mm tính từ đầu kim: dải trắng có mã vạch, chữ, ô nhìn mực. Cột 0 là s = 110 (hinh.tien trải vân theo x tăng dần, tức là về phía đầu kim), 14 điểm/mm; hàng: vòng quanh 360 độ."""
    W, H = 68 * 14, 440
    a = np.full((H, W, 3), g.uniform(38, 66), np.float32) * np.array([1, 1.02, 1.05])
    hang = lambda d: int((d % 360) / 360 * H)
    x = lambda s: int((110 - s) * 14)
    trang = g.uniform(200, 235) * np.array([1, 1, .96])
    y0, y1 = hang(22), hang(100)                                 # dải trắng rộng 78 độ, s 72..105 (đo từ độ sáng của hình thật)
    a[y0:y1, x(105):x(72)] = trang
    a[:, :x(106.5)] = g.uniform(60, 135)                         # vành xám giáp nút trong
    for q in np.cumsum(g.uniform(2, 6, 60)):                     # mã vạch
        if x(101) + q < x(83):
            a[y0 + 14:y1 - 22, int(x(101) + q):int(x(101) + q + g.integers(1, 4))] = 25
    cv2.putText(a, "".join(g.choice(list("0123456789"), 13)), (x(101), y1 - 7), 0, .36, (30, 30, 30), 1, cv2.LINE_AA)
    cv2.putText(a, "0.5", (x(81), y1 - 34), 0, .9, (30, 30, 30), 2, cv2.LINE_AA)
    o0, o1 = hang(28), hang(96)                                  # ô nhìn mực, s 52..65
    a[o0:o1, x(65):x(52)] = g.uniform(55, 95)
    a[o0 + 20:o1 - 14, x(65) + 12:x(52) - 14] *= .55
    for d, t, c in ((180, "GEL INK PEN", .95), (205, "smooth writing  0.5 mm", .5), (300, "HIGH CAPACITY", .7), (262, "|||  ||  |", .8)):
        cv2.putText(a, t, (x(g.uniform(76, 106)), hang(d)), g.integers(0, 4), c, (float(g.uniform(110, 190)),) * 3, 1, cv2.LINE_AA)
    return np.clip(a, 0, 255).astype(np.uint8)


def _ruot(g):
    """Vân ruột bút thấy qua ống trong, s = 12..42 (cột 0 là s = 42): các khía đen đều nhau trên nền xám."""
    W, H = 30 * 16, 64
    nen, khia = g.uniform(88, 130), g.uniform(42, 74)
    a = np.full((H, W), nen, np.float32)
    b = g.uniform(1.25, 1.7) * 16
    for q in np.arange(16 * 7, W - 16 * 3, b):
        a[:, int(q):int(q + b * g.uniform(.45, .6))] = khia
    a[:, :16 * 4] = khia
    a[:, W - 16 * 3:] = khia
    return np.clip(a[:, ::-1, None] * np.array([1, 1.02, 1.03]), 0, 255).astype(np.uint8)


class Dich:
    def __init__(s):
        chuan_bi()
        s.z = {k: v for t in TEN for k, v in np.load(KHO / "vat" / f"{t}.npz").items()}
        s.ta = {t: ta(t) for t in TEN if t not in GOC_BA}
        s.V = {t: s.z[t + "_V"] for t in TEN}
        s.F = {t: s.z[t + "_F"] for t in TEN}
        s.tam = {t: s.z[t + "_tam"] for t in TEN}
        s.mat = {t: s.z[t + "_mat"] for t in TEN if t != "but"}
        s.dai = {t: s.z[t + "_dai"] if t in s.ta and s.z[t + "_dai"].any() else np.array([1.0, 0, 0]) if t == "but" else None for t in TEN}      # trục dài của vật thuôn, None nếu không thuôn
        s.kep = {t: s.z[t + "_kep"] for t in s.ta}

    def mount(s, g):
        """g: bộ sinh số ngẫu nhiên của vân và màu."""
        k = np.exp(g.uniform(np.log(.105), np.log(.25)))
        mau = k * (1 + g.uniform(-.06, .06) * np.array([1, 0, -1.0]))
        # vân lớp in: sọc mảnh không đều, dài theo một chiều
        n = g.normal(0, 1, (160, 24)).astype(np.float32)
        a = cv2.resize(n, (384, 640), interpolation=cv2.INTER_CUBIC) + .5 * cv2.resize(g.normal(0, 1, (40, 60)).astype(np.float32), (384, 640), interpolation=cv2.INTER_CUBIC)
        a = np.clip(222 + a * g.uniform(1, 5), 0, 255)
        vl = vat_lieu(mau / .73, nham=g.uniform(.38, .62), bong=g.uniform(.7, 1.3), van=np.repeat(a[..., None], 3, 2).astype(np.uint8), gai=g.uniform(.2, 1.1), buoc=(.004, .003))
        V, F = s.V["camera_mount"], s.F["camera_mount"]
        return [h.uv_hop(h.Manh(V[F], s.z["camera_mount_N"], None, vl), 40.0, g.uniform(0, 1, 2))]

    def hop(s, g):
        nga = lin([.915, .872, .78]) * g.uniform(.82, 1.08) * (1 + g.uniform(-.05, .05) * np.array([1, 0, -1.0]))
        vl = vat_lieu(nga * 1.06 ** 2.2, nham=g.uniform(.12, .34), bong=g.uniform(.8, 1.4), van=(s.z["hop_van"], False))
        V, F = s.V["hop_tai_nghe"], s.F["hop_tai_nghe"]
        return [h.Manh(V[F], s.z["hop_tai_nghe_N"], s.z["hop_uv"], vl)]

    def but(s, g, n=40):
        X = _duong_sinh
        nhan, ruot = _nhan_but(g), _ruot(g)
        den = vat_lieu(np.full(3, g.uniform(.014, .045)), nham=g.uniform(.22, .45), bong=g.uniform(1.0, 1.7))
        thep = vat_lieu((.62, .62, .64), KIM_LOAI, nham=.28)
        than = vat_lieu((1, 1, 1), nham=g.uniform(.14, .36), bong=g.uniform(1.0, 1.8), van=(nhan, True))
        loi = vat_lieu((1, 1, 1), nham=.4, van=(ruot, True))
        hut = np.array([.012, .008, .006]) * g.uniform(.3, 2.2)
        trong = vat_lieu(loai=TRONG, n=g.uniform(1.48, 1.56), hut=hut)
        o, lo = 5.0, 3.3
        # côn đen: khoi.obj dựng bằng mắt nên côn hơi mảnh và bắt đầu trễ hơn số đo từ mặt nạ thật (nhan/vat.py). Lấy ngẫu nhiên giữa hai bản.
        k = g.uniform(.25, 1)
        c0 = 3.2 + k * (1.6 - 3.2)
        s0 = np.array([c0, c0 + .4, 4, 6.5, 8.5, 10.6, 10.65, 12.0])
        r0 = (1 - k) * np.interp(s0, [3.2, 3.6, 6.5, 10.6, 10.65, 12], [.8, 1.15, 1.75, 2.7, 3.3, 3.3]) + k * np.interp(s0, [1.6, 2, 4, 6, 8, 10, 12], [1.2, 1.8, 2.3, 2.9, 3.4, 3.8, 3.95])
        L = [h.tien(*X([(0, 0), (0, .2), (.3, .4), (c0 + .1, .4)]), 12, thep),
             h.tien(*X([(c0, .3), *zip(s0, r0), (12.0, 3.95), (12.1, 0)]), n, den),
             h.tien(*X([(12.15, 3.55), (41.98, 3.55)]), n, loi),
             h.tien(*X([(12.02, 0), (12.02, 4.0), (12.4, 4.65), (13.2, o), (18.1, o), (18.3, 4.75), (18.9, 4.75), (19.1, o), (41.95, o), (41.95, 0)]), n, trong),
             h.tien(*X([(42, 0), (42, o)]), n, den),
             h.tien(*X([(42, o), (110, o)]), n, than),
             h.tien(*X([(110, o), (110, 0)]), n, den),
             h.tien(*X([(110.05, 0), (110.05, o), (122.6, o), (123, o - .4), (123, lo + .3), (122.7, lo), (116, lo), (116, 0)]), n, trong)]
        # lòng ống trước: mặt trong của nhựa (pháp tuyến chỉ vào lòng ống, tức là ra phía không khí)
        b = h.tien(*X([(12.1, 4.0), (41.9, 4.0)]), n, trong)
        b = h.Manh(b.V[:, ::-1], -b.N[:, ::-1], b.UV[:, ::-1], trong)
        L.append(b)
        return [m.dat(t=(0, 0, o)) for m in L]

    def dung(s, ten, g):
        return {"camera_mount": s.mount, "but": s.but, "hop_tai_nghe": s.hop}[ten](g) if ten in GOC_BA else s.thuong(ten, g)

    def thuong(s, ten, g):
        """Vật thường. Mỗi phần trong vat.json: tep, mau ("#rrggbb"), chat (nhua / kim_loai / trong), nham và bong ([thấp, cao], không ghi thì tự lấy), lech_mau (mặc định 0.12)."""
        L, sang = [], g.uniform(.85, 1.15)
        for i, p in enumerate(s.ta[ten]["phan"]):
            chat = p.get("chat", "nhua")
            x = p.get("mau", "#8c8c8c").lstrip("#")
            le = float(p.get("lech_mau", .12))
            mau = np.clip(lin(np.array([int(x[k:k + 2], 16) for k in (0, 2, 4)]) / 255) * sang * np.exp(g.normal(0, le, 3) * [1, .6, 1]), .004, .95)
            nham = g.uniform(*p.get("nham", {"nhua": (.16, .6), "kim_loai": (.12, .45), "trong": (.03, .15)}[chat]))
            bong = g.uniform(*p.get("bong", (.7, 1.4)))
            if chat == "trong":
                vl = vat_lieu(loai=TRONG, nham=nham, bong=bong, n=g.uniform(1.46, 1.56), hut=np.clip(-np.log(np.maximum(mau, .02)) * .02, 0, .2), cho=0)
            else:
                a = 226 + cv2.resize(g.normal(0, 1, (40, 60)).astype(np.float32), (384, 384), interpolation=cv2.INTER_CUBIC) * g.uniform(0, 5)
                vl = vat_lieu(mau / .76, CHAT[chat], nham=nham, bong=bong, van=np.repeat(np.clip(a, 0, 255)[..., None], 3, 2).astype(np.uint8), gai=g.uniform(0, .8), buoc=(.004, .004))
            V, F = s.z[f"{ten}_{i}_V"], s.z[f"{ten}_{i}_F"]
            L.append(h.uv_hop(h.Manh(V[F], s.z[f"{ten}_{i}_N"], None, vl), 50.0, g.uniform(0, 1, 2)))
        return L
