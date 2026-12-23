"""Cảnh 3D ảo trên ảnh thật của tấm gỗ trống. Phần dựng hình nằm trong rust/src/gia_lap.rs, ở đây chỉ mô tả vật và gọi sang.

Đơn vị: ô (1 ô = 1 cm). Trục z hướng lên khỏi mặt gỗ.
"""
import ctypes as C
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np

GOC = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(GOC))
import cam as camera  # noqa: E402
import luoi  # noqa: E402

f3 = C.c_float * 3


class Khoi(C.Structure):
    _fields_ = [("loai", C.c_int32), ("phep", C.c_int32), ("vat", C.c_int32), ("van", C.c_int32), ("p", C.c_float * 4), ("bo", C.c_float),
                ("tam", f3), ("r", C.c_float * 9), ("mau", f3), ("bong", C.c_float)]


class Den(C.Structure):
    _fields_ = [("huong", f3), ("deu", C.c_float), ("rong", C.c_float), ("manh", C.c_float)]


_so = C.CDLL(os.environ.get("TAM_GO_SO") or str(GOC / "rust" / "target" / "release" / "libtam_go.so"))
_p = lambda a: a.ctypes.data_as(C.c_void_p)  # noqa: E731
HOP, TRU, CAU, NON, VANH, NHONG, BAU = range(7)
CONG, TRUDI, MUOT = range(3)


def xoay(z=0., y=0., x=0.):
    """Ma trận xoay (độ): xoay quanh x trước, rồi y, rồi z. Cột là trục của khối trong hệ tấm gỗ."""
    a, b, c = np.radians([z, y, x])
    Rz = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    Ry = np.array([[np.cos(b), 0, np.sin(b)], [0, 1, 0], [-np.sin(b), 0, np.cos(b)]])
    Rx = np.array([[1, 0, 0], [0, np.cos(c), -np.sin(c)], [0, np.sin(c), np.cos(c)]])
    return Rz @ Ry @ Rx


def khoi(loai, p, tam=(0, 0, 0), R=np.eye(3), mau=None, phep=CONG, bo=0., van=0, bong=0.1):
    return dict(loai=loai, p=list(p) + [0] * (4 - len(p)), tam=np.array(tam, float), R=np.array(R, float), mau=mau, phep=phep, bo=bo, van=van, bong=bong)


# Mỗi vật: hàm (màu) -> danh sách khối, đặt ở gốc toạ độ, đứng trên mặt z = 0.
DEN, XAM = (0.02, 0.02, 0.02), (0.25, 0.25, 0.25)
NAM = xoay(y=90)                                                    # khối dọc trục z nằm xuống theo trục x
VAT = {
    "hop_cao": lambda m: [khoi(HOP, (2.5, 1.5, 2.0), (0, 0, 2.0), mau=m, bo=.05, van=4)],
    "hop_thap": lambda m: [khoi(HOP, (3.0, 2.0, 0.6), (0, 0, 0.6), mau=m, bo=.1, van=4)],
    "lap_phuong": lambda m: [khoi(HOP, (1.5, 1.5, 1.5), (0, 0, 1.5), mau=m, bo=.08)],
    "coc": lambda m: [khoi(TRU, (3.2, 4.5), (0, 0, 4.5), mau=m, bo=.15), khoi(TRU, (2.9, 4.5), (0, 0, 4.8), phep=TRUDI)],
    "coc_quai": lambda m: [khoi(TRU, (3.0, 4.0), (0, 0, 4.0), mau=m, bo=.15), khoi(VANH, (1.7, .35), (3.2, 0, 4.0), xoay(x=90), mau=m), khoi(TRU, (2.7, 4.0), (0, 0, 4.3), phep=TRUDI)],
    "lon": lambda m: [khoi(TRU, (2.6, 5.5), (0, 0, 5.5), mau=m, bo=.2, van=1)],
    "nap_chai": lambda m: [khoi(TRU, (1.5, .75), (0, 0, .75), mau=m, bo=.1)],
    "dong_xu": lambda m: [khoi(TRU, (1.2, .1), (0, 0, .1), mau=XAM, bong=.4)],
    "pin_nam": lambda m: [khoi(TRU, (.72, 2.5), (0, 0, .72), NAM, mau=m, bo=.05), khoi(TRU, (.27, .1), (2.6, 0, .72), NAM, mau=XAM)],
    "bi": lambda m: [khoi(CAU, (1.2,), (0, 0, 1.2), mau=m, bong=.5)],
    "qua": lambda m: [khoi(BAU, (3.4, 3.2, 2.9), (0, 0, 2.85), mau=m, bong=.2, van=2)],
    "mach": lambda m: [khoi(HOP, (1.25, 1.2, .05), (0, 0, .12), mau=(.10, .25, .05), van=3), khoi(HOP, (.42, .42, .19), (0, .2, .36), mau=DEN), khoi(TRU, (.33, .04), (0, .2, .58), mau=(.05, .05, .05), bong=.6),
                       khoi(HOP, (1.1, .29, .12), (0, -.85, .29), mau=(.5, .52, .55))],
    "dien_thoai": lambda m: [khoi(HOP, (7.5, 3.6, .4), (0, 0, .4), mau=DEN, bo=.2, bong=.5)],
    "tai_nghe": lambda m: [khoi(BAU, (.95, .75, .72), (0, 0, .72), xoay(z=20), mau=m, bong=.3), khoi(NHONG, (1.1, .3), (1.35, -.25, .33), xoay(z=-12) @ NAM, mau=m, phep=MUOT, bo=.35, bong=.3)],
    "nem": lambda m: [khoi(HOP, (2.0, 1.5, 1.2), (0, 0, 1.2), mau=m, van=5), khoi(HOP, (4.0, 3.0, 1.5), (.55, 0, 2.65), xoay(y=31), phep=TRUDI)],
    "non": lambda m: [khoi(NON, (2.2, .7, 1.8), (0, 0, 1.8), mau=m)],
    "chu_L": lambda m: [khoi(HOP, (3.0, .9, .9), (0, 0, .9), mau=m, bo=.05), khoi(HOP, (.9, 2.0, .9), (-2.1, 1.6, .9), mau=m, bo=.05)],
    "chuot": lambda m: [khoi(BAU, (5.2, 3.1, 3.4), (0, 0, 0), mau=m, bong=.3), khoi(HOP, (9, 9, 4), (0, 0, -4), phep=TRUDI)],
    "oc": lambda m: [khoi(TRU, (.35, .2), (0, 0, .2), mau=(.08, .08, .09), bong=.6)],
    "cuon_bang": lambda m: [khoi(TRU, (4.0, 1.0), (0, 0, 1.0), mau=m, bo=.05), khoi(TRU, (2.8, 1.5), (0, 0, 1.0), phep=TRUDI)],
    "but": lambda m: [khoi(TRU, (.45, 6.2), (0, 0, .45), NAM, mau=m, bo=.05), khoi(NON, (.45, .08, .6), (6.8, 0, .45), NAM, mau=DEN)],
}
MAU = {"trắng": (.82, .82, .80), "đen": (.025, .025, .025), "đỏ": (.05, .05, .55), "xanh dương": (.45, .18, .05), "xanh lá": (.08, .35, .08), "vàng": (.05, .55, .75), "xám": (.25, .25, .25), "cam": (.03, .25, .8)}


def dat(ten, x, y, goc=0., mau="xám", so=1, van=None):
    """Đặt vật `ten` tại (x, y), xoay `goc` độ quanh trục đứng."""
    R, ds = xoay(goc), []
    for k in VAT[ten](MAU.get(mau, mau)):
        ds.append(dict(k, tam=R @ k["tam"] + [x, y, 0], R=R @ k["R"], vat=so, mau=k["mau"] or (0, 0, 0), van=k["van"] if van is None else van))
    return ds


def dong_goi(ds):
    a = (Khoi * len(ds))()
    for o, k in zip(a, ds):
        o.loai, o.phep, o.vat, o.van, o.bo, o.bong = k["loai"], k["phep"], k["vat"], k["van"], k["bo"], k["bong"]
        o.p[:], o.tam[:], o.r[:], o.mau[:] = k["p"], k["tam"], k["R"].T.ravel(), k["mau"]
    return a


def den(huong=(-.3, .4, 1.), deu=.55, rong=.25, manh=1.):
    h = np.array(huong, float)
    h /= np.linalg.norm(h)
    return Den(f3(*h), deu, rong, manh)


def ve(nen, H, K, ds, d=None, mau_phu=2, mo=.8, nhieu=1.6, rng=None, thua=1):
    """Dựng cảnh lên ảnh trống `nen` (B, G, R). Trả về (ảnh, độ cao từng điểm ảnh, số của vật từng điểm ảnh)."""
    h, w = nen.shape[:2]
    H, K, nen = np.ascontiguousarray(H, np.float64), np.ascontiguousarray(K, np.float64), np.ascontiguousarray(nen)
    a, cao, so = np.empty((h, w, 3), np.uint8), np.empty((h, w), np.float32), np.empty((h, w), np.uint8)
    g, d = dong_goi(ds), d or den()
    _so.gl_ve(_p(H), _p(K), _p(nen), w, h, g, len(g), C.byref(d), mau_phu, thua, _p(a), _p(cao), _p(so))
    vung = cv2.dilate((np.abs(a.astype(np.int16) - nen).max(-1) > 0).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    if mo:                                                          # ảnh nền đã nhoè sẵn qua ống kính thật, chỉ phần vẽ thêm mới cần nhoè
        a = np.where(vung[..., None], cv2.GaussianBlur(a, (0, 0), mo), a)
    if nhieu:
        rng = rng or np.random.default_rng(0)
        a = np.clip(a + rng.standard_normal(a.shape, np.float32) * nhieu, 0, 255).astype(np.uint8)
    return a, cao, so


def camera_tt(H, K):
    """(R, t): điểm p trên tấm gỗ (ô, z lên) nằm ở R p + t trong hệ trục camera."""
    m = np.linalg.inv(K) @ H
    m = m * np.sign(m[2, 2]) * 2 / (np.linalg.norm(m[:, 0]) + np.linalg.norm(m[:, 1]))
    u, _, vt = np.linalg.svd(np.column_stack([m[:, 0], m[:, 1], np.cross(m[:, 0], m[:, 1])]))
    return u @ vt, m[:, 2]


def the_tich(ds, cot, hang, buoc=.2, cao=13., le=0.):
    """Đáp án: mảng (z, y, x) số của vật chứa tâm từng ô nhỏ cạnh `buoc`, phủ kín tấm gỗ."""
    nx, ny, nz = int(round((cot + 2 * le) / buoc)), int(round((hang + 2 * le) / buoc)), int(round(cao / buoc))
    ra, goc, g = np.empty((nz, ny, nx), np.uint8), np.array([-le, -le, 0], np.float32), dong_goi(ds)
    _so.gl_the_tich(g, len(g), _p(goc), C.c_float(buoc), nx, ny, nz, _p(ra))
    return ra


def nen_that(rieng=True):
    """Ảnh thật của tấm gỗ trống (B, G, R, đã khử méo) và lưới trên nó: (ảnh, H, K, số cột, số hàng).

    `du_lieu/rieng/nen.npz` (không đưa lên git) còn nguyên khung cảnh sau tấm gỗ. Không có thì dùng `go_trong.png`, phần ngoài tấm gỗ đã xoá.
    """
    t = GOC / "du_lieu" / "rieng" / "nen.npz"
    if rieng and t.exists():
        z = np.load(t)
        return z["bgr"], z["H"], z["K"], int(z["cot"]), int(z["hang"])
    K = camera.thong_so(1)[0]
    a = cv2.imread(str(GOC / "du_lieu" / "go_trong.png"))
    dem = GOC / "du_lieu" / "rieng" / "luoi_go_trong.json"
    if dem.exists():
        j = json.loads(dem.read_text())
        H, cot, hang = np.array(j["H"]), j["cot"], j["hang"]
    else:
        H, cot, hang = luoi.tim((a[..., 0].astype(np.float32) - 16) * 255 / 219, K)
        dem.parent.mkdir(exist_ok=True)
        dem.write_text(json.dumps(dict(H=H.tolist(), cot=cot, hang=hang)))
    x0, y0, x1, y1 = khung(H, cot, hang)
    T = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1.]])
    return yuv_bgr(a[y0:y1, x0:x1]), T @ H, T @ K, cot, hang


def khung(H, cot, hang, w=camera.W, h=camera.H):
    """Phần ảnh quanh tấm gỗ mà chương trình đang dùng (chừa chỗ phía sau cho vật cao)."""
    g = np.array([[a, b] for a in (-2.5, cot + 2.5) for b in (-1.5, hang + 1)])
    x, y = luoi.chieu(H, g).T
    f = lambda v, a, b: int(min(max(v, a), b)) & ~1  # noqa: E731
    return f(x.min() - 60, 0, w), f(y.min() - 240, 0, h), f(x.max() + 60, 0, w), f(y.max() + 30, 0, h)


def yuv_bgr(a):
    """Y, U, V dải hẹp (BT.601) -> B, G, R."""
    y, u, v = [(a[..., i].astype(np.float32) - o) for i, o in ((0, 16), (1, 128), (2, 128))]
    y = y * 1.164
    return np.clip(np.dstack([y + 2.018 * u, y - .391 * u - .813 * v, y + 1.596 * v]), 0, 255).astype(np.uint8)


def canh_ngau_nhien(rng, cot, hang, n=None, ten=None):
    """1 đến 3 vật ở chỗ ngẫu nhiên không chạm nhau. Trả về (danh sách khối, mô tả từng vật)."""
    n = n or rng.integers(1, 4)
    ds, mo_ta, da = [], [], []
    for so in range(1, n + 1):
        t = ten or rng.choice(list(VAT))
        ks = VAT[t](DEN)
        bk = max(np.hypot(*k["tam"][:2]) + max(k["p"][:3]) for k in ks if k["phep"] != TRUDI)
        for _ in range(60):
            le = min(bk + .3, 8)
            x, y = rng.uniform(le, cot - le), rng.uniform(le, hang - le)
            if all(np.hypot(x - a, y - b) > bk + c + .5 for a, b, c in da):
                break
        else:
            continue
        goc, mau = rng.uniform(0, 360), rng.choice(list(MAU))
        da.append((x, y, bk))
        ds += dat(t, x, y, goc, mau, so)
        mo_ta.append(dict(so=so, ten=str(t), x=x, y=y, goc=goc, mau=str(mau)))
    return ds, mo_ta


def den_ngau_nhien(rng):
    g, n = rng.uniform(0, 2 * np.pi), rng.uniform(.15, .9)
    return den((n * np.cos(g), n * np.sin(g), 1), rng.uniform(.5, .8), rng.uniform(.25, .6), rng.uniform(.75, 1.15))
