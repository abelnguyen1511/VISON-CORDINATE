"""Cầu nối Python tới máy chụp ảo ve.cu (GPU). Tự dịch lại khi ve.cu mới hơn libve.so.

Một cảnh là danh sách mảnh lưới (hinh.Manh). Mỗi mảnh mang một vật liệu (vat_lieu) và số hiệu nhãn ma (0: không gắn nhãn, 1..4: vật đích).
"""
import ctypes as C
import fcntl
import os
import subprocess
from pathlib import Path

import cv2
import numpy as np

O = Path(__file__).resolve().parent
KHO = O / "tam"                                                   # thứ dựng ra được: libve.so, kho bàn tay...
VL = np.dtype([("mau", "f4", 3), ("loai", "i4"), ("nham", "f4"), ("bong", "f4"), ("duc", "f4"), ("n", "f4"), ("hut", "f4", 3), ("van", "i4"), ("gai", "f4"), ("cho", "i4"), ("du", "f4"), ("dv", "f4")])
NHUA, KIM_LOAI, TRONG, SANG = 0, 1, 2, 3
_L = None


def _nap():
    global _L
    if _L is not None:
        return _L
    KHO.mkdir(exist_ok=True)
    so, cu = KHO / "libve.so", O / "ve.cu"
    with open(KHO / "khoa", "w") as f:                            # nhiều tiến trình cùng mở: chỉ một cái dịch
        fcntl.flock(f, fcntl.LOCK_EX)
        if not so.exists() or so.stat().st_mtime < cu.stat().st_mtime:
            kt = os.environ.get("NVCC_ARCH") or ("sm_87" if os.path.exists("/etc/nv_tegra_release") else "native")      # Orin: sm_87; máy khác: theo card đang cắm
            nv = next((p for p in ("/usr/local/cuda/bin/nvcc", "nvcc") if os.path.exists(p)), "nvcc")
            subprocess.run([nv, "-O3", "-std=c++17", f"-arch={kt}", "--use_fast_math", "-shared", "-Xcompiler", "-fPIC", "-o", str(so) + ".moi", str(cu)], check=True)
            os.replace(str(so) + ".moi", so)
    _L = C.CDLL(str(so))
    _L.ve_den.argtypes = [C.c_int, C.c_void_p, C.c_float]
    if _L.ve_mo():
        raise RuntimeError("không mở được GPU")
    return _L


def _p(a):
    return a.ctypes.data_as(C.c_void_p)


def _(ma):
    if ma:
        raise RuntimeError(f"máy chụp ảo báo lỗi {ma}")


def vat_lieu(mau=(.5, .5, .5), loai=NHUA, nham=.5, bong=1.0, duc=1.0, n=1.5, hut=(0, 0, 0), van=None, gai=0.0, cho=None, buoc=(0.002, 0.002)):
    """mau: phản xạ tuyến tính RGB. van: ảnh sRGB RGB uint8 (nhân với mau). cho: tia tìm nhãn có nhìn xuyên qua không (mặc định: chất trong không nhãn và màng loãng)."""
    return dict(mau=mau, loai=loai, nham=nham, bong=bong, duc=duc, n=n, hut=hut, van=van, gai=gai, cho=cho, buoc=buoc)


class May:
    """Một GPU, một cảnh mỗi lần."""

    def __init__(s):
        s.L = _nap()

    def canh(s, manh):
        """manh: [hinh.Manh]. Nạp lưới, vật liệu, vân."""
        vl, van, idv, idm = [], [], {}, {}
        for m in manh:
            if id(m.vl) in idm:
                continue
            q, k = m.vl, -1
            if q["van"] is not None:
                a, lap = q["van"] if isinstance(q["van"], tuple) else (q["van"], True)
                k = idv.setdefault(id(a), len(van))
                if k == len(van):
                    van.append((a, lap))
            idm[id(m.vl)] = len(vl)
            cho = q["cho"]
            vl.append((q["mau"], q["loai"], q["nham"], q["bong"], q["duc"], q["n"], q["hut"], k, q["gai"], cho, *q["buoc"]))
        if len(van) > 32:
            raise ValueError(f"quá nhiều vân: {len(van)}")
        # số hiệu nhãn quyết định có nhìn xuyên không: vật đích luôn chặn, đồ trong suốt hoặc màng loãng thì cho qua
        A = np.zeros(len(vl), VL)
        for i, v in enumerate(vl):
            A[i] = v[:9] + (0,) + v[10:]
        lop = np.concatenate([np.full(len(m.V), idm[id(m.vl)], np.int32) for m in manh])
        ma = np.concatenate([np.full(len(m.V), m.ma, np.int32) for m in manh])
        for m in manh:
            i, c = idm[id(m.vl)], m.vl["cho"]
            A["cho"][i] = int(c if c is not None else m.ma == 0 and (m.vl["loai"] == TRONG or m.vl["duc"] < .5))
        V, N, UV = (np.ascontiguousarray(np.concatenate([getattr(m, k).reshape(len(m.V), -1) for m in manh]), np.float32) for k in ("V", "N", "UV"))
        for i, (a, lap) in enumerate(van):
            a = cv2.cvtColor(np.ascontiguousarray(a), cv2.COLOR_RGB2RGBA)
            _(s.L.ve_van(i, a.shape[1], a.shape[0], _p(a), 2 if lap else 0))
        _(s.L.ve_canh(len(V), _p(V), _p(N), _p(UV), _p(lop), _p(ma), len(A), _p(A)))
        s.so_tam_giac = len(V)

    def den(s, troi, tam=(), p_troi=.6):
        """troi: bản đồ trời (H, W, 3) tuyến tính. tam: [(tâm, nửa cạnh u, nửa cạnh v, độ chói RGB)], mặt sáng hướng theo u x v."""
        a = np.ascontiguousarray(np.dstack([troi, np.zeros(troi.shape[:2])]), np.float32)
        _(s.L.ve_troi(a.shape[1], a.shape[0], _p(a)))
        D = np.zeros((max(len(tam), 1), 16), np.float32)
        for i, (c, u, v, l) in enumerate(tam):
            D[i, :3], D[i, 3], D[i, 4:7], D[i, 8:11], D[i, 12:15] = c, 4 * np.linalg.norm(np.cross(u, v)), u, v, l
        _(s.L.ve_den(len(tam), _p(D), p_troi))

    @staticmethod
    def _cam(K, R, C, lo=0.0, net=300.0):
        return np.array([K[0, 0], K[1, 1], K[0, 2], K[1, 2], *np.ravel(R), *C, lo, net], np.float32)

    def chup(s, K, R, C, W, H, spp=16, sau=4, hat=1, loc=4, lo=0.0, net=300.0):
        """Ảnh tuyến tính RGB (H, W, 3)."""
        c, a = s._cam(K, R, C, lo, net), np.empty((H, W, 3), np.float32)
        _(s.L.ve_chup(_p(c), W, H, spp, 0, spp, sau, C_u(hat), loc, _p(a)))
        return a

    def chup_chon(s, K, R, C, W, H, vung, spp=32, spp_nen=16, sau=4, hat=1, loc=4, lo=0.0, net=300.0):
        """Vẽ có chọn lọc như game: cả hình vẽ nửa cỡ với ít tia, riêng vùng có vật vẽ đủ cỡ, đủ tia rồi ghép vào.
        vung: ảnh bool cỡ bất kỳ, True ở chỗ có vật."""
        w, h = (W + 1) // 2, (H + 1) // 2
        a = s.chup(np.diag([w / W, h / H, 1]) @ K, R, C, w, h, spp_nen, sau, hat, loc, lo, net)
        a = np.maximum(cv2.resize(a, (W, H), interpolation=cv2.INTER_CUBIC), 0)
        v = cv2.resize(vung.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST)
        if not v.any():
            return a
        v = cv2.dilate(v, np.ones((9, 9), np.uint8))             # rộng hơn vật một ít để mép và bóng sát vật cũng được vẽ kỹ
        o = cv2.dilate(v, np.ones((9, 9), np.uint8))
        o = np.pad(o, ((0, -H % 8), (0, -W % 8))).reshape(-(-H // 8), 8, -(-W // 8), 8).max((1, 3))     # tròn ô 8 x 8: GPU chạy theo ô
        o = np.ascontiguousarray(o.repeat(8, 0).repeat(8, 1)[:H, :W])
        _(s.L.ve_chon(W * H, _p(o)))
        try:
            b = s.chup(K, R, C, W, H, spp, sau, hat + 1, loc, lo, net)
        finally:
            _(s.L.ve_chon(0, None))
        q = (cv2.GaussianBlur(v.astype(np.float32), (9, 9), 2) * o)[..., None]                         # ghép mềm trên phần nền quanh vật
        return a + (b - a) * q

    def chup_dong(s, cac_canh, K, R, C, W, H, spp=16, sau=4, hat=1, loc=4, lo=0.0, net=300.0):
        """Nhoè động: chia spp cho nhiều thời điểm; cac_canh là các hàm nạp cảnh ở từng thời điểm."""
        c, a, n = s._cam(K, R, C, lo, net), np.empty((H, W, 3), np.float32), len(cac_canh)
        for i, nap in enumerate(cac_canh):
            nap()
            _(s.L.ve_chup(_p(c), W, H, spp, spp * i // n, spp * (i + 1) // n, sau, C_u(hat), loc, _p(a) if i == n - 1 else None))
        return a

    def so_hieu(s, K, R, C, W, H, ss=4):
        """(H, W, 4) uint8: số tia (trong ss x ss) trúng vật 1..4 trước tiên."""
        c, a = s._cam(K, R, C), np.empty((H, W, 4), np.uint8)
        _(s.L.ve_ma(_p(c), W, H, ss, _p(a)))
        return a

    def ca_vat(s, K, R, C, W, H, ma):
        """Số điểm ảnh của vật ma nếu không bị che, tính cả phần ngoài mép hình (rộng thêm một khung mỗi bên)."""
        c, n = s._cam(K, R, C), np.zeros(1, np.int32)
        _(s.L.ve_ca(_p(c), W, H, ma, _p(n)))
        return int(n[0])


def C_u(x):
    return C.c_uint(int(x) & 0xFFFFFFFF)
