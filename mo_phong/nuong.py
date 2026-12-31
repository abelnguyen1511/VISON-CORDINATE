#!/usr/bin/env python3
"""Nướng sẵn cảnh mô phỏng, làm một lần (cần GPU NVIDIA và nvcc): python mo_phong/nuong.py [số mẫu mỗi điểm ảnh, mặc định 512]

Nền, tường, đèn và hai camera đứng yên suốt lúc chạy. Máy vẽ tia (ve.cu) vẽ chúng một lần thật kỹ rồi để lại trong san/:
  - ảnh cảnh trống của từng camera, ánh sáng tuyến tính, trước cảm biến; và phần nào của từng điểm ảnh là nền, là tường, để biết chỗ nào nhận bóng đổ
  - ánh sáng ở giữa cảnh: mặt quay về hướng nào thì sáng bao nhiêu, soi bóng ra sao, và các hướng sáng chính để đổ bóng xuống nền, lên tường
  - lưới của ba vật, mỗi đỉnh kèm màu và độ khuất
Mỗi lần nướng, camera lệch ngẫu nhiên một chút so với canh.json (chỗ đứng, hướng, tiêu cự). Số thật chỉ nằm trong san/canh_that.json, hệ thống phải tự tìm ra.
"""
import ctypes as C
import json
import os
import secrets
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

O = Path(__file__).resolve().parent; sys.path.insert(0, str(O))
import canh                                                       # noqa: E402
import vat                                                        # noqa: E402
from ve import May                                                # noqa: E402

THANG = 20000.                                                    # ảnh tuyến tính lưu số nguyên 16 bit; 1,0 là giấy trắng lý tưởng nằm ngang
NUT, NUT_BONG = 33, 65                                            # cỡ bản đồ rọi sáng và bản đồ soi bóng (gấp tám mặt)


def thu_vien():
    so, c = O / "tam/libnhe.so", [O / "ve_nhanh.c", O / "nen_anh.c"]; so.parent.mkdir(exist_ok=True)
    if not so.exists() or so.stat().st_mtime < max(q.stat().st_mtime for q in c):
        moi = f"{so}.{os.getpid()}"; subprocess.run(["gcc", "-O3", "-march=native", "-ffast-math", "-fno-finite-math-only", "-shared", "-fPIC", "-o", moi, *map(str, c), "-lm", "-lpthread"], check=True); os.replace(moi, so)
    return C.CDLL(str(so))


# ---------- ánh sáng ----------
def gap8(n):
    """Hướng của từng nút trong bản đồ gấp tám mặt n x n."""
    q = np.linspace(-1, 1, n); x, y = np.meshgrid(q, q); z = 1 - np.abs(x) - np.abs(y); m = z < 0; x1, y1 = x.copy(), y.copy()
    x1[m], y1[m] = ((1 - np.abs(y)) * np.where(x >= 0, 1, -1))[m], ((1 - np.abs(x)) * np.where(y >= 0, 1, -1))[m]; d = np.stack([x1, y1, z], -1); return d / np.linalg.norm(d, axis=-1, keepdims=True)


def do_sang(may, cho, n=48, spp=256):
    """Đứng ở `cho` nhìn ra mọi phía: (hướng, độ chói RGB, góc khối) của từng ô."""
    D, L, G = [], [], []; K = np.array([[n / 2, 0, n / 2], [0, n / 2, n / 2], [0, 0, 1.]]); u, v = np.meshgrid(np.arange(n) + .5, np.arange(n) + .5); q = np.stack([(u - n / 2) / (n / 2), (v - n / 2) / (n / 2), np.ones_like(u)], -1); r = np.linalg.norm(q, axis=-1)
    for z in ([1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]):
        z = np.array(z, float); x = np.cross([0, 0, 1.], z) if abs(z[2]) < .5 else np.array([1., 0, 0]); R = np.stack([x, np.cross(z, x), z])
        L.append(may.chup(K, R, np.array(cho, float), n, n, spp=spp, sau=5, hat=int(1e4 + len(L)), loc=0).reshape(-1, 3)); D.append(((q / r[..., None]) @ R).reshape(-1, 3)); G.append((4 / (n * n) / r ** 3).ravel())
    return np.concatenate(D), np.concatenate(L).astype(float), np.concatenate(G)


def chia_deu(D, L, G, n, mat):
    """Gom nửa cầu trước một mặt (pháp tuyến `mat`) thành n hướng, mỗi hướng rọi xuống mặt ấy chừng bằng nhau. Trả về (hướng, phần rọi, phần góc nhìn)."""
    c = D @ np.asarray(mat, float); m = c > .03; D, E, U = D[m], (L.mean(1) * c * G)[m], (c * G)[m] / np.pi; nhom = [np.arange(len(D))]; e1 = np.eye(3)[np.abs(mat).argmin()]; T = np.stack([np.cross(mat, e1), np.cross(mat, np.cross(mat, e1))])
    while len(nhom) < n:
        i = max(range(len(nhom)), key=lambda k: E[nhom[k]].sum() * (len(nhom[k]) > 1)); k = nhom.pop(i); p = D[k] @ T.T; s = np.ptp(p, 0).argmax(); k = k[np.argsort(p[:, s])]; t = np.cumsum(E[k]); j = int(np.clip(np.searchsorted(t, t[-1] / 2), 1, len(k) - 1)); nhom += [k[:j], k[j:]]
    H = np.array([(D[k] * E[k, None]).sum(0) for k in nhom]); H /= np.linalg.norm(H, axis=1, keepdims=True); e = np.array([E[k].sum() for k in nhom]); return np.c_[H, e / e.sum(), [U[k].sum() for k in nhom]]


def roi(D, L, G, n=NUT):
    """Ánh sáng rọi lên mặt quay về từng hướng, tách phần từ trên xuống và phần từ dưới hắt lên."""
    M = gap8(n).reshape(-1, 3); c = np.maximum(M @ D.T, 0) * G; tren = D[:, 2] > 0; return np.stack([(c[:, m] @ L[m]).reshape(n, n, 3) for m in (tren, ~tren)])


def soi(D, L, G, nham, n=NUT_BONG):
    """Bản đồ soi bóng của mặt có độ nhám này (nham như trong ve.cu: alpha = nham bình phương)."""
    a2 = max(nham, .04) ** 4; M = gap8(n).reshape(-1, 3); ra = np.empty((len(M), 3))
    for i in range(0, len(M), 512):
        c = np.clip(M[i:i + 512] @ D.T, 0, 1); nh2 = (1 + c) / 2; t = nh2 * (a2 - 1) + 1; w = a2 / (t * t) * c * G + 1e-12; ra[i:i + 512] = w @ L / w.sum(1, keepdims=True)
    return ra.reshape(n, n, 3)


# ---------- lưới ----------
def gop_dinh(V, N, M, K):
    """Các góc tam giác trùng nhau thành một đỉnh. Trả về (đỉnh n x 9: chỗ, pháp tuyến, màu), số hiệu vật liệu, tam giác."""
    A = np.concatenate([V.reshape(-1, 3), N.reshape(-1, 3), M.reshape(-1, 3)], 1).astype(np.float32); k = np.repeat(K, 3); q = np.c_[np.round(A[:, :3] * 200), np.round(A[:, 3:6] * 60), np.round(A[:, 6:] * 400), k].astype(np.int64)
    _, i, r = np.unique(q, axis=0, return_index=True, return_inverse=True); F = r.reshape(-1, 3); F = F[(F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 2] != F[:, 0])]; return A[i], k[i].astype(np.uint8), F.astype(np.int32)


def bong_luoi(V, F, o):
    """Lưới thô để đổ bóng: các đỉnh nằm cùng ô o mm nhập làm một."""
    q = np.round(V / o).astype(np.int64); _, r, d = np.unique(q, axis=0, return_inverse=True, return_counts=True); r = r.ravel(); a = np.zeros((len(d), 3)); np.add.at(a, r, V); F = r[F]; F = F[(F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 2] != F[:, 0])]
    return (a / d[:, None]).astype(np.float32), F.astype(np.int32)


class Kho:
    """Gom các mảng vào một tệp, kèm mục lục. Người đọc chỉ ánh xạ tệp vào bộ nhớ."""
    def __init__(s): s.muc, s.b, s.tu = {}, [], 0

    def cat(s, ten, a, kieu):
        b = np.ascontiguousarray(a, kieu).tobytes(); s.muc[ten] = dict(tu=s.tu, co=list(np.shape(a)), kieu=np.dtype(kieu).str); s.b.append(b + b"\0" * (-len(b) % 64)); s.tu += len(s.b[-1])


def nhieu_cam_bien():
    """Nhiễu của cảm biến màu Bayer sau khi nội suy màu: mảng sáng 512 x 512 và mảng màu 256 x 256 x 2, độ lệch chuẩn của phần sáng là 32."""
    g = np.random.default_rng(5); a = np.clip(20000 + 1500 * g.standard_normal((516, 516)), 0, 65535).astype(np.uint16); x = cv2.cvtColor(a, cv2.COLOR_BAYER_BG2BGR_EA)[2:-2, 2:-2, ::-1].astype(float) / 1500; x -= cv2.GaussianBlur(x, (0, 0), 40)
    y = x @ [.299, .587, .114]; x2 = x.reshape(256, 2, 256, 2, 3).mean((1, 3)); uv = np.stack([x2 @ [-.169, -.331, .5], x2 @ [.5, -.419, -.081]], -1); return tuple(np.clip(np.round(q / y.std() * 32), -127, 127) for q in (y, uv))


def nuong(spp=512):
    t0 = time.time(); c = canh.doc(); ra = O / "san"; ra.mkdir(exist_ok=True); hat = secrets.randbits(48); g = np.random.default_rng(hat); cams = [canh.may_anh(c, t, g) for t in canh.CAM]; k = Kho()
    may, E = May(), canh.phong_sang(); trang = canh.roi_ngang(E); may.canh(canh.nen_canh(c)); may.den(E); in_ra = lambda *a: print(f"{time.time() - t0:5.0f} giây ", *a, flush=True); in_ra("đã nạp cảnh")
    for b, m in enumerate(cams):
        W, H = m["co"]; K = np.array([[m["K"][0], 0, m["K"][2] + .5], [0, m["K"][1], m["K"][3] + .5], [0, 0, 1.]]); R, vt = np.array(m["R"]), np.array(m["C"]); a = np.zeros((H, W, 3)); n = max(1, spp // 128)
        for q in range(n): a += may.chup(K, R, vt, W, H, spp=min(spp, 128), sau=5, hat=7 + b + 10 * q, loc=0, meo=m["D"]) / n
        k.cat(f"nen_{b}", np.clip(a * THANG + .5, 0, 65535), "<u2"); so = may.so_hieu(K, R, vt, W, H, 4, m["D"]); k.cat(f"phu_nen_{b}", so[..., 0], "u1"); k.cat(f"phu_tuong_{b}", so[..., 1], "u1"); in_ra(f"camera {m['ten']}: xong ảnh cảnh trống {W} x {H}")
    D, L, G = do_sang(may, (0, 20, 25)); k.cat("huong_nen", chia_deu(D, L, G, 64, (0, 0, 1)), "<f4"); k.cat("roi", roi(D, L, G), "<f4"); y0 = float(c["tuong"]["y"]); k.cat("huong_tuong", chia_deu(*do_sang(may, (0, y0 - 12, 50)), 48, (0, -1, 0)), "<f4")
    nh = sorted({v["nham"] for v in vat.VL}); k.cat("soi", np.stack([soi(D, L, G, q) for q in nh]), "<f4"); in_ra("xong ánh sáng")
    lib = thu_vien(); ao = lib.nhe_khuat; ao.argtypes = [C.c_int, C.c_void_p, C.c_int, C.c_void_p, C.c_int, C.c_void_p]; P = lambda a: a.ctypes.data_as(C.c_void_p); luoi = []
    for i, t in enumerate(vat.TEN):
        A, vl, F = gop_dinh(*vat.dung(t)); q = np.empty(len(A), np.float32); ao(len(A), P(A), len(F), P(F), 192, P(q)); vb, fb = bong_luoi(A[:, :3].astype(float), F, 3.); luoi.append(dict(ten=t, phan_xa=float(A[:, 6:9].mean())))
        for n, a, kieu in (("dinh", np.c_[A, q], "<f4"), ("vl", vl, "u1"), ("tg", F, "<i4"), ("bv", vb, "<f4"), ("bf", fb, "<i4")): k.cat(f"{n}_{i}", a, kieu)
        in_ra(f"vật {t}: {len(F)} tam giác, lưới đổ bóng {len(fb)}")
    ny, nuv = nhieu_cam_bien(); k.cat("nhieu_y", ny, "i1"); k.cat("nhieu_uv", nuv, "i1")
    for m in cams: m["phoi"] = (m["sang"] / (np.mean(c["mau"]["giay"]) * trang[1]) * np.ones(3)).tolist(); m["can"] = (trang[1] / trang).tolist()
    muc = dict(hat=hat, thang=THANG, y0=y0, cam=cams, luoi=luoi, vl=[dict(v, ban_do=nh.index(v["nham"])) for v in vat.VL], muc=k.muc)
    for ten, d in (("canh.bin", b"".join(k.b)), ("canh_that.json", json.dumps(muc).encode())): (ra / (ten + ".moi")).write_bytes(d); (ra / (ten + ".moi")).replace(ra / ten)
    in_ra(f"ghi {k.tu / 1e6:.0f} MB vào {ra}")


if __name__ == "__main__":
    nuong(int(sys.argv[1]) if len(sys.argv) > 1 else 512)
