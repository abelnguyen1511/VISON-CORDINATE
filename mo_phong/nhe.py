"""CẢNH ĐANG CHẠY: nền, tường, đèn và hai camera đã nướng sẵn (nuong.py), trên nền có các vật. Chỉ thư mục này biết vật thật sự nằm đâu.

Không dùng GPU, không dùng numpy. Việc nặng nằm trong ve_nhanh.c, dữ liệu chỉ ánh xạ từ tệp. Không có gì đổi thì không vẽ gì.
Nó đưa ra đúng những thứ hai camera thật cũng đưa ra: khung NV12 1640 x 1232 của camera nhìn ngang, khung JPEG 4:2:2 1280 x 720 của camera nhìn từ trên.
"""
import ctypes as C
import json
import math
import mmap
import os
import subprocess
from pathlib import Path

O = Path(__file__).resolve().parent
CAM = ("ngang", "tren")
F9, F3 = C.c_float * 9, C.c_float * 3


# ---------- ma trận 3 x 3 viết theo hàng ----------
def nhan(A, B): return [A[3 * i] * B[j] + A[3 * i + 1] * B[3 + j] + A[3 * i + 2] * B[6 + j] for i in range(3) for j in range(3)]
def xoay(A, v): return [A[3 * i] * v[0] + A[3 * i + 1] * v[1] + A[3 * i + 2] * v[2] for i in range(3)]
def qx(a): c, s = math.cos(a), math.sin(a); return [1, 0, 0, 0, c, -s, 0, s, c]
def qy(a): c, s = math.cos(a), math.sin(a); return [c, 0, s, 0, 1, 0, -s, 0, c]
def qz(a): c, s = math.cos(a), math.sin(a); return [c, -s, 0, s, c, 0, 0, 0, 1]


def quay(xoay_=0., nghieng=0., lan=0.):
    """Độ: xoay quanh trục đứng, nghiêng đầu lên xuống, lăn quanh trục dài của vật."""
    return nhan(qz(math.radians(xoay_)), nhan(qy(math.radians(nghieng)), qx(math.radians(lan))))


def nap_c():
    so, c = O / "tam/libnhe.so", O / "ve_nhanh.c"; so.parent.mkdir(exist_ok=True)
    if not so.exists() or so.stat().st_mtime < c.stat().st_mtime:
        moi = f"{so}.{os.getpid()}"; subprocess.run(["gcc", "-O3", "-march=native", "-ffast-math", "-fno-finite-math-only", "-shared", "-fPIC", "-o", moi, str(c), "-ljpeg", "-lm", "-lpthread"], check=True); os.replace(moi, so)
    return C.CDLL(str(so))


class Phong:
    """Mỗi tiến trình chỉ mở được một cảnh."""

    def __init__(s, san=O / "san"):
        if not (san / "canh_that.json").exists():
            raise SystemExit("Chưa nướng cảnh. Chạy một lần: python mo_phong/nuong.py")
        s.L = L = nap_c(); s.d = d = json.loads((san / "canh_that.json").read_text()); s.y0 = d["y0"]
        with open(san / "canh.bin", "rb") as f: s.m = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_COPY)
        dau = C.addressof(C.c_char.from_buffer(s.m)); n = lambda t: C.c_void_p(dau + d["muc"][t]["tu"]); co = lambda t: d["muc"][t]["co"]; L.nhe_day.restype = C.c_float
        so = lambda k: (C.c_float * len(k))(*k); B, N = co("soi")[1], co("roi")[1]
        L.nhe_den(co("huong_nen")[0], n("huong_nen"), co("huong_tuong")[0], n("huong_tuong"), N, n("roi"), B, C.c_float(s.y0))
        for b, c in enumerate(d["cam"]):
            p = [*c["K"], *c["D"], *c["R"][0], *c["R"][1], *c["R"][2], *c["C"], c["nhoe"], c["goc"], *c["phoi"], *c["can"]]
            L.nhe_cam(b, so(p), *c["co"], int(c["dang"] == "MJPG"), n(f"nen_{b}"), n(f"phu_nen_{b}"), n(f"phu_tuong_{b}"), C.c_float(d["thang"]))
        L.nhe_nhieu(n("nhieu_y"), n("nhieu_uv"), so([c["nhieu"] for c in d["cam"] for _ in range(16)]))
        for i, v in enumerate(d["vl"]): L.nhe_vl(i, C.c_float(v["nham"]), C.c_float(v["bong"]), C.c_void_p(n("soi").value + v["ban_do"] * B * B * 12))
        for i, l in enumerate(d["luoi"]): L.nhe_luoi(co(f"dinh_{i}")[0], n(f"dinh_{i}"), n(f"vl_{i}"), co(f"tg_{i}")[0], n(f"tg_{i}"), co(f"bv_{i}")[0], n(f"bv_{i}"), co(f"bf_{i}")[0], n(f"bf_{i}"), C.c_float(l["phan_xa"]))
        L.nhe_san(); s.ten = [l["ten"] for l in d["luoi"]]; s.vat = {}; s.tam = C.create_string_buffer(1280 * 720 * 4)

    def dat(s, ten, x, y, xoay_=0., cao=0., nghieng=0., lan=0.):
        """Đặt vật: điểm thấp nhất cách nền `cao` mm; (x, y) là chỗ của tâm hộp bao."""
        R = quay(xoay_, nghieng, lan); i = s.ten.index(ten); t = [float(x), float(y), float(cao) - s.L.nhe_day(i, F9(*R))]
        s.vat[ten] = dict(x=float(x), y=float(y), xoay=float(xoay_), cao=float(cao), nghieng=float(nghieng), lan=float(lan), R=R, t=t); s.L.nhe_dat(i, F9(*R), F3(*t), 1)

    def bo(s, ten): s.vat.pop(ten, None); s.L.nhe_dat(s.ten.index(ten), F9(1, 0, 0, 0, 1, 0, 0, 0, 1), F3(), 0)

    def ve(s): return bool(s.L.nhe_ve())

    def khung(s, b, so, ra): s.L.nhe_khung(b, C.c_uint(so & 0xffffffff), C.c_void_p(ra))

    def jpeg(s, b, so, ra, cap): return s.L.nhe_jpeg(b, C.c_uint(so & 0xffffffff), s.tam, C.c_void_p(ra), cap)

    def ma(s, b, chi=-1):
        """Sự thật cho bên chấm: mỗi điểm ảnh của camera b thuộc vật thứ mấy, 255 là không vật nào."""
        w, h = s.d["cam"][b]["co"]; a = C.create_string_buffer(w * h); s.L.nhe_ma(b, chi, a); return a.raw
