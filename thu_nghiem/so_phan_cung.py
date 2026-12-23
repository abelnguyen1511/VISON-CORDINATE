#!/usr/bin/env python3
"""So các phần cứng của Jetson khi làm cùng một việc: khử méo và nén JPEG.

Mỗi cách đo hai thứ: phải chờ bao lâu, và tốn bao nhiêu CPU (CPU còn phải chia cho AI và các chương trình khác). Hình đưa vào đều nhịp 30 khung/giây như
camera thật: chạy dồn dập liên tục thì khối phần cứng nào cũng được giữ ở xung cao nhất, số đo đẹp hơn lúc dùng thật.

    python3 thu_nghiem/so_phan_cung.py [thư mục phim thô]
"""
import ctypes as C
import os
import resource
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np

import mo_phong as mp
import cam as camera

S, p = mp._so, mp._p
SO_KHUNG, NHIP = 90, 1 / 30


def cpu():
    r = resource.getrusage(resource.RUSAGE_SELF)
    return r.ru_utime + r.ru_stime


def do(ten, ham, khung, lay=lambda r: r):
    """Gọi ham(khung thứ i) đều nhịp; in ra thời gian chờ và CPU. Trả về kết quả của khung đầu."""
    try:
        kq = [np.array(a) for a in lay(ham(khung[0]))]
        for i in range(5):
            ham(khung[i % len(khung)])
    except Exception as e:  # khối phần cứng không có hay không nhận kiểu ảnh này
        print(f"  {ten:44s} không chạy được: {str(e).splitlines()[0][:90]}")
        return None
    t, nghi = [], 0.0
    c0, moc = cpu(), time.perf_counter()
    for i in range(SO_KHUNG):
        a = time.perf_counter()
        ham(khung[i % len(khung)])
        t.append(time.perf_counter() - a)
        moc += NHIP
        time.sleep(max(moc - time.perf_counter(), 0))
    c = cpu() - c0
    # phần CPU của chính vòng lặp và các luồng nền lúc không làm gì
    c0, moc = cpu(), time.perf_counter()
    for i in range(SO_KHUNG // 3):
        moc += NHIP
        time.sleep(max(moc - time.perf_counter(), 0))
    nghi = (cpu() - c0) / (SO_KHUNG // 3)
    print(f"  {ten:44s} chờ {np.median(t) * 1e3:6.2f} ms (95%: {np.quantile(t, .95) * 1e3:6.2f})   CPU {max(c / SO_KHUNG - nghi, 0) * 1e3:6.2f} ms")
    return kq


def ban_do(K, D, kh):
    """Điểm (x, y) của ảnh đã khử méo nằm ở đâu trên ảnh gốc."""
    x0, y0, w, h = kh
    P = K.copy()
    P[0, 2] -= x0
    P[1, 2] -= y0
    return cv2.initUndistortRectifyMap(K, D, None, P, (w, h), cv2.CV_32FC1)


def khu_meo(khung, K, D, kh):
    x0, y0, w, h = kh
    mx, my = ban_do(K, D, kh)
    nx, ny = [(m[::2, ::2] + m[1::2, 1::2]) / 4 - .25 for m in (mx, my)]
    print(f"Khử méo và cắt, {khung[0][0].shape[1]}×{khung[0][0].shape[0]} NV12 → {w}×{h} NV12:")
    chuan = [cv2.remap(a.astype(np.float32), u, v, cv2.INTER_LINEAR) for a, u, v in ((khung[0][0], mx, my), (khung[0][1], nx, ny))]
    ket = {}
    a1, a2 = cv2.convertMaps(mx, my, cv2.CV_16SC2)
    b1, b2 = cv2.convertMaps(nx, ny, cv2.CV_16SC2)
    ra = [np.empty((h, w), np.uint8), np.empty((h // 2, w // 2, 2), np.uint8)]

    def cv(f):
        cv2.remap(f[0], a1, a2, cv2.INTER_LINEAR, ra[0])
        cv2.remap(f[1], b1, b2, cv2.INTER_LINEAR, ra[1])
        return ra
    for n in (6, 1):
        cv2.setNumThreads(n)
        ket[f"CPU, OpenCV, {n} luồng"] = do(f"CPU, OpenCV, {n} luồng", cv, khung)
    cv2.setNumThreads(6)

    S.me_moi.restype = S.me_chay.restype = C.c_void_p
    m = C.c_void_p(S.me_moi(p(np.ascontiguousarray(K, np.float64)), p(np.ascontiguousarray(D, np.float64).ravel()[:5].copy()), p(np.array(kh, np.int32))))

    def rust(f):
        q = C.c_void_p()
        r = S.me_chay(m, p(f[0]), p(f[1]), 1640, 1232, C.byref(q))
        return [np.ctypeslib.as_array((C.c_uint8 * (w * h)).from_address(r)).reshape(h, w), np.ctypeslib.as_array((C.c_uint8 * (w * h // 2)).from_address(q.value)).reshape(h // 2, w // 2, 2)]
    luong = os.environ.get("RAYON_NUM_THREADS", "6")
    ket["CPU, Rust"] = do(f"CPU, Rust, {luong} luồng (đang dùng)", rust, khung)
    try:
        import vpi
    except ImportError:
        print("  không có VPI")
        return
    W = vpi.WarpMap(vpi.WarpGrid((w, h)))
    a = np.asarray(W)
    a[:h, :w, 0], a[:h, :w, 1] = mx, my
    for b in ("CPU", "CUDA", "VIC", "PVA"):
        nen = getattr(vpi.Backend, b)
        dau_ra = vpi.Image((w, h), vpi.Format.NV12_ER)

        def chay(f, nen=nen, dau_ra=dau_ra):
            with nen:
                vpi.asimage([f[0], f[1]], vpi.Format.NV12_ER).remap(W, out=dau_ra, interp=vpi.Interp.LINEAR)
            with dau_ra.rlock_cpu() as d:
                return [d[0][:h, :w], d[1][: h // 2, : w // 2]]
        ket["VPI " + b] = do(f"{b}, VPI", chay, khung)
    for ten, r in ket.items():
        if r:
            print("    %-26s lệch chuẩn Y %.2f (99.9%%: %.0f)  UV %.2f" % (ten, np.abs(r[0] - chuan[0]).mean(), np.quantile(np.abs(r[0] - chuan[0]), .999), np.abs(r[1] - chuan[1]).mean()))


def jpeg(khung, cl=82):
    h, w = khung[0][0].shape
    print(f"Nén JPEG, {w}×{h} NV12, chất lượng {cl}:")
    bgr = [cv2.cvtColor(np.vstack([a, b.reshape(h // 2, w)]), cv2.COLOR_YUV2BGR_NV12) for a, b in khung[:1]]
    ket = {}
    ket["OpenCV"] = do("CPU, OpenCV (NV12 → BGR → JPEG)", lambda f: cv2.imencode(".jpg", cv2.cvtColor(np.vstack([f[0], f[1].reshape(h // 2, w)]), cv2.COLOR_YUV2BGR_NV12), [cv2.IMWRITE_JPEG_QUALITY, cl]), khung, lambda r: [r[1]])
    with tempfile.TemporaryDirectory() as t:
        so = f"{t}/nen.so"
        subprocess.run(["gcc", "-O3", "-shared", "-fPIC", "-o", so, str(mp.GOC / "rust/cpp/nen.c"), "-ljpeg"], check=True)
        n = C.CDLL(so)
    n.nen_jpeg.restype = C.c_ulong
    libc = C.CDLL(None)
    libc.free.argtypes = [C.c_void_p]

    def turbo(f):
        r = C.c_void_p()
        k = n.nen_jpeg(p(f[0]), p(f[1]), w, h, w, cl, C.byref(r))
        d = np.frombuffer(C.string_at(r, k), np.uint8)
        libc.free(r)
        return [d]
    ket["libjpeg-turbo"] = do("CPU, libjpeg-turbo thẳng từ NV12 (đang dùng)", turbo, khung)
    import gi
    gi.require_version("Gst", "1.0")
    from gi.repository import Gst
    Gst.init(None)
    b4 = (w + 3) & ~3  # GStreamer quy ước mỗi hàng của ảnh trong RAM dài bội số của 4

    def nv12(f):
        r = np.zeros((h * 3 // 2, b4), np.uint8)
        r[:h, :w], r[h:, :w] = f[0], f[1].reshape(h // 2, w)
        return r.tobytes()

    def i420(f):
        u, v = cv2.split(f[1])
        r = [np.zeros((h, b4), np.uint8), np.zeros((h // 2, (w // 2 + 3) & ~3), np.uint8), np.zeros((h // 2, (w // 2 + 3) & ~3), np.uint8)]
        r[0][:, :w], r[1][:, : w // 2], r[2][:, : w // 2] = f[0], u, v
        return b"".join(x.tobytes() for x in r)
    for ten, kieu, giua, goi in (("khối NVJPG, đưa thẳng từ RAM (I420)", "I420", "", i420), ("khối NVJPG, qua VIC (nvvidconv)", "NV12", "nvvidconv ! video/x-raw(memory:NVMM),format=NV12 !", nv12)):
        try:
            o = Gst.parse_launch(f"appsrc name=v format=time caps=video/x-raw,format={kieu},width={w},height={h},framerate=30/1 ! {giua} nvjpegenc quality={cl} ! appsink name=r max-buffers=1 sync=false")
        except Exception as e:
            print("  ", ten, e)
            continue
        v, r = o.get_by_name("v"), o.get_by_name("r")
        o.set_state(Gst.State.PLAYING)

        def nv(f, v=v, r=r, goi=goi):
            v.emit("push-buffer", Gst.Buffer.new_wrapped(goi(f)))
            x = r.emit("try-pull-sample", 2 * Gst.SECOND)
            if x is None:
                raise RuntimeError("không ra ảnh nào")
            x = x.get_buffer()
            return [np.frombuffer(x.extract_dup(0, x.get_size()), np.uint8)]
        ket[ten] = do(ten, nv, khung)
        o.set_state(Gst.State.NULL)
    for ten, r in ket.items():
        if r:
            d = cv2.imdecode(r[0], 1)
            print("    %-34s %4d KB, PSNR %.1f dB" % (ten, r[0].size // 1024, cv2.PSNR(d, bgr[0]) if d is not None and d.shape == bgr[0].shape else 0))


if __name__ == "__main__":
    K, D = camera.thong_so(1)
    t = Path(sys.argv[1]) if len(sys.argv) > 1 else mp.GOC / "tam/phim/xe_go_tho"
    n = 1640 * 1232 * 3 // 2
    d = np.fromfile(t / "hinh.nv12", np.uint8, count=30 * n).reshape(-1, n)
    khung = [(np.ascontiguousarray(f[: 1640 * 1232].reshape(1232, 1640)), np.ascontiguousarray(f[1640 * 1232:].reshape(616, 820, 2))) for f in d]
    kh = (238, 356, 1162, 700)
    khu_meo(khung, K, D, kh)
    thang = [tuple(cv2.remap(a, *[m if i == 0 else (m[::2, ::2] + m[1::2, 1::2]) / 4 - .25 for m in ban_do(K, D, kh)], cv2.INTER_LINEAR) for i, a in enumerate(f)) for f in khung[:10]]
    jpeg([(np.ascontiguousarray(a), np.ascontiguousarray(b)) for a, b in thang])
