#!/usr/bin/env python3
"""PHÁT HÌNH MÔ PHỎNG như hai camera thật: python mo_phong/phat.py [--ong tam/ong] [--cong 8090]

Bên ngoài chỉ nối với cảnh qua hai ổ cắm, giống hai sợi dây camera:
  ngang.sock   camera nhìn ngang: NV12 1640 x 1232, 30 khung mỗi giây, như nvarguscamerasrc qua nvvidconv đưa ra
  tren.sock    camera nhìn từ trên: JPEG 4:2:2 1280 x 720, 30 khung mỗi giây, như camera USB ở chế độ MJPG đưa ra
Mỗi khung là 24 byte đầu (`DAU`: loại hình 4 chữ, rộng, cao, số thứ tự, số byte, giờ chụp CLOCK_MONOTONIC) rồi tới các byte hình. Không kèm gì khác.
Như camera thật: không ai đọc thì không phát, người đọc không kịp thì mất khung, mỗi khung một nhiễu, hai camera chạy theo nhịp riêng.

Cổng web (mặc định 8090) là "bàn tay" của người thử: xem hai hình, dời vật. Vật thật nằm đâu (/that) cũng chỉ có ở cổng này, dành cho bên chấm. Hệ thống đo chạy trong
hộp kín, không có mạng nên không với tới cổng này được.
"""
import argparse
import ctypes as C
import json
import math
import os
import random
import socket
import struct
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

import nhe

O = Path(__file__).resolve().parent
DAU = struct.Struct("<4sHHIId")                                    # loại hình, rộng, cao, số thứ tự, số byte, giờ chụp
KHE = 5                                                            # số khung giữ quay vòng cho người đọc chậm
VAN_TOC, NHAC = 260., 45.                                          # tay dời vật: mm mỗi giây, nhấc cao chừng này
BAO = {"camera_mount": (100, 46), "but": (122, 10), "hop_tai_nghe": (61, 48)}


class Day:
    """Một sợi dây camera: khung mới nhất cho mọi người đang đọc."""

    def __init__(s, duong, loai, co, cap):
        s.duong, s.loai, s.co, s.khe = Path(duong), loai.encode(), co, [bytearray(cap) for _ in range(KHE)]; s.dc = [C.addressof(C.c_char.from_buffer(b)) for b in s.khe]
        s.ban, s.moi, s.so, s.cv, s.nguoi = [0] * KHE, None, 0, threading.Condition(), 0

    def cho_trong(s):
        with s.cv: return next((i for i in range(KHE) if not s.ban[i] and not (s.moi and s.moi[0] == i)), None)

    def dang(s, i, n, luc):
        with s.cv: s.so += 1; s.moi = (i, s.so, n, luc); s.cv.notify_all()

    def cac_khung(s, song=lambda: True):
        """Lần lượt trả về (số thứ tự, phần đầu, các byte hình) của khung mới nhất. Khung còn giữ nguyên tới lần lấy kế tiếp."""
        cuoi = s.so; s._them(1)
        try:
            while song():
                with s.cv:
                    if not s.cv.wait_for(lambda: s.moi and s.moi[1] > cuoi, 1.): continue
                    i, cuoi, n, luc = s.moi; s.ban[i] += 1
                try: yield cuoi, DAU.pack(s.loai, *s.co, cuoi & 0xffffffff, n, luc), memoryview(s.khe[i])[:n]
                finally:
                    with s.cv: s.ban[i] -= 1
        finally: s._them(-1)

    def _them(s, n):
        with s.cv: s.nguoi += n; s.cv.notify_all()

    def don(s):
        s.duong.parent.mkdir(parents=True, exist_ok=True); s.duong.unlink(missing_ok=True); o = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM); f = os.open(s.duong.parent, os.O_PATH); o.bind(f"/proc/self/fd/{f}/{s.duong.name}"); os.close(f); o.listen(4)      # tên ổ cắm chỉ được dài 107 ký tự nên mở qua thư mục
        while True: k, _ = o.accept(); threading.Thread(target=s._gui, args=(k,), daemon=True).start()

    def _gui(s, k):
        k.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 1 << 20); k.settimeout(5.)
        try:
            for _, dau, b in s.cac_khung(): k.sendall(dau); k.sendall(b)
        except OSError: pass
        finally: k.close()


class Canh:
    def __init__(s, ong):
        s.p = nhe.Phong(); cam = s.p.d["cam"]; s.day = [Day(Path(ong) / f"{c['ten']}.sock", c["dang"], c["co"], c["co"][0] * c["co"][1] * 3 // 2) for c in cam]; s.khoa, s.di = [threading.Lock(), threading.Lock()], {}; s.viec = threading.Lock(); s.nhat_ky = []
        for t, v in json.loads((O / "canh.json").read_text())["vat"].items(): s.p.dat(t, v["x"], v["y"], v["xoay"])
        s.p.ve()
        for b in (0, 1): threading.Thread(target=s._chup, args=(b, 1. / cam[b]["fps"]), daemon=True).start(); threading.Thread(target=s.day[b].don, daemon=True).start()
        threading.Thread(target=s._dong, daemon=True).start()

    # ---------- camera ----------
    def _chup(s, b, nhip):
        d, ke = s.day[b], time.monotonic() + b * nhip * .37
        while True:
            with d.cv:
                if not d.nguoi: d.cv.wait_for(lambda: d.nguoi); ke = time.monotonic() + 2 * nhip
            cho = ke - time.monotonic()
            if cho > 0: time.sleep(cho)
            luc = time.monotonic(); ke = max(ke + nhip, luc - nhip); i = d.cho_trong()
            if i is None: continue
            with s.khoa[b]:
                if b: n = s.p.jpeg(b, d.so, d.dc[i], len(d.khe[i]))
                else: s.p.khung(b, d.so, d.dc[i]); n = len(d.khe[i])
            d.dang(i, n, luc)

    # ---------- bàn tay dời vật ----------
    def _dong(s):
        while True:
            t = time.monotonic()
            with s.viec:
                for ten, d in list(s.di.items()):
                    k = min(1., (t - d["luc"]) / d["lau"]); a, b = d["tu"], d["toi"]; q = [x + (y - x) * (3 * k * k - 2 * k ** 3) for x, y in zip(a, b)]; q[3] = max(q[3], a[3] + (b[3] - a[3]) * k + d["nhac"] * math.sin(math.pi * k) ** .5 if d["nhac"] and 0 < k < 1 else q[3])
                    with s.khoa[0], s.khoa[1]: s.p.dat(ten, *q)
                    if k >= 1: del s.di[ten]
                with s.khoa[0], s.khoa[1]:
                    if s.p.ve(): s._ghi()
            time.sleep(max(.004, 1 / 30 - (time.monotonic() - t)))

    def _ghi(s): s.nhat_ky = s.nhat_ky[-3000:] + [(time.monotonic(), {t: (v["t"], v["R"]) for t, v in s.p.vat.items()})]

    def bao(s, ten, x, y, xoay, le=1.5):
        a, b = (v / 2 + le for v in BAO[ten]); c, k = math.cos(math.radians(xoay)), math.sin(math.radians(xoay)); return [(x + c * u - k * v, y + k * u + c * v) for u, v in ((-a, -b), (a, -b), (a, b), (-a, b))]

    def vuong(s, ten, x, y, xoay, cao, nghieng=0., lan=0.):
        """Vì sao không đặt được ở đây, None là đặt được."""
        P = s.bao(ten, x, y, xoay)
        if max(p[1] for p in P) > s.p.y0 - 1: return "đụng tường"
        if min(p[1] for p in P) < -160 or max(abs(p[0]) for p in P) > 180: return "ra ngoài tầm nhìn của hai camera"
        if cao < 30:
            for t, v in s.p.vat.items():
                d = s.di.get(t, {}).get("toi") or (v["x"], v["y"], v["xoay"], v["cao"])
                if t != ten and d[3] < 30 and de_nhau(P, s.bao(t, *d[:3])): return f"đè lên {t}"

    def dat(s, ten, x, y, xoay=0., cao=0., nghieng=0., lan=0., truot=False, ngay=False):
        with s.viec:
            loi = s.vuong(ten, x, y, xoay, cao, nghieng, lan)
            if loi: return loi
            v = s.p.vat.get(ten); b = [x, y, xoay, cao, nghieng, lan]
            if v is None or ngay: s.di[ten] = dict(tu=b, toi=b, luc=time.monotonic() - 1, lau=1., nhac=0.); return None
            a = [v["x"], v["y"], v["xoay"], v["cao"], v["nghieng"], v["lan"]]; b[2] = a[2] + (b[2] - a[2] + 180) % 360 - 180; xa = math.hypot(b[0] - a[0], b[1] - a[1]); goc = max(abs(b[i] - a[i]) for i in (2, 4, 5))
            s.di[ten] = dict(tu=a, toi=b, luc=time.monotonic(), lau=max(.05 if truot else .3, (xa + abs(b[3] - a[3])) / VAN_TOC, goc / 200), nhac=0. if truot or xa < 8 else NHAC)

    def bo(s, ten):
        with s.viec:
            s.di.pop(ten, None)
            with s.khoa[0], s.khoa[1]: s.p.bo(ten)

    def xao(s, g=random):
        """Đặt lại ngẫu nhiên cả ba vật."""
        with s.viec: s.di.clear()
        for t in s.p.ten: s.bo(t)
        for t in s.p.ten:
            for _ in range(400):
                q = g.uniform(-75, 75), g.uniform(-100, 105), g.uniform(-180, 180)
                if s.vuong(t, *q, 0) is None: s.dat(t, *q, ngay=True); time.sleep(.08); break

    def that(s):
        """Sự thật, chỉ dành cho bên chấm."""
        with s.viec: return dict(luc=time.monotonic(), dang_dong=list(s.di), vat={t: dict(v) for t, v in s.p.vat.items()}, cam=[{k: c[k] for k in ("ten", "co", "K", "D", "R", "C")} for c in s.p.d["cam"]], y0=s.p.y0)


def de_nhau(P, Q):
    """Hai tứ giác lồi có đè lên nhau không."""
    for A in (P, Q):
        for (x0, y0), (x1, y1) in zip(A, A[1:] + A[:1]):
            n = (y1 - y0, x0 - x1); a, b = [p[0] * n[0] + p[1] * n[1] for p in P], [p[0] * n[0] + p[1] * n[1] for p in Q]
            if max(a) <= min(b) or max(b) <= min(a): return False
    return True


class Web(BaseHTTPRequestHandler):
    protocol_version, canh = "HTTP/1.1", None

    def log_message(s, *a): pass

    def tra(s, d, loai="application/json", ma=200):
        d = d if isinstance(d, bytes) else json.dumps(d, ensure_ascii=False).encode(); s.send_response(ma); s.send_header("Content-Type", loai); s.send_header("Content-Length", str(len(d))); s.send_header("Cache-Control", "no-store"); s.end_headers(); s.wfile.write(d)

    def do_GET(s):
        d = urlparse(s.path).path
        if d == "/": return s.tra((O / "web/canh.html").read_bytes(), "text/html; charset=utf-8")
        if d == "/that": return s.tra(s.canh.that())
        if d == "/nhat_ky": return s.tra(s.canh.nhat_ky)
        if d in ("/xem0", "/xem1"): return s.xem(int(d[-1]))
        s.tra(b"", ma=404)

    def do_POST(s):
        try: v = json.loads(s.rfile.read(int(s.headers.get("Content-Length") or 0)) or b"{}")
        except ValueError: return s.tra(dict(loi="không đọc được yêu cầu"), ma=400)
        d, c = urlparse(s.path).path, s.canh; ten = v.get("ten")
        if d == "/xao": c.xao(); return s.tra(dict(loi=None))
        if ten not in c.p.ten: return s.tra(dict(loi="không có vật này"), ma=400)
        if d == "/bo": c.bo(ten); return s.tra(dict(loi=None))
        if d == "/dat": return s.tra(dict(loi=c.dat(ten, *(float(v.get(k, m)) for k, m in (("x", 0), ("y", 0), ("xoay", 0), ("cao", 0), ("nghieng", 0), ("lan", 0))), truot=bool(v.get("truot")), ngay=bool(v.get("ngay")))))
        s.tra(b"", ma=404)

    def xem(s, b):
        """Hình cho người thử xem, thưa hơn: chính những khung đang phát ra ổ cắm."""
        s.send_response(200); s.send_header("Content-Type", "multipart/x-mixed-replace; boundary=anh"); s.send_header("Cache-Control", "no-store"); s.end_headers(); s.close_connection = True; truoc = 0.
        try:
            for _, _, a in s.canh.day[b].cac_khung():
                if time.monotonic() - truoc < .1: continue
                truoc = time.monotonic(); a = bytes(a) if b else jpeg_nv12(a, *s.canh.day[b].co); s.wfile.write(b"--anh\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n" % len(a) + a + b"\r\n")
        except OSError: pass


def jpeg_nv12(a, w, h):
    import cv2
    import numpy as np
    return cv2.imencode(".jpg", cv2.resize(cv2.cvtColor(np.frombuffer(a, np.uint8).reshape(h * 3 // 2, w), cv2.COLOR_YUV2BGR_NV12), (w // 2, h // 2), interpolation=cv2.INTER_AREA), [1, 85])[1].tobytes()


if __name__ == "__main__":
    q = argparse.ArgumentParser(); q.add_argument("--ong", default=str(O.parent / "tam/ong")); q.add_argument("--cong", type=int, default=8090); q.add_argument("--may", default="0.0.0.0"); a = q.parse_args()
    try: w = ThreadingHTTPServer((a.may, a.cong), Web)      # mở cổng trước: cổng bận thì dừng luôn, không giành hai sợi dây của cảnh đang chạy
    except OSError as e: raise SystemExit(f"Không mở được cổng {a.cong}: {e.strerror}. Cảnh mô phỏng (hay chương trình khác) đang chạy ở đó rồi.")
    Web.canh = Canh(a.ong); w.daemon_threads = True; print(f"Cảnh mô phỏng: http://{a.may}:{a.cong}/ ; hai dây camera ở {a.ong}", flush=True); w.serve_forever()
