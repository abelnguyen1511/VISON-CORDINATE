"""Trang chung của hệ thống, một cổng duy nhất (CONG, mặc định 8091). Giữ camera trên (cam_tren.py), còn camera ngang và các con số thì lấy từ hai chương trình chạy bên trong máy.
  /                 trang xem: hai camera, vị trí 3D, điểm gắp
  /gap              điểm gắp và vị trí 3D, tự đẩy ra khi có số mới (server-sent events)
  /khoi.json        vị trí các vật và mọi cách gắp, cho phần mềm tay máy đọc
  /luong_ngang /anh_ngang.jpg      camera ngang      /luong_tren /usb.jpg /usb.json      camera trên và chỗ đứng của nó
  /trang_thai.json  từng phần đang chạy hay hỏng, vì sao          POST /can_chinh   xin cân chỉnh lại từ đầu
"""
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.nice(5)
import json
import socket
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2

import cam_tren
import duong

cv2.setNumThreads(1)
CONG = int(os.environ.get("CONG", 8091))
VIEN, KHOP = os.environ.get("NGUON", "http://127.0.0.1:8191"), os.environ.get("KHOP", "http://127.0.0.1:8192")
TRANG = os.path.join(duong.O, "nhanh.html")
CHUYEN = {"/gap": KHOP + "/gap", "/khoi.json": KHOP + "/khoi.json", "/ve.json": KHOP + "/ve.json", "/khoi_3d.json": KHOP + "/khoi_3d.json", "/luong_ngang": VIEN + "/luong0", "/anh_ngang.jpg": VIEN + "/anh0.jpg"}


class H(BaseHTTPRequestHandler):
    def dau(s, kieu, dai=None, ma=200):
        s.send_response(ma)
        s.send_header("Content-Type", kieu)
        s.send_header("Cache-Control", "no-store")
        if dai is not None:
            s.send_header("Content-Length", str(dai))
        s.end_headers()

    def tra(s, kieu, b, ma=200):
        s.dau(kieu, len(b), ma)
        s.wfile.write(b)

    def chuyen(s, u):
        """Lấy từ chương trình bên trong rồi đưa ra nguyên văn, kể cả luồng không có hồi kết."""
        s.close_connection = True
        try:
            r = urllib.request.urlopen(u, timeout=6)
        except urllib.error.HTTPError as e:
            return s.tra("text/plain", b"", e.code)
        except OSError:
            return s.tra("text/plain; charset=utf-8", "chương trình bên trong chưa chạy".encode(), 503)
        with r:
            s.dau(r.headers.get("Content-Type", "application/octet-stream"), r.headers.get("Content-Length"))
            while b := r.read1(1 << 18):
                s.wfile.write(b)

    def do_GET(s):
        d = s.path.split("?")[0]
        try:
            if d in ("/", "/nhanh"):
                with open(TRANG, "rb") as f:
                    s.tra("text/html; charset=utf-8", f.read())
            elif d in CHUYEN:
                s.chuyen(CHUYEN[d])
            elif d in ("/luong_tren", "/luong_usb"):
                s.close_connection = True
                if cam_tren.mot_hinh() is None:
                    return s.tra("text/plain; charset=utf-8", (cam_tren.S["loi"] or "").encode(), 503)
                s.dau("multipart/x-mixed-replace; boundary=khung")
                cam_tren.luong(s.wfile.write)
            elif d == "/usb.jpg":
                b = cam_tren.mot_hinh()
                s.tra("image/jpeg", b) if b else s.tra("text/plain; charset=utf-8", (cam_tren.S["loi"] or "").encode(), 503)
            elif d == "/usb.json":
                s.tra("application/json", json.dumps(cam_tren.cho()).encode())
            elif d == "/trang_thai.json":
                try:
                    r = duong.doc(os.path.join(duong.BO, "trang_thai.json"))
                except (OSError, ValueError):
                    r = {}
                r.update(tren=dict(fps=cam_tren.fps(), loi=cam_tren.S["loi"]))
                s.tra("application/json", json.dumps(r, ensure_ascii=False).encode())
            else:
                s.tra("text/plain", b"", 404)
        except OSError:                         # người xem đóng trang
            pass

    def do_POST(s):
        try:
            s.rfile.read(min(int(s.headers.get("Content-Length") or 0), 1 << 16))
            if s.path == "/can_chinh":
                open(os.path.join(duong.BO, "xin_can_chinh"), "w").close()
                return s.tra("application/json", b"{}")
            s.tra("text/plain", b"", 404)
        except (OSError, ValueError):
            pass

    def log_message(s, *a):
        pass

    def address_string(s):
        return "-"


class QuaOng(ThreadingHTTPServer):
    """Cùng trang đó, nghe trên một ổ cắm Unix: dùng khi hệ thống chạy trong hộp kín không có mạng."""
    address_family = socket.AF_UNIX

    def server_bind(s):
        if os.path.exists(s.server_address):
            os.unlink(s.server_address)
        s.socket.bind(s.server_address)
        s.server_name, s.server_port = "ong", 0


if __name__ == "__main__":
    cam_tren.mo()
    if os.environ.get("TRANG_ONG"):
        threading.Thread(target=QuaOng(os.environ["TRANG_ONG"], H).serve_forever, daemon=True).start()
    ThreadingHTTPServer((os.environ.get("NGHE", "0.0.0.0"), CONG), H).serve_forever()
