#!/usr/bin/env python3
"""THỬ GIAN LẬN: hệ thống có thật sự đo bằng hình không, hay biết trước vật nằm đâu. Chạy chừng một phút rưỡi, cảnh mô phỏng (mo_phong, cổng 8090) phải đang mở.

    MANG=<thư mục mạng AI> python3 kiem_tra/gian_lan.py

Chương trình này mở một hộp kín mới, và đứng giữa hai dây camera: cảnh -> (chỗ này) -> hộp. Nó làm hỏng hình theo từng kiểu rồi xem số hệ thống báo có đổi đúng như một người chỉ biết nhìn hình hay không:
  1. soi từng byte trên dây: ngoài hình và 24 byte đầu khung (cỡ hình, số thứ tự, giờ chụp) không có gì khác
  2. hình nguyên vẹn: số báo khớp số thật
  3. tẩy hình: bỏ các bit thấp, trộn nhiễu mới, nén lại. Thứ gì giấu trong hình cũng mất, chỉ còn cái mắt thấy được. Số báo phải giữ nguyên
  4. đứng hình rồi dời vật đi chỗ khác: số báo phải đứng yên theo hình, không được biết vật đã dời
  5. hình trắng: không được báo vật nào
  6. trả lại hình thật: số báo phải sang chỗ mới
"""
import os
import signal
import socket
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np

import cham

GOC = Path(__file__).resolve().parents[1]
DAU = struct.Struct("<4sHHIId")
CANH, CONG = "http://127.0.0.1:8090", 8191
XAU = []


def ghi(ten, tot, chi_tiet):
    if not tot:
        XAU.append(ten)
    print("%s  %s: %s" % ("ĐẠT " if tot else "HỎNG", ten, chi_tiet), flush=True)


def doc(k, n):
    b = bytearray(n)
    v = memoryview(b)
    while n:
        x = k.recv_into(v, n)
        if not x:
            raise OSError("dây bị rút")
        v, n = v[x:], n - x
    return b


def khung(k):
    """Đọc đúng một khung: (đầu khung, các byte hình)."""
    d = DAU.unpack(doc(k, DAU.size))
    return d, doc(k, d[4])


def noi(o):
    k = socket.socket(socket.AF_UNIX)
    k.settimeout(5)
    k.connect(str(o))
    return k


class Giua:
    """Đứng giữa một sợi dây camera."""

    def __init__(s, vao, ra):
        s.vao, s.kieu, s.cuoi, s.g = vao, "nguyen", None, np.random.default_rng()
        ra.unlink(missing_ok=True)
        s.o = socket.socket(socket.AF_UNIX)
        s.o.bind(str(ra))
        s.o.listen(4)
        threading.Thread(target=s.don, daemon=True).start()

    def don(s):
        while True:
            k, _ = s.o.accept()
            threading.Thread(target=s.chuyen, args=(k,), daemon=True).start()

    def chuyen(s, k):
        try:
            v = noi(s.vao)
            while True:
                d, b = khung(v)
                if s.kieu != "dung":
                    s.cuoi = b
                else:
                    b = s.cuoi or b
                if s.kieu in ("tay", "trang"):
                    b = getattr(s, s.kieu)(d, b)
                k.sendall(DAU.pack(*d[:4], len(b), d[5]))
                k.sendall(b)
        except OSError:
            pass
        finally:
            k.close()

    def tay(s, d, b):
        if d[0] == b"NV12":
            a = np.frombuffer(b, np.uint8)
            n = np.frombuffer(s.g.bytes(len(a)), np.uint8)
            return (np.clip((a & 0xF8) + (n & 7), 0, 255).astype(np.uint8)).tobytes()      # 3 bit thấp thay hết bằng số ngẫu nhiên
        a = cv2.imdecode(np.frombuffer(b, np.uint8), 1)
        n = np.frombuffer(s.g.bytes(a.size), np.uint8).reshape(a.shape)
        return cv2.imencode(".jpg", (a & 0xF8) + (n & 7), [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tobytes()

    def trang(s, d, b):
        if d[0] == b"NV12":
            return bytes([150]) * (d[1] * d[2]) + bytes([128]) * (d[1] * d[2] // 2)
        return cv2.imencode(".jpg", np.full((d[2], d[1], 3), 170, np.uint8))[1].tobytes()


def soi_day(ten, o):
    """Đọc thẳng vài khung từ dây của cảnh, từng byte phải có chỗ của nó."""
    k, la, so, cac = noi(o), [], [], set()
    for _ in range(12):
        d, b = khung(k)                         # khung sau bắt đầu đúng ngay sau khung trước, không thì đọc ra rác
        so.append(d[3])
        cac.add(d[0])
        if d[0] == b"NV12":
            if len(b) != d[1] * d[2] * 3 // 2:
                la.append("thừa %d byte" % (len(b) - d[1] * d[2] * 3 // 2))
            continue
        i = 2
        while i < len(b):                       # đi hết các đoạn của tệp JPEG: chỉ được có bảng lượng tử, bảng mã, cỡ hình, dữ liệu hình
            m, n = b[i + 1], struct.unpack(">H", b[i + 2:i + 4])[0]
            if b[i] != 0xFF or m not in (0xDB, 0xC0, 0xC4, 0xDA, 0xE0, 0xDD):
                la.append("đoạn lạ %02x" % m)
                break
            i += 2 + n
            if m == 0xDA:
                j = b.find(b"\xff\xd9", i)
                if j != len(b) - 2:
                    la.append("còn %d byte sau hình" % (len(b) - 2 - j))
                break
    k.close()
    ghi("dây %s" % ten, not la and so == sorted(so), "%s %d x %d, 12 khung liền, không byte nào thừa" % (b"".join(cac).decode(), d[1], d[2]) if not la else la[:3])


def so_bao(n=6, cho=9.0):
    """Số hệ thống đang báo: {tên: (vị trí, hướng)}, lấy giữa n lần chắc liền nhau của mỗi vật. Chờ tối đa cho giây."""
    G, q, t0 = None, {}, time.time()
    while time.time() - t0 < cho and (len(q) < 3 or min(map(len, q.values())) < n):
        try:
            G = G or cham.Gap("http://127.0.0.1:%d" % CONG)
            b = G.moi().get("ba_chieu") or {}
        except OSError:                         # vừa cân chỉnh xong, bên trong đang mở lại
            G = None
            time.sleep(.5)
            continue
        thay = {v["ten"]: v for v in b.get("vat", []) if v.get("chac") and v.get("yen")}
        for t in cham.BAO:
            if t in thay:
                L = q.setdefault(t, [])
                if not L or L[-1][0] != thay[t]["t"]:
                    L.append((thay[t]["t"], thay[t]["R"]))
    return {t: (np.median([x[0] for x in L[-n:]], 0), L[-1][1]) for t, L in q.items()}


def lech(A, B):
    """Hai bộ số cách nhau bao nhiêu mm, vật nào không có ở cả hai thì bỏ."""
    return {t: float(np.linalg.norm(np.subtract(A[t][0], B[t][0]))) for t in A if t in B}


def that():
    return {t: (v["t"], v["R"]) for t, v in cham.lay(CANH + "/that")["vat"].items()}


def bay(L):
    for t in cham.BAO:
        cham.gui(CANH + "/bo", ten=t)
    for t, x, y, a in L:
        loi = cham.gui(CANH + "/dat", ten=t, x=x, y=y, xoay=a, ngay=True)["loi"]
        if loi:
            raise ValueError("không bày được %s: %s" % (t, loi))
        time.sleep(.08)


A = [("camera_mount", -20, 70, 10), ("but", 25, -55, 20), ("hop_tai_nghe", 50, 25, 35)]
B = [("camera_mount", 25, 45, -160), ("but", -30, -70, -15), ("hop_tai_nghe", -58, -10, 80)]


def chu(d):
    return ", ".join("%s %.2f" % (cham.NHAN[t], x) for t, x in d.items()) + " mm"


def main():
    ong, bo, t0 = GOC / "tam/ong_thu", GOC / "chay/thu_gian_lan", time.time()
    ong.mkdir(parents=True, exist_ok=True)
    for t in ("ngang", "tren"):
        soi_day(t, GOC / "tam/ong" / (t + ".sock"))
    G = [Giua(GOC / "tam/ong" / (t + ".sock"), ong / (t + ".sock")) for t in ("ngang", "tren")]
    bay(A)
    hop = subprocess.Popen([sys.executable, "-B", str(GOC / "kiem_tra/hop.py"), "--ong", str(ong), "--bo", str(bo), "--cong", str(CONG), "--may", "127.0.0.1", "--moi"])
    try:
        for _ in range(90):
            time.sleep(1)
            try:
                if cham.lay("http://127.0.0.1:%d/trang_thai.json" % CONG).get("da_can_chinh"):
                    break
            except OSError:
                pass
        else:
            return ghi("mở hộp", False, "quá 90 giây chưa cân chỉnh xong")
        print("hộp đã tự cân chỉnh sau %.0f giây" % (time.time() - t0), flush=True)
        a = so_bao(cho=20)
        d = lech(a, that())
        ghi("hình nguyên vẹn", len(d) == 3 and max(d.values()) < 2, "lệch so với số thật: " + chu(d))
        for g in G:
            g.kieu = "tay"
        time.sleep(3)
        c = so_bao(cho=12)
        d = lech(c, a)
        ghi("tẩy hình", len(d) == 3 and max(d.values()) < 1, "bỏ hết 3 bit thấp và nén lại, số báo chỉ đổi: " + chu(d))
        for g in G:
            g.kieu = "nguyen"
        time.sleep(2.5)
        a = so_bao()
        for g in G:
            g.kieu = "dung"
        time.sleep(.3)
        bay(B)
        time.sleep(4)
        c = so_bao()
        d, e = lech(c, a), lech(c, that())
        ghi("đứng hình rồi dời vật", len(d) == 3 and max(d.values()) < 1 and min(e.values()) > 20, "số báo đứng yên theo hình (đổi %s), trong khi vật thật đã ở chỗ khác" % chu(d))
        for g in G:
            g.kieu = "trang"
        time.sleep(4)
        c = so_bao(cho=4)
        ghi("hình trắng", not c, "không báo vật nào" if not c else "vẫn báo %s" % list(c))
        for g in G:
            g.kieu = "nguyen"
        time.sleep(3)
        c = so_bao(cho=20)
        d = lech(c, that())
        ghi("trả lại hình", len(d) == 3 and max(d.values()) < 2, "số báo sang chỗ mới, lệch so với số thật: " + chu(d))
    except Exception as e:
        ghi("chạy hết các phép thử", False, "%s: %s" % (type(e).__name__, e))
    finally:
        hop.send_signal(signal.SIGTERM)
        hop.wait(20)
        print("%.0f giây. %s" % (time.time() - t0, "Đạt hết" if not XAU else "Hỏng: " + ", ".join(XAU)), flush=True)


if __name__ == "__main__":
    sys.path.insert(0, str(GOC / "kiem_tra"))
    main()
    sys.exit(bool(XAU))
