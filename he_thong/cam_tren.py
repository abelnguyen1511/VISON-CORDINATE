"""Camera trên. Hình JPEG của camera được chuyển thẳng cho người xem, không giải nén rồi nén lại nên gần như không tốn CPU. Không ai xem thì nhả camera ra.
NGUON_TREN: "usb" (camera USB đầu tiên cắm vào máy, mặc định), "usb:/dev/videoN", hoặc "ong:<đường tới ổ cắm>" (dây camera, day_cam.py). Từ chỗ nhận được khung hình trở đi, mọi nguồn
đi chung một đường: cùng loại hình MJPG, cùng cỡ.
  luong(ghi)   hình chạy liên tục      mot_hinh()   một hình JPEG mới
  cho()        camera đứng ở đâu so với tờ lưới"""
import collections
import glob
import os
import threading
import time

import cv2
import numpy as np

import duong
import to_luoi
from day_cam import Day

CO = (1280, 720)
NGUON = os.environ.get("NGUON_TREN", "usb")
CO_HINH = threading.Condition()
S = dict(hinh=None, luc=0.0, xem=0.0, loi="đang mở")
NHIP = collections.deque(maxlen=120)            # lúc tới của các khung gần nhất, để tính fps
G = dict(luc=0.0, thay=0.0, H=None, kq=None, tim=False)
KHOA = threading.Lock()


class Usb:
    def __init__(s, ta):
        p = [ta] if ta else sorted(glob.glob("/dev/v4l/by-id/usb-*-video-index0"))
        if not p:
            raise OSError("chưa cắm camera USB")
        s.c = cv2.VideoCapture(p[0], cv2.CAP_V4L2)
        if not s.c.isOpened():
            raise OSError("không mở được %s" % p[0])
        for k, v in ((cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG")), (cv2.CAP_PROP_FRAME_WIDTH, CO[0]), (cv2.CAP_PROP_FRAME_HEIGHT, CO[1]), (cv2.CAP_PROP_FPS, 30), (cv2.CAP_PROP_CONVERT_RGB, 0)):
            s.c.set(k, v)
        co = int(s.c.get(cv2.CAP_PROP_FRAME_WIDTH)), int(s.c.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if co != CO:
            raise OSError("camera USB không đưa được hình %dx%d (đưa %dx%d)" % (*CO, *co))

    def doc(s):
        ok, a = s.c.read()
        if not ok:
            raise OSError("không lấy được hình (lỏng dây, hoặc chương trình khác đang dùng camera)")
        return a.tobytes()

    def dong(s):
        s.c.release()


class Ong:
    def __init__(s, duong_):
        try:
            s.d = Day(duong_, b"MJPG", CO)
        except OSError as e:
            raise OSError("dây camera %s: %s" % (duong_, e))

    def doc(s):
        return s.d.doc()[0]

    def dong(s):
        s.d.dong()


def _mo():
    loai, _, ta = NGUON.partition(":")
    if loai == "ong" and ta:
        return Ong(ta)
    if loai == "usb":
        return Usb("" if ta == "auto" else ta)
    raise OSError('NGUON_TREN="%s" không hợp lệ: cần usb, usb:/dev/videoN hay ong:<đường>' % NGUON)


def _doc():
    while True:
        if time.time() - S["xem"] > 6:
            time.sleep(.2)
            continue
        c = None
        try:
            c = _mo()
            while time.time() - S["xem"] < 6:
                b = c.doc()
                k = b.rfind(b"\xff\xd9")
                if b[:2] != b"\xff\xd8" or k < 0:       # khung hỏng: bỏ
                    continue
                with CO_HINH:
                    S.update(hinh=b[:k + 2], luc=time.time(), loi=None)
                    NHIP.append(S["luc"])
                    CO_HINH.notify_all()
        except Exception as e:                  # rút dây, tắt nguồn...: báo lý do rồi thử lại mãi
            if S["loi"] != str(e):
                print("camera trên:", e, flush=True)
            S["loi"] = str(e) or type(e).__name__
            time.sleep(1)
        finally:
            if c is not None:
                c.dong()


def _moi(cho=4):
    """Hình mới hơn lúc gọi, hoặc None."""
    with CO_HINH:
        t = time.time()
        return S["hinh"] if CO_HINH.wait_for(lambda: S["luc"] > t, cho) else None


def mot_hinh():
    S["xem"] = time.time()
    return _moi()


def fps():
    n = time.time()
    return sum(n - l < 1 for l in list(NHIP))


def luong(ghi):
    """ghi: hàm gửi dữ liệu cho người xem. Trả về khi camera mất hình."""
    while True:
        b = mot_hinh()
        if b is None:
            return
        ghi(b"--khung\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n" % len(b) + b + b"\r\n")


def _tim(a, k):
    """Tìm tờ giấy từ đầu, chừng 5 giây."""
    try:
        H = to_luoi.tim_H(a, k)
        if H is not None:
            G.update(H=H, luc=0.0)
    except Exception as e:
        print("lỗi tìm giấy ở camera trên:", type(e).__name__, e, flush=True)
    finally:
        G["tim"] = False


def cho():
    """Lưới chuẩn: chỗ đứng do can_chinh.py đo, camera bị chạm thì ba_chieu.py phát hiện và gọi đo lại.
    Giấy kẻ tay: tự đọc, 2 giây một lần; tay che giấy thì giữ số cũ 10 giây. Không ai xem thì không mở camera."""
    if to_luoi.CHUAN:
        try:
            l = os.path.getmtime(duong.HIEU_CHINH)
            if l != G["luc"]:
                G.update(luc=l, kq=dict(duong.doc(duong.HIEU_CHINH)["tren"], lech=0))
        except OSError:
            G["kq"] = None
        return G["kq"]
    with KHOA:
        t = time.time()
        if t - G["luc"] > 2 and t - S["xem"] < 6 and not G["tim"]:
            b = _moi(1)
            if b is None:
                return G["kq"]
            G["luc"] = t
            c = duong.doc(duong.CHINH_USB)
            k, d = np.array(c["K"], float), np.array(c["d"], float)
            a = cv2.undistort(cv2.imdecode(np.frombuffer(b, np.uint8), 0), k, d)
            r = to_luoi.theo(a, G["H"]) if G["H"] is not None else None
            p = to_luoi.tu_the(r[0], k) if r else None
            if p and p[2] < 2:
                G.update(H=r[1], thay=t, kq=dict(K=c["K"], d=c["d"], R=p[0].tolist(), t=p[1].tolist(), lech=round(p[2], 2)))
            else:
                G["tim"] = True
                threading.Thread(target=_tim, args=(a, k), daemon=True).start()
                if t - G["thay"] > 10:
                    G.update(kq=None)
        return G["kq"]


def mo():
    threading.Thread(target=_doc, daemon=True).start()
