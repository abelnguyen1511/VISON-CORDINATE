"""Đọc một camera CSI (IMX219) ở chế độ 1640x1232, trọn góc nhìn."""
import json
import os
import threading
import time
from pathlib import Path

import cv2
import numpy as np

W, H = 1640, 1232
THU_MUC = Path(__file__).resolve().parent
TEP_CAM = THU_MUC / "du_lieu" / "cam.json"


def thong_so(so):
    """Ma trận camera và hệ số méo của camera số `so` (chép từ lần hiệu chuẩn bàn cờ của bản đo khoảng cách)."""
    d = json.loads(TEP_CAM.read_text(encoding="utf-8"))[str(so)]
    return np.array(d["K"], float), np.array(d["D"], float)


def ai_giu_camera():
    """Chương trình khác đang dùng camera CSI: [(pid, lệnh)]."""
    kq = []
    for p in Path("/proc").glob("[0-9]*"):
        try:
            if int(p.name) != os.getpid() and "nvarguscamerasrc" in (p / "maps").read_text():
                kq.append((int(p.name), (p / "cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace").strip()))
        except OSError:
            pass
    return kq


class CamCSI:
    def __init__(self, so=1, fps=30):
        self.so, self.fps, self.ong, self.loi = so, fps, None, None
        self.cv, self.moi, self.stt = threading.Condition(), None, 0

    def mo(self):
        import gi
        gi.require_version("Gst", "1.0")
        gi.require_version("GstVideo", "1.0")
        from gi.repository import Gst, GstVideo
        Gst.init(None)
        self.Gst, self.GV, self.loi, self.moi = Gst, GstVideo, None, None
        self.ong = Gst.parse_launch(
            f"nvarguscamerasrc sensor-id={self.so} ee-mode=0 tnr-mode=1 ! video/x-raw(memory:NVMM),width={W},height={H},framerate={self.fps}/1 ! "
            "nvvidconv ! video/x-raw,format=NV12 ! appsink name=ra emit-signals=true max-buffers=1 drop=true sync=false")
        self.ong.get_by_name("ra").connect("new-sample", self._mau)
        self.ong.set_state(Gst.State.PLAYING)

    def _mau(self, ra):
        m = ra.emit("pull-sample")
        if m is None:
            return self.Gst.FlowReturn.EOS
        b = m.get_buffer()
        tt = self.GV.buffer_get_video_meta(b) or self.GV.VideoInfo.new_from_caps(m.get_caps())
        ok, mp = b.map(self.Gst.MapFlags.READ)
        if ok:
            try:
                a = np.frombuffer(mp.data, np.uint8)
                s0, s1, o0, o1 = tt.stride[0], tt.stride[1], tt.offset[0], tt.offset[1]
                y = a[o0:o0 + s0 * H].reshape(H, s0)[:, :W].copy()
                uv = a[o1:o1 + s1 * (H // 2)].reshape(H // 2, s1)[:, :W].reshape(H // 2, W // 2, 2).copy()
            finally:
                b.unmap(mp)
            with self.cv:
                self.moi, self.stt = (y, uv), self.stt + 1
                self.cv.notify_all()
        return self.Gst.FlowReturn.OK

    def lay(self, stt, giay=1.0):
        """Khung mới hơn `stt`: (số thứ tự, Y, UV) hoặc None."""
        with self.cv:
            self.cv.wait_for(lambda: self.stt > stt and self.moi, giay)
            if self.moi and self.stt > stt:
                return (self.stt, *self.moi)
        m = self.ong.get_bus().pop_filtered(self.Gst.MessageType.ERROR) if self.ong else None
        if m is not None:
            self.loi = str(m.parse_error()[0].message)
        return None

    def dong(self):
        ong, self.ong = self.ong, None
        if ong is not None:
            t = threading.Thread(target=ong.set_state, args=(self.Gst.State.NULL,), daemon=True)
            t.start()
            t.join(8)


class CamAo:
    """Phát lại ảnh có sẵn (hàm `anh(k)` trả về Y, UV) để thử không cần camera."""

    def __init__(self, anh, fps=10):
        self.anh, self.fps, self.loi, self.ke = anh, fps, None, 0

    def mo(self):
        self.ke = time.monotonic()

    def lay(self, stt, giay=1.0):
        self.ke = max(self.ke + 1 / self.fps, time.monotonic())
        time.sleep(self.ke - time.monotonic() if self.ke > time.monotonic() else 0)
        return (stt + 1, *self.anh(stt + 1))

    def dong(self):
        pass


class KhuMeo:
    """Khử méo ống kính trong khung (x0, y0, rộng, cao): ảnh xám đủ nét, và ảnh Y, U, V thu nhỏ một nửa."""

    def __init__(self, K, D, khung=(0, 0, W, H)):
        x0, y0, w, h = self.khung = khung
        P = K.copy()
        P[0, 2] -= x0
        P[1, 2] -= y0
        u, v = cv2.initUndistortRectifyMap(K, D, None, P, (w, h), cv2.CV_32FC1)
        self.nua = w // 2, h // 2
        self.y = cv2.convertMaps(u, v, cv2.CV_16SC2)
        self.c = cv2.convertMaps(*((cv2.resize(m, self.nua, interpolation=cv2.INTER_AREA) + 0.5) / 2 - 0.5 for m in (u, v)), cv2.CV_16SC2)

    def xam(self, y):
        return cv2.remap(y, *self.y, cv2.INTER_LINEAR)

    def nho(self, y, uv):
        """(ảnh xám đủ nét, ảnh Y U V thu nhỏ)"""
        a = self.xam(y)
        return a, cv2.merge([cv2.resize(a, self.nua, interpolation=cv2.INTER_AREA), *cv2.split(cv2.remap(uv, *self.c, cv2.INTER_LINEAR, borderValue=(128, 128)))])
