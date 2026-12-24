#!/usr/bin/env python3
"""Thử vòng kín, đúng thời gian thực: một bộ điều khiển đẩy vật tới đích mà chỉ được nhìn qua tam-go.

    MuJoCo tính vật lý và vẽ vật -> ghép lên ảnh thật của tấm gỗ, thêm nhiễu -> tam-go nhận như từ camera
        ^                                                                              |
        +------------ lệnh cho tay đẩy <- bộ điều khiển <- quan_sat.py (RAM) <---------+

Bộ điều khiển viết bằng tay, KHÔNG phải AI đã train: nó chỉ để xem input có đủ đúng và đủ nhanh để điều khiển hay không. Thay nó bằng AI thật thì sửa
hàm `dieu_khien`. Cần gói mujoco (pip install mujoco).

    python3 thu_nghiem/vong_kin.py                 # nhìn qua tam-go
    python3 thu_nghiem/vong_kin.py --nhin that     # mốc so sánh: đọc thẳng đáp án của MuJoCo
    python3 thu_nghiem/vong_kin.py --khong-doan    # tam-go không bù độ trễ
"""
import argparse
import fcntl
import json
import os
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
import cv2
import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import phim
from mo_phong import GOC, camera_tt
from quan_sat import MatNguon, QuanSat

H, K, COT, HANG = phim.H, phim.K, phim.cot, phim.hang
R_TAY = .007
CO = np.array([.04, .04, .03])      # hộp, mét
R, t = camera_tt(H, K)
TAM = (-R.T @ t.ravel() - [COT / 2, HANG / 2, 0]) * .01
w, h = phim.rong, phim.cao


def so(v):
    return " ".join(f"{x:.6g}" for x in np.ravel(v))


CANH = f"""<mujoco>
  <option timestep="0.002" cone="elliptic" impratio="5" integrator="implicitfast"/>
  <visual><global offwidth="{w}" offheight="{h}"/><quality shadowsize="2048"/><headlight ambient=".45 .45 .45" diffuse=".2 .2 .2" specular="0 0 0"/></visual>
  <worldbody>
    <light directional="true" pos="-.1 .3 1" dir=".25 -.35 -1" diffuse=".5 .5 .5" specular=".1 .1 .1"/>
    <camera name="cam" pos="{so(TAM)}" xyaxes="{so(R[0])} {so(-R[1])}" resolution="{w} {h}" sensorsize="{w * 1e-6} {h * 1e-6}" focalpixel="{K[0, 0]:.4f} {K[1, 1]:.4f}" principalpixel="{w / 2 - K[0, 2] - .5:.4f} {h / 2 - K[1, 2] - .5:.4f}"/>
    <geom name="go" type="box" size="{(COT / 2 + 1.2) * .01} {(HANG / 2 + 1.2) * .01} .005" pos="0 0 -.005" rgba=".9 .9 .9 1" friction=".35 .005 .0001"/>
    <body name="vat" pos="0 0 {CO[2] / 2}"><freejoint/><geom name="vat" type="box" size="{so(CO / 2)}" density="600" rgba=".85 .32 .08 1" friction=".35 .005 .0001"/></body>
    <body name="tay" pos="0 0 0">
      <joint name="x" type="slide" axis="1 0 0" damping="8"/><joint name="y" type="slide" axis="0 1 0" damping="8"/>
      <geom type="capsule" fromto="0 0 .012 0 0 .13" size="{R_TAY}" mass=".15" rgba=".08 .08 .09 1" friction=".2 .005 .0001"/>
      <geom type="box" size=".02 .016 .02" pos="0 0 .145" mass=".1" rgba=".5 .5 .52 1" contype="0" conaffinity="0"/>
      <geom type="capsule" fromto="0 0 .16 .3 .12 .3" size=".018" mass=".1" rgba=".1 .1 .11 1" contype="0" conaffinity="0"/>
    </body>
  </worldbody>
  <actuator><position joint="x" kp="400" kv="25"/><position joint="y" kp="400" kv="25"/></actuator>
</mujoco>"""


class MayAnh(threading.Thread):
    """Camera giả: chụp trạng thái hiện tại, vẽ, ghép lên ảnh gỗ thật, gửi cho tam-go kèm đúng giờ chụp."""

    def __init__(self, m, d, khoa, ra, fps, dam, gat):
        super().__init__(daemon=True)
        self.m, self.d, self.khoa, self.ra, self.fps, self.chay, self.n, self.ms = m, d, khoa, ra, fps, True, 0, []
        self.xem, self.dam, self.gat = None, dam, gat

    def ve(self, d):
        m = self.m
        mujoco.mj_kinematics(m, d), mujoco.mj_comPos(m, d), mujoco.mj_camlight(m, d)
        mujoco.mjv_updateScene(m, d, self.opt, None, self.cam, mujoco.mjtCatBit.mjCAT_ALL, self.canh)
        mujoco.mjr_render(self.khung, self.canh, self.gl)
        mujoco.mjr_readPixels(self.rgb, self.sau, self.khung, self.gl)
        return self.rgb, self.sau

    def ghep(self, rgb, sau):
        """Vật và tay lấy từ MuJoCo; gỗ và mọi thứ xung quanh lấy từ ảnh thật, tối đi ở chỗ có bóng đổ."""
        vat = (np.abs(sau - self.sau0) > 1e-7).view(np.uint8)
        xam = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        toi = (xam < self.xam0 - 3).view(np.uint8) & (1 - vat)
        x, y, rw, rh = cv2.boundingRect(vat | toi)
        a = self.nen.copy()
        if rw and rh:
            le = 24
            o = slice(max(y - le, 0), y + rh + le), slice(max(x - le, 0), x + rw + le)
            kinh = cv2.GaussianBlur(vat[o].astype(np.float32), (3, 3), 0)[..., None]
            # bóng đổ trong phòng có mép mềm và không đen hẳn, vì đèn to và ánh sáng dội từ tường
            b = toi[o].astype(np.float32)
            b = b if self.gat else cv2.GaussianBlur(cv2.boxFilter(b, -1, (17, 17)), (0, 0), 4)
            # đo trên camera thật: trong bóng chỉ độ sáng giảm, U V gần như giữ nguyên, tức là ba kênh cùng bớt đi một lượng
            go = self.nen[o] - (self.dam * b * self.nen_xam[o])[..., None]
            a[o] = np.clip(kinh * rgb[o][..., ::-1] + (1 - kinh) * go + .5, 0, 255).astype(np.uint8)
        self.vat = vat
        return a

    def run(self):
        m = self.m
        ctx = mujoco.GLContext(w, h)
        ctx.make_current()
        self.gl, self.canh = mujoco.MjrContext(m, mujoco.mjtFontScale.mjFONTSCALE_100), mujoco.MjvScene(m, 100)
        mujoco.mjr_setBuffer(mujoco.mjtFramebuffer.mjFB_OFFSCREEN, self.gl)
        self.opt, self.cam, self.khung = mujoco.MjvOption(), mujoco.MjvCamera(), mujoco.MjrRect(0, 0, w, h)
        self.cam.type, self.cam.fixedcamid = mujoco.mjtCamera.mjCAMERA_FIXED, 0
        self.rgb, self.sau = np.empty((h, w, 3), np.uint8), np.empty((h, w), np.float32)
        # cảnh trống: chỉ có tấm gỗ. Ảnh đọc từ GPU lộn ngược nên lật ảnh nền thay vì lật từng khung
        d, mau = mujoco.MjData(m), m.geom_rgba[:, 3].copy()
        m.geom_rgba[1:, 3] = 0
        rgb0, self.sau0 = (x.copy() for x in self.ve(d))
        self.xam0 = cv2.cvtColor(rgb0, cv2.COLOR_RGB2GRAY).astype(np.int16)
        m.geom_rgba[:, 3] = mau
        self.nen = phim.nen[::-1].copy()
        self.nen_xam = cv2.cvtColor(self.nen, cv2.COLOR_BGR2GRAY).astype(np.float32)
        nhieu, ke = phim.May(1.5, False), time.monotonic()
        while self.chay:
            t0 = time.monotonic()
            with self.khoa:
                d.qpos[:] = self.d.qpos
            anh = self.ghep(*self.ve(d))[::-1]
            self.xem = anh, self.vat[::-1]
            try:
                self.ra.write(struct.pack("<d", t0) + nhieu(anh).tobytes())
                self.ra.flush()
            except (BrokenPipeError, ValueError):
                return
            self.n += 1
            self.ms.append((time.monotonic() - t0) * 1e3)
            ke = max(ke + 1 / self.fps, time.monotonic())
            time.sleep(max(ke - time.monotonic(), 0))


class MatThat:
    """Đọc thẳng từ MuJoCo: mốc trên cùng, không độ trễ, không nhiễu."""

    def __init__(self, d):
        self.d = d

    def __call__(self):
        return self.d.qpos[:2].copy(), 2 * np.arctan2(self.d.qpos[6], self.d.qpos[3]), CO, True


class MatMay:
    """Đọc qua tam-go. Chỉ dùng những gì AI nào cũng lấy được từ quan_sat."""

    def __init__(self, qs):
        self.qs, self.so = qs, None

    def __call__(self):
        o = self.qs.doc()
        if o is None or not o.dung_duoc:
            return None
        i = np.flatnonzero((o.mat_na > 0) & ((o.so == self.so) if self.so in o.so else True))
        if not len(i):
            return None
        # lần đầu: lấy vật chắc chắn nhất, rồi bám theo số của nó
        i = i[np.argmin(o.sai_so[i, 1])]
        self.so = o.so[i]
        return o.vi_tri[i, :2].astype(float), float(o.goc[i]), o.kich_thuoc[i], o.tinh_trang[i] != 3


def ve_tam(anh, vat, o, dich):
    """Một ô của hình minh hoạ: ảnh tam-go nhận được, đè lên là thứ AI đọc được (hộp bao, vận tốc) và đích. Ngoài tấm gỗ thì che đi, kẻo lộ khung
    cảnh phòng."""
    from ve_hinh import che
    p2 = 2 * np.eye(3)
    p2[2, 2] = 1
    a = cv2.resize(che(anh, H, COT, HANG, vat > 0), None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)

    def chieu(q):
        q = (np.atleast_2d(q) / .01 + [COT / 2, HANG / 2, 0]) @ R.T + t.ravel()
        q = q @ (p2 @ K).T
        return np.round(q[:, :2] / q[:, 2:] * 16).astype(np.int32)

    def net(q, mau, day=3):
        cv2.polylines(a, [chieu(q)], False, (255, 255, 255), day + 4, cv2.LINE_AA, 4)
        cv2.polylines(a, [chieu(q)], False, mau, day, cv2.LINE_AA, 4)
    g = np.linspace(0, 2 * np.pi, 40)
    for r in (.006, .012):
        net(np.c_[dich[0] + r * np.cos(g), dich[1] + r * np.sin(g), 0 * g], (40, 40, 220))
    i = int(np.flatnonzero(o.mat_na)[0])
    h8 = o.hop8[i]                                                              # 8 góc: bit 0, 1, 2 là trục x, y, z của vật
    for j in range(8):
        for b in (1, 2, 4):
            if not j & b:
                net(h8[[j, j | b]], (70, 200, 40))
    v = o.van_toc[i]
    if np.linalg.norm(v[:2]) > .005:
        c = np.array([*o.vi_tri[i][:2], o.vi_tri[i][2] * 2])
        dau = c + [*v[:2] * .8, 0]
        u = (dau - c) / np.linalg.norm(dau - c) * .006
        net([c, dau], (230, 120, 20), 4)
        net([dau - u + [-u[1], u[0], 0], dau, dau - u + [u[1], -u[0], 0]], (230, 120, 20), 4)
    return a


def dieu_khien(p, goc, co, dich, tay):
    """Vận tốc của tay đẩy (m/s). p, goc, co: chỗ đứng, góc, cỡ của vật; tay: chỗ đầu tay (robot nào cũng tự biết tay mình ở đâu)."""
    d = dich - p
    xa = np.linalg.norm(d)
    u = d / max(xa, 1e-6)
    n = np.array([-u[1], u[0]])
    c, s = np.cos(goc), np.sin(goc)
    ur = np.array([c * u[0] + s * u[1], -s * u[0] + c * u[1]])                 # hướng đẩy trong hệ của vật
    lung = np.min(co[:2] / 2 / np.maximum(np.abs(ur), 1e-6)) + R_TAY            # mép sau của vật cách tâm bao xa
    vong = np.hypot(*co[:2]) / 2 + R_TAY + .008                                 # đi vòng quanh thì giữ khoảng cách này
    e = tay - p
    doc, ngang = e @ u, e @ n
    if doc < -.75 * lung and abs(ngang) < .012:
        toi = np.clip(2 * xa, .008, .05) * np.clip(1.5 - abs(ngang) / .006, .1, 1)
        return u * toi - n * np.clip(5 * ngang, -.05, .05)
    r, a = np.linalg.norm(e), np.arctan2(ngang, doc)                            # a = ±pi là đứng đúng sau lưng vật
    lech = (np.pi - abs(a)) * (1 if a >= 0 else -1)
    if abs(lech) < .15:                                                         # đã ở sau lưng, tiến lại gần
        return u * .06 - n * 5 * ngang
    tiep = np.array([-e[1], e[0]]) / max(r, 1e-6)
    return tiep * np.clip(4 * lech, -1, 1) * .14 - e / max(r, 1e-6) * np.clip(6 * (r - vong), -.12, .12)


def chinh():
    a = argparse.ArgumentParser()
    a.add_argument("--nhin", choices=("may", "that"), default="may")
    a.add_argument("--khong-doan", action="store_true", help="không bù độ trễ")
    a.add_argument("--dich", type=int, default=10, help="số đích phải đẩy tới")
    a.add_argument("--fps", type=float, default=30)
    a.add_argument("--hat", type=int, default=0)
    a.add_argument("--dam", type=float, default=.3, help="bóng đổ tối đi mấy phần (mặc định 0,3)")
    a.add_argument("--gat", action="store_true", help="bóng đổ sắc cạnh như dưới một ngọn đèn nhỏ")
    a.add_argument("--mau", default=".85 .32 .08", help="màu vật: ba số 0..1, hay `go` là đúng màu tấm gỗ")
    a.add_argument("--anh", help="lưu ba ảnh lúc đang đẩy tới đích thứ hai, kèm những gì AI đọc được")
    a.add_argument("--nhat-ky", help="ghi nhật ký của tam-go")
    c = a.parse_args()
    m = mujoco.MjModel.from_xml_string(CANH)
    vung = cv2.warpPerspective(np.ones((HANG, COT), np.uint8), H @ np.array([[1, 0, .5], [0, 1, .5], [0, 0, 1.]]), (w, h), flags=cv2.INTER_NEAREST) > 0
    m.geom_rgba[m.geom("vat").id, :3] = np.median(phim.nen[vung], 0)[::-1] / 255 if c.mau == "go" else [float(x) for x in c.mau.split()]
    d, khoa, rng = mujoco.MjData(m), threading.Lock(), np.random.default_rng(c.hat)
    d.qpos[:3], d.qpos[3:7], d.qpos[7:9] = (-.03, -.03, CO[2] / 2), (np.cos(.2), 0, 0, np.sin(.2)), (.07, .1)
    d.ctrl[:] = d.qpos[7:9]
    p = None
    if c.nhin == "may":
        tam = GOC / "tam" / "vong_kin"
        tam.mkdir(parents=True, exist_ok=True)
        (tam / "mo_ta.json").write_text(json.dumps(dict(rong=w, cao=h, fps=c.fps, H=H.tolist(), K=K.tolist(), cot=COT, hang=HANG)))
        hs = json.loads((GOC / "ho_so" / "mac_dinh.json").read_text()) | {"du_doan": not c.khong_doan}
        (tam / "ho_so.json").write_text(json.dumps({k: v for k, v in hs.items() if k not in ("ban_do", "diem")}))
        p = subprocess.Popen([str(GOC / "rust/target/release/tam-go"), "--ong", str(tam / "mo_ta.json"), "--ho-so", str(tam / "ho_so.json"), "--chia-se", "tam_go_vk", "--cong", "0", *(["--nhat-ky", c.nhat_ky] if c.nhat_ky else [])],
                             stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, bufsize=0)
        fcntl.fcntl(p.stdin, 1031, 1 << 20)                                     # F_SETPIPE_SZ
        may = MayAnh(m, d, khoa, p.stdin, c.fps, c.dam, c.gat)
        may.start()
        nhin = MatMay(QuanSat("tam_go_vk", han=20))
        time.sleep(4)                                                           # tay còn đứng ngoài: đợi vật được dựng hình
        het = time.monotonic() + 15
        while nhin() is None and time.monotonic() < het:
            time.sleep(.05)
    else:
        nhin = MatThat(d)
    ket, lech, mat, tam_anh = [], [], 0, []
    BUOC, ke = .01, time.monotonic()
    for k in range(c.dich):
        with khoa:
            dau = d.qpos[:2].copy()
        while True:
            dich = rng.uniform((-.06, -.08), (.06, .06))
            if .05 < np.linalg.norm(dich - dau) < .12:
                break
        t0, xong, lui = time.monotonic(), None, 0
        while time.monotonic() - t0 < 20:
            o = nhin()
            tay = d.qpos[7:9].copy()
            v = np.zeros(2)
            if o is None or not o[3]:
                mat += 1                                                        # không thấy vật: đứng yên chờ
            else:
                lech.append(np.linalg.norm(o[0] - d.qpos[:2]))
                if np.linalg.norm(o[0] - dich) < .003:
                    xong = xong or time.monotonic()
                    ra = tay - o[0]
                    v = ra / np.linalg.norm(ra) * .06                           # tới nơi: rời tay ra
                    lui += 1
                    if lui > 40:
                        break
                else:
                    lui = 0
                    v = dieu_khien(*o[:3], dich, tay)
            with khoa:
                d.ctrl[:] = np.clip(d.ctrl + np.clip(v, -.15, .15) * BUOC, tay - .01, tay + .01)
                mujoco.mj_step(m, d, round(BUOC / m.opt.timestep))
            if c.anh and p and k == 1 and time.monotonic() - t0 > .2 * len(tam_anh) and (o3 := nhin.qs.doc()) is not None and o3.mat_na.any():
                tam_anh.append((*may.xem, o3, dich))
            ke += BUOC
            time.sleep(max(ke - time.monotonic(), 0))
            if time.monotonic() - ke > .1:
                ke = time.monotonic()                                           # máy không kịp: chấp nhận chậm hơn thời gian thực
        for _ in range(50):
            mujoco.mj_step(m, d)
        cuoi = np.linalg.norm(d.qpos[:2] - dich) * 1e3
        ket.append((cuoi, (xong or time.monotonic()) - t0, xong is not None))
        print(f"  đích {k + 1}: từ xa {np.linalg.norm(dich - dau) * 1e3:.0f} mm, {'tới sau' if xong else 'HẾT GIỜ'} {ket[-1][1]:.1f} giây, thật sự cách đích {cuoi:.1f} mm", flush=True)
    if tam_anh:
        dau = next(i for i, x in enumerate(tam_anh) if np.linalg.norm(x[2].van_toc[x[2].mat_na > 0][0, :2]) > .02)
        a = [ve_tam(*tam_anh[i]) for i in (dau, (dau + len(tam_anh)) // 2, -1)]
        # cắt quanh tấm gỗ, ba ô cạnh nhau
        g = np.array([[x, y, 1.] for x in (-1, COT + 1) for y in (-1, HANG + 1)]) @ H.T
        g = g[:, :2] / g[:, 2:] * 2
        x0, y0, x1, y1 = [int(v) for v in np.clip([g[:, 0].min(), g[:, 1].min() - 130, g[:, 0].max(), g[:, 1].max()], 0, [2 * w, 2 * h] * 2)]
        cv2.imwrite(c.anh, cv2.resize(np.hstack([x[y0:y1, x0:x1] for x in a]), None, fx=.42, fy=.42, interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 88])
    r = np.array([x[0] for x in ket])
    print(f"{c.nhin}{' không bù trễ' if c.khong_doan else ''}: tới đích {sum(x[2] for x in ket)}/{len(ket)}, sai lúc dừng giữa {np.median(r):.1f} mm, lớn nhất {r.max():.1f} mm, trung bình {np.mean([x[1] for x in ket]):.1f} giây mỗi đích")
    print(f"vị trí AI đọc được lệch vị trí thật ngay lúc đó: giữa {np.median(lech) * 1e3:.2f} mm, 95 % {np.percentile(lech, 95) * 1e3:.2f} mm; không thấy vật {mat * BUOC:.1f} giây")
    if p:
        may.chay = False
        print(f"camera giả: {may.n / sum(may.ms) * 1e3:.0f} khung/giây tối đa, {np.median(may.ms):.0f} ms mỗi khung")
        may.join(2)
        p.stdin.close()
        p.wait(10)


if __name__ == "__main__":
    try:
        chinh()
    except MatNguon as e:
        sys.exit(str(e))
