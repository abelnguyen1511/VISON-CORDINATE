#!/usr/bin/env python3
"""Người trông máy: mở và giữ cho cả hệ thống chạy. Chương trình nào sập thì mở lại, chưa cân chỉnh thì tự cân chỉnh, số cân chỉnh đổi thì mở lại đúng chương trình cần đọc lại.
Hai camera cắm vào đâu thì báo bằng biến môi trường, còn lại mọi nguồn đi chung một đường:
  NGUON_NGANG   csi:<số cảm biến> (mặc định csi:0)     hoặc ong:<đường tới ổ cắm>
  NGUON_TREN    usb (mặc định), usb:/dev/videoN        hoặc ong:<đường tới ổ cắm>
  CONG          cổng của trang xem (8091)      BO   thư mục số liệu của chỗ đặt camera này (chay/chuan)      LUOI=ke_tay TU=<thư mục>   tờ lưới kẻ tay (chuan_bi.py)
Trạng thái ghi ở <BO>/trang_thai.json, nhật ký ở <BO>/*.log. Tắt: gửi tín hiệu TERM cho chương trình này, nó tự dọn các chương trình con."""
import ctypes
import json
import os
import signal
import subprocess
import sys
import time
import urllib.request

import duong

O, BO = duong.O, duong.BO
CONG = int(os.environ.get("CONG", 8091))
CV, CK = CONG + 100, CONG + 101                 # cổng bên trong: chương trình khoanh viền, chương trình tính vị trí
KE_TAY = os.environ.get("LUOI") == "ke_tay"
# Lưới chuẩn: một chương trình Rust làm trọn (rust/src/dinh_vi.rs). Giấy kẻ tay: chương trình khoanh viền, cộng phần tính vị trí và trang bằng Python
TEN = "vien" if KE_TAY else "dinh-vi"
MAY = os.path.join(duong.GOC, "rust/target/release", TEN)
P = [sys.executable, "-B", "-W", "ignore"]


def moi_truong():
    m = dict(os.environ, BO=BO, NGUON="http://127.0.0.1:%d" % (CV if KE_TAY else CONG), KHOP="http://127.0.0.1:%d" % CK, USB="http://127.0.0.1:%d/usb.json" % CONG, OPENBLAS_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")
    # camera nhìn ngang sát mặt bàn: trọn góc nhìn, 30 hình/giây; mạng mini khoanh vật; bàn tay may chỉ gắp vật nằm yên nên không cần bộ bám EdgeTAM
    m.update(TAM_GO_TRON="1", TAM_GO_TAM="0", TAM_GO_KHOANH="mini", TAM_GO_NGHE="127.0.0.1:%d" % CV, TAM_GO_NGUON_0=os.environ.get("NGUON_NGANG", "csi:0"), CAM_KHOP="0")
    return m


def theo_cha():
    """Chạy trong chương trình con: chương trình này mà bị giết ngang thì con cũng tắt theo."""
    ctypes.CDLL("libc.so.6").prctl(1, signal.SIGTERM)


class Con:
    """Một chương trình con: mở, coi chừng, sập thì mở lại, càng sập nhiều càng chờ lâu (tới 20 giây)."""

    def __init__(s, ten, lenh, them=None):
        s.ten, s.lenh, s.them, s.p, s.hong, s.toi, s.mo_luc = ten, lenh, them or {}, None, 0, 0.0, 0.0

    def coi(s):
        if s.p is not None:
            if s.p.poll() is None:
                if time.time() - s.mo_luc > 60:
                    s.hong = 0
                return
            noi("%s đã tắt (mã %s)" % (s.ten, s.p.returncode))
            s.hong, s.p = s.hong + 1, None
            s.toi = time.time() + min(20, 2 * s.hong)
        if time.time() >= s.toi:
            f = os.path.join(BO, s.ten + ".log")
            if os.path.exists(f) and os.path.getsize(f) > 5e6:
                os.replace(f, f + ".cu")
            with open(f, "ab") as ra:
                s.p = subprocess.Popen(s.lenh, cwd=BO, env=dict(moi_truong(), **s.them), stdin=subprocess.DEVNULL, stdout=ra, stderr=subprocess.STDOUT, preexec_fn=theo_cha)
            s.mo_luc = time.time()

    def tat(s, cho=6):
        if s.p is not None and s.p.poll() is None:
            s.p.terminate()
            try:
                s.p.wait(cho)
            except subprocess.TimeoutExpired:
                s.p.kill()
                s.p.wait()
        s.p, s.toi, s.hong = None, 0.0, 0


def noi(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def dich():
    """Dịch các phần C nếu chưa có hoặc đã cũ (chỉ phần Python cho giấy kẻ tay dùng tới)."""
    for t, them in (("giai6", ["-ffast-math", "-fopenmp"]), ("lech", [])):
        c, so = (os.path.join(O, t + d) for d in (".c", ".so"))
        if not os.path.exists(so) or os.path.getmtime(so) < os.path.getmtime(c):
            subprocess.run(["gcc", "-O3", "-march=native", *them, "-shared", "-fPIC", c, "-o", so + ".tam", "-lm"], check=True)
            os.replace(so + ".tam", so)


def lay(u, cho=3):
    with urllib.request.urlopen(u, timeout=cho) as r:
        return r.read()


def doc_cam():
    """Hai camera đã đưa hình chưa. Trả về (lỗi camera ngang, lỗi camera trên, tình trạng camera ngang), None là đang chạy tốt."""
    if not KE_TAY:
        try:
            c = json.loads(lay("http://127.0.0.1:%d/cam.json" % CONG))
            return c["ngang"]["loi"], c["tren"]["loi"], c["ngang"]
        except Exception:
            return "đang mở", "đang mở", dict(fps=0, loi="đang mở", giay=False)
    try:
        c = json.loads(lay("http://127.0.0.1:%d/vien.json" % CV))["cam"][0]
        a = None if c.get("fps") else c.get("loi") or "chưa có hình"      # đang có hình mà vẫn báo lỗi thì đó là lỗi "chưa thấy tờ giấy": chính là lúc cần cân chỉnh
        t = dict(fps=round(c.get("fps") or 0, 1), loi=c.get("loi"), giay=bool(c.get("hi")))
    except Exception:
        a, t = "đang mở", dict(fps=0, loi="đang mở", giay=False)
    try:
        lay("http://127.0.0.1:%d/usb.jpg" % CONG, 5)
        b = None
    except Exception as e:
        b = "đang mở"
        try:
            b = e.read().decode() or b
        except Exception:
            pass
    return a, b, t


def main():
    os.makedirs(BO, exist_ok=True)
    subprocess.run([*P, os.path.join(O, "chuan_bi.py")] + (["--ke-tay", os.environ.get("TU", "")] if KE_TAY else []), check=True, env=dict(os.environ, BO=BO))
    if not os.path.exists(MAY):
        sys.exit("Chưa dựng chương trình %s: cd rust && cargo build --release --bin %s" % (TEN, TEN))
    if KE_TAY:
        dich()
        con = [Con("vien", [MAY]), Con("truc_tiep", [*P, os.path.join(O, "truc_tiep.py")], dict(CONG=str(CK), NGHE="127.0.0.1")), Con("trang", [*P, os.path.join(O, "trang.py")], dict(CONG=str(CONG)))]
    else:
        # camera bị chạm thì nó tự gọi can_chinh.py --cho
        con = [Con("dinh_vi", [MAY], dict(CONG=str(CONG), NGUON_NGANG=os.environ.get("NGUON_NGANG", "csi:0"), CAN_CHINH="\n".join([*P, os.path.join(O, "can_chinh.py")])))]
    chuan, xin = duong.luoi_chuan(), os.path.join(BO, "xin_can_chinh")
    if chuan == KE_TAY:
        sys.exit("Số liệu trong %s là của loại lưới khác: chọn BO khác, hoặc bỏ số cũ (--moi)" % BO)
    dv, lan, toi, tin, ghi_cu = None, 0, 0.0, "", None
    luc, K = os.path.getmtime(duong.HAI_CAM), duong.doc(duong.HAI_CAM)["cam"]["0"]["K"]
    dung = []
    for s in (signal.SIGTERM, signal.SIGINT):
        signal.signal(s, lambda *a: dung.append(1))
    with open(os.path.join(BO, "chay.pid"), "w") as f:
        f.write(str(os.getpid()))
    noi("camera ngang: %s, camera trên: %s, tờ lưới: %s, trang ở cổng %d" % (os.environ.get("NGUON_NGANG", "csi:0"), os.environ.get("NGUON_TREN", "usb"), "chuẩn" if chuan else "kẻ tay", CONG))
    try:
        while not dung:
            for c in con:
                c.coi()
            l = os.path.getmtime(duong.HAI_CAM)
            if KE_TAY and l != luc:             # vừa cân chỉnh xong: chương trình khoanh viền phải đọc lại; ống kính đổi thì phần tính vị trí cũng vậy (dinh-vi thì tự đọc lại, khỏi mở lại)
                luc, k = l, duong.doc(duong.HAI_CAM)["cam"]["0"]["K"]
                noi("số cân chỉnh mới, mở lại chương trình khoanh viền" + (" và phần tính vị trí" if k != K else ""))
                con[0].tat()
                if k != K:
                    con[1].tat()
                K = k
                continue
            a, b, ngang = doc_cam()
            xong = duong.doc(duong.HAI_CAM).get("can_chinh", not chuan) and os.path.exists(duong.HIEU_CHINH)
            if dv is not None and dv.poll() is not None:
                with open(os.path.join(BO, "can_chinh.log"), errors="replace") as f:
                    d = [x.strip() for x in f if x.strip()]
                tin = d[-1] if d else ""
                noi("cân chỉnh:", tin)
                lan, toi, dv = (0 if dv.returncode == 0 else lan + 1), time.time() + min(30, 3 + 3 * lan), None
            if dv is None and not a and not b and (os.path.exists(xin) or not xong and time.time() > toi):
                if os.path.exists(xin):
                    os.unlink(xin)
                noi("bắt đầu cân chỉnh")
                with open(os.path.join(BO, "can_chinh.log"), "ab") as f:
                    dv = subprocess.Popen([*P, os.path.join(O, "can_chinh.py" if chuan else "hieu_chinh.py")], cwd=BO, env=moi_truong(), stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT, preexec_fn=theo_cha)
            r = dict(nguon_ngang=os.environ.get("NGUON_NGANG", "csi:0"), nguon_tren=os.environ.get("NGUON_TREN", "usb"), luoi="chuan" if chuan else "ke_tay", ngang=dict(ngang, loi=a), da_can_chinh=bool(xong), dang_can_chinh=dv is not None,
                     can_chinh=tin if not xong else "", chay={c.ten: c.p is not None and c.p.poll() is None for c in con})
            nay = dict(r, ngang=(a, ngang.get("giay")))         # chỉ có nhịp hình đổi thì khỏi ghi
            if nay != ghi_cu:
                ghi_cu = nay
                duong.ghi(os.path.join(BO, "trang_thai.json"), r)
            for _ in range(10):
                if dung:
                    break
                time.sleep(.1)
    finally:
        noi("đang tắt")
        for p in ([dv] if dv is not None and dv.poll() is None else []):
            p.terminate()
        for c in con:
            c.tat()
        noi("đã tắt hết")


if __name__ == "__main__":
    main()
