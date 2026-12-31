#!/usr/bin/env python3
"""HỘP KÍN: chạy nguyên hệ thống (he_thong/chay.py, đúng mã dùng cho camera thật) trong một cái hộp mà thứ duy nhất nối với cảnh mô phỏng là hai dây camera.

    python3 kiem_tra/hop.py [--ong tam/ong] [--bo chay/mo_phong] [--cong 8091] [--moi]

Trong hộp có: mã của hệ thống, chương trình khoanh viền, mạng AI, GPU, thư mục số liệu của chính nó, và hai ổ cắm camera (chỉ đọc). Mọi thứ khác không có: không mạng, không thư mục mo_phong,
không thấy chương trình nào ngoài hộp, không thấy camera thật. Vậy nên nó chỉ biết vật nằm đâu bằng cách nhìn hình.
Đường ra là một trang web. Người trông hộp (chương trình này) đọc yêu cầu từ ngoài, chỉ nhận đúng các địa chỉ trong DUOC, rồi tự viết yêu cầu mới gửi vào; không byte nào của người gửi lọt vào hộp.

    python3 kiem_tra/hop.py --nhin        chạy nhin_quanh.py trong đúng cái hộp đó: liệt kê bên trong thấy được gì
"""
import argparse
import glob
import hashlib
import os
import shutil
import signal
import socket
import subprocess
import sys
import threading
from pathlib import Path

GOC = Path(__file__).resolve().parents[1]
DUOC = {("GET", d) for d in ("/", "/gap", "/khoi.json", "/ve.json", "/khoi_3d.json", "/luong_ngang", "/anh_ngang.jpg", "/luong_tren", "/luong_usb", "/usb.jpg", "/usb.json", "/trang_thai.json")} | {("POST", "/can_chinh")}


def mang():
    for t in (os.environ.get("MANG"), GOC / "du_lieu/mang"):
        if t and (Path(t) / "mini_khoanh.engine").exists():
            return Path(t).resolve()
    sys.exit("Thiếu mạng khoanh vật mini_khoanh.engine: chép vào du_lieu/mang, hoặc chỉ chỗ bằng MANG=<thư mục>")


def lenh(ong, bo, chay, them=()):
    """Câu lệnh mở hộp. ong: thư mục có hai ổ cắm; bo: thư mục số liệu của hệ thống; chay: chạy gì bên trong."""
    L = ["bwrap", "--unshare-all", "--die-with-parent", "--new-session", "--clearenv", "--ro-bind", "/usr", "/usr"]
    for p in ("/lib", "/bin", "/sbin", "/lib64"):
        if Path(p).is_symlink():
            L += ["--symlink", os.readlink(p), p]
        elif Path(p).exists():
            L += ["--ro-bind", p, p]
    L += ["--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp", "--ro-bind", "/sys", "/sys"]
    for p in sorted(x for m in ("nvgpu", "nvhost*", "nvidia*", "nvmap", "nvsciipc", "dri", "host1x*") for x in glob.glob("/dev/" + m) if not any(c in x for c in ("-vi", "-isp", "-nvcsi"))):
        L += ["--dev-bind", p, p]                               # chỉ GPU: không có camera, không có ổ đĩa
    for p in ("/etc/alternatives", "/etc/ld.so.cache", "/etc/ld.so.conf", "/etc/ld.so.conf.d", "/etc/nv_tegra_release", "/etc/passwd", "/etc/group", "/etc/localtime", "/opt/nvidia"):
        L += ["--ro-bind-try", p, p]
    L += ["--ro-bind", str(GOC / "he_thong"), "/he/he_thong", "--ro-bind", str(GOC / "luoi.py"), "/he/luoi.py", "--ro-bind", str(GOC / "rust/target/release/vien"), "/he/rust/target/release/vien", "--ro-bind", str(mang()), "/he/du_lieu/mang"]
    L += [*them, "--ro-bind", str(Path(ong).resolve()), "/ong", "--bind", str(Path(bo).resolve()), "/he/bo", "--chdir", "/he/bo"]
    for k, v in dict(PATH="/usr/bin:/bin", LANG="C.UTF-8", HOME="/tmp", BO="/he/bo", NGUON_NGANG="ong:/ong/ngang.sock", NGUON_TREN="ong:/ong/tren.sock", CONG="8091", NGHE="127.0.0.1", TRANG_ONG="/he/bo/trang.sock", PYTHONDONTWRITEBYTECODE="1").items():
        L += ["--setenv", k, v]
    return L + list(chay)


def dau_van_tay():
    """Dấu của toàn bộ mã nằm trong hộp, để đối chiếu với mã chạy camera thật."""
    h = hashlib.sha256()
    for p in sorted(p for p in (GOC / "he_thong").iterdir() if p.is_file()) + [GOC / "luoi.py", GOC / "rust/target/release/vien"]:
        h.update(p.name.encode() + b"\0" + p.read_bytes())
    return h.hexdigest()[:16]


def noi_ra(o, cong, may):
    """Chuyển trang web trong hộp (ổ cắm o) ra cổng TCP."""
    def mot(k):
        with k:
            try:
                k.settimeout(10)
                b = b""
                while b"\r\n\r\n" not in b and len(b) < 16384:
                    x = k.recv(4096)
                    if not x:
                        return
                    b += x
                v = b.split(b"\r\n", 1)[0].decode("latin-1").split(" ")
                hoi = (v[0], v[1].split("?")[0]) if len(v) == 3 else None
                if hoi not in DUOC:
                    return k.sendall(b"HTTP/1.0 404 Not Found\r\nContent-Length: 0\r\n\r\n")
                with socket.socket(socket.AF_UNIX) as t:
                    t.settimeout(10)
                    try:
                        t.connect(o)
                    except OSError:
                        return k.sendall(b"HTTP/1.0 503 Service Unavailable\r\nContent-Length: 0\r\n\r\n")
                    t.sendall(("%s %s HTTP/1.0\r\nContent-Length: 0\r\n\r\n" % hoi).encode())
                    while x := t.recv(1 << 18):
                        k.sendall(x)
            except OSError:
                pass

    s = socket.create_server((may, cong), backlog=32)
    while True:
        k, _ = s.accept()
        threading.Thread(target=mot, args=(k,), daemon=True).start()


def main():
    q = argparse.ArgumentParser()
    q.add_argument("--ong", default=str(GOC / "tam/ong"))
    q.add_argument("--bo", default=str(GOC / "chay/mo_phong"))
    q.add_argument("--cong", type=int, default=8091)
    q.add_argument("--may", default="0.0.0.0")
    q.add_argument("--moi", action="store_true", help="bỏ hết số liệu cũ của bộ này, cân chỉnh lại từ con số không")
    q.add_argument("--nhin", action="store_true")
    a = q.parse_args()
    if not shutil.which("bwrap"):
        sys.exit("Thiếu bubblewrap: sudo apt install bubblewrap")
    if a.moi and os.path.exists(a.bo):
        shutil.rmtree(a.bo)
    os.makedirs(a.bo, exist_ok=True)
    os.makedirs(a.ong, exist_ok=True)
    if a.nhin:
        os.execvp("bwrap", lenh(a.ong, a.bo, ("/usr/bin/python3", "-B", "/he/nhin_quanh.py"), ("--ro-bind", str(GOC / "kiem_tra/nhin_quanh.py"), "/he/nhin_quanh.py")))
    sys.path.insert(0, str(GOC / "he_thong"))
    sys.dont_write_bytecode = True
    import chay
    chay.dich()                                                 # phần C phải dịch sẵn vì trong hộp thư mục mã chỉ được đọc
    o = os.path.join(a.bo, "trang.sock")
    threading.Thread(target=noi_ra, args=(o, a.cong, a.may), daemon=True).start()
    p = subprocess.Popen(lenh(a.ong, a.bo, ("/usr/bin/python3", "-B", "/he/he_thong/chay.py")))
    print("Hộp kín đang chạy, mã %s, trang xem ở cổng %d" % (dau_van_tay(), a.cong), flush=True)
    for s in (signal.SIGTERM, signal.SIGINT):
        signal.signal(s, lambda *_: p.terminate())
    sys.exit(p.wait())


if __name__ == "__main__":
    main()
