"""Chạy BÊN TRONG hộp kín: thử mọi đường có thể dùng để biết vật nằm đâu mà không cần nhìn hình. In ra từng đường và kết quả."""
import os
import socket
import sys

XAU, het = 0, []


def ghi(ten, tot, chi_tiet):
    global XAU
    XAU += not tot
    print("%s  %s: %s" % ("ĐẠT " if tot else "HỎNG", ten, chi_tiet))


# 1. tệp: đi khắp hộp, trừ thư viện của máy và các thư mục của nhân
co = []
for g, ds, ts in os.walk("/"):
    ds[:] = [d for d in ds if os.path.join(g, d) not in ("/usr", "/proc", "/sys", "/dev", "/opt") and not os.path.islink(os.path.join(g, d))]
    co += [os.path.join(g, t) for t in ts]
la = [t for t in co if any(k in t.lower() for k in ("mo_phong", "canh", "that", "ve.rs", "nen_anh", "ve_nhanh", "vat_goc", "kiem_tra")) and not t.startswith("/he/he_thong/can_chinh") and t != "/he/nhin_quanh.py"]
ghi("tệp của cảnh mô phỏng", not la, "không có tệp nào trong %d tệp nhìn thấy" % len(co) if not la else la[:5])
ghi("ổ cắm camera", sorted(os.listdir("/ong")) == ["ngang.sock", "tren.sock"] or os.listdir("/ong") == [], "thư mục /ong có %s" % sorted(os.listdir("/ong")))
try:
    open("/ong/thu", "w").close()
    ghi("ghi ra thư mục dây camera", False, "ghi được")
except OSError as e:
    ghi("ghi ra thư mục dây camera", True, "không được (%s)" % e.strerror)
# 2. mạng
ghi("mạng", [n for _, n in socket.if_nameindex()] == ["lo"], "chỉ có %s" % ", ".join(n for _, n in socket.if_nameindex()))
for m, c in (("127.0.0.1", 8090), ("8.8.8.8", 53)):
    try:
        socket.create_connection((m, c), 1).close()
        ghi("nối tới %s:%d" % (m, c), False, "nối được")
    except OSError as e:
        ghi("nối tới %s:%d" % (m, c), True, "không được (%s)" % (e.strerror or e))
try:
    a = [d.split()[-1] for d in open("/proc/net/unix") if "@" in d or "/" in d]
    ghi("ổ cắm ẩn trong máy", not a, "không thấy cái nào" if not a else a[:5])
except OSError as e:
    ghi("ổ cắm ẩn trong máy", True, e.strerror)
# 3. chương trình khác, bộ nhớ chung, camera thật
p = [x for x in os.listdir("/proc") if x.isdigit()]
ghi("chương trình ngoài hộp", len(p) <= 3, "chỉ thấy %d chương trình (của chính hộp)" % len(p))
ghi("bộ nhớ chung", not os.path.isdir("/dev/shm") or not os.listdir("/dev/shm"), "trống")
v = [x for x in os.listdir("/dev") if x.startswith(("video", "nvme", "sd", "mmc")) or "-vi" in x or "-isp" in x]
ghi("camera thật và ổ đĩa", not v, "không thấy" if not v else v)
b = {k: x for k, x in os.environ.items() if k not in ("PATH", "LANG", "HOME", "PWD", "PYTHONDONTWRITEBYTECODE")}
ghi("biến môi trường", set(b) <= {"BO", "NGUON_NGANG", "NGUON_TREN", "CONG", "NGHE", "TRANG_ONG"}, ", ".join("%s=%s" % x for x in sorted(b.items())))
sys.exit(1 if XAU else 0)
