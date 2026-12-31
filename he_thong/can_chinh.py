#!/usr/bin/env python3
"""Cân chỉnh hai camera bằng nền lưới và tường lưới chuẩn, không cần ai báo camera đứng ở đâu. Mất chừng nửa phút lần đầu, vài giây các lần sau.

    python can_chinh.py            từ đầu: chỗ đứng và ống kính của cả hai camera, tường lệch bao nhiêu
    python can_chinh.py --cho      camera bị chạm: chỉ tìm lại chỗ đứng, ống kính giữ số cũ (hệ thống tự gọi)
Trên bàn có vật cũng được, miễn còn thấy phần lớn nét kẻ. Ghi hai_cam.json, nen_giay_cam0.png, chinh_usb.json, hieu_chinh.json (chỗ của chúng: duong.py)."""
import fcntl
import json
import os
import sys
import time
import urllib.request

os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
import cv2
import numpy as np

import duong
import luoi_chuan as lc
import to_luoi as tl

cv2.setNumThreads(2)
VIEN, TREN = os.environ.get("NGUON", "http://127.0.0.1:8191"), os.environ.get("USB", "http://127.0.0.1:8091/usb.json").rsplit("/", 1)[0]
SAI_NHAT = .6                                   # đo lại giao điểm mà sai giữa quá chừng này mm thì không dùng


def lay(d):
    with urllib.request.urlopen(d, timeout=8) as r:
        return r.read()


def chup(n):
    """Trung bình n hình mỗi camera. Camera ngang: hình màu đã nắn méo do vien đưa ra. Camera trên: hình xám gốc."""
    L = [[], []]
    for _ in range(n):
        for l, u, c in zip(L, (VIEN + "/anh0.jpg?moi", TREN + "/usb.jpg"), (1, 0)):
            l.append(cv2.imdecode(np.frombuffer(lay(u), np.uint8), c).astype(np.float32))
    d = [np.abs(l[0] - l[-1]).mean() for l in L]
    return np.mean(L[0], 0), np.mean(L[1], 0), d


def xam(a):
    return cv2.cvtColor(a.astype(np.float32), cv2.COLOR_BGR2GRAY)


def ve_nen_trong(a, m, w):
    """Hình nền lưới lúc trống mà camera ngang sẽ thấy: tính từ lưới chuẩn và độ sáng giấy đo trên hình thật, nên trên bàn đang có vật cũng dựng được.
    Trả về ảnh ba lớp Y, U, V theo thang của camera, và độ giống với hình thật ở những ô không bị che."""
    g, _, _, _, _, _, thay = lc.doc_net(xam(a), m, lc.LOI, 3.0, 4.5, w)
    co = np.zeros(len(lc.LOI[0]), bool)
    co[g[thay]] = True
    x0, x1, r0, r1 = lc.NEN
    n, k = round((x1 - x0) / lc.OC), round((r1 - r0) / lc.OC)
    doc = co[:(n + 1) * k * 3].reshape(n + 1, k, 3).all(2)                                 # cạnh ô dọc, ngang nào thấy trọn
    ngang = co[(n + 1) * k * 3:(n + 1) * k * 3 + (k + 1) * n * 3].reshape(k + 1, n, 3).all(2)
    o = np.argwhere(doc[:-1] & doc[1:] & ngang[:-1].T & ngang[1:].T)                       # ô thấy đủ bốn cạnh: chắc chắn là nền trống
    if len(o) < 25:
        raise ValueError("bàn bị che nhiều quá, không thấy đủ nền trống")
    X = np.c_[o * 10 + [x0 + 5, r0 + 5], np.zeros(len(o))]
    yuv = np.dstack([xam(a), *(cv2.GaussianBlur(c, (0, 0), 2) for c in cv2.split(cv2.cvtColor(np.clip(a, 0, 255).astype(np.uint8), cv2.COLOR_BGR2YUV))[1:])]).astype(np.float32)
    q = lc.chieu(m, X)[0].astype(np.float32)
    v = np.stack([cv2.remap(yuv[:, :, c], q[None, :, 0], q[None, :, 1], cv2.INTER_LINEAR)[0] for c in range(3)], 1)
    cs = lambda x, y: np.stack([np.ones_like(x), x, y, x * y, x * x, y * y], -1)           # độ sáng giấy đổi từ từ trên cả nền
    A = cs(X[:, 0] / 100, X[:, 1] / 100)
    W = np.ones(len(A))
    for _ in range(5):
        h = np.linalg.lstsq(A * W[:, None], v * W[:, None], rcond=None)[0]
        e = np.abs(A @ h - v)[:, 0]
        W = 1 / (1 + (e / max(2, 2 * np.median(e))) ** 2)
    # từng pixel từ chân tường trở xuống nằm ở đâu trên nền
    cao, rong = a.shape[:2]
    H = np.linalg.inv(m["K"] @ np.c_[m["R"][:, :2], m["t"]])
    chan = lc.chieu(m, np.array([[x, lc.Y0, 0] for x in range(-300, 301, 20)], float))[0]
    chan = chan[(chan[:, 0] > -20) & (chan[:, 0] < rong + 20)]
    y0 = min(max(int(chan[:, 1].min()) - 2, 0), cao - 40)
    s = 4                                       # chia nhỏ mỗi pixel để nét mảnh ra đúng độ đậm
    x, y = np.meshgrid((np.arange(rong * s, dtype=np.float32) + .5) / s - .5, (np.arange((cao - y0) * s, dtype=np.float32) + .5) / s - .5 + y0)
    z = H[2, 0] * x + H[2, 1] * y + H[2, 2]
    P, R = (H[0, 0] * x + H[0, 1] * y + H[0, 2]) / z, (H[1, 0] * x + H[1, 1] * y + H[1, 2]) / z
    gan = lambda c: c - np.round(c / 10) * 10   # cách đường kẻ gần nhất bao nhiêu mm
    net = (np.abs(gan(P)) < np.where(np.abs(P) < 5, lc.NET_DAM, lc.NET) / 2) | (np.abs(gan(R)) < lc.NET / 2)
    nho = lambda c: cv2.resize(c.astype(np.float32), (rong, cao - y0), interpolation=cv2.INTER_AREA)
    nen_ = nho((R < lc.Y0 + .3) & (z * H[2, 2] > 0 if H[2, 2] else z > 0)) > .99
    dam, P, R = nho(net), nho(P), nho(R)
    nen = cs(np.clip(P, x0, x1) / 100, np.clip(R, r0, r1) / 100) @ h
    # nét đậm và nhoè chừng nào thì giống hình thật nhất
    nut = lc.chieu(m, X - [5, 5, 0])[0].round().astype(int)
    nut = nut[(nut[:, 0] > 20) & (nut[:, 1] > y0 + 20) & (nut[:, 0] < rong - 21) & (nut[:, 1] < cao - 21)][:200]
    manh = lambda I, u, d: (lambda t: (t - t.mean()) / (t.std() + 1e-6))(I[d - 16:d + 17, u - 16:u + 17])
    that, tot = xam(a), None
    for nh in (.7, 1.0, 1.4, 1.9):
        mo = cv2.GaussianBlur(dam, (0, 0), nh)
        t = nen[:, :, 0] * (1 - .8 * mo)
        gi = float(np.median([(manh(t, u, d - y0) * manh(that, u, d)).mean() for u, d in nut])) if len(nut) else 0.0
        if tot is None or gi > tot[0]:
            tot = gi, t
    ra = yuv.copy()
    ra[y0:][nen_] = np.dstack([tot[1], nen[:, :, 1], nen[:, :, 2]])[nen_]
    ra[:, :, 0] = ra[:, :, 0] * 219 / 255 + 16  # về thang của camera: 16 là đen
    ra[:, :, 1:] = (ra[:, :, 1:] - 128) * 224 / 255 + 128
    return ra.clip(0, 255).round().astype(np.uint8), tot[0]


def chinh(chi_cho=False, noi=print):
    hc = duong.doc(duong.HAI_CAM)
    c, u = hc["cam"]["0"], duong.doc(duong.CHINH_USB)
    K, D, Ku, du = (np.array(v, float) for v in (c["K"], c["D"], u["K"], u["d"]))
    cu = duong.doc(duong.HIEU_CHINH) if os.path.exists(duong.HIEU_CHINH) and hc.get("can_chinh") else None
    chi_cho = chi_cho and cu is not None
    a, b, dong = chup(6 if chi_cho else 12)
    if max(dong) > 4:
        raise ValueError("cảnh còn đang động, chờ yên")
    anh = xam(a), cv2.undistort(b, Ku, du)
    M = []
    for ten, x, k, cho in zip(("ngang", "trên"), anh, (K, Ku), ("ngang", "tren")):
        try:
            M.append(lc.tim(x, k, cho == "ngang", cu and tuple(np.array(cu[cho][v], float).reshape((3, 3) if v == "R" else 3) for v in "Rt"), noi))
        except ValueError as e:
            raise ValueError("camera %s: %s" % (ten, e))
        if chi_cho:                             # ống kính đã đo kỹ rồi: tính lại chỗ đứng với đúng ống kính đó
            M[-1].update(K=k.copy(), d=np.zeros(5))
    M, w, kiem = lc.chinh(anh, M, chi_cho, noi)
    if kiem["giao_diem"] < 30:
        raise ValueError("hai camera cùng thấy quá ít giao điểm (%d)" % kiem["giao_diem"])
    if kiem["sai"] > SAI_NHAT:
        raise ValueError("đo lại giao điểm còn sai %.2f mm nên không dùng. Ô lưới có đúng 10 mm, chân tường có nằm đúng trên đường kẻ y = 150 không?" % kiem["sai"])
    if not chi_cho:
        K1, D1, le = lc.gop_kinh(M[0], K, D, (1640, 1232))
        Ku1, du1, leu = lc.gop_kinh(M[1], Ku, du, (1280, 720))
        chuan = duong.doc(os.path.join(duong.O, "camera.json"))
        for ten, k, k0 in (("ngang", K1, chuan["ngang"]["K"]), ("trên", Ku1, chuan["tren"]["K"])):
            if abs(k[0, 0] / k0[0][0] - 1) > .03 or max(abs(k[0, 2] - k0[0][2]), abs(k[1, 2] - k0[1][2])) > 25:
                raise ValueError("ống kính camera %s đo ra khác hẳn số trong camera.json, không tin được" % ten)
        noi("  ống kính: tiêu cự ngang %.1f, trên %.1f; gộp méo lệch nhiều nhất %.2f và %.2f pixel" % (K1[0, 0], Ku1[0, 0], le, leu))
    else:
        K1, D1, Ku1, du1 = K, D, Ku, du
    # từ đây camera ngang là camera lỗ kim đúng K1 (vien nắn méo bằng K1, D1)
    m = dict(K=K1, d=np.zeros(5), R=M[0]["R"], t=M[0]["t"])
    lap = cv2.initUndistortRectifyMap(K1, D1, None, K1, (1640, 1232), cv2.CV_32FC1)
    q = cv2.undistortPointsIter(np.dstack(lap).reshape(-1, 1, 2)[::1], K, D, None, K, (3, 30, 1e-6)).reshape(1232, 1640, 2).astype(np.float32) if not chi_cho else None
    a1 = a if chi_cho else cv2.remap(a, q[:, :, 0], q[:, :, 1], cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)       # hình này nếu nắn bằng số mới
    nen, giong = ve_nen_trong(a1, m, w)
    noi("  hình nền trống dựng lại giống hình thật %.2f" % giong)
    if giong < .8:
        raise ValueError("hình nền trống dựng lại không giống hình thật (%.2f)" % giong)
    cv2.imwrite(duong.NEN_TRONG + ".tam.png", nen, [cv2.IMWRITE_PNG_COMPRESSION, 3])
    os.replace(duong.NEN_TRONG + ".tam.png", duong.NEN_TRONG)
    tep = os.path.join(os.path.dirname(duong.NEN_TRONG), "vien_giay_cam0.json")              # chỗ vien tự nhớ lần trước: đã cũ
    if os.path.exists(tep):
        os.unlink(tep)
    hi = np.linalg.inv(tl.H_tu(K1, m["R"], m["t"]))
    bo = lambda K, d, M: dict(K=K.tolist(), d=np.ravel(d).tolist(), R=M["R"].tolist(), t=np.ravel(M["t"]).tolist())
    duong.ghi(duong.CHINH_USB, dict(u, K=Ku1.tolist(), d=du1.tolist(), cach="tự cân chỉnh " + time.strftime("%Y-%m-%d %H:%M:%S")))
    hc.update(can_chinh=True, ngay=time.strftime("%Y-%m-%d %H:%M:%S"), cam={"0": dict(K=K1.tolist(), D=np.ravel(D1).tolist(), R=m["R"].tolist(), t=((m["R"] @ -tl.GIUA + m["t"]) / 10).tolist())})
    duong.ghi(duong.HAI_CAM, hc)                # tệp này đổi thì chay.py mở lại chương trình khoanh viền
    duong.ghi(duong.HIEU_CHINH, dict(luc=time.strftime("%Y-%m-%d %H:%M:%S"), so=0, ngang=bo(K1, np.zeros(5), M[0]), tren=bo(Ku1, du1, M[1]), hi=(hi / hi[2, 2]).tolist(), san_cu=None,
                                     lech_tuong=w.tolist(), tuong=[w[0], w[1] * 100, w[2] * 60, 0, 0, 0, 0, 0, 0], kiem=dict(kiem, mang=kiem["giao_diem"], sau=kiem["sai"], sau_90=kiem["sai_90"])))
    return kiem


if __name__ == "__main__":
    khoa = open(os.path.join(duong.BO, "can_chinh.khoa"), "w")
    try:
        fcntl.flock(khoa, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        sys.exit("Đang có một lượt cân chỉnh khác chạy.")
    t = time.time()
    try:
        r = chinh("--cho" in sys.argv)
    except (ValueError, OSError) as e:
        sys.exit("Không cân chỉnh được: %s" % (e or type(e).__name__))
    print("Đã cân chỉnh trong %.0f giây: %s" % (time.time() - t, json.dumps(r, ensure_ascii=False)))
