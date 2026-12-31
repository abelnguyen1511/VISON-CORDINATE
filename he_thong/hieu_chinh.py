#!/usr/bin/env python3
"""Cân chỉnh hai camera bằng hai tờ lưới KẺ TAY: tờ nằm trên bàn và tờ dựng đứng phía sau. Kết quả ghi vào hieu_chinh.json, mất vài giây. Lưới kẻ bằng máy thì dùng can_chinh.py.

Chỉ dùng tờ nằm thì hai camera khớp nhau ở sát bàn nhưng càng lên cao càng lệch (31/12: 2 mm ở độ cao 100 mm). Tờ đứng cho thấy chỗ lệch đó.
Tờ đứng KHÔNG cần phẳng hay thẳng: mỗi mảng trên tờ là một chỗ hai camera cùng thấy, hai tia nhìn phải cắt nhau. Hình cong của tờ được đo ra luôn.
Cần chương trình khoanh viền và trang (vien, trang.py) đang chạy. Trên bàn có vài vật cũng được, miễn tờ đứng không bị che nhiều.
    python hieu_chinh.py              cân chỉnh từ đầu, cả ống kính
    python hieu_chinh.py --dinh-vi    chỉ tìm lại chỗ đứng khi camera bị chạm (ba_chieu.py tự gọi)
    --thu: không ghi
"""
import json
import os
import sys
import time
import urllib.request

os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
O = os.path.dirname(os.path.abspath(__file__))
import cv2
import numpy as np
from scipy.optimize import least_squares

import duong
import to_luoi as tl

TEP = duong.HIEU_CHINH
VIEN, TREN = os.environ.get("NGUON", "http://127.0.0.1:8191"), os.environ.get("USB", "http://127.0.0.1:8091/usb.json").rsplit("/", 1)[0]
T, X0, X1, Z0, Z1 = 4, -150, 150, 0, 125        # tờ đứng trải phẳng: 4 điểm mỗi mm, ngang -150..150, cao 0..125 mm
Y0 = 148.5                                      # chân tờ đứng: mép xa của tờ A4 nằm (297 / 2)
SAI = .35                                       # nét kẻ và cách đọc sai chừng này mm
TIEN = np.array([.004, .004, .03, .05])         # tiêu cự hai camera, k1 k2 camera trên được phép đổi chừng nào


def lay(d):
    with urllib.request.urlopen(d, timeout=6) as r:
        return r.read()


def chup(n=12):
    """Trung bình n hình mỗi camera cho đỡ nhiễu. Trả về (hình ngang, hình trên, H của camera ngang, số camera ngang, số vật đang thấy)."""
    L = [[], []]
    j = json.loads(lay(VIEN + "/vien.json"))
    i, c = next(((i, c) for i, c in enumerate(j["cam"]) if not c.get("loi") and c.get("hi")), (0, None))
    if c is None:
        sys.exit("Camera ngang chưa thấy tờ lưới kẻ tay: xem tờ giấy có nằm trong hình không")
    for _ in range(n):
        for l, u in zip(L, (VIEN + "/anh%d.jpg?moi" % i, TREN + "/usb.jpg")):
            l.append(cv2.imdecode(np.frombuffer(lay(u), np.uint8), 0).astype(np.float32))
    return np.mean(L[0], 0), np.mean(L[1], 0), np.array(c["hi"], float).reshape(3, 3), c.get("so", i), len(c["vat"])


def coso(x, z):
    x, z = x / 100, z / 60
    return np.stack([1 + 0 * x, x, z, x * z, z * z, x * x, x * z * z, x * x * z, z ** 3], -1)


def mat(x, z, h):
    return np.stack([x, Y0 + coso(x, z) @ h, z], -1)


def px(M, X):
    return cv2.projectPoints(np.asarray(X, float).reshape(-1, 3), np.asarray(M[1], float), np.asarray(M[2], float), M[0], M[3])[0][:, 0]


def net(x):
    return cv2.morphologyEx(cv2.GaussianBlur(x, (0, 0), 1.6), cv2.MORPH_BLACKHAT, np.ones((21, 21)))


def trai(hinh, M, h):
    w, c, b = (X1 - X0) * T, (Z1 - Z0) * T, 10  # tính chỗ chiếu ở điểm thưa 10 ô rồi nội suy, nhanh hơn chừng 50 lần
    x, z = np.meshgrid(X0 + np.arange(0, w + b, b) / T, Z1 - np.arange(0, c + b, b) / T)
    q = px(M, mat(x, z, h)).reshape(*x.shape, 2).astype(np.float32)
    x, z = np.meshgrid(np.arange(w, dtype=np.float32) / b, np.arange(c, dtype=np.float32) / b)
    q = cv2.remap(q, x, z, cv2.INTER_LINEAR)
    return net(cv2.remap(hinh, q[..., 0], q[..., 1], cv2.INTER_CUBIC, borderValue=0))


def so_tuong(a, b, s, k=100, buoc=50):
    """Từng mảng 25 mm của tờ đứng: trên hình camera ngang nằm lệch bao nhiêu mm so với hình camera trên. Dòng: x, z, dx, dz, độ giống."""
    L = []
    for z in range(0, a.shape[0] - k + 1, buoc // 2):
        for x in range(40, a.shape[1] - k - 39, buoc):
            B = b[z:z + k, x:x + k]
            p0, q0 = max(0, z - s), max(0, x - s)
            A = a[p0:z + k + s, q0:x + k + s]
            if B.std() < .5 or A.std() < .5:
                continue
            m = cv2.matchTemplate(A, B, cv2.TM_CCOEFF_NORMED)
            _, g, _, p = cv2.minMaxLoc(m)
            if g > .45 and 0 < p[0] < m.shape[1] - 1:
                L.append(((x + k / 2) / T + X0, Z1 - (z + k / 2) / T, (q0 + p[0] - x) / T, -(p0 + p[1] - z) / T, g))
    return np.array(L).reshape(-1, 5)


def dung(M):
    return -cv2.Rodrigues(np.asarray(M[1], float))[0].T @ np.ravel(M[2])


def do_cong(a, b, A, B, h0=None):
    """Hình cong của tờ đứng. Các ô gần giống hệt nhau nên dò bằng mảng to 50 mm trước (nét kẻ tay mỗi chỗ một khác), rồi mới tới mảng 25 mm.
    h0: hình lần trước, thử trước tiên; không khớp mới thử các vị trí và độ phồng khác."""
    Ca, Cb, tot = dung(A), dung(B), None
    thu = [] if h0 is None else [np.array(h0, float)]
    for dau, phong in ((0, 0), (0, -5), (-5, -5), (0, -10), (-10, 0), (0, 5), (5, 0)):
        h = np.zeros(9)
        h[0], h[2], h[4] = dau, 2 * phong, -phong       # chân tờ dịch, giữa tờ (z = 60) phồng chừng này mm
        thu.append(h)
    for h in thu:
        for k, s, lan in ((200, 44, 3), (100, 22, 2), (100, 14, 4)):
            for _ in range(lan):
                L = so_tuong(trai(a, A, h), trai(b, B, h), s, k, k // 2)
                if len(L) < (15 if k > 100 else 60):
                    break
                X = mat(L[:, 0], L[:, 1], h)
                g = [(X - C)[:, [0, 2]] / (X - C)[:, 1:2] for C in (Ca, Cb)]
                g = g[1] - g[0]
                n = np.linalg.norm(g, axis=1)
                de = (L[:, 2:4] * g).sum(1) / n ** 2
                w = (np.abs(de - np.median(de)) < (8 if k > 100 else 4)) * L[:, 4]
                C = coso(L[:, 0], L[:, 1])
                h = h + .8 * np.linalg.solve((C * w[:, None]).T @ C + (1 if k > 100 else 1e-2) * np.eye(9), (C * w[:, None]).T @ de)
            else:
                continue
            break
        else:
            vg = np.abs(L[:, 2] * g[:, 1] - L[:, 3] * g[:, 0]) / n
            d = L[:, 4].sum() / (1 + de.std() + np.median(vg))
            if tot is None or d > tot[0]:
                tot = d, h, L
            if len(L) > 200 and de.std() < 1 and np.median(vg) < 2:
                break
    return tot


def tia(M, q):
    k, rv, tv, d = M
    R = cv2.Rodrigues(np.asarray(rv, float))[0]
    n = cv2.undistortPointsIter(q[:, None].astype(float), k, d, None, None, (3, 30, 1e-9))[:, 0]
    v = np.c_[n, np.ones(len(n))] @ R
    return -R.T @ tv, v / np.linalg.norm(v, axis=1)[:, None]


def giao(A, B, pa, pb):
    """Hai tia cách nhau bao nhiêu mm, và điểm giữa chỗ gần nhau nhất."""
    (oa, va), (ob, vb) = tia(A, pa), tia(B, pb)
    n, w = np.cross(va, vb), ob - oa
    l = np.linalg.norm(n, axis=1)
    return (n @ w) / l, (oa + va * ((np.cross(w, vb) * n).sum(1) / l ** 2)[:, None] + ob + vb * ((np.cross(w, va) * n).sum(1) / l ** 2)[:, None]) / 2


def chinh(a, b, hi, so, cu=None):
    """a, b: hình xám camera ngang (đã nắn méo) và camera trên (gốc). cu: kết quả lần trước, để chỉ tìm lại chỗ đứng (camera hay tờ đứng bị chạm), ống kính giữ số cũ, trên bàn có vật cũng được. Trả về dict kết quả; ném ValueError kèm lý do nếu không làm được."""
    K = np.array(duong.doc(duong.HAI_CAM)["cam"][str(so)]["K"], float)
    u = duong.doc(duong.CHINH_USB)
    Ku, du = np.array(u["K"], float), np.r_[np.ravel(u["d"]), np.zeros(5)][:5].astype(float)
    if cu:
        K, Ku, du = (np.array(v, float) for v in (cu["ngang"]["K"], cu["tren"]["K"], cu["tren"]["d"]))
    tien = TIEN * (1e-4 if cu else 1)
    r = tl.theo(a, np.linalg.inv(hi))
    P = tl.tu_the(r[0], K) if r else None
    if not P or P[2] > 2:
        raise ValueError("camera ngang không đọc được tờ lưới nằm")
    c = cv2.undistort(b, Ku, du)
    g = None
    try:
        g = json.loads(lay(TREN + "/usb.json"))
        H = Ku @ np.c_[np.array(g["R"])[:, 0] * 10, np.array(g["R"])[:, 1] * 10, np.array(g["R"]) @ -tl.GIUA + g["t"]]
    except Exception:
        z = tl.doc(c, Ku)
        H = tl._khop(z[0], z[1])[0] if z else None
    r2 = tl.theo(c, H) if H is not None else None
    Q = tl.tu_the(r2[0], Ku) if r2 else None
    if not Q or Q[2] > 2:
        raise ValueError("camera trên không đọc được tờ lưới nằm")
    A, B = (K, cv2.Rodrigues(P[0])[0].ravel(), P[1], np.zeros(5)), (Ku, cv2.Rodrigues(Q[0])[0].ravel(), Q[1], du)
    XA, fa = tl.GOC[P[3], 0], np.array([r[0][i][0] for i in P[3]])
    XB, fb = tl.GOC[Q[3], 0], np.array([r2[0][i][0] for i in Q[3]])
    fb = cv2.projectPoints(np.c_[fb, np.ones(len(fb))] @ np.linalg.inv(Ku).T, np.zeros(3), np.zeros(3), Ku, du)[0][:, 0]

    def mo(p):
        k1, k2 = K.copy(), Ku.copy()
        k1[[0, 1], [0, 1]] *= 1 + p[12]
        k2[[0, 1], [0, 1]] *= 1 + p[13]
        return (k1, p[:3], p[3:6], np.zeros(5)), (k2, p[6:9], p[9:12], np.array([p[14], p[15], 0, 0, 0]))

    p0 = np.r_[A[1], A[2], B[1], B[2], 0, 0, du[0], du[1]]
    ma, mb = (np.linalg.norm(np.median(X, 0) - dung(M)) / M[0][0, 0] for X, M in ((XA, A), (XB, B)))      # mm mỗi pixel

    def sai(p, s):
        A, B = mo(p)
        return np.r_[((px(A, XA) - fa) * ma).ravel() / SAI, ((px(B, XB) - fb) * mb).ravel() / SAI, giao(A, B, pa[s], pb[s])[0] / SAI / 2, (p[12:] - p0[12:]) / tien]

    giai = lambda s: least_squares(sai, p, loss="soft_l1", x_scale=np.r_[[.01] * 3, [1] * 3, [.01] * 3, [1] * 3, tien], args=(s,)).x
    lech = lambda p, s: np.abs(giao(*mo(p), pa[s], pb[s])[0])
    p, h, nho = p0, cu and cu["tuong"], None
    for vong in range(4):                       # chỗ đứng camera đúng hơn thì đọc tờ đứng đúng hơn, và ngược lại
        A, B = mo(p)
        t = do_cong(a, b, A, B, h)
        if t is None or len(t[2]) < 100:
            raise ValueError("hai camera không cùng thấy rõ tờ lưới đứng")
        h, L = t[1], t[2]
        pa, pb = px(A, mat(L[:, 0] + L[:, 2], L[:, 1] + L[:, 3], h)), px(B, mat(L[:, 0], L[:, 1], h))
        p = giai(slice(None))
        e = float(np.median(lech(p, slice(None))))
        if os.environ.get("NOI"):
            print("  vòng %d: %d mảng, hai tia lệch %.2f mm" % (vong, len(L), e))
        if nho is not None and e > nho - .03:
            break
        nho = e
    trai_, tat = L[:, 0] < 0, slice(None)
    kiem = np.r_[lech(giai(trai_), ~trai_), lech(giai(~trai_), trai_)]        # chấm trên nửa tờ không dùng để chỉnh
    A, B = mo(p)
    X = giao(A, B, pa, pb)[1]
    M = coso(X[:, 0], X[:, 2])
    h = np.linalg.solve(M.T @ M + 1e-2 * np.eye(9), M.T @ (X[:, 1] - Y0))
    bo = lambda M: dict(K=M[0].tolist(), R=cv2.Rodrigues(M[1])[0].tolist(), t=np.ravel(M[2]).tolist(), d=np.ravel(M[3]).tolist())
    return dict(luc=time.strftime("%Y-%m-%d %H:%M:%S"), so=so, ngang=bo(A), tren=bo(B), hi=hi.tolist(), san_cu=g and dict(R=g["R"], t=g["t"]), tuong=h.tolist(),
                kiem=dict(mang=len(L), truoc=round(float(np.median(lech(p0, tat))), 2), truoc_cao=round(float(np.median(lech(p0, L[:, 1] > 80))), 2), sau=round(float(np.median(kiem)), 2), sau_90=round(float(np.percentile(kiem, 90)), 2),
                          san_ngang=round(float(np.median(np.abs(px(A, XA) - fa)) * ma), 2), san_tren=round(float(np.median(np.abs(px(B, XB) - fb)) * mb), 2)))


if __name__ == "__main__":
    cu = json.load(open(TEP)) if "--dinh-vi" in sys.argv else None
    a, b, hi, so, vat = chup(6 if cu else 12)
    try:
        r = chinh(a, b, hi, so, cu)
    except ValueError as e:
        sys.exit("Không cân chỉnh được: %s" % e)
    print("Hai tia lệch nhau trên tờ đứng (mm): trước %(truoc)s (trên cao %(truoc_cao)s), sau %(sau)s, 90 %% dưới %(sau_90)s. Tờ nằm: ngang %(san_ngang)s, trên %(san_tren)s. %(mang)s mảng" % r["kiem"])
    if r["kiem"]["sau"] > 1:
        sys.exit("Còn lệch nhiều quá nên không ghi. Tờ đứng có bị che, hay camera còn đang động không?")
    if "--thu" not in sys.argv:
        json.dump(r, open(TEP + ".tam", "w"))
        os.replace(TEP + ".tam", TEP)
        print("Đã ghi", TEP)
