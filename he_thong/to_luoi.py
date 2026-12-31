"""Đọc tờ lưới nền trong một ảnh: mỗi giao điểm là giao điểm nào của tờ giấy, kể cả khi tờ giấy quay ngang hay quay ngược.
Tìm lưới thô bằng luoi.py. Tờ kẻ tay thì mỗi nét lệch một kiểu, nên so với số đo hôm hiệu chuẩn (hai_cam.json) thì biết hướng (cùng cách với tim_giay.rs).
Lưới chuẩn thì ô nào cũng giống nhau, việc nhận ra ô nào là ô nào nằm ở luoi_chuan.py; tệp này chỉ cho nó mảng giao điểm, và giữ gốc toạ độ chung."""
import os
import sys

import cv2
import numpy as np

O = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [O]
sys.path.append(os.path.join(O, ".."))
import duong
import luoi

CHUAN = duong.luoi_chuan()
_j = duong.doc(duong.HAI_CAM)
COT, HANG = _j["cot"], _j["hang"]
_d = np.array(_j["diem"])
DIEM = _d.reshape(COT + 1, HANG + 1, 3)     # giao điểm (nét dọc i, nét ngang j), cm


def giao_diem(anh, H, v):
    """Các giao điểm đọc được trong vùng v: (chỉ số nguyên Nx2, pixel Nx2)."""
    m = luoi.do_canh(anh, H, v, xa=9.0)
    # mỗi giao điểm: trung bình các cạnh ô đọc được quanh nó, theo từng chiều (cạnh song song x, cạnh song song y)
    t = m["tot"]
    g, h, nu, e = m["g"][t], m["huong"][t], m["nu"][t], m["e"][t]
    x0, y0 = v[0], v[2]
    n, k = v[1] - v[0] + 1, v[3] - v[2] + 1
    T = np.zeros((2, n * k, 4))
    for s in (-.5, .5):
        a = np.round(g + s * np.eye(2)[h]).astype(int) - [x0, y0]
        np.add.at(T, (h, a[:, 0] * k + a[:, 1]), np.c_[nu, e, np.ones(len(e))])
    o = np.nonzero((T[:, :, 3] > 0).all(0))[0]
    a, b = (T[c, o, :3] / T[c, o, 3:] for c in (0, 1))
    D = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
    r = np.abs(D) > .15
    o, a, b, D = o[r], a[r], b[r], D[r]
    if not len(o):
        return np.zeros((0, 2), int), np.zeros((0, 2))
    ds = np.c_[o // k + x0, o % k + y0]
    return ds, luoi.chieu(H, ds) + np.c_[a[:, 2] * b[:, 1] - a[:, 1] * b[:, 2], a[:, 0] * b[:, 2] - a[:, 2] * b[:, 0]] / D[:, None]


def lan(anh, H, v):
    """Từ mảng lưới thô, nới dần ra; vật che chỗ nào thì bỏ qua chỗ đó."""
    v, ds, px = list(v), None, None
    for _ in range(16):
        d, p = giao_diem(anh, H, v)
        if len(d) < 12:
            break
        M, giu = cv2.findHomography(d.astype(float), p, cv2.RANSAC, 6.0)
        if M is None or giu.sum() < 12:
            break
        g = giu.ravel() > 0
        H, ds, px = M, d[g], p[g]
        a, b = ds.min(0), ds.max(0)
        m = [a[0] - 2, b[0] + 2, a[1] - 2, b[1] + 2]
        if m == v or max(m[1] - m[0], m[3] - m[2]) > 40:
            break
        v = m
    return ds, px


def nhan_ra(ds, px):
    """Thử mọi cách đặt (4 hướng xoay, mọi độ dời), chấm bằng độ lệch còn lại sau khi khớp một phép phối cảnh."""
    kq = []
    M = cv2.findHomography(ds.astype(float), px, 0)[0]
    t = np.r_[ds.mean(0), 1]
    if np.linalg.det(M) / (M[2] @ t) ** 3 > 0:      # lưới thô bị lật gương: nhìn từ mặt trên thì không thể thế
        ds = ds * [-1, 1]
    for k in range(4):
        q = ds.copy()
        for _ in range(k):
            q = np.c_[-q[:, 1], q[:, 0]]
        a, b = q.min(0), q.max(0)
        for i in range(-a[0] - 3, COT - b[0] + 4):
            for j in range(-a[1] - 3, HANG - b[1] + 4):
                r = q + [i, j]
                o = ((r >= 0) & (r <= [COT, HANG])).all(1)
                if o.sum() < max(40, .85 * len(r)):
                    continue
                X = DIEM[r[o, 0], r[o, 1], :2]
                H, _ = cv2.findHomography(X, px[o], 0)
                if H is None:
                    continue
                kq.append((float(np.median(np.linalg.norm(luoi.chieu(H, X) - px[o], axis=1))), k, r[o], px[o]))
    return sorted(kq, key=lambda x: x[0])


def doc(anh, K, chi_tiet=False):
    """anh: ảnh xám. Trả về (giao điểm Nx2, pixel Nx2, lệch, bằng mấy phần cách đặt tốt nhì) hoặc None."""
    anh = anh.astype(np.float32)
    tot = None
    for _, H, v in luoi.tim_tho(anh.astype(np.uint8), K)[:4]:
        ds, px = lan(anh, H, v)
        if ds is None or len(ds) < 60:
            continue
        kq = nhan_ra(ds, px)
        if chi_tiet:
            print("  thấy %d giao điểm, cách đặt tốt nhất:" % len(ds), [(round(x[0], 2), x[1], x[2].min(0).tolist()) for x in kq[:3]])
        if len(kq) > 1 and (tot is None or kq[0][0] < tot[2]):
            tot = (kq[0][2], kq[0][3], kq[0][0], kq[0][0] / kq[1][0])
            if tot[3] < .6:
                break
    return tot


# ---------- đơn vị mm, X sang phải, Y ra xa, Z lên
GIUA = np.array(_j.get("giua", [95.0, 135.0, 0.0]), float)      # gốc toạ độ cách giao điểm số 0 bao nhiêu. Giấy kẻ tay: gốc ở giữa tờ
GOC = (DIEM.reshape(-1, 3) * 10 - GIUA)[:, None]      # giao điểm số i * 28 + j


def _khop(d, px, cach=cv2.RANSAC):
    X = DIEM[d[:, 0], d[:, 1], :2]
    H, _ = cv2.findHomography(X, px, cach, 3.0)
    if H is None:
        return None, None, 99.0
    e = np.linalg.norm(luoi.chieu(H, X) - px, axis=1)
    return H, e, float(np.median(e))


def tim_H(anh, K):
    """Tìm tờ giấy kẻ tay từ đầu, vài giây. Trả về H (cm -> pixel) hoặc None."""
    r = doc(anh, K)
    return _khop(r[0], r[1])[0] if r and r[2] <= 1.6 and r[3] <= .85 else None


def H_tu(K, R, t):
    """Chỗ đứng của camera (mm) -> H của tờ nền (cm -> pixel)."""
    R = np.asarray(R, float)
    return np.asarray(K, float) @ np.c_[R[:, 0] * 10, R[:, 1] * 10, R @ -GIUA + np.ravel(t)]


def theo(anh, H):
    """Đã biết gần đúng tờ giấy ở đâu (H: cm -> pixel): đọc lại giao điểm cho chính xác. Trả về ({số: 1x2 pixel}, H mới) hoặc None."""
    d, p = giao_diem(anh.astype(np.float32), H, (0, COT, 0, HANG))
    if len(d) < 60:
        return None
    H1, e, m = _khop(d, p)
    if H1 is None or m > 1.6:
        return None
    d1, p1 = d[e < max(2.5, 3 * m)], p[e < max(2.5, 3 * m)]
    for s in ((1, 0), (-1, 0), (0, 1), (0, -1)):      # lệch đi một ô mà khớp hơn thì chỗ đoán đã sai
        q = d1 + s
        o = ((q >= 0) & (q <= [COT, HANG])).all(1)
        if o.sum() > 40 and _khop(q[o], p1[o], 0)[2] < m:
            return None
    g = e < max(2.5, 3 * m)
    return {int(i * (HANG + 1) + j): v[None] for (i, j), v in zip(d[g], p[g])}, H1


def tu_the(ma, K):
    """(R, t, lệch px, các giao điểm dùng được) từ {số: 1x2 pixel}."""
    ds = np.array(sorted(ma))
    if len(ds) < 40:
        return None
    X, x = GOC[ds, 0], np.array([ma[i][0] for i in ds])
    g = np.ones(len(ds), bool)
    for _ in range(3):
        ok, r, t = cv2.solvePnP(X[g] * [1, 1, 0], x[g], K, None, flags=cv2.SOLVEPNP_IPPE)      # đoán coi giấy phẳng, rồi chỉnh theo độ cong thật
        if ok:
            ok, r, t = cv2.solvePnP(X[g], x[g], K, None, r, t, True, cv2.SOLVEPNP_ITERATIVE)
        if not ok:
            return None
        R = cv2.Rodrigues(r)[0]
        e = np.linalg.norm(chieu(R, t.ravel(), K, X) - x, axis=1)
        g = e < max(3 * np.median(e), 1.0)
    return R, t.ravel(), float(np.sqrt((e[g] ** 2).mean())), [int(i) for i in ds[g]]


def chieu(R, t, K, X):
    q = (np.asarray(X, float) @ R.T + t) @ K.T
    return q[:, :2] / q[:, 2:]


def huong(R, t):
    """Camera nhìn tờ giấy từ hướng nào, dốc bao nhiêu (độ)."""
    C = -R.T @ t
    return float(np.degrees(np.arctan2(C[1], C[0])) % 360), float(np.degrees(np.arctan2(C[2], np.hypot(C[0], C[1]))))


def do_tieu_cu(ds, px, co):
    """Tiêu cự và méo của một camera từ một hình tờ giấy nhìn nghiêng, coi tâm ống kính ở giữa hình. Thử trên camera trái (đã biết đáp số): lệch 0,4%."""
    X, x = GOC[ds[:, 0] * (HANG + 1) + ds[:, 1], 0].astype(np.float32), px.astype(np.float32)
    k0 = np.array([[.8 * co[0], 0, co[0] / 2], [0, .8 * co[0], co[1] / 2], [0, 0, 1.0]])
    c = cv2.CALIB_USE_INTRINSIC_GUESS | cv2.CALIB_FIX_PRINCIPAL_POINT | cv2.CALIB_FIX_ASPECT_RATIO | cv2.CALIB_ZERO_TANGENT_DIST | cv2.CALIB_FIX_K2 | cv2.CALIB_FIX_K3
    g = np.ones(len(X), bool)
    for _ in range(3):
        rms, k, d, r, t = cv2.calibrateCamera([X[g]], [x[g]], co, k0.copy(), None, flags=c)
        e = np.linalg.norm(cv2.projectPoints(X, r[0], t[0], k, d)[0][:, 0] - x, axis=1)
        g = e < max(3 * np.median(e), 1)
    return k, d.ravel(), float(rms)
