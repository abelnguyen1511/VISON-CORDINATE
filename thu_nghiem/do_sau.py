"""Mạng đo độ sâu một ảnh, lấy lưới trên tấm gỗ làm thước để đổi ra độ cao thật (ô) của từng điểm ảnh so với mặt gỗ."""
import sys

import cv2
import numpy as np

AIV2 = "/home/ollama002/PROJECT/aiv2"
sys.path.insert(0, AIV2)


def tu_the(H, K):
    """(R, t): toạ độ tấm gỗ -> toạ độ camera, trục z của tấm gỗ hướng về phía camera."""
    M = np.linalg.inv(K) @ H
    M = M / (np.sqrt(np.linalg.norm(M[:, 0]) * np.linalg.norm(M[:, 1])) * np.sign(M[2, 2]))
    U, _, V = np.linalg.svd(np.c_[M[:, 0], M[:, 1]], full_matrices=False)
    q = U @ V
    R = np.c_[q, np.cross(q[:, 0], q[:, 1])]
    return (R if (-R.T @ M[:, 2])[2] > 0 else np.c_[q, -np.cross(q[:, 0], q[:, 1])]), M[:, 2]


class Mang:
    """Depth Anything V2 bản nhỏ (đơn vị mét, trong nhà) chạy bằng TensorRT."""
    def __init__(self, tep=AIV2 + "/models/da2_s_518x392_fp16.engine"):
        from da2.runtime import TrtRunner
        self.r = TrtRunner(tep)
        _, self.h, self.w, _ = self.r.inputs["image"].host.shape

    def __call__(self, bgr):
        a = cv2.resize(bgr, (self.w, self.h), interpolation=cv2.INTER_AREA if bgr.shape[1] > self.w else cv2.INTER_CUBIC)
        return 1 / np.maximum(self.r(image=a[None])["depth"].reshape(self.h, self.w).astype(np.float32), 1e-3)      # nghịch đảo độ sâu


def cat_khung(m, he, ti=4 / 3, nho=120):
    """Khung cắt tỉ lệ 4:3 quanh vùng m (mặt nạ), rộng gấp `he` lần vật, nằm trong ảnh. Trả về x, y, rộng, cao."""
    H, W = m.shape
    x, y, w, h = cv2.boundingRect(m.astype(np.uint8))
    rong = max(he * max(w, h * ti), nho)
    rong = min(rong, W, H * ti)
    cao = rong / ti
    x0 = np.clip(x + w / 2 - rong / 2, 0, W - rong)
    y0 = np.clip(y + h / 2 - cao / 2, 0, H - cao)
    return int(x0), int(y0), int(rong), int(cao)


def do_cao(q, khung, H, K, cot, hang, vat, can="gan", le=.6):
    """q: nghịch đảo độ sâu mạng trả ra cho khung cắt; vat: mặt nạ mọi vật trên ảnh gốc. Trả về độ cao (ô) từng điểm ảnh của q.

    Trên mặt gỗ trống độ sâu thật đã biết (từ lưới), nên tìm được a, b sao cho a·q + b = 1/độ sâu thật. can="gan": bù tiếp phần
    lệch còn lại bằng mặt phẳng khớp ở gỗ sát quanh vật.
    """
    x0, y0, w, h = khung
    hh, ww = q.shape
    u, v = np.meshgrid((np.arange(ww) + .5) * w / ww - .5 + x0, (np.arange(hh) + .5) * h / hh - .5 + y0)
    R, T = tu_the(H, K)
    tia = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u)], -1)
    n = R[:, 2]
    qg = (tia @ n) / (n @ T)                                        # nghịch đảo độ sâu của mặt gỗ
    X = (tia / qg[..., None] - T) @ R
    co = cv2.remap(cv2.dilate(vat.astype(np.uint8), np.ones((9, 9), np.uint8)), u.astype(np.float32), v.astype(np.float32), cv2.INTER_NEAREST) > 0
    go = (X[..., 0] > -le) & (X[..., 0] < cot + le) & (X[..., 1] > -le) & (X[..., 1] < hang + le) & ~co
    x, y = q[go], qg[go]
    if len(x) < 200:
        return np.zeros_like(q), go
    k = max(len(x) // 20000, 1)
    x, y, t = x[::k], y[::k], np.ones(len(x[::k]))
    for _ in range(10):
        A = np.c_[x, np.ones(len(x))]
        p = np.linalg.lstsq(A * t[:, None], y * t, rcond=None)[0]
        e = y - A @ p
        t = 1 / (1 + (e / (2 * 1.4826 * np.median(np.abs(e)) + 1e-9)) ** 2)
    qz = p[0] * q + p[1]
    if can == "gan":
        # trọng số giảm dần theo khoảng cách tới vật; khớp phần lệch theo mặt phẳng a·u + b·v + c
        trong = cv2.remap(vat.astype(np.uint8), u.astype(np.float32), v.astype(np.float32), cv2.INTER_NEAREST) > 0
        d = cv2.distanceTransform((~trong).astype(np.uint8), cv2.DIST_L2, 5)
        s = max(np.sqrt(trong.sum()) * .5, 12)
        tt = np.exp(-d[go] / s)[::k]
        A = np.c_[(u[go][::k] - x0) / w - .5, (v[go][::k] - y0) / h - .5, np.ones(len(tt))]
        e, t = (qg[go] - qz[go])[::k], tt
        for _ in range(6):
            p2 = np.linalg.lstsq(A * t[:, None], e * t, rcond=None)[0]
            r = e - A @ p2
            t = tt / (1 + (r / (2 * 1.4826 * np.median(np.abs(r)) + 1e-9)) ** 2)
        qz = qz + p2[0] * ((u - x0) / w - .5) + p2[1] * ((v - y0) / h - .5) + p2[2]
    Z = 1 / np.maximum(qz, 1e-4)
    return ((tia * Z[..., None] - T) @ R)[..., 2], go
