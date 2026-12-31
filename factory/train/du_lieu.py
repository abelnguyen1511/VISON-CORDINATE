"""Đọc hình + nhãn viền kiểu YOLO (640x360), dán thêm vật che, trải ra lưới cho mang.mat_mat."""
import os
from pathlib import Path

import cv2
import numpy as np
import torch

G = Path(os.environ.get("BO_HINH", Path(__file__).resolve().parents[1] / "du_lieu"))      # chia_bo.py dựng ra; để chỗ khác thì đặt BO_HINH
_t = G / "vat.txt"                                                             # tên các vật, mỗi dòng một tên, theo đúng số lớp trong nhãn. Không có tệp này: ba vật gốc
TEN = [l.strip() for l in _t.read_text().splitlines() if l.strip()] if _t.exists() else ["camera_mount", "but", "hop_tai_nghe"]
RONG, CAO, DEM, BUOC = 640, 384, 12, 8
O_VAT, D_MEP, D_TRONG, D_NGOAI = 25, 384, 256, 384                            # mỗi vật: số ô được chọn làm tâm; số điểm chấm viền ở sát mép, trong lòng, bên ngoài
hinh = lambda t: sorted((G / t / "images").glob("*.jpg"))


def doc(f):
    """Trả về hình BGR đưa về 640x360 (hình thật gốc 1280x720) và danh sách (lớp, đa giác theo điểm ảnh)."""
    f = Path(f)
    a = cv2.imread(str(f))
    if a.shape[:2] != (360, 640):
        a = cv2.resize(a, (640, 360), interpolation=cv2.INTER_AREA)
    v = []
    for l in (f.parents[1] / "labels" / f"{f.stem}.txt").read_text().splitlines():
        q = l.split()
        v.append((int(q[0]), np.array(q[1:], np.float32).reshape(-1, 2) * [a.shape[1], a.shape[0]]))
    return a, v


def bien_hinh(a, v, r):
    """Lật, phóng, dời, xoay nhẹ."""
    H, W = a.shape[:2]
    M = cv2.getRotationMatrix2D((W / 2, H / 2), r.uniform(-8, 8), np.exp(r.uniform(-.4, .4)))
    M[:, 2] += r.uniform(-.12, .12, 2) * [W, H]
    if r.random() < .5:
        M = M @ np.array([[-1, 0, W - 1], [0, 1, 0], [0, 0, 1.]])
    return cv2.warpAffine(a, M, (W, H), borderValue=(114, 114, 114)), [(c, p @ M[:, :2].T + M[:, 2]) for c, p in v]


def bien_mau(a, r):
    h = cv2.cvtColor(a, cv2.COLOR_BGR2HSV).astype(np.float32)
    h[..., 0] = (h[..., 0] + r.uniform(-4, 4)) % 180
    h[..., 1:] = np.clip(h[..., 1:] * [r.uniform(.5, 1.5), r.uniform(.6, 1.4)], 0, 255)
    return cv2.cvtColor(h.astype(np.uint8), cv2.COLOR_HSV2BGR)


def ve(p):
    m = np.zeros((CAO, RONG), np.uint8)
    cv2.fillPoly(m, [np.round((p + [0, DEM]) * 16).astype(np.int32)], 1, shift=4)
    return m


def ve_hinh(p):
    """Như ve nhưng bỏ phần rơi vào dải đệm: bản 1 dạy cả phần vật nằm trong dải đệm xám nên lúc chạy mặt nạ tràn ra ngoài hình."""
    m = ve(p)
    m[:DEM] = m[CAO - DEM:] = 0
    return m


def dan(a, ms, r, tep, rong):
    """Dán 1-2 thứ đè lên vật đang có: vật cắt từ hình khác (có nhãn), hoặc miếng nền của hình không có vật nào (không nhãn, đóng vai tay kẹp, đồ lạ).
    Phần bị đè mất khỏi nhãn; còn dưới 1/10 (đúng mức bộ giả lập bỏ nhãn) hoặc dưới 40 điểm thì bỏ hẳn."""
    for _ in range(r.integers(1, 3)):
        co = [m for _, m in ms if m.any()]
        if co and r.random() < .85:                                           # nhắm vào một điểm bất kỳ trên một vật
            ys, xs = np.nonzero(co[r.integers(len(co))])
            i = r.integers(len(ys))
            cx, cy = float(xs[i]), float(ys[i]) - DEM
        else:
            cx, cy = r.uniform(0, RONG), r.uniform(0, CAO - 2 * DEM)
        if rong and r.random() < .4:
            b, c, M = doc(rong[r.integers(len(rong))])[0], None, None
            if r.random() < .5:
                b = b[:, ::-1].copy()
            d, k = np.exp(r.uniform(np.log(30), np.log(240))), np.exp(r.uniform(np.log(12), np.log(80)))
            e = ((cx, cy), (float(max(d, k)), float(min(d, k))), float(r.uniform(0, 180)))
            p = cv2.boxPoints(e) if r.random() < .5 else cv2.ellipse2Poly((int(cx), int(cy)), (int(e[1][0] / 2), int(e[1][1] / 2)), int(e[2]), 0, 360, 15).astype(np.float32)
        else:
            b, v = doc(tep[r.integers(len(tep))])
            if not v:
                continue
            c, p = v[r.integers(len(v))]
            g = (p.min(0) + p.max(0)) / 2
            M = cv2.getRotationMatrix2D((float(g[0]), float(g[1])), r.uniform(-30, 30), np.exp(r.uniform(-.5, .4)))
            if r.random() < .5:
                M = M @ np.array([[-1, 0, 2 * g[0]], [0, 1, 0], [0, 0, 1.]])
            M[:, 2] += [cx, cy] - (M[:, :2] @ g + M[:, 2]) + r.normal(0, 10, 2)
            b, p = cv2.warpAffine(b, M, (RONG, CAO - 2 * DEM), borderMode=cv2.BORDER_REPLICATE), p @ M[:, :2].T + M[:, 2]
        o = ve_hinh(p)
        if o.sum() < 40:
            continue
        w = cv2.GaussianBlur(o[DEM:CAO - DEM].astype(np.float32), (3, 3), 0)[..., None]      # mép mềm một điểm ảnh, không để lại đường cắt sắc
        a = (a * (1 - w) + np.clip(b.astype(np.float32) * r.uniform(.75, 1.3), 0, 255) * w).astype(np.uint8)
        con = [(cu, m, m & (1 - o)) for cu, m in ms]
        ms = [(cu, n) for cu, m, n in con if n.sum() >= max(40, .1 * m.sum())]
        if c is not None:
            ms.append((c, o))
    return a, ms


def trai(ms, r):
    """Mỗi vật: tối đa 25 ô nằm TRÊN phần nhìn thấy, gần trọng tâm nhất (mạng tự chọn một ô làm đỉnh, xem mang.mat_mat), và các điểm chấm viền ở đúng độ phân giải của hình."""
    h, w = CAO // BUOC, RONG // BUOC
    ms = [(c, m) for c, m in ms if m.sum() >= 40]
    phu = np.zeros((len(TEN), h, w), np.float32)                              # nhãn phụ: mỗi ô có bao nhiêu phần là lớp nào
    if not ms:
        return phu, *[np.zeros((0, *k), t) for k, t in (((), np.int64), ((O_VAT, 2), np.int64), ((O_VAT,), np.float32), ((4,), np.float32), ((D_MEP + D_TRONG + D_NGOAI, 2), np.float32),
                                                       ((D_MEP + D_TRONG + D_NGOAI,), np.float32), ((D_MEP + D_TRONG + D_NGOAI,), np.float32))]
    S = np.stack([cv2.resize(m.astype(np.float32), (w, h), interpolation=cv2.INTER_AREA) for _, m in ms])
    chu, ra = S.argmax(0), []
    Y, X = np.mgrid[:h, :w]
    for i, (c, m) in enumerate(ms):
        phu[c] = np.maximum(phu[c], S[i])
        ys, xs = np.nonzero(m)
        x1, y1, x2, y2 = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
        ung = (S[i] >= .5 * S[i].max()) & (chu == i)
        if not ung.any():
            ung = S[i] == S[i].max()
        oy, ox = np.nonzero(ung)
        d = (ox + .5 - (xs.mean() + .5) / BUOC) ** 2 + (oy + .5 - (ys.mean() + .5) / BUOC) ** 2
        t = np.argsort(d, kind="stable")[:O_VAT]
        o, u = np.zeros((O_VAT, 2), np.int64), np.zeros(O_VAT, np.float32)
        o[:len(t)] = np.stack([oy[t], ox[t]], 1)
        o[len(t):] = o[0]
        u[:len(t)] = np.exp(-(d[t] - d[t[0]]) / (2 * (1.5 + .1 * np.sqrt((x2 - x1) * (y2 - y1)) / BUOC) ** 2))
        X1, Y1, X2, Y2 = max(x1 - BUOC, 0), max(y1 - BUOC, 0), min(x2 + BUOC, RONG), min(y2 + BUOC, CAO)      # chấm viền trong hộp nới 8 điểm ảnh
        q, k7 = m[Y1:Y2, X1:X2], np.ones((7, 7), np.uint8)
        mep = cv2.dilate(q, k7) - cv2.erode(q, k7, borderValue=1)
        D, N, T = [], [], []
        for vung, so in ((mep > 0, D_MEP), ((mep == 0) & (q > 0), D_TRONG), ((mep == 0) & (q == 0), D_NGOAI)):
            vy, vx = np.nonzero(vung)
            j = r.integers(len(vy), size=so) if len(vy) else np.zeros(so, np.int64)
            vy, vx = (vy[j], vx[j]) if len(vy) else (j, j)
            D.append(np.stack([(vx + X1 + .5) * 2 / RONG - 1, (vy + Y1 + .5) * 2 / CAO - 1], 1))
            N.append(q[vy, vx]), T.append(np.full(so, vung.sum() / so / 16))  # mỗi điểm đại diện cho bấy nhiêu ô 1/4
        ra.append((c, o, u, np.array([x1, y1, x2, y2]) / BUOC, np.concatenate(D), np.concatenate(N), np.concatenate(T)))
    return phu, *[np.stack(k).astype(t) for k, t in zip(zip(*ra), (np.int64, np.int64, *[np.float32] * 5))]


class Bo(torch.utils.data.Dataset):
    def __init__(s, tep, bien=True, dan=.5):
        s.tep, s.bien, s.dan = list(tep), bien, dan
        s.rong = [f for f in dict.fromkeys(s.tep) if not (f.parents[1] / "labels" / f"{f.stem}.txt").read_text().strip()]

    def __len__(s):
        return len(s.tep)

    def __getitem__(s, i):
        r = np.random.default_rng(int(torch.randint(2**62, ())))
        a, v = doc(s.tep[i])
        if s.bien:
            a, v = bien_hinh(a, v, r)
        ms = [(c, ve_hinh(p)) for c, p in v]
        if s.bien:
            if r.random() < s.dan:
                a, ms = dan(a, ms, r, s.tep, s.rong)
            a = bien_mau(a, r)
        a = cv2.copyMakeBorder(a, DEM, DEM, 0, 0, cv2.BORDER_CONSTANT, value=(114, 114, 114))
        return torch.from_numpy(a[..., ::-1].transpose(2, 0, 1).copy()), *map(torch.from_numpy, trai(ms, r))


def gom(b):
    a, phu, c, o, u, hop, diem, nh, nang = zip(*b)
    return torch.stack(a), dict(phu=torch.stack(phu), hinh=torch.cat([torch.full((len(z),), i) for i, z in enumerate(c)]), lop=torch.cat(c), o=torch.cat(o), u=torch.cat(u), hop=torch.cat(hop),
                                diem=torch.cat(diem), nh=torch.cat(nh), nang=torch.cat(nang))
