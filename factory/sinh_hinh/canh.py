"""Dựng một cảnh (mm, mặt bàn z = 0, X sang phải, Y ra xa, Z lên), chụp bằng máy ảo ve.py, lấy nhãn từ ảnh số hiệu.

Thứ tự: camera -> đồ lạ -> thả vật đích bằng vật lý -> vật cầm trên tay -> tay che -> xem còn thấy vật không -> vân, đèn -> chụp.
Cùng tập và cùng số thứ tự thì luôn ra cùng một hình.
"""
import os

import cv2
import numpy as np
from scipy.spatial import ConvexHull

import den
import do_la
import hinh as h
import may_anh
import van
import vat_ly
import ve
from tay import Kho
from vat_dich import GOC_BA, LA_BA, TEN, Dich
from ve import vat_lieu

cv2.setNumThreads(1)
W, H = 640, 360
MOI_TRUONG = {1: "go_sang", 2: "ban_toi", 3: "ban_trang", 4: "kim_loai_xam", 5: "vai_hoa_van", 6: "giay_ke_o_tren_go", 7: "ban_bua", 8: "toi_hoac_sang_xien",
              9: "tham_cat (chỉ val)", 10: "mat_da (chỉ test)"}
RIENG = {"val": 9, "test": 10}
TAP = {"train": 0, "val": 1_000_000, "test": 2_000_000}
IT_NHAT, TI_IT_NHAT = 60, .10                                      # dưới mức này thì bỏ nhãn

# Thế đứng camera: tâm (mm), chúi, xoay ngang, nghiêng (độ).
# trai, tren: nhan/khung.py (28/12) và tu_the_20261229_102850.json (sáng 29/12). phai: đo từ tờ giấy kẻ ô lúc 17:08 ngày 29/12.
CAM = dict(
    trai=dict(f=1220.42, tam=(794.79 - 188, 609.38 - 257), co=(1270, 714), the=[((21.9, -255.2, 186.0), 42.15, 2.10, -2.34), ((20.8, -250.4, 187.0), 40.46, 4.64, -2.25), ((20.6, -248.6, 187.0), 40.48, 5.14, -2.24), ((18.9, -245.3, 186.8), 40.56, 5.76, -2.24), ((42.0, -255.0, 187.0), 40.5, 2.0, -2.2)]),
    phai=dict(f=1199.69, tam=(833.11 - 188, 648.55 - 257), co=(1270, 714), the=[((21.16, -289.7, 74.05), 12.27, .01, -1.31)]),
    tren=dict(f=1068.96, tam=(640, 360), co=(1280, 720), the=[((-158.8, -8.63, 458.07), 69.02, 94.84, -8.37), ((-160.27, -6.36, 462.72), 66.72, 96.54, -10.13)]))


def huong_may(chui, ngang, nghieng):
    """Ma trận bàn -> camera (hàng: phải, xuống, tới)."""
    p, y, r = np.radians([chui, ngang, nghieng])
    z = np.array([np.cos(p) * np.sin(y), np.cos(p) * np.cos(y), -np.sin(p)])
    x0 = np.cross(z, (0, 0, 1.0)); x0 /= np.linalg.norm(x0)
    x = np.cos(r) * x0 + np.sin(r) * np.cross(z, x0)
    return np.stack([x, np.cross(z, x), z])


class Cam:
    def __init__(s, g, goc):
        c = CAM[goc]
        s.goc, s.co = goc, c["co"]
        t = c["the"][int(g.integers(len(c["the"])))]
        rong = 2.2 if g.random() < .1 else 1.0
        lac = rong * (1.3 if goc == "phai" else 1.0)              # camera phải mới đo một lần nên cho lệch rộng hơn
        s.C = np.array(t[0]) + (g.normal(0, 4, 3) * lac).clip(-14, 14)
        s.goc_do = np.array(t[1:]) + (g.normal(0, 1.0, 3) * lac).clip(-5, 5)
        s.R = huong_may(*s.goc_do)
        f = c["f"] * g.uniform(.985, 1.015)
        s.K = np.array([[f, 0, c["tam"][0] + g.normal(0, 4)], [0, f, c["tam"][1] + g.normal(0, 4)], [0, 0, 1]])
        s.Kn = np.diag([W / s.co[0], H / s.co[1], 1]) @ s.K

    def chieu(s, X):
        """Điểm (n, 3) -> (n, 2) toạ độ trên hình nhỏ và độ sâu."""
        q = (np.atleast_2d(X) - s.C) @ s.R.T @ s.Kn.T
        z = np.where(np.abs(q[:, 2]) < 1e-6, 1e-6, q[:, 2])
        return q[:, :2] / z[:, None], q[:, 2]

    def tia(s, u, v):
        d = np.array([(u - s.Kn[0, 2]) / s.Kn[0, 0], (v - s.Kn[1, 2]) / s.Kn[1, 1], 1.0]) @ s.R
        return d / np.linalg.norm(d)


def quay_tu(a, b):
    """Ma trận quay đưa hướng a về hướng b."""
    a, b = np.asarray(a, float) / np.linalg.norm(a), np.asarray(b, float) / np.linalg.norm(b)
    c, d = np.cross(a, b), a @ b
    if d < -1 + 1e-9:
        x = np.cross(a, [1, 0, 0] if abs(a[0]) < .9 else [0, 1, 0]); x /= np.linalg.norm(x)
        return 2 * np.outer(x, x) - np.eye(3)
    k = np.array([[0, -c[2], c[1]], [c[2], 0, -c[0]], [-c[1], c[0], 0]])
    return np.eye(3) + k + k @ k / (1 + d)


def mau_mat(V, n, g):
    """n điểm rải đều trên các tam giác V (m, 3, 3)."""
    s = np.linalg.norm(np.cross(V[:, 1] - V[:, 0], V[:, 2] - V[:, 0]), axis=1) + 1e-9
    i = g.choice(len(V), n, p=s / s.sum())
    r = g.random((n, 2)); r[r.sum(1) > 1] = 1 - r[r.sum(1) > 1]
    return V[i, 0] + (V[i, 1] - V[i, 0]) * r[:, :1] + (V[i, 2] - V[i, 0]) * r[:, 1:]


class Xuong:
    """Những thứ nạp một lần cho mỗi tiến trình."""

    def __init__(s):
        s.D, s.may, s.tay = Dich(), ve.May(), Kho()
        s.loi = vat_ly.manh_loi(s.D)
        g = np.random.default_rng(0)
        s.diem = {t: np.r_[s.D.V[t][_dinh_bao(s.D.V[t])], mau_mat(s.D.V[t][s.D.F[t]], 420, g)] for t in TEN}
        s.giua = {t: (s.D.V[t].max(0) + s.D.V[t].min(0)) / 2 for t in TEN}


def _dinh_bao(V):
    """Khoảng 160 đỉnh của bao lồi."""
    v = ConvexHull(V).vertices
    return v[:: max(1, len(v) // 160)]


# ---------------- đồ lạ ----------------
def _chan(manh):
    """Dấu chân trên bàn: đa giác lồi (hệ riêng của món đồ)."""
    P = np.concatenate([m.V[..., :2].reshape(-1, 2) for m in manh]).astype(np.float32)
    return cv2.convexHull(P)[:, 0]


def bay_do(g, vt, cam, mt, so, xa, khong):
    """Bày đồ lạ. khong: có ít nhất một thứ giống vật đích không. Trả về (mảnh lưới, khối va chạm, tên)."""
    ten = list(do_la.KHO)
    p = np.array([do_la.KHO[t][2 if mt == 7 else 1] for t in ten]); p /= p.sum()
    L, CC, tens, cho, day = [], [], [], [], .16
    chon = [str(t) for t in g.choice(ten, so, p=p)]
    if khong and so:
        chon[0] = str(g.choice(["but_khac", "hop_trang", "ga_xam"]))
    if mt in (1, 6) and g.random() < .35:                        # bàn làm việc thật: gần như lúc nào cũng có bàn phím trong hình
        chon.append("ban_phim")
    chon.sort(key=lambda t: -do_la.KHO[t][4])                    # đồ to bày trước
    for t in chon:
        f, _, _, det, to = do_la.KHO[t]
        m, cc = f(vt)
        chan = _chan(m)
        for thu in range(14):
            if cam.goc == "tren":
                q = g.uniform([-290, -260], [80, 260]) if not to else np.array([g.uniform(-60, 160), g.uniform(-260, 260)])
            elif to:
                q = np.array([g.uniform(-300, 300), g.uniform(70, max(xa - 40, 120))])
            else:
                y = g.uniform(-150, min(300, xa - 20))
                q = np.array([20 + g.uniform(-.62, .62) * (y + 330), y])
            a = g.uniform(0, 360) if t != "ban_phim" or g.random() < .3 else g.normal(0, 12)
            R = h.quay(0, 0, a)
            c = (chan @ R[:2, :2].T + q).astype(np.float32)
            if c[:, 1].max() > xa + 25 and thu < 13:
                continue
            if np.linalg.norm(c - cam.C[:2], axis=1).min() < 95 or cv2.pointPolygonTest(c[:, None], tuple(map(float, cam.C[:2])), False) >= 0:
                continue
            if not det and t != "day_cap" and any(cv2.intersectConvexConvex(c, k)[0] > 4 for k in cho):
                continue
            if t == "day_cap" and thu < 13:                      # dây không chui qua hộp, bàn phím...
                P = np.array([(R @ o)[:2] + q for k, _, o, _ in cc if k == "nang"], np.float32)
                if sum(cv2.pointPolygonTest(k[:, None], tuple(map(float, x)), False) > 0 for k in cho for x in P) > 1:
                    continue
            z = 0.0
            if det:
                z, day = day, day + .12
            elif t != "day_cap":
                cho.append(c)
            moi = [x.dat(R, (*q, z)) for x in m]
            L += moi
            CC += [(k, co, R @ np.asarray(o, float) + [*q, z], R @ np.asarray(r)) for k, co, o, r in cc]
            tens.append(t)
            break
    return L, CC, tens


def phu_len(g, vt, X, vat):
    """Túi bạc, khăn hoặc giấy phủ lên một phần của một vật. vat: [(điểm mẫu của mọi thứ quanh đó)], X: điểm giữa chỗ phủ."""
    P = np.concatenate(vat)
    a, b = g.uniform(60, 130), g.uniform(50, 105)
    R = h.quay(0, 0, g.uniform(0, 360))
    Q = (P - [X[0], X[1], 0]) @ R                                # về hệ của tấm phủ
    n, o = 3.0, 110
    A = np.zeros((2 * o, 2 * o), np.float32)
    i = np.floor(Q[:, :2] / n).astype(int) + o
    ok = ((i >= 0) & (i < 2 * o)).all(1)
    np.maximum.at(A, (i[ok, 0], i[ok, 1]), Q[ok, 2].astype(np.float32))
    A = cv2.dilate(A, np.ones((5, 5), np.uint8))
    B = cv2.GaussianBlur(cv2.dilate(A, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))), (0, 0), 2.2)
    B = np.maximum(A, B) + .5
    m, _ = do_la.tui_bac(vt, a, b, lambda x, y: cv2.remap(B, ((y / n + o)).astype(np.float32), ((x / n + o)).astype(np.float32), cv2.INTER_LINEAR))
    return [q.dat(R, (X[0], X[1], 0)) for q in m]


# ---------------- vật đích ----------------
TS_MAT = {"camera_mount": np.array([.46, .17, .17, .10, .10]), "hop_tai_nghe": np.array([.38, .32, .08, .08, .07, .07])}


def the_nam(X, g, ten, yaw=None):
    """Ma trận quay cho thế nằm trên một mặt vững."""
    yaw = g.uniform(0, 360) if yaw is None else yaw
    if ten == "but":
        return h.quay(0, 0, yaw) @ h.quay(g.uniform(0, 360))
    M = X.D.mat[ten]
    if not len(M):                                               # vật tròn, không có mặt nào nằm vững
        return h.quay(0, 0, yaw) @ h.quay(*g.uniform(0, 360, 2))
    p = TS_MAT[ten][:len(M)] if ten in TS_MAT else np.sqrt(M[:, 3] * M[:, 4]) + .05 * np.sqrt(M[:, 3] * M[:, 4]).max()
    i = int(g.choice(len(M), p=p / p.sum()))
    return h.quay(0, 0, yaw) @ quay_tu(M[i, :3], (0, 0, -1))


def day_vat(X, ten, R):
    return -float((X.D.V[ten] @ R.T)[:, 2].min())


def goc_doi(cam, tam, truc):
    """Góc giữa trục bút và hướng nhìn: đo trên mặt bàn, và đo trong không gian (0: nhìn thẳng dọc bút)."""
    r = tam - cam.C
    a, b = r[:2], truc[:2]
    ng = np.degrees(np.arccos(np.clip(abs(a @ b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9), 0, 1)))
    return float(ng), float(np.degrees(np.arccos(np.clip(abs(r @ truc) / np.linalg.norm(r), 0, 1))))


def cho_dat(g, cam, xa, mep=False):
    """Một chỗ trên bàn cho tâm vật, nhìn thấy trong hình (hoặc sát mép hình)."""
    for _ in range(400):
        if cam.goc == "tren":
            q = g.uniform([-235, -220], [45, 220])
        else:
            y = g.uniform(-140, 125) if g.random() < .86 else g.uniform(125, 240)
            q = np.array([20 + g.uniform(-.6, .6) * (y + 330), y])
        if q[1] > xa - 45:
            continue
        p, z = cam.chieu((*q, 6))
        u, v = p[0] / [W, H]
        if z[0] < 60:
            continue
        trong = .10 < u < .90 and .10 < v < .92
        if (not mep and trong) or (mep and not trong and -.06 < u < 1.06 and -.05 < v < 1.05):
            return q
    return np.array([20.0, 0.0])


def tha_vat(X, g, cam, S, xa, mep_ts=.10):
    """Thả lần lượt các vật không cầm tay. Trả về [cách muốn đặt] hoặc None nếu không yên."""
    cach, tam = {}, []
    for j, ten in enumerate(S.vat):
        if j not in S.can:
            continue
        for thu in range(6):
            k = g.random()
            kieu = "nam" if not tam else "cham" if k < .22 else "chong" if k < .40 else "gan" if k < .52 else "nam"
            q = cho_dat(g, cam, xa, g.random() < mep_ts)
            if kieu in ("gan", "chong"):
                o = tam[int(g.integers(len(tam)))]
                t = g.uniform(0, 2 * np.pi)
                r = g.uniform(35, 95) if kieu == "gan" else abs(g.normal(0, 16))
                q = S.the(o)[1][:2] + (S.the(o)[0] @ X.giua[S.vat[o]])[:2] + r * np.array([np.cos(t), np.sin(t)])
            yaw = None
            if ten == "but" and cam.goc != "tren" and g.random() < (.66 if cam.goc == "phai" else .40):
                yaw = np.degrees(np.arctan2(q[1] - cam.C[1], q[0] - cam.C[0])) + g.uniform(-24, 24) + 180 * g.integers(2)
            R = the_nam(X, g, ten, yaw)
            if ten not in GOC_BA and X.D.dai[ten] is not None and cam.goc != "tren" and g.random() < .45:      # vật thuôn: xoay cho chĩa về camera
                a = R @ X.D.dai[ten]
                R = h.quay(0, 0, np.degrees(np.arctan2(q[1] - cam.C[1], q[0] - cam.C[0]) - np.arctan2(a[1], a[0])) + g.uniform(-24, 24) + 180 * g.integers(2)) @ R
            if ten == "but" and kieu == "chong" and g.random() < .7:  # cho một đầu gác lên vật kia
                R = h.quay(0, 0, np.degrees(np.arctan2(R[1, 0], R[0, 0]))) @ h.quay(0, g.choice([-1, 1]) * g.uniform(10, 34)) @ h.quay(g.uniform(0, 360))
                q = q + R[:2, 0] / np.linalg.norm(R[:2, 0]) * g.choice([-1, 1]) * g.uniform(15, 50)
            giua = R @ X.giua[ten]
            z = day_vat(X, ten, R) + .03
            t = np.array([q[0] - giua[0], q[1] - giua[1], z])
            if kieu == "cham":                                   # đẩy dần vào tới khi chạm vật có sẵn
                o = tam[int(g.integers(len(tam)))]
                To, Go = S.the(o)[1], S.the(o)[0] @ X.giua[S.vat[o]]
                a = g.uniform(0, 2 * np.pi)
                u = np.array([np.cos(a), np.sin(a), 0])
                bat = To + Go + g.normal(0, 14, 3) * [1, 1, 0]
                lo, hi = 0.0, 150.0
                dat = lambda d: np.array([bat[0] - giua[0], bat[1] - giua[1], z]) + u * d
                D = np.arange(0, 150, 5.0)
                sau = []
                for d in D:
                    S.dat(j, R, dat(d)); sau.append(S.cham(j)[0])
                sau = np.array(sau)
                ch = np.nonzero(sau > .05)[0]
                if len(ch) == 0 or ch[-1] == len(D) - 1:
                    S.cat_di(j)
                    continue
                lo, hi = D[ch[-1]], D[ch[-1] + 1]
                for _ in range(7):
                    m = (lo + hi) / 2
                    S.dat(j, R, dat(m))
                    lo, hi = (m, hi) if S.cham(j)[0] > .05 else (lo, m)
                t = dat(hi)
            S.dat(j, R, t)
            for _ in range(160):                                 # nhấc lên cho khỏi mọi thứ bên dưới
                s = S.cham(j)[0]
                if s < .04:
                    break
                t = t + [0, 0, min(max(s * .6, .8), 6)]
                S.dat(j, R, t)
            yen = S.lang(1.6 if kieu == "chong" else 1.0)
            G = S.the(j)[0] @ X.giua[ten] + S.the(j)[1]
            p, d = cam.chieu(G)
            if yen and G[2] > 0 and G[1] < xa - 15 and d[0] > 60 and -.08 < p[0, 0] / W < 1.08 and -.08 < p[0, 1] / H < 1.08:
                cach[j] = kieu
                tam.append(j)
                break
            if S.hong:
                return None
            S.cat_di(j)
        else:
            return None
    return cach if S.lang(.8) else None


def the_cam(X, g, cam, S, j, xa):
    """Thế treo cho vật cầm trên tay: (R, t) không chạm gì."""
    ten = S.vat[j]
    for _ in range(80):
        u, v = g.uniform(.16, .84) * W, g.uniform(.15, .82) * H
        d = cam.tia(u, v)
        G = cam.C + d * (g.uniform(170, 400) if cam.goc != "tren" else g.uniform(250, 440))
        if G[2] < 6 or G[1] > xa + 60 or G[2] > 260:
            continue
        if ten == "but":
            if cam.goc != "tren" and g.random() < .72:           # chĩa về phía camera
                e = np.cross(d, g.normal(0, 1, 3)); e /= np.linalg.norm(e)
                a = np.radians(g.uniform(2, 23))
                truc = (d * np.cos(a) + e * np.sin(a)) * g.choice([-1, 1])
            else:
                truc = np.array([*g.normal(0, 1, 2), g.normal(0, .55)])
            R = h.huong_toi(truc) @ h.quay(g.uniform(0, 360))
        else:
            R = the_nam(X, g, ten)
            R = h.quay(*(g.normal(0, 32, 2) if g.random() < .8 else g.uniform(-180, 180, 2)), g.uniform(0, 360)) @ R
            if ten not in GOC_BA and X.D.dai[ten] is not None and cam.goc != "tren" and g.random() < .5:
                R = quay_tu(R @ X.D.dai[ten], d * g.choice([-1, 1]) + g.normal(0, .16, 3)) @ R
        t = G - R @ X.giua[ten]
        thap = float((X.D.V[ten] @ R.T)[:, 2].min() + t[2])
        if thap < 3:
            t = t + [0, 0, 3 + g.uniform(0, 12) - thap] if thap > -25 else None
            if t is None:
                continue
        S.dat(j, R, t)
        if S.cham(j)[0] < .01:
            return R, t
    S.cat_di(j)
    return None


# ---------------- tay ----------------
def cho_kep(g, ten, X):
    """Chỗ có thể kẹp trên vật: (tâm, trục kẹp, bề rộng) trong hệ của vật."""
    if ten not in GOC_BA:
        q = X.D.kep[ten][int(g.integers(len(X.D.kep[ten])))]
        return q[:3], q[3:6], float(q[6])
    k = g.random()
    if ten == "but":
        x, a = 61.5 - g.uniform(18, 112), g.uniform(0, 2 * np.pi)
        return np.array([x, 0, 5.0]), np.array([0, np.cos(a), np.sin(a)]), 10
    if ten == "camera_mount":
        if k < .6:                                               # mép tấm đế dày 3 mm
            return np.array([g.uniform(-38, 38), g.uniform(-19, -9), 1.5]), np.array([0, 0, 1.0]), 3
        if k < .8:                                               # vách đứng
            return np.array([g.uniform(-12, 12), 10.2, g.uniform(12, 20)]), np.array([0, 1.0, 0]), 3
        return np.array([g.uniform(-35, 35), 0, 1.5]), np.array([0, 1.0, 0]), 48
    if k < .6:
        return np.array([g.uniform(-14, 14), g.uniform(-9, 9), 12.1]), np.array([0, 0, 1.0]), 24
    return np.array([g.uniform(-10, 10), 0, 12.1]), np.array([0, 1.0, 0]), 48


def _truc(n, t):
    e1 = n / np.linalg.norm(n)
    e2 = t - e1 * (t @ e1); e2 /= np.linalg.norm(e2)
    return np.stack([e1, e2, np.cross(e1, e2)], 1)


def _duoc(T, R, t, cam, diem):
    """Tay đặt ở (R, t) có ổn không: không ăn vào vật, ở trên bàn, không sát camera. diem: [(điểm mẫu, độ lún cho phép)]."""
    than = T.than @ R.T + t
    if than[:, 2].min() < 40:
        return False
    a, b = than[0], than[-1]
    k = np.clip((cam.C - a) @ (b - a) / ((b - a) @ (b - a)), 0, 1)
    if np.linalg.norm(a + k * (b - a) - cam.C) < 105:
        return False
    if T.sdf(((cam.C - t) @ R)[None])[0] < 55:
        return False
    V = T.manh[0].V.reshape(-1, 3)[::37] @ R.T + t
    if V[:, 2].min() < .4 or min((q.V[..., 0:3].reshape(-1, 3)[::29] @ R.T + t)[:, 2].min() for q in T.manh[-3:]) < 1:
        return False
    for P, lun in diem:
        P = P[np.linalg.norm(P - (T.cho @ R.T + t), axis=1) < 480]
        if len(P) and T.sdf((P - t) @ R).min() < -lun:
            return False
    return True


def tay_cam(X, g, vt, cam, ten, R, t, khac):
    """Tay hoặc tay kẹp đang cầm vật ở thế (R, t). khac: điểm mẫu của mọi thứ còn lại."""
    P = X.diem[ten] @ R.T + t
    robot, T = g.random() < .24, None
    if ten not in GOC_BA and not any(min(abs(w - q) for q in (2, 3, 5, 10, 24, 48)) <= 1.1 for w in X.D.kep[ten][:, 6]):
        robot = True
    for thu in range(70):
        c, n, w = cho_kep(g, ten, X)
        if ten not in GOC_BA and not robot:                      # kho tay người chỉ có vài bề rộng kẹp
            if min(abs(w - q) for q in (2, 3, 5, 10, 24, 48)) > 1.1:
                continue
            T = X.tay.nguoi(vt, w) if T is None or abs(T.w - w) > 1.3 else T
        elif thu % 6 == 0:
            T = X.tay.robot(vt, w) if robot else X.tay.nguoi(vt, w)
        if abs(T.w - w) > 1.3:
            continue
        E = _truc(T.n, np.array([1.0, 0, 0]))
        n = n * g.choice([-1, 1])
        x = np.cross(n, [.31, .47, .83]); x /= np.linalg.norm(x)
        a = g.uniform(0, 2 * np.pi)
        F = _truc(n, x * np.cos(a) + np.cross(n, x) * np.sin(a))
        Ro = F @ E.T
        Rw = R @ Ro
        tw = R @ (c - Ro @ T.cho) + t
        if _duoc(T, Rw, tw, cam, [(P, 1.9 if not robot else .9), (khac, .6)]):
            return T, Rw, tw
    return None


def tay_che(X, g, vt, cam, diem_tren, khac):
    """Bàn tay đi ngang qua: đặt sao cho chỗ đầu ngón nằm trên đường nhìn tới điểm diem_tren."""
    T = X.tay.robot(vt) if g.random() < .22 else X.tay.nguoi(vt, kieu=("mo", "chi", "nam", "kep"))
    for _ in range(45):
        f = g.uniform(.6, .97)
        p = cam.C + (diem_tren - cam.C) * f
        a = g.uniform(0, 2 * np.pi)
        d = np.array([np.cos(a), np.sin(a), -np.tan(np.radians(g.uniform(-8, 52)))])
        d /= np.linalg.norm(d)
        up = np.array([0, 0, 1.0]) + g.normal(0, .35, 3)
        z = up - d * (up @ d); z /= np.linalg.norm(z)
        R = np.stack([d, np.cross(z, d), z], 1)
        o = T.cho * g.uniform(.45, 1.05)
        t = p - R @ o
        if _duoc(T, R, t, cam, [(khac, .8)]):
            return T, R, t
    return None


# ---------------- mặt bàn, phông ----------------
def nen_ban(g, vt, cam, mt, xa, tay_y=-1e9):
    """(mảnh lưới của bàn, tấm lót, giấy, phông; mô tả). tay_y: chỗ xa nhất của cánh tay, phông phải đứng sau nó."""
    w, h_, m = (1700, 1280, 2.1) if KY else (1190, 896, 1.47)    # hình cuối có khoảng 1,5 điểm ảnh mỗi mm và đã nhoè qua ống kính: vân dày hơn là phí
    kieu = {1: "go", 2: "toi", 3: "trang", 4: "kim_loai", 6: "go", 9: ["toi", "go", "trang"][int(g.integers(3))], 10: "da"}.get(mt)
    if mt == 5:
        kieu = "vai" if g.random() < .45 else ["go", "trang", "toi"][int(g.integers(3))]
    elif mt == 7:
        kieu = str(g.choice(["go", "trang", "toi", "kim_loai"], p=[.45, .25, .2, .1]))
    elif mt == 8:
        kieu = str(g.choice(["go", "trang", "toi", "kim_loai", "vai"], p=[.4, .2, .15, .12, .13]))
    kl = False
    if kieu == "go":
        a, nham, bong = van.go(vt, w, h_, m), vt.uniform(.22, .6), vt.uniform(.5, 1.1)
    elif kieu == "toi":
        a, nham, bong = van.ban_toi(vt, w, h_, m), vt.uniform(.15, .6), vt.uniform(.6, 1.2)
    elif kieu == "trang":
        a, nham, bong = van.ban_trang(vt, w, h_, m), vt.uniform(.12, .6), vt.uniform(.6, 1.1)
    elif kieu == "kim_loai":
        a, kl = van.kim_loai(vt, w, h_, m)
        nham, bong = vt.uniform(.22, .5), 1.0
    elif kieu == "vai":
        a, nham, bong = van.vai(vt, w, h_, m), .95, .08
    else:
        a, nham, bong = van.da(vt, w, h_, m), vt.uniform(.06, .35), vt.uniform(.8, 1.2)
    vl = vat_lieu((1, 1, 1), ve.KIM_LOAI if kl else ve.NHUA, nham=nham, bong=bong, van=a, gai=vt.uniform(0, .5) if kieu != "vai" else vt.uniform(.5, 2), buoc=(1 / w, 1 / h_))
    rong, sau = 1900, xa + 760
    lot = 0.0
    phu = []
    if mt == 5 and kieu != "vai":                                # khăn, tấm lót có hoa văn
        lot = .5
        b, c = g.uniform(300, 620), g.uniform(230, 470)
        phu.append(h.hop(b, c, lot, 0, 1, vat_lieu((1, 1, 1), nham=.95, bong=.08, van=van.vai(vt, 1400, int(1400 * c / b), 1400 / b), gai=1.2, buoc=(1 / 1400, 1 / 1400))).dat(h.quay(0, 0, g.uniform(-25, 25)), (g.uniform(-30, 40), g.uniform(-25, 40), -lot)))
    if mt == 9:
        lot = 1.2
        b, c = [(600, 450), (450, 300), (900, 600)][int(g.integers(3))]
        k = min(2.6, 1500 / b)
        phu.append(h.hop(b, c, lot, 0, 1, vat_lieu((1, 1, 1), nham=vt.uniform(.4, .7), bong=.6, van=(van.tham_cat(vt, int(b * k), int(c * k), k), False))).dat(h.quay(0, 0, g.normal(0, 9)), (g.uniform(-60, 60), g.uniform(-20, 60), -lot)))
    dai_mm = np.array([w / m, h_ / m])                           # một lần vân phủ ngần này mm
    dai = (rong / dai_mm[0], sau / dai_mm[1])
    ban = h.tam(rong, sau, -lot, vl, dai).dat(t=(g.uniform(-200, 200), xa - sau / 2, 0))
    a = np.radians(g.normal(0, 4) + 90 * int(g.random() < .35))              # thớ gỗ, vết xước chạy ngang hoặc dọc bàn
    uv = ban.UV * dai_mm
    ban.UV = (uv @ np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]]) / dai_mm + g.uniform(0, 1, 2)).astype(np.float32)
    L = [ban] + phu
    p_giay = {6: 1, 7: .25, 8: .25, 1: .06, 2: .05}.get(mt, 0)
    co_giay = g.random() < p_giay
    if co_giay:
        t = g.uniform(-14, 14) + (90 if g.random() < .08 else 0)
        L.append(h.tam(210, 297, .1, vat_lieu((1, 1, 1), nham=.6, bong=.6, van=(van.giay_ke(vt), False))).dat(h.quay(0, 0, t), (g.uniform(-18, 18), g.uniform(-22, 28), 0)))
    phong = None
    if g.random() < .8:                                          # tường, vách hoặc đồ đạc mờ phía sau
        d = xa + g.uniform(8, 60) if g.random() < .35 else xa + g.uniform(100, 1300)
        d = max(d, tay_y + 60)
        rg, cg = 2 * d + 1600, g.uniform(260, 700) if g.random() < .4 else 2300
        b = h.tam(rg, cg + 750, 0, vat_lieu((1, 1, 1), nham=.8, bong=.3, van=(van.tuong(vt, 900, 460), False))).dat(h.quay(90, 0, 0), (g.uniform(-150, 150), d, (cg - 750) / 2))
        L.append(b)
        phong = round(float(d), 0)
    return L, dict(mat_ban=kieu, giay=bool(co_giay), phong=phong)


KY = os.environ.get("VE") == "ky"                                # VE=ky: vẽ kỹ cả hình như bản đầu, chậm hơn, để đối chiếu
KIEU_DEN = ["tran", "cua_so", "deu", "den_ban", "xien", "toi"]


def chon_den(ls, mt):
    return str(ls.choice(KIEU_DEN, p=[.0, .0, .0, .16, .42, .42] if mt == 8 else [.46, .2, .13, .14, .07, .0]))


# ---------------- nhãn ----------------
def _ranh(m):
    """Mặt nạ một khúc -> một vòng: lỗ nhỏ lấp đi như người gắn nhãn, lỗ to nối ra ngoài bằng khe một điểm ảnh."""
    m = m.copy()
    c, cha = cv2.findContours(m, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    for i, q in enumerate(c):
        if cha[0][i][3] < 0:
            continue
        lo = np.zeros_like(m)
        cv2.drawContours(lo, c, i, 1, -1)
        lo &= 1 - m
        if lo.sum() < 40:
            m |= lo
            continue
        ng = max((x for k, x in enumerate(c) if cha[0][k][3] < 0), key=len)[:, 0]
        a = q[:, 0]
        d = ((a[:, None] - ng[None]) ** 2).sum(2)
        x, y = np.unravel_index(int(d.argmin()), d.shape)
        cv2.line(m, tuple(map(int, a[x])), tuple(map(int, ng[y])), 0, 1)
    return m


def cac_vong(m):
    """[đa giác (n, 2)] của mọi khúc còn thấy, lớn trước."""
    n, lb = cv2.connectedComponents(m, connectivity=8)
    P = []
    for i in range(1, n):
        k = (lb == i).astype(np.uint8)
        if k.sum() < 12:
            continue
        for c in cv2.findContours(_ranh(k), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]:
            q = cv2.approxPolyDP(c, .5, True)[:, 0]
            if len(q) >= 3 and cv2.contourArea(q) >= 6:
                P.append(q.astype(float))
    return sorted(P, key=lambda q: -cv2.contourArea(q.astype(np.float32)))


def noi_vong(P):
    """Nhiều khúc thành một vòng nối bằng đường mảnh (cùng cách với gói train hình thật, dong_goi/ghep.py)."""
    p = P[0]
    for q in P[1:]:
        d = np.linalg.norm(p[:, None] - q[None], axis=2)
        i, j = np.unravel_index(int(d.argmin()), d.shape)
        p = np.r_[p[:i + 1], np.roll(q, -j, 0), q[j:j + 1], p[i:]]
    return p


# ---------------- một hình ----------------
def bo_cuc(X, g, vt, cam, mt):
    """Sắp đồ, vật, tay. Trả về None nếu phải làm lại."""
    xa = g.uniform(240, 420) if g.random() < .55 else g.uniform(420, 900)
    so = 0 if g.random() < .10 else int(g.choice([1, 2, 3], p=[.32, .39, .29]))
    n = int(g.integers(*{7: (6, 13), 8: (1, 6), 4: (1, 6), 6: (1, 7)}.get(mt, (0, 5)))) + (int(g.integers(1, 4)) if so == 0 else 0)
    la, cc, tens = bay_do(g, vt, cam, mt, n, xa, so == 0 or g.random() < .3)
    if any(np.linalg.norm(m.V.reshape(-1, 3) - cam.C, axis=1).min() < 80 for m in la):
        return None
    p = np.array([.36, .40, .24])
    if LA_BA:
        vat = [TEN[i] for i in g.choice(3, so, replace=g.random() < .10, p=p)] if so else []
    else:                                                        # mỗi loại vật có cơ hội như nhau; tác vụ ít loại thì đôi khi có hai, ba cái cùng loại
        if so > len(TEN) and g.random() < .6:
            so = len(TEN)
        vat = [TEN[i] for i in g.choice(len(TEN), so, replace=so > len(TEN) or g.random() < .10)] if so else []
    S = vat_ly.San(X.loi, vat, cc, ma_sat=g.uniform(.3, .6), dich=X.D) if so else None
    cam_j = int(g.integers(so)) if so and g.random() < .24 else -1
    if cam_j >= 0 and vat[cam_j] not in GOC_BA and not len(X.D.kep[vat[cam_j]]):      # không có chỗ nào kẹp nổi thì không cầm
        cam_j = -1
    cach = {}
    if so:
        S.can = [j for j in range(so) if j != cam_j]
        cach = tha_vat(X, g, cam, S, xa)
        if cach is None:
            return None
        if cam_j >= 0:
            if the_cam(X, g, cam, S, cam_j, xa) is None:
                return None
            cach[cam_j] = "cam"
    the = {j: S.the(j) for j in range(so)}
    vt_ = [X.D.dung(t, vt) for t in vat]
    dich = [[m.dat(*the[j], ma=j + 1) for m in vt_[j]] for j in range(so)]
    diem = {j: X.diem[vat[j]] @ the[j][0].T + the[j][1] for j in range(so)}
    dl = [mau_mat(np.concatenate([m.V for m in la]), 900, g)] if la else []
    tay, ten_tay = [], []
    if cam_j >= 0 and g.random() < .90:
        khac = np.concatenate(dl + [diem[j] for j in range(so) if j != cam_j] + [np.array([[0, 0, -999.0]])])
        r = tay_cam(X, g, vt, cam, vat[cam_j], *the[cam_j], khac)
        if r is None:
            return None
        T, R, t = r
        tay += [m.dat(R, t) for m in T.manh]; ten_tay.append("cam:" + T.ten)
    het = dl + list(diem.values()) + [np.array([[0, 0, -999.0]])]
    che = None
    if so and not tay and g.random() < .15:
        che = int(g.integers(so))
        r = tay_che(X, g, vt, cam, diem[che][int(g.integers(len(diem[che])))], np.concatenate(het))
    elif not tay and g.random() < (.30 if so == 0 else .05):
        q = cho_dat(g, cam, xa)
        r = tay_che(X, g, vt, cam, np.array([*q, g.uniform(3, 60)]), np.concatenate(het))
    else:
        r = None
    if r is not None:
        T, R, t = r
        tay += [m.dat(R, t) for m in T.manh]; ten_tay.append("che:" + T.ten)
    if so and g.random() < .07:
        j = int(g.integers(so))
        if j != cam_j:
            rai = [mau_mat(np.concatenate([m.V for m in dich[i]]), 9000, g) for i in range(so) if i != cam_j]
            rai += [mau_mat(np.concatenate([m.V for m in la]), 20000, g)] if la else []
            tam = rai[[i for i in range(so) if i != cam_j].index(j)]
            tay += phu_len(g, vt, tam[int(g.integers(len(tam)))], rai)
            ten_tay.append("phu")
    # xem nhãn trước khi vẽ vân cho đỡ tốn
    if so:
        X.may.canh(la + sum(dich, []) + tay)
        q = X.may.so_hieu(cam.Kn, cam.R, cam.C, W, H, 2)
        thay = [(q[..., j] >= 2).sum() for j in range(so)]
        if max(thay) < IT_NHAT:
            return None
        if tay and che is not None and thay[che] < IT_NHAT and g.random() < .8:
            return None
        if cam_j >= 0 and thay[cam_j] < 150:
            return None
    return dict(la=la, dich=dich, tay=tay, vat=vat, the=the, cach=cach, cam_j=cam_j, do=tens, ten_tay=ten_tay, xa=xa, S=S, so=so)


def dung(X, tap, k, chup=True):
    """Trả về (ảnh BGR, ảnh số hiệu, thông tin, chất lượng JPEG)."""
    b = TAP[tap]
    hv, hd = b + 2 * k, b + 2 * k + 1                            # hạt vân, hạt đèn: mỗi tập một dải riêng
    for lan in range(60):
        g, vt = np.random.default_rng([7, b, k, lan]), np.random.default_rng([11, hv, lan])
        goc = str(g.choice(["phai", "trai", "tren"], p=[.40, .35, .25])) if lan == 0 else goc
        if lan == 0:
            mt = RIENG[tap] if tap in RIENG and g.random() < .20 else int(g.integers(1, 9))
        cam = Cam(g, goc)
        B = bo_cuc(X, g, vt, cam, mt)
        if B is not None:
            break
    else:
        raise RuntimeError(f"không dựng được cảnh {tap} {k}")
    ls = np.random.default_rng([13, hd])
    kd = chon_den(ls, mt)
    D = den.phong(ls, kd)
    nen, mo_ta = nen_ban(g, vt, cam, mt, B["xa"], max([float(m.V[..., 1].max()) for m in B["tay"]] or [-1e9]))
    X.may.canh(nen + B["la"] + sum(B["dich"], []) + B["tay"])
    ss = X.may.so_hieu(cam.Kn, cam.R, cam.C, W, H, 4)
    so_ = B["so"]
    idm = np.zeros((H, W), np.uint8)
    vat, bo = [], []
    for j in range(so_):
        m = (ss[..., j] >= 8).astype(np.uint8)
        ca = X.may.ca_vat(cam.Kn, cam.R, cam.C, W, H, j + 1)
        thay = int(m.sum())
        ti = min(1.0, thay / max(ca, 1))
        ten = B["vat"][j]
        R, t = B["the"][j]
        G = R @ X.giua[ten] + t
        lun, voi = B["S"].cham(j)
        z = float((X.D.V[ten] @ R.T)[:, 2].min() + t[2])
        r = dict(ma=j + 1, lop=TEN.index(ten), cach=B["cach"][j], thay_px=thay, ca_px=ca, ti_le_thay=round(ti, 3), day=round(z, 2), lun=round(float(lun), 3), cham_voi=sorted(i + 1 for i in voi),
                 xa=round(float(np.linalg.norm(G - cam.C)), 1), R=np.round(R, 5).tolist(), t=np.round(t, 3).tolist())
        if ten == "but":
            a, c3 = goc_doi(cam, G, R[:, 0])
            nghieng = float(np.degrees(np.arcsin(np.clip(abs(R[2, 0]), 0, 1))))
            r.update(doi_ngang=round(a, 1), doi_3d=round(c3, 1), nghieng=round(nghieng, 1), dau_toi=bool((G - cam.C) @ R[:, 0] < 0), mat="nam" if nghieng < 2 else "nghieng")
        else:
            if X.D.dai[ten] is not None:
                a, c3 = goc_doi(cam, G, R @ X.D.dai[ten])
                r.update(doi_ngang=round(a, 1), doi_3d=round(c3, 1))
            M = X.D.mat[ten][:, :3] @ R.T if len(X.D.mat[ten]) else np.array([[0, 0, -1.0]])
            i = int(M[:, 2].argmin())
            ng = float(np.degrees(np.arccos(np.clip(-M[i, 2], -1, 1))))
            r.update(nghieng=round(ng, 1), mat=i if ng < (2.5 if ten == "camera_mount" else 8) else "nghieng")    # hộp cong nên thế nằm yên lệch vài độ so với mặt bao lồi
        P = cac_vong(m) if thay >= IT_NHAT and ti >= TI_IT_NHAT else []
        if not P:
            bo.append(r)
            continue
        idm[m > 0] = j + 1
        ys, xs = np.nonzero(m)
        r.update(da_giac=[np.round(q, 1).ravel().tolist() for q in P], yolo=np.round(noi_vong(P), 2).tolist(), hop=[int(xs.min()), int(ys.min()), int(np.ptp(xs)) + 1, int(np.ptp(ys)) + 1])
        vat.append(r)
    ts = may_anh.thong_so(ls, goc, kd, mo_ta["mat_ban"] == "toi", mo_ta["giay"])
    tin = dict(tap=tap, k=k, lan=lan, goc=goc, moi_truong=mt, den=kd, huong_den=D["huong"], hat_van=hv, hat_den=hd, so_dat=so_, vat=vat, bo=bo, do=B["do"], tay=B["ten_tay"], **mo_ta, xa_ban=round(float(B["xa"]), 0),
               cam=dict(C=np.round(cam.C, 2).tolist(), goc=np.round(cam.goc_do, 2).tolist(), K=np.round(cam.K[[0, 0, 1], [0, 2, 2]], 2).tolist()), may_anh=may_anh.ghi_nho(ts), tam_giac=X.may.so_tam_giac)
    if not chup:
        return None, idm, tin, None
    X.may.den(D["troi"], D["tam"], D["p_troi"])
    lo, net = (ls.uniform(0, .55), ls.uniform(230, 480)) if goc != "tren" else (ls.uniform(0, .6), ls.uniform(360, 620))
    if KY:
        a = X.may.chup(cam.K, cam.R, cam.C, *cam.co, spp=32, sau=4, hat=hd, loc=4, lo=lo, net=net)
    else:                                                        # như game: kỹ ở vật, thô ở nền
        a = X.may.chup_chon(cam.K, cam.R, cam.C, *cam.co, ss.any(2), spp=32, spp_nen=16, sau=4, hat=hd, loc=4, lo=lo, net=net)
    anh = may_anh.chup(a, ts, den.mau_giay(D), ls)
    for r in vat:
        r["mau"] = np.round(anh[idm == r["ma"]].mean(0), 1).tolist()
    return anh, idm, tin, ts["nen2"]
