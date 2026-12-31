"""CẢNH MÔ PHỎNG LÝ TƯỞNG: nền lưới phẳng và một bức tường lưới dựng thẳng đứng, phủ kín tầm nhìn; hai camera nhìn hai góc, đèn trần dịu.

Chỉ thư mục này biết sự thật: camera thật sự đứng đâu, vật thật sự nằm đâu. Hệ thống đo chạy trong hộp kín, không mở được thư mục này (xem ../kiem_tra/hop.py).

Hệ trục (mm): x sang phải, y đi về phía tường, z lên. Mọi bội số của 10 là một đường kẻ. Chân tường nằm đúng trên đường kẻ y = 150, nên lưới nền chạy liền lên lưới tường.
Đường kẻ đậm là x = 0: lưới phủ kín thì ô nào cũng giống ô nào, phải có một dấu mốc như vậy mới biết đâu là gốc.
"""
import json
from pathlib import Path

import numpy as np

import hinh as h
from ve import vat_lieu

O = Path(__file__).resolve().parent
CAM = ("ngang", "tren")
DIEM = 20                                                         # vân ô lưới: 20 điểm mỗi mm


def doc():
    return json.loads((O / "canh.json").read_text())


def lin(c):
    """sRGB 0..1 -> tuyến tính."""
    c = np.asarray(c, float)
    return np.where(c <= .04045, c / 12.92, ((np.maximum(c, 0) + .055) / 1.055) ** 2.4)


def srgb(c):
    c = np.clip(c, 0, None)
    return np.where(c <= .0031308, 12.92 * c, 1.055 * np.maximum(c, 1e-9) ** (1 / 2.4) - .055)


# ---------- camera ----------
def huong_cam(huong, ngang_len, nghieng=0.):
    """Ma trận camera (hàng: phải, xuống, tới) khi nhìn về phương `huong` độ (0: +x, 90: +y), ngước `ngang_len` độ, xoay quanh trục nhìn `nghieng` độ."""
    a, e, r = np.radians([huong, ngang_len, nghieng])
    z = np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
    x = np.cross(z, [0, 0, 1.]); x /= np.linalg.norm(x); y = np.cross(z, x)
    return np.stack([np.cos(r) * x + np.sin(r) * y, np.cos(r) * y - np.sin(r) * x, z])


def quay_nho(v):
    """Ma trận quay theo véctơ góc nhỏ v (radian)."""
    t = float(np.linalg.norm(v))
    if t < 1e-12:
        return np.eye(3)
    k = np.asarray(v) / t; K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(t) * K + (1 - np.cos(t)) * K @ K


def may_anh(c, ten, g):
    """Camera thật sự của lần nướng này: chỗ đứng trong canh.json cộng một chút lệch ngẫu nhiên, như tay người lắp và ống kính thật. Độ lệch không báo cho ai."""
    k, l = c["cam"][ten], c["lech"]
    f = k["K"][0] * (1 + g.normal(0, l["tieu_cu"]))
    return dict(ten=ten, co=k["co"], fps=k["fps"], dang=k["dang"],
                K=[f, f, *(np.array(k["K"][2:]) + g.normal(0, l["tam_anh"], 2)).tolist()], D=list(k["D"]),
                R=(quay_nho(np.radians(g.normal(0, l["goc"], 3))) @ huong_cam(k["huong"], k["ngang_len"], k["nghieng"])).tolist(),
                C=(np.array(k["C"], float) + g.normal(0, l["cho"], 3)).tolist(), nhoe=k["nhoe"], goc=k["toi_goc"], sang=k["sang"], nhieu=k["nhieu"])


# ---------- nền lưới và tường lưới ----------
def van_o(o, net, dam, giay, muc):
    """Vân sRGB của một ô o x o mm, chữ thập nét kẻ ở giữa ô. Lát ô này cạnh nhau thì thành lưới dài bao nhiêu cũng được. dam: bề rộng nét đứng."""
    n = int(round(o * DIEM)); q = np.abs((np.arange(n) + .5) / DIEM - o / 2)
    phu = lambda b: np.clip((b / 2 - q) * DIEM + .5, 0, 1)        # mỗi điểm bị nét kẻ phủ bao nhiêu phần
    k = np.maximum(phu(dam)[None], phu(net)[:, None])[..., None]
    return np.clip(srgb(np.asarray(giay) * (1 - k) + np.asarray(muc) * k) * 255 + .5, 0, 255).astype(np.uint8)


def mat_luoi(a0, a1, b0, b1, o, vl, cho, n):
    """Mảng phẳng chữ nhật, a và b là hai toạ độ trên mặt; mọi bội số của o đều là một đường kẻ. cho(a, b): chỗ trong không gian, n: pháp tuyến."""
    Q = np.array([[a0, b0], [a1, b0], [a1, b1], [a0, b1]], float); V = np.array([cho(*q) for q in Q], float)
    U = np.c_[Q[:, 0], -Q[:, 1]] / o + .5; F = np.array([[0, 1, 2], [0, 2, 3]])
    if np.cross(V[1] - V[0], V[2] - V[0]) @ n < 0: F = F[:, ::-1]
    return h.Manh(V[F], np.broadcast_to(np.float32(n), (2, 3, 3)).copy(), U[F], vl)


def nen_canh(c):
    """Những thứ đứng yên: nền và tường, lưới liền một mạch từ nền lên tường. ma = 1: mặt nhận bóng nằm ngang, ma = 2: mặt nhận bóng thẳng đứng."""
    o, n, t, m = c["o"], c["nen"], c["tuong"], c["mau"]; y0 = t["y"]; ra = []
    if y0 % o or t["z"][0] or n["y"][1] != y0: raise ValueError("chân tường phải nằm đúng trên một đường kẻ của nền")
    giay = lambda dam: vat_lieu((1, 1, 1), nham=.75, bong=.35, van=(van_o(o, c["net"], dam, m["giay"], m["net"]), True)); thuong, giua = giay(c["net"]), giay(c["net_dam"])
    for vl, tu, den in ((thuong, None, -o / 2), (giua, -o / 2, o / 2), (thuong, o / 2, None)):       # dải giữa mang nét đậm x = 0
        for q, b, cho, phap, ma in ((n["x"], n["y"], lambda x, y: (x, y, 0), (0, 0, 1), 1), (t["x"], t["z"], lambda x, z: (x, y0, z), (0, -1, 0), 2)):
            g = mat_luoi(q[0] if tu is None else tu, q[1] if den is None else den, *b, o, vl, cho, phap); g.ma = ma; ra.append(g)
    return ra + [mat_luoi(*t["x"], *t["z"], o, vat_lieu(m["giay"], nham=.75, bong=.35), lambda x, z: (x, y0 + .3, z), (0, 1, 0))]


# ---------- ánh sáng ----------
def phong_sang(W=256, H=128, ss=4):
    """Một căn phòng sáng sủa có bốn tấm đèn trần, vẽ thành bản đồ trời (hàng 0: thẳng đứng lên trên). Độ sáng chuẩn hoá: giấy trắng nằm ngang có độ chói 1."""
    x, y = np.meshgrid((np.arange(W * ss) + .5) / (W * ss), (np.arange(H * ss) + .5) / (H * ss)); a, t = (x - .5) * 2 * np.pi, y * np.pi
    D = np.stack([np.sin(t) * np.cos(a), np.sin(t) * np.sin(a), np.cos(t)], -1)
    with np.errstate(divide="ignore"):
        L = np.stack([2200 / np.maximum(np.abs(D[..., 0]), 1e-9), 2400 / np.maximum(np.abs(D[..., 1]), 1e-9), np.where(D[..., 2] > 0, 1700., 750.) / np.maximum(np.abs(D[..., 2]), 1e-9)], -1)
    k = L.argmin(-1); P = D * L.min(-1)[..., None]
    E = np.where(k == 2, np.where(D[..., 2] > 0, .75, .25), .5)[..., None] * np.array([1.02, 1., .97])
    E = E * (1 - .25 * np.clip(-P[..., 2:] / 750, 0, 1) * (k != 2)[..., None])
    den = np.zeros(E.shape)
    for cx in (-900, 900):
        for cy in (-800, 700):
            den[(k == 2) & (D[..., 2] > 0) & (np.abs(P[..., 0] - cx) < 300) & (np.abs(P[..., 1] - cy) < 300)] = [1., 1., 1.02]
    thu = lambda q: q.reshape(H, ss, W, ss, 3).mean((1, 3)); E, den = thu(E), thu(den)
    return (.5 * E / roi_ngang(E)[1] + .5 * den / roi_ngang(den)[1]).astype(np.float32)


def roi_ngang(E):
    """Độ chói của giấy trắng nằm ngang dưới bản đồ trời E, từng màu."""
    H, W = E.shape[:2]; t = (np.arange(H) + .5) / H * np.pi; w = np.sin(t) * np.clip(np.cos(t), 0, None) * (np.pi / H) * (2 * np.pi / W)
    return (E * w[:, None, None]).sum((0, 1)) / np.pi
