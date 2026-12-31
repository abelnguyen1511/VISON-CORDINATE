"""Từ chỗ nằm của vật (khop.py) ra cách gắp. Điểm gắp tính sẵn trên khối (tao_gap.py), ở đây chỉ đổi sang chỗ vật đang nằm. Chưa xét vật bên cạnh (trang_thai.py)."""
import math

import numpy as np

from khop import VAT

NGON = 7.0                                      # ngón tròn, đường kính (mm), giống tao_gap.py


def dat_khoi(p, X):
    """Các điểm X của khối (mm, đáy khối ở z = 0) đang ở đâu so với tờ giấy. p có R thì vật được đặt theo đúng vị trí 3D, không thì coi như nằm sát giấy."""
    X = np.asarray(X, float)
    if p.get("R") is None:
        c, k = math.cos(math.radians(p["yaw"])), math.sin(math.radians(p["yaw"]))
        return np.c_[X[:, 0] * c - X[:, 1] * k + p["x"], X[:, 0] * k + X[:, 1] * c + p["y"], X[:, 2]]
    return (X - [0, 0, VAT[p["ten"]]["co"][2] / 2]) @ np.array(p["R"], float).T + [p["x"], p["y"], p["z_tam"]]


def diem_gap(p):
    """Các cách gắp thẳng từ trên xuống bằng kẹp hai ngón. x y: giữa hai ngón; z: đầu ngón cách giấy; goc: hướng hai ngón khép lại (độ);
    rong: bề dày chỗ kẹp; mo: mở kẹp trước khi hạ xuống = rong + 2 x error_mm + 4 (đúng công thức của phần mềm tay máy).
    Vật có vị trí 3D (R, z_tam) thì điểm gắp nằm đúng chỗ đó trên vật, dù vật được kê hay hơi nghiêng: z đã gồm độ cao của vật."""
    if p.get("R") is not None:
        ra, R = [], np.array(p["R"], float)
        for g in VAT[p["ten"]]["gap"]:
            X, a = dat_khoi(p, [[*g["tam"], g["z"]]])[0], math.radians(g["goc"])
            d = R @ [math.cos(a), math.sin(a), 0]
            ra.append(dict(x=float(X[0]), y=float(X[1]), z=float(X[2]), goc=float((math.degrees(math.atan2(d[1], d[0])) + 90) % 180 - 90), rong=g["rong"], mo=g["rong"] + 2 * p["error_mm"] + 4))
        return ra
    ra, c, k = [], math.cos(math.radians(p["yaw"])), math.sin(math.radians(p["yaw"]))
    for g in VAT[p["ten"]]["gap"]:
        u, v = g["tam"]
        ra.append(dict(x=p["x"] + u * c - v * k, y=p["y"] + u * k + v * c, z=g["z"], goc=float((g["goc"] + p["yaw"] + 90) % 180 - 90), rong=g["rong"], mo=g["rong"] + 2 * p["error_mm"] + 4))
    return ra


def hinh_kep(g):
    """Kẹp lúc đã mở, để vẽ (mm): [giữa hai ngón, tâm ngón 1, tâm ngón 2, 16 điểm vành ngón 1, 16 điểm vành ngón 2]. Hai mặt trong cách nhau đúng bằng mo."""
    a, t = np.radians(g["goc"]), np.arange(16) * np.pi / 8
    u, c = np.array([np.cos(a), np.sin(a), 0]), np.array([g["x"], g["y"], g["z"]])
    n = [c + s * u * (g["mo"] + NGON) / 2 for s in (1, -1)]
    vanh = np.c_[np.cos(t), np.sin(t), 0 * t] * NGON / 2
    return np.vstack([c, n, n[0] + vanh, n[1] + vanh])
