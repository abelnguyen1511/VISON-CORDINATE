#!/usr/bin/env python3
"""Vật nào nằm đâu, gắp ở đâu. Đọc viền từ chương trình khoanh viền (NGUON) và hình camera trên (USB), khớp khối. Chỉ đọc, không mở camera. Chạy bên trong máy (cổng CONG),
người xem và tay máy đọc qua trang.py.

  /khoi        trang soi: khối vẽ chồng lên hình hai camera
  /ve.json     như trên, thêm hình dạng khối để vẽ
  /gap         chỉ điểm gắp, tự đẩy ra ngay khi có số mới
  /khoi.json   vị trí các vật (mm, gốc giữa tờ giấy, X sang phải, Y ra xa, Z lên), kèm gap: các cách gắp, chỗ không vướng vật bên cạnh đứng đầu
               gap: x y giữa hai ngón, z đầu ngón cách giấy, goc hướng hai ngón khép (độ, từ trục X, ngược chiều kim đồng hồ), rong bề dày chỗ kẹp, mo độ mở kẹp, vuong vật bị vướng
               trang_thai, gap_duoc, ma, ly_do: vật đang thế nào, gắp được chưa, vì sao chưa (trang_thai.py). tuoi_ms: số này cũ chừng bao lâu, tính từ lúc camera chụp
"""
import collections
import functools
import itertools
import json
import os
import sys
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.dont_write_bytecode = True
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")      # phép tính nhỏ, chia ra nhiều luồng chỉ tốn CPU. Phải đặt trước khi nạp numpy
O = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [O]
import cv2
import numpy as np

import doc_than
import duong
import khop as kh
from diem_gap import dat_khoi, hinh_kep
from trang_thai import TEN, TrangThai
import to_luoi

cv2.setNumThreads(1)
NGUON = os.environ.get("NGUON", "http://127.0.0.1:8191")
USB = os.environ.get("USB", "http://127.0.0.1:8091/usb.json")      # chỗ đứng của camera USB (nhìn từ trên), để vẽ khối lên hình đó
DUNG = [int(i) for i in os.environ.get("CAM_KHOP", "0").split(",")]      # camera ngang nào của vien
CONG = int(os.environ.get("CONG", 8192))
K = {int(k): np.array(v["K"], float) for k, v in duong.doc(duong.HAI_CAM)["cam"].items()}
MAU = dict(hop_tai_nghe=(20, 120, 255), camera_mount=(210, 120, 20), but=(60, 160, 40))


def cac_mat(m):
    """Các mặt của một mảnh lồi, mỗi mặt là số thứ tự đỉnh, đi ngược chiều kim đồng hồ khi nhìn từ ngoài vào."""
    ra = {}
    for a, b, c in itertools.permutations(range(len(m)), 3):
        n = np.cross(m[b] - m[a], m[c] - m[a])
        if a > b or a > c or np.linalg.norm(n) < 1e-6:
            continue
        n = n / np.linalg.norm(n)
        d = (m - m[a]) @ n
        if d.max() > .05:
            continue
        i = np.nonzero(d > -.05)[0]
        g = m[i].mean(0)
        u = (m[i[0]] - g) / np.linalg.norm(m[i[0]] - g)
        ra[tuple(i)] = i[np.argsort(np.arctan2((m[i] - g) @ np.cross(n, u), (m[i] - g) @ u))].tolist()
    return list(ra.values())


MAT = {k: [cac_mat(m) for m in v] for k, v in kh.MANH.items()}
CU = 1.0                                    # số liệu cũ quá chừng này giây thì không dùng
KHOA = threading.Lock()
RA = dict(hop_le=False, ly_do="đang mở", luc=0.0, vat=[])
TREN = dict(cam=None)                       # chỗ đứng của camera trên
CANH = {}                                   # camera i đang đứng ở đâu so với tờ giấy
MOI = threading.Condition()                 # báo cho người đang nghe /gap là có số mới
DEM = collections.deque(maxlen=120)         # (lúc xong, số ms từ lúc hỏi viền tới lúc có điểm gắp) của các lần khớp gần nhất


VONG = collections.deque(maxlen=200)        # lúc xong của các vòng gần nhất, để tính số lần tính mỗi giây
HINH = dict(luc=[])                         # lúc tới của các hình camera trên gần nhất, đếm theo người xem mở sau cùng


def lay(d):
    with urllib.request.urlopen(NGUON + d, timeout=4) as r:
        return r.read()


class Cam:
    """Một camera: tờ giấy nằm đâu, và mỗi viền đang là vật nào. Hai việc nặng (đọc tờ giấy, nhận vật mới) chạy ở luồng riêng, vật đang bám không phải chờ."""

    def __init__(s, i, k):
        s.i, s.k, s.tu_the, s.hi, s.can, s.nho = i, k, None, None, None, {}
        s.hoi, s.dap = {}, {}               # viền chờ nhận tên, và kết quả
        s.vien = {}                         # số viền: (các điểm, hàm tính tâm viền rọi xuống giấy)
        s.toi, s.toi_luc = None, 0.0        # camera đã đưa tới khung thứ mấy, từ lúc nào
        for f in (s.luong_nhan,) if to_luoi.CHUAN else (s.luong_giay, s.luong_nhan):
            threading.Thread(target=f, daemon=True).start()

    def nhin_giay(s, hi):
        """Chỗ đứng của camera so với tờ giấy, hoặc None khi tờ giấy vừa bị xê dịch mà chưa đọc lại xong."""
        if to_luoi.CHUAN:                       # lưới chuẩn: can_chinh.py đã đo bằng cả nền lẫn tường, chỉ cần vien vẫn thấy tờ nền ở đúng chỗ đó
            try:
                l = os.path.getmtime(duong.HIEU_CHINH)
                if s.can is None or s.can[0] != l:
                    c = duong.doc(duong.HIEU_CHINH)
                    s.can, s.hi, s.tu_the = (l, None), np.array(c["hi"], float), {k: np.array(c["ngang"][k], float) for k in "KRt"}
            except OSError:
                return None
            g = [q[:, :2] / q[:, 2:] for q in (np.array([[4, 4, 1], [15, 4, 1], [4, 15, 1], [15, 15, 1], [9.5, 22, 1]], float) @ np.linalg.inv(h).T for h in (hi, s.hi))]
            return s.tu_the if np.abs(g[0] - g[1]).max() <= 1.5 else None      # pixel, so ở các giao điểm trên tờ nền
        g = np.array([[300, 500, 1], [800, 500, 1], [1300, 500, 1], [800, 900, 1]], float) @ hi.T
        g = g[:, :2] / g[:, 2:]
        s.can = hi, g
        return s.tu_the if s.hi is not None and np.abs(g - s.hi).max() <= .1 else None

    def luong_giay(s):
        luc = 0
        while True:
            c = s.can
            if c is None or (s.hi is not None and np.abs(c[1] - s.hi).max() <= .1 and time.time() - luc < 5):
                time.sleep(.02)
                continue
            try:
                a = cv2.imdecode(np.frombuffer(lay("/anh%d.jpg" % s.i), np.uint8), 0)
                r = to_luoi.theo(a, np.linalg.inv(c[0]))
                t = to_luoi.tu_the(r[0], s.k) if r else None
            except Exception as e:
                print("lỗi đọc giấy:", type(e).__name__, e, flush=True)
                t = None
            if t and t[2] < 2:
                s.tu_the, s.hi = dict(K=s.k, R=t[0], t=t[1]), c[1]
            luc = time.time()
            time.sleep(.05)

    def luong_nhan(s):
        while True:
            so = next(iter(list(s.hoi)), None)      # chép ra trước: luồng kia có thể thêm viền đúng lúc đang đọc
            if so is None:
                time.sleep(.004)
                continue
            q, cam, ten = s.hoi[so]
            try:
                s.dap[so] = kh.khop(ten, [q], [cam]) if ten in kh.VAT else kh.nhan_ten([q], [cam])      # vien đã biết tên (YOLO) thì khỏi thử cả ba khối
            except Exception as e:
                print("lỗi nhận vật:", type(e).__name__, e, flush=True)
                s.dap[so] = None
            s.hoi.pop(so, None)


def tren_ban(q, cam, cao):
    """Tâm viền rọi xuống mặt phẳng cao chừng đó (mm)."""
    tia, o = np.linalg.solve(cam["K"], np.r_[q.mean(0), 1]) @ cam["R"], -cam["R"].T @ np.ravel(cam["t"])
    return (o + tia * (cao - o[2]) / tia[2])[:2]


def rai_ban(q, cam, cao):
    """Từng điểm của viền rọi xuống mặt phẳng cao chừng đó (mm)."""
    tia, o = np.linalg.solve(cam["K"], np.c_[q, np.ones(len(q))].T).T @ cam["R"], -cam["R"].T @ np.ravel(cam["t"])
    return (o + tia * ((cao - o[2]) / tia[:, 2])[:, None])[:, :2]


def on_dinh(L):
    """Vật nằm yên: lấy số giữa của vài lần gần nhất cho đỡ rung. Chỉ gom các lần sát nhau, để vật dời chậm không bị kéo trễ lại."""
    p = L[-1]
    L[:] = [q for q in L if np.hypot(q["x"] - p["x"], q["y"] - p["y"]) < .6 and abs((q["yaw"] - p["yaw"] + 180) % 360 - 180) < 1.5][-9:]
    g = [(q["yaw"] - p["yaw"] + 180) % 360 - 180 for q in L]
    return dict(p, x=float(np.median([q["x"] for q in L])), y=float(np.median([q["y"] for q in L])), yaw=float((p["yaw"] + np.median(g) + 180) % 360 - 180))


def mot_camera(s, j, cam):
    """Mỗi viền thành một vật, hoặc bỏ qua. Viền đã biết là vật gì thì bám theo ngay, viền lạ thì gửi sang luồng nhận vật. Trả về (các vật, có gì mới không)."""
    ra, doi_gi, con, la = [], False, {v["so"] for v in j["vat"]}, {}
    s.vien = {}
    if set(s.nho) - con:
        s.nho, doi_gi = {k: v for k, v in s.nho.items() if k in con}, True
    for v in j["vat"]:
        q = np.array(v["v"], float).reshape(-1, 2)
        if len(q) < 8:
            continue
        s.vien[v["so"]] = q, functools.partial(tren_ban, q, cam, 5)        # chỉ tính khi cần, lúc vật bị khuất
        dau = np.r_[q.mean(0), q.min(0), q.max(0)]
        n = s.nho.setdefault(v["so"], dict(dau=None, L=[], luc=0.0, tam=None))
        if v["so"] in s.dap:                # luồng nhận vật vừa trả lời: khớp lại theo viền lúc này
            p = s.dap.pop(v["so"])
            if p and not n["L"]:
                n.update(L=[p], dau=dau + 9, tam=None)
        if n["L"] and np.abs(dau - n["dau"]).max() > 1:
            p, h = n["L"][-1], kh.CAO[n["L"][-1]["ten"]] / 2
            tam = tren_ban(q, cam, h)
            if n["tam"] is not None:        # vật đã đi chừng nào thì đoán khối đi chừng đó, rồi mới khớp
                p = dict(p, x=p["x"] + tam[0] - n["tam"][0], y=p["y"] + tam[1] - n["tam"][1])
            p, doi_gi = kh.khop(p["ten"], [q], [cam], p), True
            n["L"] = n["L"] + [p] if p else []
            n.update(dau=dau, tam=tam, luc=0.0 if not p else time.time())
        if not n["L"] and v["so"] not in s.hoi and (n["dau"] is None or np.abs(dau - n["dau"]).max() > (1.5 if time.time() - n["luc"] > .25 else 6) or time.time() - n["luc"] > 5):
            n.update(dau=dau, luc=time.time())
            s.hoi[v["so"]] = q, cam, v.get("ten")
        if not n["L"]:                      # chưa biết là gì, mà thon dài: có thể là bút bị khoanh hụt hay khoanh thừa
            if n.get("hop") is None or np.abs(dau - n["hop"][0]).max() > .5:
                n["hop"] = dau, cv2.minAreaRect(rai_ban(q, cam, 5).astype(np.float32))
            c = n["hop"][1]
            if max(c[1]) > 45 and min(c[1]) < 45:
                la[v["so"]] = dict(tam=c[0], dau=dau)
        if n["L"]:
            ra.append(dict(on_dinh(n["L"]), so=v["so"], che=bool(v["che"]), vien=q))
    LA[s.i] = la
    return ra, doi_gi


def cung_vat(r, p):
    """Hai camera có đang nhìn cùng một vật không: lệch dọc thân thì cho rộng (bút hay bị khoanh thiếu đầu), lệch ngang và lệch góc thì không."""
    g, dx, dy = np.radians(r["yaw"]), p["x"] - r["x"], p["y"] - r["y"]
    doc, ngang = abs(dx * np.cos(g) + dy * np.sin(g)), abs(dy * np.cos(g) - dx * np.sin(g))
    lech = abs((p["yaw"] - r["yaw"] + 90) % 180 - 90)
    return r["ten"] == p["ten"] and ngang < 6 and doc < 5 + r["error_doc_mm"] + p["error_doc_mm"] and lech < 5 + r["error_deg"]


def gop(T):
    """Cùng một vật thấy ở hai camera thì khớp chung cả hai viền. Hai viền không khớp chung được thì tin viền trọn vẹn hơn."""
    ra = []
    for i, (cam, L) in T.items():
        for p in L:
            r = next((r for r in ra if i not in r["camera"] and cung_vat(r, p)), None)
            if r is None:
                ra.append(dict(p, camera=[i], _c=cam))
                continue
            hon = max((r, p), key=lambda v: v["trung"])
            c = kh.khop(p["ten"], [r["vien"], p["vien"]], [r["_c"], cam], hon)
            che = r["che"] and p["che"]
            r.update(dict(c, error_deg=min(3, c["error_deg"])) if c else hon, camera=r["camera"] + [i], che=che)
    return [{k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.items() if k not in ("vien", "_c")} for r in ra]


def bo_trung(V):
    """Một vật có khi bị khoanh thành hai viền, ra hai khối chồng lên nhau: giữ khối khớp hơn."""
    ra = []
    for v in sorted(V, key=lambda v: -v["trung"]):
        if not any(r["ten"] == v["ten"] and np.hypot(r["x"] - v["x"], r["y"] - v["y"]) < 15 for r in ra):
            ra.append(v)
    return sorted(ra, key=lambda v: v["so"])


DOC = {}                                    # viền số mấy: bút đó đang lệch dọc thân bao nhiêu, có ngược đầu không (luong_doc đo trên hình camera trên)


LA = {}                                     # camera i: những viền thon dài chưa biết là vật gì
TIM = {}                                    # (camera, viền số mấy): bút tìm thấy trên hình camera trên ở chỗ viền đó


def them_but():
    """Bút nằm yên mà viền của camera ngang hụt hay thừa quá nên khối không khớp được: lấy chỗ nằm từ camera trên (luong_doc tìm)."""
    ra, n, co = [], time.time(), {(i, so): v for i, la in list(LA.items()) for so, v in la.items()}
    for k in set(TIM) - set(co):
        TIM.pop(k, None)
    for k, v in co.items():
        t = TIM.setdefault(k, dict(dau=v["dau"], yen=n, lan=0, thu=0.0, hut=0, kq=None))
        if np.abs(v["dau"] - t["dau"]).max() > 2:
            t.update(dau=v["dau"], yen=n, lan=0, hut=0, kq=None)
        t["tam"] = v["tam"]
        if t["kq"]:
            p, c = t["kq"], kh.VAT["but"]
            ra.append(dict(ten="but", x=round(p["x"], 2), y=round(p["y"], 2), yaw=round(p["yaw"], 2), length=c["co"][0], width=c["co"][1], height=c["co"][2], z=0.0, error_mm=c["sai"], error_doc_mm=round(p["sai_doc"], 1),
                           error_deg=c["sai_goc"], lech=0.0, trung=round(1 - p["lech"], 2), so=k[1], che=False, camera=[k[0]], doc_tren=True, nguon="camera trên"))
    return ra


def tim_but(n, u):
    """Một lượt tìm bút trên hình camera trên cho các viền lạ đang nằm yên. Vừa yên thì thử ngay vài lần, sau đó 4 giây một lần."""
    L = [t for t in list(TIM.values()) if n - t["yen"] > .35 and n - t["thu"] > (.4 if t["lan"] < 3 else 4)]
    if not L or not u:
        return
    a = hinh_tren()
    for t in L:
        yen = t["yen"]
        p = doc_than.tim(a, u, "but", *t["tam"])
        t.update(thu=time.time(), lan=t["lan"] + 1)
        if yen != t["yen"]:
            continue
        cu = t["kq"]
        if p is None:
            t["hut"] += 1
            if t["hut"] > 1:                # một lần hụt có thể do tay che ngang
                t["kq"] = None
        elif np.hypot(p["x"] - t["tam"][0], p["y"] - t["tam"][1]) < 45:
            t["hut"] = 0
            if not cu or np.hypot(p["x"] - cu["x"], p["y"] - cu["y"]) > 1.5 or p["sai_doc"] < cu["sai_doc"] - 1:
                t["kq"] = p


def hinh_tren():
    with urllib.request.urlopen(USB.replace("usb.json", "usb.jpg"), timeout=4) as r:
        return cv2.imdecode(np.frombuffer(r.read(), np.uint8), 1)


def sua_doc(V):
    """Sửa chỗ trượt dọc và chiều đầu đuôi của bút theo lần đo gần nhất trên hình camera trên. Lúc bút đang dời thì viền dời theo cả khối nên số đo cũ vẫn dùng được."""
    n = time.time()
    for so in set(DOC) - {v["so"] for v in V if v["ten"] in doc_than.DOAN and not v.get("nguon")}:
        DOC.pop(so, None)
    for i, v in enumerate(V):
        if v["ten"] not in doc_than.DOAN or v.get("nguon"):
            continue
        d, cho = DOC.get(v["so"]), (v["x"], v["y"], v["yaw"])
        if d is None or abs((v["yaw"] - d["cho"][2] + 180) % 360 - 180) > 90:      # vật mới, hoặc vừa được nhận lại theo chiều ngược: đo lại từ đầu
            d = DOC[v["so"]] = dict(cho=cho, yen=n, do=0.0, ra=None, cu=None)
        if np.hypot(cho[0] - d["cho"][0], cho[1] - d["cho"][1]) > .5 or abs((cho[2] - d["cho"][2] + 180) % 360 - 180) > 1:
            d.update(cho=cho, yen=n)
        if d["ra"]:
            V[i] = doc_than.dat(v, *d["ra"])
            V[i].update({k: round(V[i][k], 2) for k in ("x", "y", "yaw")}, doc_tren=d["do"] > d["yen"])
            if d["do"] > d["yen"]:          # số đo của đúng chỗ đang nằm
                V[i]["error_doc_mm"] = 3.0
    return V


def luong_doc():
    """Bút vừa nằm yên thì đo trên hình camera trên, hai lần liền giống nhau mới nhận. Nằm yên lâu thì 5 giây xem lại một lần."""
    while True:
        time.sleep(.05)
        n, u = time.time(), TREN["cam"]
        L = [(so, d) for so, d in list(DOC.items()) if n - d["yen"] > .25 and (d["do"] < d["yen"] or n - d["do"] > 5) and n - d.get("thu", 0) > .1]
        try:
            tim_but(n, u)
            if not L:
                continue
            a = hinh_tren()
            for so, d in L:
                d["thu"], yen, c = time.time(), d["yen"], d["cho"]
                k = doc_than.chinh(a, u, dict(ten="but", x=c[0], y=c[1], yaw=c[2]), d["ra"] and d["ra"][1]) if u else None
                cu, d["cu"] = d["cu"], k and (k, c)
                if yen != d["yen"] or not k or not cu or cu[1] != c or cu[0][1] != k[1] or abs(cu[0][0] - k[0]) > 1.5:
                    if n - d["do"] > 5 and d["do"] > yen:       # đang xem lại mà bị che: giữ số cũ, lát nữa xem tiếp
                        d["thu"] = time.time() + .4
                    continue
                if not d["ra"] or d["do"] < yen or d["ra"][1] != k[1] or abs(d["ra"][0] - k[0]) > 1:
                    d["ra"] = (k[0] + cu[0][0]) / 2, k[1]
                d["do"] = time.time()
        except Exception as e:
            print("lỗi đo dọc thân:", type(e).__name__, e, flush=True)
            time.sleep(2)


BA = dict(luc=0.0, vat=[], ly_do="đang mở", ms=None, kiem=None)      # vị trí 3D, luong_3d ghi
BA_NHIP = collections.deque(maxlen=60)


def luong_3d():
    """x, y, z và độ nghiêng của từng vật, đo bằng cả hai camera. ba_chieu.py chạy ở tiến trình riêng để không giành máy với phần bám viền."""
    import subprocess

    while True:
        try:
            p = subprocess.Popen([sys.executable, "-B", "-W", "ignore", os.path.join(O, "ba_chieu.py"), NGUON, USB, ",".join(map(str, DUNG))], stdout=subprocess.PIPE, stdin=subprocess.DEVNULL, preexec_fn=lambda: __import__("ctypes").CDLL("libc.so.6").prctl(1, 15))      # chương trình này tắt thì nó tắt theo
            for d in p.stdout:
                r = json.loads(d)
                if r["luc"]:
                    BA_NHIP.append(r["luc"])
                BA.update(r)
                with MOI:
                    MOI.notify_all()
            BA.update(luc=0.0, vat=[], ly_do="phần đo 3D bị tắt (mã %s), đang mở lại" % p.wait())
        except Exception as e:
            BA.update(luc=0.0, vat=[], ly_do="phần đo 3D lỗi: %s" % e)
        print(BA["ly_do"], flush=True)
        time.sleep(3)


def ba_chieu_gon():
    n = time.time()
    if not BA["luc"] or n - BA["luc"] > 1.5:
        return dict(vat=[], ly_do=BA["ly_do"] or "số liệu đã cũ")
    V = [dict(v, nhan=TEN.get(v["ten"], v["ten"])) for v in BA["vat"]]
    return dict(vat=V, ly_do=BA["ly_do"], ms=BA["ms"], kiem=BA["kiem"], tuong=BA["tuong"], nhip=sum(n - l < 1 for l in list(BA_NHIP)), tuoi_ms=round((n - BA["luc"]) * 1e3))


GAP_3D = ("camera_mount", "but", "hop_tai_nghe") if to_luoi.CHUAN else ("camera_mount", "but")      # những vật mà điểm gắp theo vị trí 3D; vật khác tính như nằm sát bàn. Tờ kẻ tay: bút và hộp chưa kiểm bằng 3D nên giữ cách cũ


BUT_CAO = 4.85                                  # trục bút cao hơn mặt tựa chừng này mm (khoi_6.json)


def theo_3d(V, vien, n):
    """Thay chỗ nằm của các vật trong GAP_3D bằng vị trí 3D (có độ cao và độ nghiêng). Chưa đo được 3D thì giữ chỗ cũ để vẽ, nhưng ghi lý do để không ai gắp theo số đó."""
    ra = [v for v in V if v["ten"] not in GAP_3D]
    if n - BA["luc"] > .8:
        chung = "chưa đo được độ cao: " + (BA["ly_do"] or "phần 3D đứng lại")
    else:
        chung = BA["ly_do"] and "chưa đo được độ cao: " + BA["ly_do"]
    for i, ten in enumerate(GAP_3D):
        cu, q = next((v for v in V if v["ten"] == ten), None), next((v for v in BA["vat"] if v["ten"] == ten), None)
        ly = chung or (None if q else "chưa đo được độ cao: camera 3D chưa thấy vật") or (not q["chac"] and "chưa đo được độ cao: " + q["ly_do"]) or (not q["yen"] and "đang đo độ cao")
        if ly:
            if cu:
                ra.append(dict(cu, cho_3d=ly))
            continue
        c, R = kh.VAT[ten], np.array(q["R"], float)
        so = cu["so"] if cu else next((k for k, t in vien.items() if t == ten), 900 + i)      # vật kê cao thì bộ khớp cũ có khi không nhận ra, chỉ 3D thấy
        ra.append(dict(ten=ten, x=round(q["t"][0], 2), y=round(q["t"][1], 2), yaw=q["yaw"], length=c["co"][0], width=c["co"][1], height=c["co"][2], z=round(q["t"][2] - (BUT_CAO if ten == "but" else c["co"][2] / 2), 1), z_tam=q["t"][2], R=q["R"], cach_ban=q["do_ho"], nam=q["nam"],
                       nghieng=round(float(np.degrees(np.arcsin(np.clip(abs(R[2, 0]), 0, 1)) if ten == "but" else np.arccos(np.clip(R[2, 2], -1, 1)))), 1), error_mm=c["sai"] if q.get("ro", True) else max(3.0, c["sai"]), error_doc_mm=min(c["sai_doc"], 3.0 if q.get("chieu") or ten != "but" else 4.5), doc_tren=True, error_deg=c["sai_goc"], lech=0.0, trung=1.0, so=so, che=False, camera=[DUNG[0], 2], nguon="3D"))
    return ra


def hinh_3d():
    """Hình dạng các khối cho trang vẽ 3D: đỉnh (mm, gốc ở tâm hộp bao) và các tam giác, đã thưa bớt."""
    import ba_chieu as bc
    from scipy.spatial import ConvexHull

    ra, h = {}, bc.huong_deu(90, 1)[:, :, 2]
    for k, L in bc.KHOI.items():
        ra[k] = []
        for m in L:
            m = m[np.unique((m @ h.T).argmax(0))]
            c = ConvexHull(m)
            f = [[int(i) for i in (s if np.cross(m[s[1]] - m[s[0]], m[s[2]] - m[s[0]]) @ e[:3] > 0 else s[::-1])] for s, e in zip(c.simplices, c.equations)]
            ra[k].append(dict(dinh=m.round(2).tolist(), mat=f))
    return ra


def vong():
    C, loi, dong, truoc, TT = {}, None, 0.0, None, TrangThai()
    while True:
        t = time.time()
        try:
            j, T, ly, doi = json.loads(lay("/vien.json")), {}, [], False
            for i, c in enumerate(j["cam"]):
                if i not in DUNG:
                    continue
                so = c.get("so", 1 - i)
                if c.get("loi") or not c.get("hi") or so not in K:
                    ly.append("camera %d: %s" % (i, c.get("loi") or "không thấy tờ giấy"))
                    continue
                s = C.get(i) or C.setdefault(i, Cam(i, K[so]))
                if c.get("toi") != s.toi:
                    s.toi, s.toi_luc = c.get("toi"), t
                elif s.toi is not None and t - s.toi_luc > .5:
                    ly.append("camera %d: hình đứng lại" % i)
                    continue
                cam = s.nhin_giay(np.array(c["hi"], float).reshape(3, 3))
                if cam is None:
                    ly.append("camera %d: đang đọc tờ giấy" % i)
                    continue
                L, d = mot_camera(s, c, cam)
                T[i], doi = (cam, L), doi or d
            V = []
            if T:
                V = bo_trung(sua_doc(bo_trung(gop(T))) + them_but())
                if GAP_3D:
                    V = theo_3d(V, {v["so"]: v.get("ten") for i in T for v in j["cam"][i]["vat"]}, time.time())
                V = TT.cap(V, {so: v for i in reversed(T) for so, v in C[i].vien.items()}, time.time())
            else:                               # chưa biết camera đứng đâu so với tờ giấy thì không có số nào dùng được
                TT.ngung(t)
            n = time.time()
            VONG.append(n)
            if doi:
                dong = n
                DEM.append((n, (n - t) * 1e3))
            with KHOA:
                RA.clear()
                RA.update(hop_le=bool(T), ly_do=None if T else "; ".join(ly) or "không có camera nào", ghi_chu=ly, luc=t, fps_trai=max((j["cam"][i].get("fps") or 0 for i in DUNG if i < len(j["cam"])), default=0), bam=max((j["cam"][i].get("bam") or 0 for i in T), default=0), ms=round((n - t) * 1e3, 1), so_vien=sum(len(c["vat"]) for i, c in enumerate(j["cam"]) if i in DUNG), don_vi="mm, độ", goc="giữa tờ giấy", vat=V)
                CANH.clear()
                CANH.update({i: cam for i, (cam, _) in T.items()})
            loi, dau = None, (bool(T), [(v["ten"], v["gap"][0], v["trang_thai"], v["ly_do"]) for v in V])
        except Exception as e:                  # luồng này mà chết thì trang đứng im, nên mọi thứ có thể hỏng đều nằm trong try
            if str(e) != loi:
                loi = str(e)
                print("lỗi:", type(e).__name__, e, flush=True)
            with KHOA:
                RA.clear()
                RA.update(hop_le=False, ly_do="chương trình khoanh viền đang mở" if isinstance(e, OSError) else "lỗi: %s" % type(e).__name__, luc=t, vat=[])
                CANH.clear()
            TT.ngung(t)
            dau = False, []
            time.sleep(1)
        if dau != truoc:
            truoc = dau
            with MOI:
                MOI.notify_all()
        # đang có vật dời thì hỏi theo nhịp camera, nằm yên thì thưa ra cho nhẹ máy
        time.sleep(max(.001, (.016 if time.time() - dong < 1 else .04) - (time.time() - t)))


def ve(a, cam, V):
    for v in V:
        for m in kh.MANH[v["ten"]]:
            q = kh._chieu(cam, dat_khoi(v, m))
            n = len(q) // 2                 # mảnh nào cũng là hai vòng đỉnh nối nhau, riêng mũi bút là một vòng và một đỉnh
            h = cv2.convexHull(q.astype(np.float32))
            cv2.polylines(a, [np.round(h * 16).astype(np.int32)], True, MAU[v["ten"]], 3, cv2.LINE_AA, 4)
            if v["ten"] != "but" and len(q) == 2 * n:
                cv2.polylines(a, [np.round(cv2.convexHull(q[n:].astype(np.float32)) * 16).astype(np.int32)], True, MAU[v["ten"]], 1, cv2.LINE_AA, 4)
    return cv2.imencode(".jpg", cv2.resize(a[257:971, 188:1458], (960, 540), interpolation=cv2.INTER_AREA), [1, 80])[1].tobytes()


def theo_usb():
    while True:
        try:
            with urllib.request.urlopen(USB, timeout=4) as r:
                c = json.load(r)
            TREN["cam"] = {k: np.array(c[k], float) for k in "KdRt"} if c else None
        except Exception:
            TREN["cam"] = None
        time.sleep(1)


def hinh_khoi():
    """Khối của từng vật để vẽ: đỉnh trên tờ giấy (mm), chỗ của đỉnh trên từng hình camera (pixel), và các mặt."""
    with KHOA:
        V, cam = [dict(v) for v in RA["vat"]], dict(CANH)
    tren = TREN["cam"]

    def px(X):
        r = {i: kh._chieu(c, X).round(1).tolist() for i, c in cam.items()}
        if tren:                            # hình USB chiếu trên trang là hình gốc, chưa nắn méo
            r[2] = cv2.projectPoints(X, cv2.Rodrigues(tren["R"])[0], tren["t"], tren["K"], tren["d"])[0][:, 0].round(1).tolist()
        return r

    for v in V:
        if v["gap"]:
            X = hinh_kep(v["gap"][0])
            v["kep"] = dict(dinh=X.round(1).tolist(), px=px(X))
        v["nhan"], v["khoi"] = TEN.get(v["ten"], v["ten"]), []
        for m, f in zip(kh.MANH[v["ten"]], MAT[v["ten"]]):
            X = dat_khoi(v, m)
            v["khoi"].append(dict(dinh=X.round(1).tolist(), mat=f, px=px(X)))
    return V


TRANG = """<!doctype html><html lang="vi"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Khối trên camera</title>
<style>body{font:16px/1.45 system-ui,sans-serif;margin:0;padding:16px;background:#f2f4f6;color:#1d232a}h1{font-size:20px;margin:0 0 4px}#tt{margin:0 0 12px;color:#47515c}
#hinh{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,420px),1fr));gap:12px}img{width:100%;display:block;border-radius:6px;background:#d5dbe1}
figure{margin:0}figure div{position:relative}#fps{margin:0;font-size:18px;font-weight:600;font-variant-numeric:tabular-nums}svg{position:absolute;inset:0;width:100%;height:100%}img{aspect-ratio:16/9}.b{overflow-x:auto}table{border-collapse:collapse;margin-top:14px;background:#fff;border-radius:6px}td,th{padding:8px 12px;text-align:right;border-bottom:1px solid #e3e7eb;white-space:nowrap;font-variant-numeric:tabular-nums}td:first-child,th:first-child{text-align:left}</style>
<h1>Khối trên camera</h1><p id="fps"></p><p id="tt">Đang nối</p><div id="hinh"><figure><img id="trai" alt="Hình camera ngang"><figcaption>Camera ngang</figcaption></figure><figure><div><img id="tren" alt="Hình camera trên"><svg id="ve" viewBox="0 0 1280 720"></svg></div><figcaption>Camera trên</figcaption></figure></div>
<div class="b"><table><thead><tr><th>Vật<th>Gắp<th>X (mm)<th>Y (mm)<th>Góc (°)<th>Sai ngang<th>Sai dọc</thead><tbody id="b"></tbody></table></div>
<script>const $=i=>document.getElementById(i),nghi=n=>new Promise(r=>setTimeout(r,n)),MAU={hop_tai_nghe:"#ff7814",camera_mount:"#1478d2",but:"#28a03c"};
const mau=v=>v.gap_duoc?"#15803d":["moi","doi","cho_do","so_moi"].includes(v.ma)?"#a16207":"#b91c1c";
const mo=()=>$("tren").src="luong_tren?"+Date.now();$("tren").onerror=()=>setTimeout(mo,2000);mo();
function ve(j){$("ve").innerHTML=j.vat.map(v=>v.khoi.map(k=>k.px[2]?k.mat.map(f=>`<polygon points="${f.map(i=>k.px[2][i]).join(" ")}" fill="none" stroke="${MAU[v.ten]||"#fff"}" stroke-width="2"/>`).join(""):"").join("")+(v.kep&&v.kep.px[2]?(([c,a,b])=>`<path d="M${a}L${b}" stroke="${mau(v)}" stroke-width="4"/>`+[a,b].map(p=>`<circle cx="${p[0]}" cy="${p[1]}" r="8" fill="${mau(v)}"/>`).join(""))(v.kep.px[2]):"")).join("")}
(async()=>{for(;;await nghi(120)){let j;try{j=await(await fetch("ve.json")).json()}catch(e){$("tt").textContent="Mất nối với chương trình khớp khối";await nghi(1500);continue}
$("fps").textContent=`Camera ngang ${Math.round(j.fps_trai||0)} fps · Camera trên ${j.fps_tren} fps · Tính ${j.vong_giay} lần/giây, mỗi lần ${j.ms??"?"} ms · Trễ ${j.tuoi_ms??"?"} ms`;
$("tt").textContent=j.hop_le?`${j.vat.length} vật khớp khối, ${j.so_vien} viền đang thấy`:"Chưa dùng được: "+j.ly_do;if(!j.hop_le)j.vat=[];ve(j);
$("b").replaceChildren(...j.vat.map(o=>{const r=document.createElement("tr");[o.nhan,o.gap_duoc?"gắp được":o.ly_do,o.x.toFixed(1),o.y.toFixed(1),o.yaw.toFixed(0),"±"+o.error_mm,"±"+o.error_doc_mm].forEach((x,i)=>{const d=document.createElement("td");d.textContent=x;if(i==1){d.style.color=mau(o);d.style.fontWeight=600}r.append(d)});return r}))}})();
(async()=>{for(;;await nghi(150)){const i=new Image;i.src="khung0.jpg?"+Date.now();try{await i.decode();$("trai").src=i.src}catch(e){await nghi(500)}}})()</script>"""


def moi_nhat():
    """Số mới nhất để đưa ra ngoài. Cũ quá CU giây (chương trình khoanh viền treo) thì bỏ hết."""
    with KHOA:
        r = dict(RA, camera=sorted(CANH))
    cu = time.time() - r["luc"]
    r["tuoi_ms"] = round(cu * 1e3 + r.pop("bam", 0)) if r["luc"] else None
    n = time.time()
    r.update(vong_giay=sum(n - l < 1 for l in list(VONG)), fps_tren=sum(n - l < 1 for l in list(HINH["luc"])))
    if r["hop_le"] and cu > CU:
        r.update(hop_le=False, ly_do="số liệu đã cũ", vat=[])
    return r


NET = {}                                    # nét khối đã tính của từng vật, vật nằm yên thì dùng lại


def net_khoi(v, tren, trai):
    """Khối và kẹp của một vật trên hình camera trên và camera ngang (pixel), để trang chính vẽ."""
    g = v["gap"][0]
    khoa = v["ten"], v["x"], v["y"], v["yaw"], v.get("z_tam"), repr(v.get("R")), repr(g), repr(tren), repr(trai)
    cu = NET.get(v["so"])
    if cu is None or cu[0] != khoa:
        def px(X):
            return [cv2.projectPoints(X, cv2.Rodrigues(tren["R"])[0], tren["t"], tren["K"], tren["d"])[0][:, 0].round(1).tolist() if tren else None,
                    kh._chieu(trai, X).round(1).tolist() if trai else None]

        kep = px(hinh_kep(g)[:3])
        k = [dict(px=px(dat_khoi(v, m)), mat=f) for m, f in zip(kh.MANH[v["ten"]], MAT[v["ten"]])]
        if len(NET) > 50:
            NET.clear()
        cu = NET[v["so"]] = khoa, dict(px=kep[0], px_trai=kep[1], khoi=k)
    return cu[1]


def gap_gon():
    """Chỉ điểm gắp, đủ cho trang gọn vẽ: mỗi vật một cách gắp tốt nhất, gắp được chưa, và chỗ của kẹp trên hình camera trên."""
    r, c, ra, n = moi_nhat(), TREN["cam"], [], time.time()
    with KHOA:
        trai = next(iter(CANH.values()), None)
    for v in r["vat"]:
        g = v["gap"][0]
        ra.append(dict(g, nhan=TEN.get(v["ten"], v["ten"]), sai_ngang=v["error_mm"], sai_doc=v["error_doc_mm"], **net_khoi(v, c, trai), nguon=v.get("nguon"), cach_ban=v.get("cach_ban"), nam=v.get("nam"), nghieng=v.get("nghieng"),
                       **{k: v[k] for k in ("id", "ten", "so", "che", "trang_thai", "gap_duoc", "ma", "ly_do", "chieu_chac", "yen_giay", "thay_ms")}))
    m = [k for l, k in list(DEM) if n - l < 1]
    return dict(ba_chieu=ba_chieu_gon(), hop_le=r["hop_le"], ly_do=r["ly_do"], tuoi_ms=r["tuoi_ms"], cam=DUNG[0], fps_trai=round(r.get("fps_trai", 0)), fps_tren=r["fps_tren"], vong_giay=r["vong_giay"], usb=c is not None, nhip=len(m), ms=round(float(np.median(m)), 1) if m else None, vat=ra)


class H(BaseHTTPRequestHandler):
    def dong_gap(s):
        """Đẩy điểm gắp ngay khi có số mới (server-sent events), không có gì mới thì nửa giây một lần."""
        s.close_connection = True
        s.send_response(200)
        s.send_header("Content-Type", "text/event-stream")
        s.send_header("Cache-Control", "no-store")
        s.end_headers()
        while True:
            s.wfile.write(b"data: " + json.dumps(gap_gon(), ensure_ascii=False).encode() + b"\n\n")
            with MOI:
                MOI.wait(.5)

    def luong_tren(s):
        """Chuyển thẳng luồng hình của camera trên, đếm số hình đi qua để biết fps."""
        s.close_connection = True
        with urllib.request.urlopen(USB.replace("usb.json", "luong_usb"), timeout=6) as r:
            s.send_response(200)
            s.send_header("Content-Type", r.headers["Content-Type"])
            s.send_header("Cache-Control", "no-store")
            s.end_headers()
            duoi, luc = b"", collections.deque(maxlen=200)
            HINH["luc"] = luc
            while b := r.read1(262144):
                k = (duoi + b).count(b"--khung\r\n")
                duoi = b[-8:]
                luc.extend([time.time()] * k)
                s.wfile.write(b)

    def tra(s, ma, kieu, b):
        s.send_response(ma)
        s.send_header("Content-Type", kieu)
        s.send_header("Content-Length", str(len(b)))
        s.send_header("Cache-Control", "no-store")
        s.end_headers()
        s.wfile.write(b)

    def do_GET(s):
        d = s.path.split("?")[0]
        try:
            if d in ("/", "/khoi"):
                s.tra(200, "text/html; charset=utf-8", TRANG.encode())
            elif d in ("/khoi.json", "/ve.json"):
                r = moi_nhat()
                if d == "/ve.json" and r["hop_le"]:
                    r.update(vat=hinh_khoi(), usb=TREN["cam"] is not None)
                s.tra(200, "application/json", json.dumps(r, ensure_ascii=False).encode())
            elif d in ("/khung0.jpg", "/khung1.jpg"):
                i = int(d[6])
                with KHOA:
                    cam, V = CANH.get(i), [v for v in RA["vat"] if i in v["camera"]]
                s.tra(200, "image/jpeg", ve(cv2.imdecode(np.frombuffer(lay("/anh%d.jpg" % i), np.uint8), 1), cam, V)) if cam else s.tra(404, "text/plain", b"chua co hinh")
            elif d in ("/luong_tren", "/luong_usb"):
                s.luong_tren()
            elif d == "/gap":
                s.dong_gap()
            elif d == "/khoi_3d.json":
                s.tra(200, "application/json", json.dumps(hinh_3d()).encode())
            else:
                s.tra(404, "text/plain", b"khong co")
        except OSError:                         # người xem đóng trang, hoặc camera trên chưa có hình
            pass

    def log_message(s, *a):
        pass


if __name__ == "__main__":
    sys.setswitchinterval(.001)             # luồng nhận vật không được giữ máy lâu, vật đang bám cần chạy ngay
    threading.Thread(target=vong, daemon=True).start()
    threading.Thread(target=theo_usb, daemon=True).start()
    threading.Thread(target=luong_doc, daemon=True).start()
    threading.Thread(target=luong_3d, daemon=True).start()
    print("Khối trên camera ở cổng", CONG, flush=True)
    ThreadingHTTPServer((os.environ.get("NGHE", "127.0.0.1"), CONG), H).serve_forever()
