#!/usr/bin/env python3
"""Đọc input đã chuẩn hoá của chương trình tam-go để đưa thẳng vào AI. Chỉ cần numpy.

    from quan_sat import QuanSat

    qs = QuanSat()                             # cùng máy: đọc thẳng từ RAM
    qs = QuanSat("http://192.168.1.5:8093")    # máy khác: qua mạng

    while True:
        o = qs.cho()                           # đợi số mới rồi lấy
        hanh_dong = ai(o.vec)                  # vector phẳng, xếp và chia tỉ lệ theo hồ sơ
        o.vi_tri[o.mat_na > 0]                 # hoặc lấy từng mảng theo tên

Tên và hình dạng các mảng: `python3 quan_sat.py --mo-ta`. Ý nghĩa: docs/moc-3-input-cho-ai.md.

    python3 quan_sat.py                        xem số đang chảy
    python3 quan_sat.py --do                   đo độ trễ
    python3 quan_sat.py --ghi tap.npz --giay 30   ghi lại để so với dữ liệu lúc train
"""
import argparse
import http.client
import json
import mmap
import os
import sys
import time
from urllib.parse import urlsplit

import numpy as np


class MatNguon(RuntimeError):
    """Chương trình tam-go chưa chạy, hoặc vừa tắt."""


class Ban:
    """Một lần đọc: các mảng numpy theo tên, viết o["vi_tri"] hay o.vi_tri đều được. Là bản sao riêng, giữ bao lâu cũng không đổi.

    Thêm `lan`: lần công bố thứ mấy, và `luc_cong_bo`: công bố lúc nào (chỉ khi đọc cùng máy)."""

    __slots__ = ("_b", "lan", "luc_cong_bo")

    def __init__(self, b, lan, luc):
        self._b, self.lan, self.luc_cong_bo = b, lan, luc

    def keys(self):
        return self._b.dtype.names

    def __iter__(self):
        return iter(self.keys())

    def __contains__(self, ten):
        return ten in self.keys()

    def __getitem__(self, ten):
        try:
            return self._b[ten][0]
        except ValueError:
            raise KeyError(f"Không có mảng {ten!r}. Đang có: {', '.join(self)}") from None

    def __getattr__(self, ten):
        try:
            return self[ten]
        except KeyError as e:
            raise AttributeError(e.args[0]) from None

    @property
    def dung_duoc(self):
        """Thấy lưới và tấm gỗ đứng yên. Không thì đừng cho AI ra lệnh theo các số này."""
        return bool(self["hop_le"])


def _kieu(g):
    """Cả nhóm mảng thành một kiểu bản ghi của numpy: chép một lần, mảng nào dùng tới mới tách ra."""
    m = g["mang"]
    return np.dtype(dict(names=[a["ten"] for a in m], formats=[a["kieu"] if a["hinh"] == [1] else (a["kieu"], tuple(a["hinh"])) for a in m], offsets=[a["tu"] for a in m], itemsize=g["co"]))


class _Ram:
    """Đọc /dev/shm/<tên>. Cách bố trí: đầu tệp rust/src/chia_se.rs."""

    def __init__(self, ten):
        self.tep = os.path.join("/dev/shm", ten)
        try:
            f = open(self.tep, "rb")
        except OSError:
            raise MatNguon(f"Không có {self.tep}: chương trình tam-go chưa chạy") from None
        with f:
            self.ino = os.fstat(f.fileno()).st_ino
            self.m = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        if self.m[:8] != b"TAMGO3D1":
            raise MatNguon(f"{self.tep} không phải của chương trình tam-go")
        self.co = np.frombuffer(self.m, "<u4", 1, 12)
        self.mo_ta = json.loads(self.m[256:256 + int.from_bytes(self.m[8:12], "little")])
        self.nhom = {g["ten"]: g for g in self.mo_ta["nhom"]}
        self.dem = {t: np.frombuffer(self.m, "<u8", 1, g["dem"]) for t, g in self.nhom.items()}
        # mỗi nhóm: từng vùng xoay vòng dưới dạng (giờ công bố, bản ghi)
        self.vung = {t: [(np.frombuffer(self.m, "<f8", 1, v + 8), np.frombuffer(self.m, _kieu(g), 1, v + g["mang_tu"])) for v in range(g["tu"], g["tu"] + g["so_vung"] * g["buoc"], g["buoc"])] for t, g in self.nhom.items()}

    def con(self):
        try:
            return self.co[0] == 1 and os.stat(self.tep).st_ino == self.ino
        except OSError:
            return False

    def so(self, nhom):
        return int(self.dem[nhom][0])

    def chep(self, nhom):
        vung = self.vung[nhom]
        while True:
            n = self.so(nhom)
            if n == 0:
                return 0, 0.0, None
            luc, b = vung[(n - 1) % len(vung)]
            luc, b = float(luc[0]), b.copy()
            # người ghi xoay vòng 4 vùng: chưa đi quá 2 bước thì vùng vừa chép chưa bị ghi đè
            if self.so(nhom) - n <= len(vung) - 2:
                return n, luc, b


class _Mang:
    """Đọc qua HTTP. Đồng hồ hai máy khác nhau nên chỉ so được các mốc giờ với nhau, không so với giờ máy này."""

    def __init__(self, url, han):
        u = urlsplit(url)
        self.noi = http.client.HTTPConnection(u.hostname, u.port or 80, timeout=han)
        self.mo_ta = json.loads(self._lay("/api/dac_ta"))
        self.nhom = {g["ten"]: g for g in self.mo_ta["nhom"] if g["co"]}
        self.kieu = {t: _kieu(g) for t, g in self.nhom.items()}
        self.cu = {}

    def _lay(self, duong):
        for lan in (0, 1):
            try:
                self.noi.request("GET", duong)
                r = self.noi.getresponse()
                d = r.read()
                if r.status != 200:
                    raise MatNguon(f"{duong}: máy chủ trả về {r.status}")
                return d
            except (OSError, http.client.HTTPException) as e:
                self.noi.close()
                if lan:
                    raise MatNguon(f"Không nối được tới {self.noi.host}:{self.noi.port}: {e}") from None

    def con(self):
        return True

    def chep(self, nhom):
        b = self._lay(f"/api/quan_sat.bin?nhom={nhom}")
        # số thứ tự: qua mạng không có số đếm, nên thấy nội dung khác đi thì tính là mới
        n, truoc = self.cu.get(nhom, (0, None))
        if b != truoc:
            n += 1
            self.cu[nhom] = (n, b)
        return n, None, np.frombuffer(b, self.kieu[nhom]).copy()

    def so(self, nhom):
        return self.chep(nhom)[0]


class QuanSat:
    def __init__(self, nguon="tam_go", han=5.0):
        """nguon: tên bộ nhớ chung (như --chia-se của tam-go) hoặc địa chỉ http://máy:cổng. han: đợi chương trình bật lên tối đa mấy giây."""
        self.nguon = nguon
        self._mo(han)

    def _mo(self, han):
        het = time.monotonic() + han
        while True:
            try:
                self._n = _Mang(self.nguon, max(han, 1.0)) if self.nguon.startswith("http") else _Ram(self.nguon)
                break
            except MatNguon:
                if time.monotonic() > het:
                    raise
                time.sleep(0.1)
        self.mo_ta = self._n.mo_ta
        self.ho_so = self.mo_ta["ho_so"]
        self.nhip = 1.0 / float(self.ho_so.get("tan_so", 100))
        self._cu = {"nhanh": 0, "day": 0}
        self._cho_luc = 0.0

    def ten_vec(self):
        """Tên của từng số trong `vec`, ví dụ "vi_tri.1 vật 0"."""
        n = next(m["hinh"][0] for m in self._n.nhom["nhanh"]["mang"] if m["ten"] == "vec")
        ds = [""] * n
        for d in self.mo_ta["vec"]:
            for i in range(d["tu"], d["den"]):
                ds[i] = d["lay"] + (f".{i - d['tu']}" if d["den"] - d["tu"] > 1 else "") + (f" vật {d['vat']}" if d.get("vat") is not None else "")
        return ds

    def _doc(self, nhom):
        n, luc, b = self._n.chep(nhom)
        if b is None:
            return None
        self._cu[nhom] = n
        return Ban(b, n, luc)

    def doc(self):
        """Số mới nhất, không đợi. None nếu chương trình chưa thấy lưới lần nào."""
        if not self._n.con():
            self._mo(1.0)
        return self._doc("nhanh")

    def cho(self, han=1.0, khung_moi=False):
        """Đợi tới khi có số mới hơn lần đọc trước. khung_moi: đợi hẳn khung hình mới của camera (~30 lần mỗi giây) thay vì mỗi lần công bố.

        Quá `han` giây mà không có gì thì ném MatNguon: AI phải dừng robot lại, đừng chạy tiếp bằng số cũ."""
        het = time.monotonic() + han
        khung = getattr(self, "_khung", -1)
        qua_mang = isinstance(self._n, _Mang)
        while True:
            if not self._n.con():
                self._mo(max(het - time.monotonic(), 0.0))
            if self._n.so("nhanh") != self._cu["nhanh"]:
                o = self._doc("nhanh")
                if o is not None and (not khung_moi or o.khung != khung):
                    self._khung = o.khung
                    return o
            if time.monotonic() > het:
                raise MatNguon(f"Đã {han} giây không có số mới")
            time.sleep(self.nhip / 4 if qua_mang else 0.0004)

    def doc_day(self):
        """Các mảng lớn (bản đồ độ cao, khối 3D, đám mây điểm, camera ảo). None nếu hồ sơ không xin cái nào hay chưa có."""
        return self._doc("day") if "day" in self._n.nhom else None

    def con_song(self, qua=0.5):
        """Chương trình còn chạy và vẫn đang công bố trong `qua` giây gần đây."""
        try:
            n, luc, _ = self._n.chep("nhanh")
        except MatNguon:
            return False
        return n > 0 and self._n.con() and (luc is None or time.monotonic() - luc < qua)


class LichSu:
    """Nối n lần gần nhất thành [n, ...], cũ trước mới sau, như obs horizon hay frame stack lúc train. Lần đầu thì chép số đầu ra cho đủ."""

    def __init__(self, n):
        self.n, self.ds = n, []

    def them(self, v):
        self.ds = (self.ds or [np.array(v)] * self.n)[1:] + [np.array(v)]
        return np.stack(self.ds)

    def xoa(self):
        """Gọi khi bắt đầu lượt mới."""
        self.ds = []


class ChuanHoa:
    """Đưa số về đúng khoảng AI đã học, theo thống kê của dữ liệu train.

    kieu: "mean_std", "min_max" (ra -1..1), hoặc "q01_q99" (ra -1..1, theo hai phân vị)."""

    def __init__(self, thong_ke, kieu="mean_std"):
        s = {k: np.asarray(v, np.float32) for k, v in thong_ke.items()}
        a, b = {"mean_std": ("mean", "std"), "min_max": ("min", "max"), "q01_q99": ("q01", "q99")}[kieu]
        if a not in s or b not in s:
            raise ValueError(f"Thống kê thiếu {a} hoặc {b}. Đang có: {', '.join(s)}")
        self.giua, self.nua = (s[a], s[b]) if kieu == "mean_std" else ((s[a] + s[b]) / 2, (s[b] - s[a]) / 2)
        # số không đổi lúc train thì để nguyên 0, đừng chia cho 0
        self.nua = np.where(self.nua < 1e-6, 1.0, self.nua)

    @classmethod
    def tu_lerobot(cls, tep, muc="observation.state", kieu="mean_std"):
        """Đọc meta/stats.json của bộ dữ liệu LeRobot."""
        with open(tep) as f:
            return cls(json.load(f)[muc], kieu)

    def __call__(self, v):
        return (np.asarray(v, np.float32) - self.giua) / self.nua

    def nguoc(self, v):
        """Từ số AI trả ra về đơn vị thật."""
        return np.asarray(v, np.float32) * self.nua + self.giua


def thong_ke(ds):
    """Thống kê của các dòng số ghi được, cùng tên mục với stats.json của LeRobot."""
    a = np.asarray(ds, np.float64)
    r = dict(min=a.min(0), max=a.max(0), mean=a.mean(0), std=a.std(0), q01=np.percentile(a, 1, 0), q99=np.percentile(a, 99, 0))
    return {k: v.tolist() for k, v in r.items()} | {"count": [len(a)]}


DANG = ("hộp", "trụ đứng", "cầu", "bầu dục", "trụ nằm", "nón", "vòm", "cốc", "vòng", "nêm", "ghép")
TINH_TRANG = ("yên", "dời", "nhấc", "che")


def _xem(qs):
    dv = qs.ho_so.get("he_truc", {}).get("don_vi_m", 1)
    while True:
        o = qs.cho(han=5, khung_moi=True)
        print(f"\033[2J\033[Hkhung {o.khung}  {'dùng được' if o.dung_duoc else 'CHƯA DÙNG ĐƯỢC'}{'  có tay' if o.co_tay else ''}  (đơn vị {dv:g} m)")
        for i in np.flatnonzero(o.mat_na):
            print(f"  {o.so[i]:3d} {DANG[o.dang[i]]:9s} {TINH_TRANG[o.tinh_trang[i]]:5s} vị trí {np.round(o.vi_tri[i], 4)} ± {np.round(o.sai_so[i, :3], 4)}  cỡ {np.round(o.kich_thuoc[i], 4)}  vận tốc {np.round(o.van_toc[i], 3)}")
        sys.stdout.flush()
        time.sleep(0.1)


def _do(qs, giay):
    # đọc qua mạng thì chỉ đúng khi máy đọc cũng là máy chạy tam-go: hai đồng hồ phải là một
    tuoi, doc, cach, truoc = [], [], [], None
    het = time.monotonic() + giay
    while time.monotonic() < het:
        o = qs.cho()
        t = time.monotonic()
        tuoi.append(t - (o.luc_cong_bo or o.luc_tri))
        t0 = time.perf_counter()
        qs.doc()
        doc.append(time.perf_counter() - t0)
        if truoc:
            cach.append(t - truoc)
        truoc = t
    for ten, d in (("đọc một lần", doc), ("từ lúc công bố tới lúc AI cầm được", tuoi), ("khoảng cách giữa hai lần", cach)):
        a, b, c = np.percentile(np.array(d) * 1e3, (50, 95, 100))
        print(f"{ten:36s} {a:7.3f} ms   95 %: {b:7.3f}   lâu nhất: {c:7.3f}")


def chinh():
    a = argparse.ArgumentParser(description="Đọc input của chương trình tam-go")
    a.add_argument("nguon", nargs="?", default="tam_go", help="tên bộ nhớ chung hoặc http://máy:cổng (mặc định tam_go)")
    a.add_argument("--mo-ta", action="store_true", help="in tên, kiểu, hình dạng các mảng và cách xếp vec")
    a.add_argument("--do", action="store_true", help="đo độ trễ khi đọc")
    a.add_argument("--ghi", metavar="TEP", help="ghi vec và các mảng nhỏ vào tệp .npz, kèm thống kê .json")
    a.add_argument("--giay", type=float, default=10, help="đo hay ghi trong bao lâu (mặc định 10)")
    c = a.parse_args()
    qs = QuanSat(c.nguon)
    if c.mo_ta:
        for g in qs.mo_ta["nhom"]:
            for m in g["mang"]:
                print(f"{m['ten']:16s} {np.dtype(m['kieu']).name:8s} {str(m['hinh']):16s} {m['y_nghia']}")
        print("\nvec:", *(f"{i:4d}  {t}" for i, t in enumerate(qs.ten_vec())), sep="\n")
    elif c.do:
        _do(qs, c.giay)
    elif c.ghi:
        ds, het = [], time.monotonic() + c.giay
        while time.monotonic() < het:
            ds.append(qs.cho(han=5))
        np.savez_compressed(c.ghi, lan=[o.lan for o in ds], **{k: np.stack([o[k] for o in ds]) for k in ds[0]})
        tep = os.path.splitext(c.ghi)[0] + ".json"
        with open(tep, "w") as f:
            json.dump({"observation.state": thong_ke([o.vec for o in ds]), "ten": qs.ten_vec()}, f, ensure_ascii=False)
        print(f"Đã ghi {len(ds)} lần vào {c.ghi}, thống kê ở {tep}")
    else:
        _xem(qs)


if __name__ == "__main__":
    try:
        chinh()
    except MatNguon as e:
        sys.exit(str(e))
    except KeyboardInterrupt:
        pass
