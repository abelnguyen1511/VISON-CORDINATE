"""Theo dõi từng vật: đang ở tình trạng nào, số nào tin được, đã gắp được chưa và vì sao chưa. Không đụng tới hình ảnh, chỉ nhận kết quả khớp khối.

    TT = TrangThai()
    vat = TT.cap(V, vien, n)        # V: các vật khớp được lúc này; vien: {số viền: (các điểm pixel, hàm tính tâm viền trên giấy, mm)}; n: giờ
    TT.ngung(n)                     # lúc này camera hay tờ giấy không dùng được

trang_thai: moi   vừa thấy
            doi   đang dời
            yen   nằm yên
            khuat không nhìn ra được (tay che, viền hỏng): giữ số cũ, không cho gắp, tay máy vẫn phải tránh
"""
import cmath
import math

import cv2
import numpy as np

from diem_gap import NGON, diem_gap
from khop import MANH

YEN = .7                                        # nằm yên chừng này giây mới cho gắp
ON = .3                                         # và số đưa ra không đổi chừng này giây
CHO_DO = 2.0                                    # bút: chờ camera trên đo dọc thân lâu nhất chừng này giây
HUT = .25                                       # hụt khớp chưa tới chừng này giây thì coi như vẫn đang thấy
MAT = .7                                        # viền cũng không còn quá chừng này giây: vật đã rời bàn
NHAM = 3.0                                      # khuất quá chừng này giây mà đang thấy rõ một cái cùng loại ở chỗ khác: cái khuất là nhận nhầm
XEM = 1.0                                       # số mới kém hơn mà khác số đã chắc: chờ chừng này giây rồi mới theo
DOI = 1.5                                       # số đổi quá chừng này mm là có đổi
DOI_VIEN = 5.0                                  # điểm viền dời quá chừng này pixel là vật dời thật
CHUA = 2.0                                      # ngón kẹp cách vật bên cạnh ít nhất chừng này mm, cộng thêm sai số của vật đó
NGHIENG_MAX = 10.0                              # vật nghiêng quá chừng này độ thì kẹp thẳng từ trên xuống không chắc
SAI_MAX = 8.0                                   # sai ngang hơn chừng này thì không gắp (theo phần mềm tay máy)
# goc: góc đổi quá chừng này độ là có đổi (hộp nhìn từ một camera thì góc hay rung); doc: sai dọc thân bao nhiêu mm thì hai ngón vẫn còn nằm trên vật;
# tren: có camera trên đo lại chỗ dọc thân và chiều đầu đuôi
CHUNG = dict(goc=2, doc=5, tren=False)
LUAT = dict(but=dict(goc=2, doc=35, tren=True), hop_tai_nghe=dict(goc=5, doc=5, tren=False))
TEN = dict(hop_tai_nghe="Hộp tai nghe", camera_mount="Camera mount", but="Bút")
SO = "x", "y", "yaw", "error_doc_mm"           # những số được giữ lại khi vật chưa dời


def so_cho(a, b):
    """b nằm lệch a bao nhiêu: ngang thân, dọc thân (mm), góc không kể đầu đuôi (độ), có ngược đầu không."""
    g, dx, dy, d = math.radians(a["yaw"]), b["x"] - a["x"], b["y"] - a["y"], abs((b["yaw"] - a["yaw"] + 180) % 360 - 180)
    return abs(dy * math.cos(g) - dx * math.sin(g)), abs(dx * math.cos(g) + dy * math.sin(g)), min(d, 180 - d), d > 90


def da_do(p):
    """Camera trên đã đo đúng chỗ đang nằm, và phân biệt được đầu nào là đầu kim (doc_than.py chỉ ghi sai 3 mm khi rõ)."""
    return bool(p.get("doc_tren")) and p["error_doc_mm"] <= 3


class Vat:
    def __init__(s, ma, p, n):
        s.ma, s.ten, s.so, s.luat, s.sinh = ma, p["ten"], p["so"], LUAT.get(p["ten"], CHUNG), n
        s.ra = s.cuoi = s.moc = p           # số đưa ra, số lúc còn thấy, và số lúc bắt đầu đứng
        s.chac = None                       # số đã chắc gần nhất, kèm luc
        s.yen = s.on = s.hien = s.thay = s.con = n      # nằm yên, số đứng, thấy liền từ lúc nào; thấy, còn viền lần cuối lúc nào
        s.dong, s.khac, s.da_yen, s.q, s.tam = n, None, False, None, None
        s.chieu = False                     # đã biết chắc đầu nào là đầu kim, và từ đó vật chưa dời

    def vien_doi(s, vien):
        """Viền có dời thật không. Bộ bám dời viền thì từng điểm vẫn là điểm cũ. Khoanh lại thì số điểm khác đi: lúc đó chưa nói được gì."""
        if vien is None:
            return False
        q = vien[0]
        if s.q is None or len(q) != len(s.q):
            s.q = q
        elif np.abs(q - s.q).max() > DOI_VIEN:
            s.q = q
            return True
        return False

    def nhin(s, p, vien, n):
        """Vật đang được thấy ở p."""
        if n - s.thay > HUT:
            s.hien = n
        s.thay, s.con, s.so = n, n, p["so"]
        if vien is not None:
            s.tam = vien[1]
        if s.vien_doi(vien):
            s.dong = s.yen = n
        ra, c, s.chieu = p, s.chac, da_do(p)
        if c:
            ngang, doc, goc, nguoc = so_cho(c, p)
            if s.luat["tren"]:
                chua_doi = s.dong < c["luc"]
                if s.chieu:
                    pass
                elif ngang < 3 and goc < 4 and doc < (3 + p["error_doc_mm"] if chua_doi else 12):       # chưa đo lại mà vẫn cùng chỗ: số cũ đúng hơn, có điều đã dời thì hết chắc
                    ra = dict(p, **{k: c[k] for k in SO}, doc_tren=chua_doi)
                    ra["error_doc_mm"] = round((c if chua_doi else p)["error_doc_mm"] + (doc if doc > DOI else 0), 1)
                    s.chieu = chua_doi
                else:
                    s.dong = n              # đã thấy ở chỗ khác. Có quay về chỗ cũ thì cũng phải đo lại, vì có thể đã trở đầu
            elif s.dong < c["luc"] and (p["che"] or p["trung"] < c["trung"] - .03) and max(ngang, doc) < 8 and goc < 6 and (max(ngang, doc) > DOI or goc > s.luat["goc"] or nguoc):
                if p["che"] or s.khac is None:
                    s.khac = n
                if n - s.khac < XEM:        # bị che một phần thì khớp kém đi, có khi ngược cả đầu
                    ra = dict(p, **{k: c[k] for k in SO})
            else:
                s.khac = None
        ngang, doc, goc, nguoc = so_cho(s.moc, ra)
        if max(ngang, doc) > DOI or goc > s.luat["goc"] or nguoc:
            s.on = n
            if not (s.luat["tren"] and da_do(ra) and ngang < 3 and goc < 4):        # camera trên chỉnh lại số thì không phải là vật dời
                s.yen = n
            s.moc = ra
        s.ra = s.cuoi = ra
        if not p["che"] and (da_do(p) if s.luat["tren"] else ra is p and n - s.yen >= YEN):
            s.chac = dict(p, luc=n)

    def khong_nhin(s, vien, n):
        """Không khớp được. Viền còn thì vật còn đó: viền đi đâu thì số cũ đi theo đó."""
        if vien is not None:
            s.con = n
            if s.vien_doi(vien):
                s.dong = s.yen = n
            if s.tam is not None and n - s.thay > HUT:
                d = np.subtract(vien[1](), s.tam())
                s.ra = dict(s.cuoi, x=round(s.cuoi["x"] + float(d[0]), 2), y=round(s.cuoi["y"] + float(d[1]), 2)) if np.hypot(*d) > 5 else s.cuoi

    def xet(s, n):
        """(tình trạng, mã lý do chưa gắp được, câu giải thích)."""
        ra, yen = s.ra, n - s.yen
        if n - s.thay > HUT:
            return ("khuat", "khuat", "không nhìn rõ, giữ số cũ") if yen >= YEN else ("doi", "doi", "đang dời, chưa khớp lại được")
        tt = "yen" if yen >= YEN else "doi" if s.da_yen or s.dong > s.sinh else "moi"
        s.da_yen |= tt == "yen"
        if ra["che"]:
            return tt, "che", "đang bị che"
        if tt != "yen":
            return tt, tt, "đang dời" if tt == "doi" else "vừa thấy, chờ nằm yên"
        if s.luat["tren"] and not s.chieu and yen < CHO_DO:
            return tt, "cho_do", "chờ camera trên đo lại"
        if n - s.on < ON or n - s.hien < ON:
            return tt, "so_moi", "số vừa đổi, chờ đứng"
        if ra.get("cho_3d"):                # chưa đo được độ cao thì không được coi là vật nằm sát bàn
            return tt, "cho_3d", ra["cho_3d"]
        if ra.get("nghieng", 0) > NGHIENG_MAX:
            return tt, "nghieng", "đang nghiêng %.0f°, kẹp thẳng xuống không chắc" % ra["nghieng"]
        if ra["error_mm"] > SAI_MAX or ra["error_doc_mm"] > s.luat["doc"]:
            return tt, "sai_lon", "sai số còn lớn (±%.0f mm)" % max(ra["error_mm"], ra["error_doc_mm"])
        return tt, None, None

    def so_ra(s, n):
        """Số đưa ra ngoài. Chưa có điểm gắp, chưa xét vật bên cạnh."""
        tt, ma, ly = s.xet(n)
        r = dict(s.ra, id=s.ma, so=s.so, trang_thai=tt, gap_duoc=ma is None, ma=ma, ly_do=ly, chieu_chac=not s.luat["tren"] or s.chieu,
                 yen_giay=round(n - s.yen, 1) if tt == "yen" else 0.0, thay_ms=round((n - s.thay) * 1e3))
        if n - s.thay > HUT:
            r.update(che=True, trung=0.0, doc_tren=False, chieu_chac=False)
        return r


def _bong(M):
    """Bóng các mảnh của một vật trên giấy, theo toạ độ của vật, x + yi: các đỉnh, cạnh đi từ mỗi đỉnh (ngược chiều kim đồng hồ), số cạnh và chiều cao từng mảnh."""
    Q = []
    for m in M:
        q = cv2.convexHull(m[:, :2].astype(np.float32))
        Q.append((q if cv2.contourArea(q, True) > 0 else q[::-1])[:, 0].astype(float) @ [1, 1j])
    return np.concatenate(Q), np.concatenate([np.roll(q, -1) - q for q in Q]), [len(q) for q in Q], [m[:, 2].max() for m in M]


BONG = {k: _bong(v) for k, v in MANH.items()}


def vuong(V, G):
    """V: các vật, G: các cách gắp của từng vật. Với từng cách gắp: hạ hai ngón xuống rồi khép lại thì đụng vật nào, None là không đụng. Tính một lượt cho mọi vật."""
    if len(V) < 2:
        return [[None] * len(g) for g in G]
    B, quay = [BONG[v["ten"]] for v in V], [cmath.rect(1, math.radians(v["yaw"])) for v in V]
    q = np.concatenate([complex(v["x"], v["y"]) + b[0] * u for v, b, u in zip(V, B, quay)])
    e = np.concatenate([b[1] * u for b, u in zip(B, quay)])
    gan = np.repeat([NGON / 2 + CHUA + v["error_mm"] for v in V], [len(b[0]) for b in B])
    dau, cao, chu = np.cumsum([0] + [k for b in B for k in b[2]])[:-1], np.array([h + v.get("z", 0) for v, b in zip(V, B) for h in b[3]]), np.repeat(range(len(V)), [len(b[3]) for b in B])
    L = [(i, g) for i, L in enumerate(G) for g in L]
    P = np.array([complex(g["x"], g["y"]) + cmath.rect(d * (r + NGON) / 2, math.radians(g["goc"])) for _, g in L for r in (g["mo"], g["rong"]) for d in (1, -1)])
    d = P[:, None] - q                      # từ mỗi đỉnh tới tâm ngón; mỗi cách gắp bốn tâm: hai ngón lúc mở, hai ngón lúc khép
    w = d * e.conj()
    dung = np.logical_or.reduceat(abs(d - np.clip(w.real / abs(e) ** 2, 0, 1) * e) < gan, dau, 1) | np.logical_and.reduceat(w.imag > 0, dau, 1)
    dung = dung.reshape(len(L), 4, -1).any(1) & (cao > np.array([g["z"] for _, g in L])[:, None]) & (chu != np.array([i for i, _ in L])[:, None])      # mảnh thấp hơn đầu ngón thì ngón đi qua bên trên
    ra = iter([V[chu[k.argmax()]]["ten"] if k.any() else None for k in dung])
    return [[next(ra) for _ in g] for g in G]


class TrangThai:
    def __init__(s):
        s.ds, s.dem, s.dut = [], 0, None

    def ngung(s, n):
        s.dut = s.dut or n

    def cap(s, V, vien, n):
        if s.dut:                           # vừa dùng lại được: đếm lại từ đầu
            if n - s.dut > 10:
                s.ds = []
            if n - s.dut > .3:
                for v in s.ds:              # trong lúc đó vật hay tờ giấy có thể đã dời
                    v.yen = v.on = v.hien = v.thay = v.con = v.dong = n
            s.dut = None
        cho, con = [], list(s.ds)
        for p in V:                         # cùng số viền thì là vật cũ
            v = next((v for v in con if v.so == p["so"] and v.ten == p["ten"]), None)
            if v:
                con.remove(v)
                v.nhin(p, vien.get(p["so"]), n)
            else:
                cho.append(p)
        for p in cho:                       # viền mang số mới: là vật cùng tên đang khuất, nếu viền cũ của nó không còn, hoặc nằm ngay chỗ đó
            xa, v = min(((math.dist((v.ra["x"], v.ra["y"]), (p["x"], p["y"])), v) for v in con if v.ten == p["ten"]), key=lambda c: c[0], default=(0, None))
            if v and (xa < 15 or v.so not in vien):
                con.remove(v)
            else:
                s.dem += 1
                v = Vat(s.dem, p, n)
                s.ds.append(v)
            v.nhin(p, vien.get(p["so"]), n)
        thay = {p["so"] for p in V}
        for v in con:
            v.khong_nhin(None if v.so in thay else vien.get(v.so), n)       # viền đó giờ là vật khác thì vật này không còn viền
        ro = {v.ten for v in s.ds if n - v.thay <= HUT}
        s.ds = [v for v in s.ds if n - v.con <= MAT and not (v.ten in ro and n - v.thay > NHAM)]
        ra = [v.so_ra(n) for v in s.ds]
        G = [diem_gap(r) for r in ra]
        for r, L, W in zip(ra, G, vuong(ra, G)):
            r["gap"] = [dict({k: round(x, 1) for k, x in g.items()}, vuong=w) for g, w in zip(L, W)]
            r["gap"].sort(key=lambda g: g["vuong"] is not None)             # chỗ không vướng đứng trước, còn lại giữ thứ tự cũ
            w = r["gap"][0]["vuong"]
            if r["ma"] is None and sum(u["ten"] == r["ten"] for u in ra) > 1:       # mỗi loại chỉ có một cái trên bàn: có cái bị nhận nhầm, hoặc là viền còn sót ở chỗ cũ
                r.update(gap_duoc=False, ma="hai_cai", ly_do="thấy hai %s, chưa rõ cái nào thật" % TEN.get(r["ten"], r["ten"]))
            elif r["ma"] is None and w:
                r.update(gap_duoc=False, ma="vuong", ly_do="vướng " + TEN.get(w, w))
        return ra
