"""Từ ánh sáng tuyến tính (đúng cỡ khung camera thật) ra hình 640 x 360 như camera chụp: loá, nhoè ống kính, tự phơi sáng, cân trắng, đường cong, làm nét, hạt, nén JPEG.

Các con số giữa khoảng lấy từ hình train thật (đo 29/12): camera bàn mép vật rộng khoảng 5 điểm ảnh, hạt 0,9 mức, độ sáng trung bình 129;
camera trên mép 6 điểm, hạt 1,4 mức, sáng 144, và có quầng loá quanh vùng sáng (bút đen nằm trên giấy trắng nhìn từ trên thành xám). Khoảng ngẫu nhiên rộng hơn thật.
Mức sáng đặt cao hơn trung bình thật một ít: cảnh thật có bàn phím, điện thoại đen kéo trung bình xuống, nên tờ giấy thật sáng tới 170 (trái) và 226 (trên).
"""
import cv2
import numpy as np

W, H = 640, 360
Y = np.array([.299, .587, .114], np.float32)


def thong_so(g, goc, kieu, ban_toi=False, giay=False):
    """Rút một bộ thông số chụp. goc: 'trai', 'phai', 'tren'. kieu: kiểu đèn (den.py). ban_toi: mặt bàn sẫm (máy thật không kéo sáng hết cỡ); giay: có tờ giấy trắng trên bàn."""
    tren = goc == "tren"
    toi = kieu in ("toi",)
    lech = kieu in ("xien",)
    rong = g.random() < .25                                      # một phần tư số hình lệch hẳn khỏi máy đang dùng
    t = dict(
        sang=float(np.clip(g.normal(160, 19) if tren else g.normal(140, 17), 90, 205)),
        loa=g.uniform(.07, .22) if tren else g.uniform(.02, .10),
        nhoe=g.uniform(1.2, 2.6) if tren else g.uniform(1.0, 2.3),
        hat=float(np.exp(g.uniform(np.log(.6), np.log(2.6)))), min_hat=g.uniform(.3, .9), hat_mau=g.uniform(.2, .8),
        am=g.uniform(-.055, .055, 2), bu_mau=g.uniform(.8, 1.0), bao_hoa=g.uniform(.75, 1.15), tuong_phan=g.uniform(-.05, .09), net=g.uniform(0, .5),
        toi_goc=g.uniform(0, .18), giu_sang=g.uniform(.2, .9), nen1=int(g.integers(78, 96)), nen2=int(g.integers(84, 98)), thu=int(g.random() < .6), dong=None)
    if rong:
        t.update(sang=g.uniform(95, 192) if tren else g.uniform(86, 180), nhoe=g.uniform(.5, 3.6), hat=float(np.exp(g.uniform(np.log(1.2), np.log(5)))), am=g.uniform(-.09, .09, 2), bao_hoa=g.uniform(.5, 1.4),
                 tuong_phan=g.uniform(-.12, .16), net=g.uniform(0, 1.0), toi_goc=g.uniform(0, .4), nen1=int(g.integers(45, 90)), nen2=int(g.integers(65, 96)))
    if toi:
        t.update(sang=g.uniform(50, 104), hat=float(np.exp(g.uniform(np.log(1.6), np.log(7)))), min_hat=g.uniform(.5, 1.2))
    elif lech:
        t.update(sang=g.uniform(66, 138))
    if ban_toi:
        t["sang"] *= g.uniform(.82, 1) if giay else g.uniform(.5, .88)
    if g.random() < .07:                                         # rung tay hoặc bàn bị chạm
        t["dong"] = (float(g.uniform(3, 11)), float(g.uniform(0, np.pi)))
    return t


def _cong(x, tp):
    """Đường cong máy ảnh: sRGB, vai mềm ở vùng sáng, chữ S nhẹ."""
    x = np.where(x < .7, x, .7 + .3 * (1 - np.exp(-(x - .7) / .3)))
    y = np.where(x <= .0031308, 12.92 * x, 1.055 * np.power(np.maximum(x, 1e-6), 1 / 2.4) - .055)
    return y - tp * np.sin(2 * np.pi * y)


def _cong_bang(a, tp):
    """Như _cong nhưng tra bảng (chia theo căn bậc hai, 65536 nấc): nhanh hơn nhiều, lệch dưới 0,01 mức xám. Từ 4 trở lên đường cong đã nằm ngang."""
    bang = _cong(np.linspace(0, 1, 65536) ** 2 * 4, tp).astype(np.float32)
    return bang[(cv2.sqrt(np.clip(a, 0, 4)) * np.float32(65535 / 2) + .5).astype(np.uint16)]


def _nho(a, k=8):
    return cv2.resize(a, (a.shape[1] // k, a.shape[0] // k), interpolation=cv2.INTER_AREA)


def chup(a, t, mau_den, g):
    """a: (cao, rộng, 3) RGB tuyến tính. mau_den: màu của ánh sáng rọi xuống bàn (để cân trắng). Trả về hình BGR uint8 640 x 360 (chưa nén lần cuối)."""
    h, w = a.shape[:2]
    a = np.minimum(a, 12.0)
    if t["toi_goc"] > .01:
        y, x = np.ogrid[-1:1:h * 1j, -1:1:w * 1j]
        a = a * (1 - t["toi_goc"] * (x * x + y * y) / 2).astype(np.float32)[..., None]
    if t["dong"]:
        n, f = t["dong"]
        k = int(np.ceil(n)) | 1
        q = np.zeros((k, k), np.float32)
        e = np.array([np.cos(f), np.sin(f)]) * (k - 1) / 2
        cv2.line(q, np.round((k - 1) / 2 - e).astype(int).tolist(), np.round((k - 1) / 2 + e).astype(int).tolist(), 1, 1, cv2.LINE_AA)
        a = cv2.filter2D(a, -1, q / q.sum(), borderType=cv2.BORDER_REPLICATE)
    # quầng loá: một phần ánh sáng toả ra xa hơn mép
    n = _nho(a)
    q = .45 * cv2.GaussianBlur(n, (0, 0), 1.3) + .35 * cv2.GaussianBlur(n, (0, 0), 4.5) + .2 * n.mean((0, 1))
    a = cv2.GaussianBlur(a, (0, 0), t["nhoe"]) * (1 - t["loa"]) + cv2.resize(q, (w, h), interpolation=cv2.INTER_LINEAR) * t["loa"]
    # cân trắng: bù gần hết màu đèn, còn sót một ít
    c = np.asarray(mau_den, np.float32) / mau_den[1]
    k = c ** -t["bu_mau"] * np.exp(np.array([t["am"][0], 0, t["am"][1]]))
    a = a * k.astype(np.float32)
    # tự phơi sáng: tìm hệ số để độ sáng trung bình của hình đạt mức đặt
    n = _nho(a, 10)
    lo, hi = -9.0, 9.0
    for _ in range(14):
        m = (lo + hi) / 2
        if (_cong(n * 2 ** m, t["tuong_phan"]) @ Y).mean() * 255 < t["sang"]:
            lo = m
        else:
            hi = m
    lo -= t["giu_sang"] * max(np.log2(np.percentile(n @ Y, 97) * 2 ** lo), 0)      # bớt phơi khi có mảng cháy trắng
    y = _cong_bang(a * np.float32(2 ** lo), t["tuong_phan"]) * 255
    L = y @ Y
    if t["net"] > .02:                                           # làm nét của mạch xử lý hình
        d = L - cv2.GaussianBlur(L, (0, 0), 1.4)
        y += (d * t["net"])[..., None]
    y = L[..., None] + (y - L[..., None]) * t["bao_hoa"]
    z = g.standard_normal((h, w), np.float32)
    if t["min_hat"] > .35:
        z = cv2.GaussianBlur(z, (0, 0), t["min_hat"]); z /= z.std()
    m = cv2.resize(g.standard_normal((h // 3, w // 3, 3)).astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    y += (z * t["hat"])[..., None] * (1.25 - .5 * L / 255)[..., None] + m * (t["hat"] * t["hat_mau"])
    b = np.clip(y + .5, 0, 255).astype(np.uint8)[..., ::-1]
    b = cv2.imdecode(cv2.imencode(".jpg", b, [cv2.IMWRITE_JPEG_QUALITY, t["nen1"]])[1], 1)
    return cv2.resize(b, (W, H), interpolation=cv2.INTER_AREA if t["thu"] else cv2.INTER_LINEAR)


def ghi_nho(t):
    """Thông số chụp, dạng ghi được ra JSON."""
    return {k: (np.round(v, 3).tolist() if isinstance(v, np.ndarray) else round(v, 3) if isinstance(v, float) else v) for k, v in t.items()}
