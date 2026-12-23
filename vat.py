"""
Tìm vật đặt trên tấm gỗ và tính toạ độ chân vật, chỉ từ một camera.

Làm như phông xanh quay phim: mặt gỗ chỉ có một màu nâu, chỗ nào không phải màu đó là vật. Không cần ảnh tấm gỗ lúc trống, nên
xê dịch tấm gỗ hay đổi đèn cũng không sao. Bóng đổ làm gỗ tối đi nhưng vẫn là màu gỗ nên không bị tính là vật.

Camera nhìn xiên nên vật cao bị "đổ dài" ra phía sau trên mặt gỗ. Chỗ chạm gỗ gần camera nhất thì luôn đúng; phần chân bị
khuất phía sau thì suy ra từ hình dáng (xem chan_vat).
"""
import cv2
import numpy as np

from luoi import chieu


# ================================================================ CHÂN VẬT
def chan_vat(vien, cam, cham_xa=False):
    """vien: đường viền của vật chiếu xuống mặt gỗ (Nx2, theo ô); cam: (x, y, cao) của camera, theo ô.

    Nhìn từ chân camera toả ra: mỗi hướng, vật che mặt gỗ từ chỗ chạm gần nhất tới chỗ tia nhìn lướt qua đỉnh vật chạm gỗ.
    Vật đứng thẳng thì 2 mép trái phải của nó là 2 đoạn thẳng đứng, chiều dài của chúng cho biết vật cao bao nhiêu, từ đó bỏ
    được phần "đổ dài" đi. cham_xa: phần trên của vật tràn ra ngoài tấm gỗ nên không biết nó cao tới đâu.
    """
    d = vien - cam[:2]
    r, goc = np.hypot(d[:, 0], d[:, 1]), np.arctan2(d[:, 1], d[:, 0])
    giua = np.angle(np.exp(1j * goc).mean())
    goc = np.angle(np.exp(1j * (goc - giua)))

    a0, a1 = np.percentile(goc, [0.5, 99.5])
    W = r.min() * (a1 - a0)                                         # bề ngang, đo ở chỗ chạm gỗ gần nhất
    m = cv2.moments(vien.astype(np.float32))
    he, truc = np.linalg.eigh(np.array([[m["mu20"], m["mu11"]], [m["mu11"], m["mu02"]]]) / max(m["m00"], 1e-9))
    thon = np.sqrt(he[1] / max(he[0], 1e-6))                        # vết dài gấp mấy lần bề rộng, và chéo bao nhiêu độ so với hướng nhìn
    cheo = np.degrees(np.arccos(min(abs(truc[:, 1] @ [np.cos(giua), np.sin(giua)]), 1)))
    n = int(np.clip(len(r) / 12, 8, 60))
    o = np.floor((goc - a0) / max(a1 - a0, 1e-6) * n).astype(int)
    trong = (o >= 0) & (o < n)
    gan, xa = np.full(n, np.inf), np.zeros(n)
    np.minimum.at(gan, o[trong], r[trong])
    np.maximum.at(xa, o[trong], r[trong])
    co = np.isfinite(gan) & (xa > gan)
    if co.sum() < 4:
        c = vien.mean(0)
        return dict(x=c[0], y=c[1], rong=W, sau=W, cao=None, kieu="nho", chan=vien[:: max(len(vien) // 40, 1)])
    i = np.arange(n)
    gan, xa = np.interp(i, i[co], gan[co]), np.interp(i, i[co], xa[co])
    L = np.log(xa / gan)
    # Bề dày chân vật giảm về 0 ở 2 mép trái phải (cong nếu chân tròn, thẳng nếu chân chữ nhật), còn phần đổ dài do chiều cao thì
    # mép nào cũng bằng nhau. Thử từng dáng chân để tách 2 phần đó, rồi lấy trung bình, dáng nào khớp hơn thì nặng hơn: chọn hẳn một
    # dáng thì ảnh nhiễu chút xíu là đổi dáng, làm toạ độ nhảy.
    u = (i + 0.5) / n
    lech, do = [], []
    for f in [np.sqrt(1 - (2 * u - 1) ** 2)] + [np.minimum(1, np.minimum(u, 1 - u) / p) for p in (0.02, 0.05, 0.09, 0.14, 0.2, 0.28, 0.36, 0.5)]:
        A = np.c_[f, np.ones(n)]
        he = np.maximum(np.linalg.lstsq(A, L, rcond=None)[0], 0)
        lech.append(np.abs(A @ he - L).mean())
        do.append(min(he[1], 0.95 * np.median(L)))
    tin = np.exp(-(np.array(lech) - min(lech)) / (0.25 * min(lech) + 0.004))
    dau = float(tin @ do / tin.sum())
    r0 = float(np.min(gan))
    nghieng = np.arctan2(cam[2], r0 + W / 2)                        # góc nhìn xuống
    dai = float(np.median((xa - gan)[n // 4: max(3 * n // 4, n // 4 + 1)]))
    sau = float(np.median((xa * np.exp(-dau) - gan)[n // 4: max(3 * n // 4, n // 4 + 1)]))
    kieu, cao = "dung", float(cam[2] * (1 - np.exp(-dau)))
    if thon > 5 and cheo <= 8 and W < 1.8:                          # que mảnh dọc theo hướng nhìn: coi như nằm, hiếm khi đứng
        kieu, cao, dau = "dung", W, float(-np.log(1 - min(W / cam[2], 0.5)))
    elif cham_xa and dai < 5 * W:
        kieu, cao, sau = "cao", None, min(sau, W)
    elif sau > 1.35 * W and 0.6 < dai / W * np.sin(nghieng) < 1.45:
        kieu, cao, sau = "tron", W, W                               # trong ảnh nó tròn: vật tròn, không phải vật dẹt nằm dọc theo hướng nhìn
    if kieu == "dung":
        xa2 = np.maximum(xa * np.exp(-dau), gan + 0.02)
        g = giua + a0 + (i + 0.5) / n * (a1 - a0)
        dt = (xa2 ** 2 - gan ** 2) / 2
        rc = 2 / 3 * (xa2 ** 3 - gan ** 3) / np.maximum(xa2 ** 2 - gan ** 2, 1e-9)
        tam = cam[:2] + (np.stack([np.cos(g), np.sin(g)], 1) * (rc * dt)[:, None]).sum(0) / dt.sum()
        chan = cam[:2] + np.concatenate([np.stack([np.cos(g), np.sin(g)], 1) * gan[:, None], (np.stack([np.cos(g), np.sin(g)], 1) * xa2[:, None])[::-1]])
    else:
        g = giua + (a0 + a1) / 2
        rn = float(np.median(gan[n // 3: max(2 * n // 3, n // 3 + 1)]))
        rc = rn + W / 2 * (np.tan(nghieng / 2) if kieu == "tron" else 1.0)
        tam = cam[:2] + rc * np.array([np.cos(g), np.sin(g)])
        t = np.linspace(0, 2 * np.pi, 41)[:-1]
        chan = tam + W / 2 * np.stack([np.cos(t), np.sin(t)], 1)
    return dict(x=float(tam[0]), y=float(tam[1]), rong=float(W), sau=sau, cao=cao, kieu=kieu, chan=chan)


# ================================================================ CHỖ NÀO KHÔNG PHẢI MÀU GỖ
class TimVat:
    """Làm việc trên ảnh khử méo thu nhỏ một nửa cho nhanh: ảnh 3 lớp Y, U, V, float32.

    H: ô -> pixel của ảnh thu nhỏ; cam: (x, y, cao) của camera, theo ô; anh: một ảnh lúc này, để xem mép gỗ ở đâu.
    """
    # Lệch màu tính theo độ đậm của màu gỗ: đen, trắng, xám lệch khoảng 1, chữ in trên gỗ lệch tới 0,6. Sáng, tối so với mức giữa của
    # mặt gỗ thì để rộng, chỉ để bắt vật cùng màu gỗ nhưng sáng hay tối hơn hẳn; bóng đổ không tới mức đó.
    # Da tay gần giống màu gỗ, chỉ đỏ hơn một chút (DA), gỗ trơn thì không bao giờ đỏ hơn tới mức đó.
    MAU, SANG, TOI, DA = 0.7, 1.5, 0.4, 0.3

    def __init__(self, H, cam, cot, hang, anh):
        self.H, self.Hi, self.cam, self.cot, self.hang = H, np.linalg.inv(H), cam, cot, hang
        self.co = anh.shape[1::-1]
        self.luoi = self._vung(0, cot, 0, hang).astype(bool)
        self.ra = np.zeros(4)
        self.do_mep(anh)

    def _vung(self, x0, x1, y0, y1):
        m = np.zeros(self.co[::-1], np.uint8)
        cv2.fillConvexPoly(m, np.round(chieu(self.H, [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]) * 16).astype(np.int32), 1, cv2.LINE_8, 4)
        return m

    def do_mep(self, anh):
        """Mặt gỗ còn ra ngoài lưới bao xa ở mỗi cạnh: tới chỗ hết gỗ, hoặc tới kẹp sắt. Lần đo sau rộng hơn thì lấy theo lần sau."""
        m, c, h = self.khac_go(anh)[2], self.cot, self.hang
        for canh in range(4):
            for d in np.arange(0.2, 2.6, 0.1):
                t = np.arange(0.5, (h if canh < 2 else c), 0.25)
                p = np.stack([np.full(len(t), (-d, c + d)[canh]), t] if canh < 2 else [t, np.full(len(t), (-d, h + d)[canh - 2])], 1)
                x, y = np.round(chieu(self.H, p)).astype(int).T
                trong = (x >= 0) & (y >= 0) & (x < self.co[0]) & (y < self.co[1])
                if (m[y[trong], x[trong]] == 0).sum() < 0.9 * len(t):
                    break
            self.ra[canh] = max(self.ra[canh], d - 0.35, 0.05)
        x0, x1, y0, y1 = -self.ra[0], c + self.ra[1], -self.ra[2], h + self.ra[3]
        self.mat = self._vung(x0, x1, y0, y1)
        # mép xa: vật chạm mép này là vật cao. Chạm các mép khác là tay, hoặc vật thò ra ngoài tấm gỗ
        self.xa = np.zeros_like(self.mat)
        a, b = np.round(chieu(self.H, [[x0, y1], [x1, y1]]) * 16).astype(int)
        cv2.line(self.xa, tuple(a.tolist()), tuple(b.tolist()), 1, 5, cv2.LINE_8, 4)
        self.canh = (self.mat - cv2.erode(self.mat, np.ones((3, 3), np.uint8), borderValue=0)) & (1 - self.xa)

    def khac_go(self, anh):
        """3 mặt nạ: các điểm không phải màu gỗ, các điểm giống da tay, các điểm chắc chắn là vật."""
        o = np.ones((5, 5), np.uint8)
        y = np.maximum(cv2.morphologyEx(anh[..., 0], cv2.MORPH_CLOSE, o) - 16, 4)       # đường kẻ, chữ in mảnh nên lấp được
        u, v = (cv2.blur(anh[..., k] - 128, (3, 3)) / y for k in (1, 2))                # chia cho độ sáng: bóng đổ không làm đổi màu
        um, vm, ym = (float(np.median(z[self.luoi])) for z in (u, v, y))
        dam = max(np.hypot(um, vm), 0.03)
        lech, do = np.hypot(u - um, v - vm) / dam, (v - vm) / dam
        r = y / ym
        chac = ((lech > self.MAU) | (do > self.DA) | (r > self.SANG) | (r < self.TOI)).astype(np.uint8)
        chac = cv2.morphologyEx(chac, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        # Ở gần chỗ chắc chắn là vật thì hạ ngưỡng xuống để ôm hết phần vật khuất sáng, ngả màu gỗ. Chỗ vừa hơi khác màu vừa tối đi là
        # bóng của vật, không lấy.
        quanh = cv2.dilate(chac, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 25)))
        hoi = (lech > 0.55) | ((lech > 0.38) & (r > 0.85)) | (do > 0.2) | (r > 1.12) | (r < 0.45)
        m = cv2.morphologyEx(chac | (quanh & hoi.astype(np.uint8)), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 7)))
        # đáy vật là chỗ bóng sát chân bắt đầu: lấp khoảng hở giữa phần đã khoanh và bóng, rồi bỏ bóng ra
        bong = quanh & (r < 0.87).astype(np.uint8) & (1 - m)
        m = cv2.morphologyEx(m | bong, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 9))) & (1 - bong)
        return cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)), ((do > 0.2) & (lech < 1)).astype(np.uint8), chac

    def tim(self, anh, nho_nhat=0.12):
        """Các vật trên mặt gỗ: [dict(x, y, rong, sau, cao, kieu, chan (đa giác, theo ô), vien (pixel), tam, ngoai)].

        tam: giữa vùng khoanh, theo ô, để bám vật qua các khung hình. ngoai: tay, hoặc vật thò ra ngoài tấm gỗ.
        """
        kq = []
        m, da, chac = self.khac_go(anh)
        for v in cv2.findContours(m & self.mat, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]:
            if len(v) < 8 or cv2.contourArea(v) < 8:
                continue
            b = chieu(self.Hi, v[:, 0].astype(float))
            if cv2.contourArea(b.astype(np.float32)) < nho_nhat:
                continue
            x, y, w, h = cv2.boundingRect(v)
            trong = cv2.drawContours(np.zeros((h, w), np.uint8), [v], 0, 1, -1, offset=(-x, -y))
            if (trong & chac[y:y + h, x:x + w]).sum() < 5:          # mảng chỉ hơi khác màu, không dính với vật nào
                continue
            cham = lambda z: int(z[v[:, 0, 1], v[:, 0, 0]].sum())
            d = chan_vat(b, self.cam, cham_xa=cham(self.xa) > 3)
            t = cv2.moments(v)
            ngoai = cham(self.canh) > max(4, 0.04 * len(v))
            if not ngoai and cham(self.xa) > 3:                     # chạm mép xa: vật cao, hay tay với từ phía đó sang
                ngoai = (trong & da[y:y + h, x:x + w]).sum() > 0.4 * trong.sum()
            d.update(vien=v[:, 0], tam=chieu(self.Hi, [[t["m10"] / t["m00"], t["m01"] / t["m00"]]])[0], ngoai=bool(ngoai))
            kq.append(d)
        return kq
