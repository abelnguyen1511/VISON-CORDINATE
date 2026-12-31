"""Chỉnh chỗ trượt dọc thân và chiều đầu đuôi của bút bằng hình camera trên.

Nút bút trong suốt nên viền hay bị hụt một đầu, khối khớp theo viền thì trượt dọc thân, có khi còn ngược đầu. Nhìn từ trên xuống thì các đoạn của bút
(nút trong thì mờ, từ nhãn tới côn thì đậm) khác nhau rõ: cắt một dải hình dọc thân rồi trượt mẫu đậm nhạt trên đó, chỗ giống nhất là chỗ của bút.
Phần đậm được cắt ngọn cho bằng nhau, vì đèn loá trên nhãn làm độ đậm trong thân đổi theo chỗ nằm.
"""
import cv2
import numpy as np

DOAN = dict(but=[(0, 3.2, .5), (3.2, 110, 1.), (110, 123, .42)])       # cách đầu kim (mm), độ đậm; mốc từ chi_tiet/but/so_do.json
DAI = dict(but=123.0)
BUOC = .5                                       # mm mỗi điểm trên dải
TRUOT = 28.0                                    # tìm trong khoảng này mm về mỗi phía
LECH = .12                                      # lệch mẫu quá chừng này thì không tin
HON = 1.15                                      # chiều ngược lại phải lệch hơn ít nhất chừng này lần


def _mau(ten):
    L = DAI[ten]
    s = np.arange(-L / 2 - 14, L / 2 + 14, BUOC) + BUOC / 2      # đầu kim ở +L/2; thêm 14 mm giấy trống mỗi đầu
    m = np.full(len(s), .1)
    for a, b, v in DOAN[ten]:
        m[(L / 2 - s >= a) & (L / 2 - s < b)] = v
    m = np.convolve(np.pad(m, 4, "edge"), np.ones(9) / 9, "same")[4:-4]
    return m


MAU = {k: _mau(k) for k in DOAN}


def dai_than(a, u, p):
    """Độ khác nền dọc thân bút. a: hình gốc của camera trên (BGR); u: K d R t; p: x y yaw, z_than là độ cao của trục bút (không có thì coi như nằm sát giấy)."""
    n = len(MAU[p["ten"]]) + int(2 * TRUOT / BUOC)
    s, g = np.meshgrid((np.arange(n) - (n - 1) / 2) * BUOC, np.arange(-19, 19.1, 1.0))
    c, k = np.cos(np.radians(p["yaw"])), np.sin(np.radians(p["yaw"]))
    X = np.c_[(p["x"] + s * c - g * k).ravel(), (p["y"] + s * k + g * c).ravel(), np.full(s.size, p.get("z_than", 5.0))]
    m = cv2.projectPoints(X, cv2.Rodrigues(u["R"])[0], u["t"], u["K"], u["d"])[0][:, 0].astype(np.float32).reshape(*s.shape, 2)
    b = cv2.cvtColor(cv2.remap(a, m[..., 0], m[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE), cv2.COLOR_BGR2LAB).astype(np.float32)
    d = np.linalg.norm((b - np.median(np.r_[b[:9], b[-9:]], 0)) * [.7, 1.5, 1.5], axis=2)
    return d[14:25].mean(0)


def do_lech(a, u, p):
    """Hai chiều đầu đuôi, chiều khớp hơn đứng trước: (lệch mẫu, trượt dọc mm, có quay đầu không, có nằm trọn trong khoảng tìm không)."""
    d, ra = dai_than(a, u, p), []
    d = np.minimum(d / max(.6 * np.median(np.sort(d)[len(d) // 2:]), 12), 1)
    for dao in (False, True):
        m = MAU[p["ten"]][::-1] if dao else MAU[p["ten"]]
        e = np.sqrt(((np.lib.stride_tricks.sliding_window_view(d, len(m)) - m) ** 2).mean(1))
        i = int(e.argmin())
        ra.append((float(e[i]), (i - (len(e) - 1) / 2) * BUOC, dao, 0 < i < len(e) - 1))
    return sorted(ra)


def chinh(a, u, p, dao_cu=None):
    """Trả về (trượt dọc bao nhiêu mm theo chiều của p, có phải quay đầu không, lệch mẫu bao nhiêu), hoặc None khi không chắc (bị che, có vật sát bên).
    dao_cu: chiều đã biết chắc từ lần đo trước, dùng khi lần này hai chiều khớp ngang nhau."""
    L = do_lech(a, u, p)
    if L[1][0] < HON * L[0][0]:
        L = [l for l in L if l[2] == dao_cu]
    return (L[0][1], L[0][2], L[0][0]) if L and L[0][3] and L[0][0] <= LECH else None


def dat(p, t, dao):
    """Chỗ nằm mới của bút sau khi chỉnh."""
    c, k = np.cos(np.radians(p["yaw"])), np.sin(np.radians(p["yaw"]))
    return dict(p, x=p["x"] + t * c, y=p["y"] + t * k, yaw=(p["yaw"] + (360 if dao else 180)) % 360 - 180)


def tim(a, u, ten, x, y, tam=70.0):
    """Tìm bút trên hình camera trên quanh chỗ (x, y), khi viền của camera trái hụt hay thừa quá nên khối không khớp được. Trả về dict x y yaw lech sai_doc, hoặc None."""
    n = int(tam)
    X, Y = np.meshgrid(np.arange(x - n, x + n + 1.), np.arange(y + n, y - n - 1., -1.))
    m = cv2.projectPoints(np.c_[X.ravel(), Y.ravel(), np.full(X.size, 5.)], cv2.Rodrigues(u["R"])[0], u["t"], u["K"], u["d"])[0][:, 0].astype(np.float32).reshape(*X.shape, 2)
    b = cv2.cvtColor(cv2.remap(a, m[..., 0], m[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE), cv2.COLOR_BGR2LAB)
    nen = np.dstack([cv2.medianBlur(b[..., i], 61) for i in range(3)]).astype(np.float32)
    d = np.linalg.norm((b.astype(np.float32) - nen) * [.7, 1.5, 1.5], axis=2)
    ra = []
    for nguong in (25, 38):                         # ngưỡng cao tách được bút khỏi bóng hay vật sát bên
        k, l, st, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx((d > nguong).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)))
        for i in range(1, k):
            if not 350 < st[i][4] < 2600:
                continue
            q = np.argwhere(l == i)[:, ::-1].astype(np.float32)
            r = cv2.minAreaRect(q)
            if max(r[1]) < 55 or min(r[1]) > 24:
                continue
            g = q.mean(0)
            v = np.linalg.svd(q - g, full_matrices=False)[2][0]
            p = dict(ten=ten, x=float(x - n + g[0]), y=float(y + n - g[1]), yaw=float(np.degrees(np.arctan2(-v[1], v[0]))))
            (e, t, dao, trong), kia = do_lech(a, u, p)
            if e > LECH or not trong:
                continue
            ro = kia[0] >= HON * e                  # không rõ đầu nào là đầu kim: lấy giữa hai cách đặt, sai dọc nhiều hơn
            ra.append(dict(dat(p, t if ro else (t + kia[1]) / 2, dao), lech=e, sai_doc=3.0 if ro else 3.0 + abs(t - kia[1]) / 2))
        if ra:
            break
    return min(ra, key=lambda p: p["lech"]) if ra else None
