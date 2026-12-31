"""Dựng thư mục của một bộ camera (duong.py) nếu chưa có. Chưa cân chỉnh thì mọi số đều là số danh định của ống kính (camera.json), chưa biết camera đứng ở đâu.

    python chuan_bi.py                        bộ lưới chuẩn (BO, mặc định chay/chuan)
    python chuan_bi.py --ke-tay <thư mục>     bộ giấy kẻ tay: lấy lại số đo cũ trong <thư mục>/du_lieu (hai_cam.json và ảnh giấy trống rieng/nen_giay_cam0.png)
"""
import os
import shutil
import sys
import time

import cv2
import numpy as np

import duong

COT, HANG, GIUA = 20, 28, [100, 130, 0]          # mảng lưới nền mà vien theo dõi: 20 x 28 ô, x -100..100, y -130..150 mm


def mang(tu):
    """Nối các tệp mạng đã biên dịch (.engine) vào bộ này. tu: thư mục đang có chúng."""
    dich = os.path.join(duong.BO, "du_lieu", "mang")
    if os.path.exists(os.path.join(dich, "mini_khoanh.engine")):
        return
    for t in (tu, os.path.join(duong.GOC, "du_lieu", "mang")):
        if t and os.path.exists(os.path.join(t, "mini_khoanh.engine")):
            if os.path.islink(dich):
                os.unlink(dich)
            os.symlink(os.path.abspath(t), dich)
            return
    sys.exit("Thiếu mạng khoanh vật mini_khoanh.engine. Chỉ chỗ bằng biến MANG=<thư mục có tệp đó>, hoặc chép vào du_lieu/mang.")


def chuan():
    c = duong.doc(os.path.join(duong.O, "camera.json"))
    diem = [[i, j, 0] for i in range(COT + 1) for j in range(HANG + 1)]
    # camera chưa biết đứng đâu: để tạm một chỗ bất kỳ, cân chỉnh xong mới có số thật
    R = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float)
    n = c["ngang"]
    duong.ghi(duong.HAI_CAM, dict(ngay=time.strftime("%Y-%m-%d"), kieu="chuan", can_chinh=False, don_vi="cm", cot=COT, hang=HANG, giua=GIUA, chinh=0, diem=diem,
                                  cam={"0": dict(K=n["K"], R=R.tolist(), t=[-9.5, 5, 10], D=n["D"])}))
    if not os.path.exists(duong.CHINH_USB):
        duong.ghi(duong.CHINH_USB, dict(co=c["tren"]["co"], K=c["tren"]["K"], d=c["tren"]["D"], cach="số danh định"))
    w, h = n["co"]
    cv2.imwrite(duong.NEN_TRONG, np.full((h, w, 3), 128, np.uint8))


def ke_tay(tu):
    j = duong.doc(os.path.join(tu, "du_lieu", "hai_cam.json"))
    j.update(kieu="ke_tay", chinh=0, cam={"0": j["cam"]["0"]})        # chỉ dùng một camera nhìn ngang
    shutil.copy(os.path.join(tu, "du_lieu", "rieng", "nen_giay_cam0.png"), duong.NEN_TRONG)
    c = duong.doc(os.path.join(duong.O, "camera.json"))["tren"]
    if not os.path.exists(duong.CHINH_USB):
        duong.ghi(duong.CHINH_USB, dict(co=c["co"], K=c["K"], d=c["D"], cach="số danh định"))
    duong.ghi(duong.HAI_CAM, j)


if __name__ == "__main__":
    os.makedirs(os.path.join(duong.BO, "du_lieu", "rieng"), exist_ok=True)
    mang(os.environ.get("MANG"))
    if not os.path.exists(duong.HAI_CAM):
        ke_tay(sys.argv[2]) if sys.argv[1:2] == ["--ke-tay"] else chuan()
        print("Đã dựng", duong.BO)
