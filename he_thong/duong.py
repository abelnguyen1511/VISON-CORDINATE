"""Mọi đường dẫn của hệ thống nằm ở đây, để cùng một bộ mã chạy được với nhiều chỗ đặt camera.

Mỗi chỗ đặt là một thư mục ("bộ"), mặc định chay/chuan. Trong đó: du_lieu/hai_cam.json và du_lieu/rieng (chương trình khoanh viền đọc), chinh_usb.json (ống kính camera trên),
hieu_chinh.json (hai camera đứng đâu). Các tệp này máy tự ghi lúc cân chỉnh. Đổi bộ: biến môi trường BO."""
import json
import os

O = os.path.dirname(os.path.abspath(__file__))
GOC = os.path.dirname(O)
BO = os.path.abspath(os.environ.get("BO") or os.path.join(GOC, "chay", "chuan"))
HAI_CAM = os.path.join(BO, "du_lieu", "hai_cam.json")
NEN_TRONG = os.path.join(BO, "du_lieu", "rieng", "nen_giay_cam0.png")
MANG = os.path.join(BO, "du_lieu", "mang", "mini_khoanh.engine")
CHINH_USB = os.path.join(BO, "chinh_usb.json")
HIEU_CHINH = os.path.join(BO, "hieu_chinh.json")


def doc(tep):
    with open(tep) as f:
        return json.load(f)


def ghi(tep, d):
    """Ghi trọn tệp rồi mới thay tệp cũ: chương trình khác không bao giờ đọc phải nửa tệp."""
    with open(tep + ".tam", "w") as f:
        json.dump(d, f)
    os.replace(tep + ".tam", tep)


def luoi_chuan():
    """Tờ lưới kẻ bằng máy (đúng 10 mm mỗi ô) hay kẻ bằng tay (số đo từng giao điểm nằm trong hai_cam.json)."""
    return doc(HAI_CAM).get("kieu") == "chuan"
