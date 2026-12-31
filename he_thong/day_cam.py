"""Đọc một camera nối qua ổ cắm Unix ("dây camera"). Mỗi khung: 24 byte đầu rồi tới hình, không có gì khác; phía đọc không gửi gì lại.
24 byte đầu: loại hình (4 chữ), rộng, cao (u16), số thứ tự, số byte (u32), giờ chụp (f64, CLOCK_MONOTONIC). Little endian. Bản Rust: `TuDay` trong rust/src/cam.rs."""
import socket
import struct

DAU = struct.Struct("<4sHHIId")


class Day:
    def __init__(s, duong, loai, co, cho=5.0):
        s.loai, s.co = loai, co
        s.s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        s.s.settimeout(cho)
        s.s.connect(duong)
        s.f = s.s.makefile("rb", 1 << 20)

    def _du(s, n):
        b = s.f.read(n)
        if len(b) != n:
            raise OSError("dây camera bị rút")
        return b

    def doc(s):
        """Khung kế tiếp: (byte của hình, giờ chụp, số thứ tự)."""
        loai, w, h, so, n, luc = DAU.unpack(s._du(DAU.size))
        if loai != s.loai or (w, h) != s.co or n > 4 * w * h:
            raise OSError("dây camera đưa hình %s %dx%d, cần %s %dx%d" % (loai.decode("latin1"), w, h, s.loai.decode(), *s.co))
        return s._du(n), luc, so

    def dong(s):
        try:
            s.f.close()
        finally:
            s.s.close()
