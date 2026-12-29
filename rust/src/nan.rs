//! Khử méo ống kính trên GPU (cpp/nan.cpp). GPU hỏng thì `KhuMeo` trên CPU làm thay.
use tam_go::giay::{CAO, RONG};
use tam_go::hinh_hoc::M3;
use tam_go::meo::{Lop, Meo};
use tam_go::tach::AnhYuv;

extern "C" {
    fn nan_mo(kd: *const f64, vao: *const i32, ra: *const i32) -> *mut libc::c_void;
    fn nan_chay(x: *mut libc::c_void, y: *const u8, by: i32, uv: *const u8, buv: i32, ry: *mut u8, ruv: *mut u8, buoc: i32) -> i32;
    fn nan_dong(x: *mut libc::c_void);
}

pub struct NanGpu {
    x: *mut libc::c_void,
    /// Cỡ hình camera đưa vào
    co: (usize, usize),
}

// SAFETY: mỗi lúc chỉ một luồng dùng (&mut self), và nan_chay tự đặt lại ngữ cảnh VPI cho luồng đang gọi
unsafe impl Send for NanGpu {}

impl NanGpu {
    /// Camera chỉ đưa phần (x, y, w, h) của ảnh gốc. Không mở được thì None.
    pub fn moi(k: &M3, d: &Meo, chi: [usize; 4]) -> Option<NanGpu> {
        let kd: Vec<f64> = k.iter().chain(d).copied().collect();
        // khử méo xê dịch mép vài pixel; mỗi chiều phải chia hết cho 16
        let (x0, y0) = (chi[0].saturating_sub(32) / 32 * 32, chi[1].saturating_sub(32) / 32 * 32);
        let (w, h) = ((chi[0] + chi[2] + 32 - x0).next_multiple_of(64), (chi[1] + chi[3] + 32 - y0).next_multiple_of(16));
        if x0 + w > RONG || y0 + h > CAO {
            return None;
        }
        let (vao, ra) = (chi.map(|v| v as i32), [x0, y0, w, h].map(|v| v as i32));
        // SAFETY: kd có 14 số, vao và ra mỗi cái 4 số; nan_mo chép lại hết
        let x = unsafe { nan_mo(kd.as_ptr(), vao.as_ptr(), ra.as_ptr()) };
        (!x.is_null()).then_some(NanGpu { x, co: (chi[2], chi[3]) })
    }

    /// false: không nắn được, `ra` chưa dùng được.
    pub fn ca(&mut self, y: Lop, uv: Lop, ra: &mut AnhYuv) -> bool {
        let (w, h) = self.co;
        if (y.w, y.h) != (w, h) || (uv.w, uv.h) != (w / 2, h / 2) || y.buoc < w || uv.buoc < w || y.d.len() < (h - 1) * y.buoc + w || uv.d.len() < (h / 2 - 1) * uv.buoc + w {
            return false;
        }
        if (ra.w, ra.h, ra.y.len(), ra.uv.len()) != (RONG, CAO, RONG * CAO, RONG * CAO / 2) {
            // ngoài phần camera thấy là màu xám đều, như KhuMeo; ảnh dùng lại thì đã có sẵn
            *ra = AnhYuv { w: RONG, h: CAO, y: vec![110; RONG * CAO], uv: vec![128; RONG * CAO / 2] };
        }
        // SAFETY: đã kiểm tra cỡ hình vào; `moi` bảo đảm khung ra nằm trong RONG x CAO
        unsafe { nan_chay(self.x, y.d.as_ptr(), y.buoc as i32, uv.d.as_ptr(), uv.buoc as i32, ra.y.as_mut_ptr(), ra.uv.as_mut_ptr(), RONG as i32) == 0 }
    }
}

impl Drop for NanGpu {
    fn drop(&mut self) {
        // SAFETY: x do nan_mo cấp, chỉ đóng một lần
        unsafe { nan_dong(self.x) }
    }
}
