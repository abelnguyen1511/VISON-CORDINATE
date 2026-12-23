//! Nén JPEG cho hình trên web.
use tam_go::tach::AnhYuv;

extern "C" {
    fn nen_jpeg(y: *const u8, uv: *const u8, w: i32, h: i32, buoc: i32, chat_luong: i32, ra: *mut *mut u8) -> libc::c_ulong;
}

pub fn jpeg(a: &AnhYuv, chat_luong: i32) -> Vec<u8> {
    if a.w < 2 || a.h < 2 {
        return vec![];
    }
    let mut p = std::ptr::null_mut();
    // SAFETY: AnhYuv luôn có đủ w * h byte Y và w * h / 2 byte UV; vùng trả về do malloc cấp, chép ra rồi trả lại
    unsafe {
        let n = nen_jpeg(a.y.as_ptr(), a.uv.as_ptr(), a.w as i32, a.h as i32, a.w as i32, chat_luong, &mut p);
        if p.is_null() {
            return vec![];
        }
        let v = std::slice::from_raw_parts(p, n as usize).to_vec();
        libc::free(p as *mut libc::c_void);
        v
    }
}
