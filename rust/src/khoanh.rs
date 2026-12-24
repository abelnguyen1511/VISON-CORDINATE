//! Mạng khoanh vật (EfficientViT-SAM) chạy trên GPU. Đưa cho nó một ô ảnh vuông và vài câu hỏi ("vật nằm gọn trong hộp này", "điểm này thuộc vật, điểm kia thì
//! không"), nó khoanh trọn vật đó, kể cả vật trong suốt mà so với giấy trống thì chỉ thấy được vài mảnh. Hỏi gì và chọn câu trả lời nào: xem `tam_go::hoi`.
use crate::mang::sang_bgr;
use std::ffi::{c_char, c_int, CString};
use std::path::Path;
use tam_go::hoi::{CauHoi, OCat, TraLoi};
use tam_go::tach::AnhYuv;

#[repr(C)]
struct Tho([u8; 0]);

extern "C" {
    fn khoanh_mo(nhin: *const c_char, hoi: *const c_char, loi: *mut c_char, n: c_int) -> *mut Tho;
    fn khoanh_co(m: *const Tho, n: *mut c_int, cau: *mut c_int, cho: *mut c_int, canh: *mut c_int);
    fn khoanh_anh(m: *mut Tho) -> *mut u8;
    fn khoanh_diem(m: *mut Tho) -> *mut f32;
    fn khoanh_nhan(m: *mut Tho) -> *mut f32;
    fn khoanh_nhin(m: *mut Tho) -> c_int;
    fn khoanh_hoi(m: *mut Tho, mat: *mut *const f32, tin: *mut *const f32) -> c_int;
    fn khoanh_dong(m: *mut Tho);
}

pub struct Khoanh {
    m: *mut Tho,
    /// Cạnh ô ảnh đưa vào
    n: usize,
    /// Mỗi lượt hỏi được mấy câu, mỗi câu mấy chỗ điểm
    pub cau: usize,
    pub cho: usize,
    /// Cạnh mặt nạ trả về
    canh: usize,
}

// chỉ một luồng giữ và dùng nó
unsafe impl Send for Khoanh {}

impl Drop for Khoanh {
    fn drop(&mut self) {
        unsafe { khoanh_dong(self.m) }
    }
}

/// Toạ độ trong câu hỏi tính theo ô ảnh cạnh 1024, dù ảnh đưa vào nhỏ hơn.
const THUOC: f64 = 1024.0;

impl Khoanh {
    /// Hai engine nằm trong cùng thư mục: khoanh_nhin.engine và khoanh_hoi.engine.
    pub fn mo(muc: &Path) -> Result<Khoanh, String> {
        let t = |s: &str| CString::new(muc.join(s).to_string_lossy().as_bytes()).map_err(|e| e.to_string());
        let (a, b) = (t(TEP[0])?, t(TEP[1])?);
        let mut loi = vec![0u8; 400];
        let m = unsafe { khoanh_mo(a.as_ptr(), b.as_ptr(), loi.as_mut_ptr() as *mut c_char, loi.len() as c_int) };
        if m.is_null() {
            let n = loi.iter().position(|&c| c == 0).unwrap_or(0);
            return Err(String::from_utf8_lossy(&loi[..n]).into_owned());
        }
        let mut c = [0; 4];
        unsafe { khoanh_co(m, &mut c[0], &mut c[1], &mut c[2], &mut c[3]) };
        let [n, cau, cho, canh] = c.map(|v| v as usize);
        Ok(Khoanh { m, n, cau, cho, canh })
    }

    /// Nhìn ô `o` của ảnh rồi trả lời các câu hỏi. Mỗi câu có bốn câu trả lời: cả vật, hay chỉ một phần của nó.
    pub fn hoi(&mut self, a: &AnhYuv, o: &OCat, cau: &[CauHoi]) -> Result<Vec<TraLoi>, String> {
        let n = self.n;
        unsafe {
            sang_bgr(a, [o.x0, o.y0, o.canh, o.canh], n, n, std::slice::from_raw_parts_mut(khoanh_anh(self.m), 3 * n * n));
            if khoanh_nhin(self.m) == 0 {
                return Err("GPU không chạy được mạng khoanh vật".into());
            }
        }
        self.hoi_them(o, cau)
    }

    /// Hỏi thêm về ô ảnh vừa nhìn, khỏi nhìn lại.
    pub fn hoi_them(&mut self, o: &OCat, cau: &[CauHoi]) -> Result<Vec<TraLoi>, String> {
        let tong = self.cau * self.cho;
        unsafe {
            let (diem, nhan) = (std::slice::from_raw_parts_mut(khoanh_diem(self.m), 2 * tong), std::slice::from_raw_parts_mut(khoanh_nhan(self.m), tong));
            let mut ra = vec![];
            for lo in cau.chunks(self.cau) {
                diem.fill(0.0);
                nhan.fill(-1.0);
                for (i, c) in lo.iter().enumerate() {
                    for (j, (x, y, l)) in c.iter().take(self.cho).enumerate() {
                        let k = i * self.cho + j;
                        (diem[2 * k], diem[2 * k + 1]) = (((x + 0.5 - o.x0) / o.canh * THUOC) as f32, ((y + 0.5 - o.y0) / o.canh * THUOC) as f32);
                        nhan[k] = *l as f32;
                    }
                }
                let (mut mat, mut tin) = (std::ptr::null(), std::ptr::null());
                if khoanh_hoi(self.m, &mut mat, &mut tin) == 0 {
                    return Err("GPU không chạy được mạng khoanh vật".into());
                }
                let co = self.canh * self.canh;
                for i in 0..4 * lo.len() {
                    ra.push(TraLoi { o: *o, canh: self.canh, m: std::slice::from_raw_parts(mat.add(i * co), co).to_vec(), tin: *tin.add(i) });
                }
            }
            Ok(ra)
        }
    }
}

pub const TEP: [&str; 2] = ["khoanh_nhin.engine", "khoanh_hoi.engine"];
