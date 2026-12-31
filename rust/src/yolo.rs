//! YOLO hoặc mạng mini của mình khoanh vật: nhìn cả bàn một lần, ra thẳng tên và mặt nạ từng vật đã học, khỏi phải hỏi từng điểm như SAM. Chỉ để thử: YOLO dùng giấy phép AGPL.
use std::ffi::{c_char, c_int, CString};
use std::path::Path;
use tam_go::hoi::{OCat, TraLoi};
use tam_go::tach::AnhYuv;

#[repr(C)]
struct Tho([u8; 0]);

extern "C" {
    fn yolo_mo(tep: *const c_char, loi: *mut c_char, n: c_int) -> *mut Tho;
    fn yolo_co(m: *const Tho, co: *mut c_int);
    fn yolo_anh(m: *mut Tho) -> *mut f32;
    fn yolo_chay(m: *mut Tho, o: *mut *const f32, p: *mut *const f32) -> c_int;
    fn yolo_dong(m: *mut Tho);
}

pub const TEP: &str = "yolo_khoanh.engine";
/// Đúng thứ tự lớp lúc train
pub const TEN: [&str; 2] = ["camera_mount", "but"];
/// Mạng mini (segment_mini_v2)
pub const TEP_MINI: &str = "mini_khoanh.engine";
const TEN_MINI: [&str; 3] = ["camera_mount", "but", "hop_tai_nghe"];
/// Ngưỡng tốt nhất trên tập val lúc chấm
const NGUONG_MINI: f32 = 0.46;
/// Phần hình có thật của ảnh đã nắn (x0, y0, x1, y1), đúng như lúc train
const VUNG: [usize; 4] = [188, 257, 1458, 971];
/// Trọn góc nhìn: lấy phần dưới của hình, tỉ lệ 16:9, chỗ có mặt bàn và vật.
const VUNG_TRON: [usize; 4] = [0, 309, 1640, 1232];

/// Camera đang chạy trọn góc nhìn (TAM_GO_TRON=1) hay chỉ phần giữa.
pub fn tron() -> bool {
    std::env::var("TAM_GO_TRON").is_ok_and(|v| v == "1")
}
const NGUONG: f32 = 0.45;
const TRUNG: f32 = 0.6;

pub struct Thay {
    pub ten: &'static str,
    pub tin: f32,
    /// Hộp trên ảnh: x0, y0, x1, y1
    pub hop: [f64; 4],
    pub t: TraLoi,
}

pub struct Yolo {
    m: *mut Tho,
    mini: bool,
    /// W, H, số hàng, số ô đoán, số mặt nạ gốc, Wm, Hm
    co: [usize; 7],
}

// mỗi lúc chỉ một luồng dùng (&mut self)
unsafe impl Send for Yolo {}

impl Drop for Yolo {
    fn drop(&mut self) {
        unsafe { yolo_dong(self.m) }
    }
}

/// Nội suy thẳng một chiều: lấy điểm i, i + 1 với phần của điểm sau.
fn bang(n: usize, buoc: f64, dau: f64, chia: f64, dai: usize) -> Vec<(usize, f32)> {
    (0..n).map(|i| {
        let x = (((i as f64 + 0.5) * buoc + dau) / chia - 0.5).clamp(0.0, dai as f64 - 1.001);
        (x as usize, x.fract() as f32)
    }).collect()
}

fn giao(a: &[f32; 4], b: &[f32; 4]) -> f32 {
    let g = (a[2].min(b[2]) - a[0].max(b[0])).max(0.0) * (a[3].min(b[3]) - a[1].max(b[1])).max(0.0);
    let s = |r: &[f32; 4]| (r[2] - r[0]) * (r[3] - r[1]);
    g / (s(a) + s(b) - g).max(1e-6)
}

impl Yolo {
    pub fn mo(muc: &Path, mini: bool) -> Result<Yolo, String> {
        let t = CString::new(muc.join(if mini { TEP_MINI } else { TEP }).to_string_lossy().as_bytes()).map_err(|e| e.to_string())?;
        let mut loi = vec![0u8; 400];
        let m = unsafe { yolo_mo(t.as_ptr(), loi.as_mut_ptr() as *mut c_char, loi.len() as c_int) };
        if m.is_null() {
            let n = loi.iter().position(|&c| c == 0).unwrap_or(0);
            return Err(String::from_utf8_lossy(&loi[..n]).into_owned());
        }
        let mut c = [0; 7];
        unsafe { yolo_co(m, c.as_mut_ptr()) };
        let y = Yolo { m, mini, co: c.map(|v| v as usize) };
        if if mini { y.co[3] != 6 || y.co[2] != y.co[4] } else { y.co[2] != 4 + TEN.len() + y.co[4] } {
            return Err("engine khoanh vật không đúng loại hoặc không đúng số lớp".into());
        }
        Ok(y)
    }

    /// Chạy mạng mini trên hình do `nap` ghi vào (ba lớp R G B từ 0 tới 1, cỡ w x h). Trả về các hàng 6 số (hộp, điểm, lớp), mặt nạ thô của từng hàng, và cỡ một mặt nạ.
    #[allow(dead_code)]
    pub fn chay_tho(&mut self, nap: impl FnOnce(&mut [f32], usize, usize)) -> Result<(&[f32], &[f32], usize, usize), String> {
        let [w, h, hang, so, goc, mw, mh] = self.co;
        // SAFETY: vùng ảnh vào do yolo_mo cấp, đúng 3 * w * h số; chỉ &mut self mới chạm tới
        nap(unsafe { std::slice::from_raw_parts_mut(yolo_anh(self.m), 3 * w * h) }, w, h);
        let (mut o, mut p) = (std::ptr::null(), std::ptr::null());
        // SAFETY: hai vùng ra do yolo_mo cấp, cỡ đúng như yolo_co báo, còn nguyên tới lần chạy sau
        unsafe {
            if yolo_chay(self.m, &mut o, &mut p) == 0 {
                return Err("GPU không chạy được mạng khoanh vật".into());
            }
            Ok((std::slice::from_raw_parts(o, hang * so), std::slice::from_raw_parts(p, goc * mw * mh), mw, mh))
        }
    }

    pub fn nhin(&mut self, a: &AnhYuv) -> Result<Vec<Thay>, String> {
        let [w, h, hang, so, goc, mw, mh] = self.co;
        let [x0, y0, x1, y1] = if tron() { VUNG_TRON } else { VUNG };
        if a.w < x1 || a.h < y1 {
            return Err("ảnh nhỏ hơn phần YOLO cần xem".into());
        }
        let (cw, ch) = ((x1 - x0) as f64, (y1 - y0) as f64);
        let k = (w as f64 / cw).min(h as f64 / ch);
        let (dw, dh) = ((cw * k).round() as usize, (ch * k).round() as usize);
        let (px, py) = ((w - dw) / 2, (h - dh) / 2);
        let (bx, by) = (cw / dw as f64, ch / dh as f64);
        // SAFETY: vùng ảnh vào do yolo_mo cấp, đúng 3 * w * h số; chỉ &mut self mới chạm tới
        let vao = unsafe { std::slice::from_raw_parts_mut(yolo_anh(self.m), 3 * w * h) };
        vao.fill(114.0 / 255.0);
        let (r, con) = vao.split_at_mut(w * h);
        let (g, b) = con.split_at_mut(w * h);
        // hình là Y U V dải đủ, như JPEG lúc train
        let (cot, hg) = (bang(dw, bx, x0 as f64, 1.0, a.w), bang(dh, by, y0 as f64, 1.0, a.h));
        let (cot2, hg2) = (bang(dw, bx, x0 as f64, 2.0, a.w / 2), bang(dh, by, y0 as f64, 2.0, a.h / 2));
        for j in 0..dh {
            let ((q, t), (q2, t2)) = (hg[j], hg2[j]);
            let (s0, s1) = (&a.y[q * a.w..][..a.w], &a.y[(q + 1) * a.w..][..a.w]);
            let (c0, c1) = (&a.uv[q2 * a.w..][..a.w], &a.uv[(q2 + 1) * a.w..][..a.w]);
            let d = (py + j) * w + px;
            let ra = r[d..][..dw].iter_mut().zip(&mut g[d..][..dw]).zip(&mut b[d..][..dw]);
            for (((r, g), b), ((i, p), (i2, p2))) in ra.zip(cot.iter().zip(&cot2)) {
                let lay = |s0: &[u8], s1: &[u8], i: usize, sau: usize, p: f32, t: f32| {
                    let (m, n) = (s0[i] as f32 * (1.0 - p) + s0[sau] as f32 * p, s1[i] as f32 * (1.0 - p) + s1[sau] as f32 * p);
                    m * (1.0 - t) + n * t
                };
                let y = lay(s0, s1, *i, i + 1, *p, t);
                let u = lay(c0, c1, 2 * i2, 2 * i2 + 2, *p2, t2) - 128.0;
                let v = lay(c0, c1, 2 * i2 + 1, 2 * i2 + 3, *p2, t2) - 128.0;
                *r = (y + 1.402 * v).clamp(0.0, 255.0) / 255.0;
                *g = (y - 0.344136 * u - 0.714136 * v).clamp(0.0, 255.0) / 255.0;
                *b = (y + 1.772 * u).clamp(0.0, 255.0) / 255.0;
            }
        }
        let (mut o, mut p) = (std::ptr::null(), std::ptr::null());
        // SAFETY: hai vùng ra do yolo_mo cấp, cỡ đúng như yolo_co báo, còn nguyên tới lần chạy sau
        let (o, p) = unsafe {
            if yolo_chay(self.m, &mut o, &mut p) == 0 {
                return Err("GPU không chạy được YOLO".into());
            }
            (std::slice::from_raw_parts(o, hang * so), std::slice::from_raw_parts(p, goc * mw * mh))
        };
        let mut ds: Vec<(usize, f32, usize, [f32; 4])> = vec![];
        if self.mini {
            // mỗi hàng một vật: hộp, điểm, lớp
            for (q, v) in o.chunks_exact(6).enumerate().filter(|t| t.1[4] > NGUONG_MINI) {
                ds.push(((v[5] as usize).min(TEN_MINI.len() - 1), v[4], q, [v[0], v[1], v[2], v[3]]));
            }
        }
        for l in 0..if self.mini { 0 } else { TEN.len() } {
            for (q, tin) in o[(4 + l) * so..][..so].iter().enumerate().filter(|t| *t.1 > NGUONG) {
                let [x, y, bw, bh] = [0, 1, 2, 3].map(|i| o[i * so + q]);
                ds.push((l, *tin, q, [x - bw / 2.0, y - bh / 2.0, x + bw / 2.0, y + bh / 2.0]));
            }
        }
        ds.sort_by(|a, b| b.1.total_cmp(&a.1));
        let mut giu: Vec<(usize, f32, usize, [f32; 4])> = vec![];
        for d in ds {
            if giu.len() < 30 && !giu.iter().any(|g| g.0 == d.0 && giao(&g.3, &d.3) > TRUNG) {
                giu.push(d);
            }
        }
        // mặt nạ trải trên ảnh vào của mạng, nới thành ô vuông cho vừa TraLoi
        let n = mw.max(mh);
        let o_cat = OCat { x0: x0 as f64 - px as f64 * bx, y0: y0 as f64 - py as f64 * by, canh: n as f64 * (w as f64 / mw as f64) * bx };
        Ok(giu.into_iter().map(|(lop, tin, q, r)| {
            let mut m = vec![-20f32; n * n];
            for j in 0..mh {
                m[j * n..][..mw].fill(0.0);
            }
            if self.mini {
                let p = &p[q * mw * mh..][..mw * mh];
                (0..mh).for_each(|j| m[j * n..][..mw].copy_from_slice(&p[j * mw..][..mw]));
            }
            for c in 0..if self.mini { 0 } else { goc } {
                let (he, p) = (o[(4 + TEN.len() + c) * so + q], &p[c * mw * mh..][..mw * mh]);
                for j in 0..mh {
                    m[j * n..][..mw].iter_mut().zip(&p[j * mw..][..mw]).for_each(|(m, p)| *m += he * p);
                }
            }
            let hop = [0, 1, 2, 3].map(|i| if i % 2 == 0 { x0 as f64 + (r[i] as f64 - px as f64) * bx } else { y0 as f64 + (r[i] as f64 - py as f64) * by });
            let hop = [hop[0].max(x0 as f64), hop[1].max(y0 as f64), hop[2].min(x1 as f64), hop[3].min(y1 as f64)];
            Thay { ten: if self.mini { TEN_MINI[lop] } else { TEN[lop] }, tin, hop, t: TraLoi { o: o_cat, canh: n, m, tin } }
        }).collect())
    }
}
