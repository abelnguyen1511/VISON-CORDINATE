//! Hai camera: nhận hình, xem hình có đổi không, và đưa khung mới cho ai cần. Hình đứng yên mà không ai cần thì không chép, không giải nén gì.
//!   NGUON_NGANG   csi:<số cảm biến> hoặc ong:<đường tới ổ cắm>            hình NV12 1640 x 1232
//!   NGUON_TREN    usb, usb:/dev/videoN hoặc ong:<đường tới ổ cắm>        hình JPEG 1280 x 720, giữ nguyên như camera gửi
//! Từ chỗ nhận được khung hình trở đi, mọi nguồn đi chung một đường.
use super::bo::{Anh, MauTren, Nua, LAY, RT, VUNG};
use super::nhin::AnhXam;
use super::toan::M3;
use crate::cam::{bay_gio, NguonVien, CAO, DAU_KHUNG, RONG};
use crate::DUNG;
use std::collections::VecDeque;
use std::ffi::{c_char, c_int, CString};
use std::io::Read;
use std::os::unix::net::UnixStream;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::time::Duration;
use tam_go::meo::Lop;

extern "C" {
    fn jpg_ba_lop(b: *const u8, n: libc::c_ulong, w: c_int, h: c_int, y: *mut u8, u: *mut u8, v: *mut u8, cw: *mut c_int, ch: *mut c_int) -> c_int;
    fn jpg_xam8(b: *const u8, n: libc::c_ulong, ra: *mut u8, w: c_int, h: c_int) -> c_int;
    fn usb_mo(ten: *const c_char, w: c_int, h: c_int, fps: c_int, loi: *mut c_char, nl: c_int) -> *mut Tho;
    fn usb_doc(u: *mut Tho, ra: *mut u8, co: usize, ms: c_int) -> libc::c_long;
    fn usb_dong(u: *mut Tho);
}
#[repr(C)]
struct Tho([u8; 0]);

/// Quá chừng này giây không có khung mới thì coi như hình đứng lại
pub const DUNG_LAI: f64 = 0.5;

pub struct Khung {
    pub d: Vec<u8>,
    /// Lúc chụp
    pub luc: f64,
}
#[derive(Default)]
pub struct TinhTrang {
    pub khung: Option<Arc<Khung>>,
    /// Khung gần nhất tới lúc nào; hình đổi lần cuối lúc nào; đổi khắp hình (camera bị chạm, tắt đèn) lần cuối lúc nào
    pub toi: f64,
    pub doi: f64,
    pub lac: f64,
    nhip: VecDeque<f64>,
    loi: Option<String>,
}
impl TinhTrang {
    pub fn fps(&self) -> f64 {
        let n = bay_gio();
        self.nhip.iter().filter(|l| n - **l < 1.).count() as f64
    }
    /// Vì sao lúc này không dùng được camera.
    pub fn hong(&self) -> Option<String> {
        self.loi.clone().or_else(|| (bay_gio() - self.toi > DUNG_LAI).then(|| if self.toi > 0. { "hình đứng lại" } else { "chưa có hình" }.into()))
    }
}
/// Ai chờ hình đổi thì ngủ ở đây.
#[derive(Default)]
pub struct Chuong(Mutex<u64>, Condvar);
impl Chuong {
    pub fn reo(&self) {
        *self.0.lock().unwrap() += 1;
        self.1.notify_all();
    }
    /// Ngủ chừng này giây. Có `da` thì chuông reo thêm lần nữa sau lần thứ `da` là dậy ngay. Trả về đã reo mấy lần.
    pub fn cho(&self, da: Option<u64>, giay: f64) -> u64 {
        let t = Duration::from_secs_f64(giay.max(0.));
        match da {
            Some(da) => *self.1.wait_timeout_while(self.0.lock().unwrap(), t, |n| *n == da).unwrap().0,
            None => {
                std::thread::sleep(t);
                *self.0.lock().unwrap()
            }
        }
    }
}
#[derive(Default)]
pub struct Mat {
    t: Mutex<TinhTrang>,
    co: Condvar,
    /// Có người đang chờ khung kế tiếp
    xin: AtomicBool,
}
impl Mat {
    pub fn xem(&self) -> MutexGuard<'_, TinhTrang> {
        self.t.lock().unwrap()
    }
    pub fn xin(&self) {
        self.xin.store(true, Ordering::Relaxed);
    }
    /// Khung chụp sau lúc `sau`; không có sẵn thì chờ, lâu nhất chừng này giây.
    pub fn khung(&self, sau: f64, cho: f64) -> Option<Arc<Khung>> {
        let (het, mut t) = (bay_gio() + cho, self.xem());
        loop {
            if let Some(k) = t.khung.as_ref().filter(|k| k.luc > sau) {
                return Some(k.clone());
            }
            let con = het - bay_gio();
            if con <= 0. || t.loi.is_some() {
                return None;
            }
            self.xin();
            t = self.co.wait_timeout(t, Duration::from_secs_f64(con.min(0.2))).unwrap().0;
        }
    }
    fn hong(&self, e: String) {
        let mut t = self.xem();
        if t.loi.as_ref() != Some(&e) {
            eprintln!("camera: {e}");
        }
        t.loi = Some(e);
        self.co.notify_all();
    }
    /// Một khung vừa tới. doi: 0 không đổi, 1 có chỗ đổi, 2 đổi khắp hình. chep: lấy dữ liệu, chỉ gọi khi cần.
    fn nhan(&self, luc: f64, doi: u8, chuong: &Chuong, chep: impl FnOnce() -> Vec<u8>) {
        let dang_doi = doi > 0 || luc - self.xem().doi < 0.35;
        let khung = (self.xin.swap(false, Ordering::Relaxed) || dang_doi).then(|| Arc::new(Khung { d: chep(), luc }));
        let mut t = self.xem();
        (t.toi, t.loi) = (bay_gio(), None);
        let toi = t.toi;
        t.nhip.push_back(toi);
        while t.nhip.front().is_some_and(|l| toi - l > 1.) {
            t.nhip.pop_front();
        }
        if doi > 0 {
            t.doi = luc;
        }
        if doi > 1 {
            t.lac = luc;
        }
        if khung.is_some() {
            t.khung = khung;
            self.co.notify_all();
        }
        drop(t);
        if doi > 0 {
            chuong.reo();
        }
    }
}

/// Cảnh có đổi không, xem trên hình thô (trung bình từng ô), so với hình thô lúc trước.
/// Mép một vật tối trên giấy trắng nhích nửa pixel là các ô dọc mép đổi chừng 5 mức. Nhiễu đo trên hai camera thật: ô đổi nhiều nhất trong cả hình là 2,2 mức (ngang), 3 tới 4 mức (trên),
/// và chỉ lẻ loi từng ô, nên phải có hai ô cùng đổi mới tính.
#[derive(Default)]
struct Moc {
    o: Vec<f32>,
    luc: f64,
}
impl Moc {
    fn so(&mut self, o: Vec<f32>, luc: f64) -> u8 {
        let mut ra = 2;
        if self.o.len() == o.len() {
            // đèn hay camera làm cả hình sáng lên tối đi đều thì không tính; hình càng nhiễu thì ngưỡng càng cao
            let n = o.len() as f32;
            let tb = o.iter().zip(&self.o).map(|(a, b)| a - b).sum::<f32>() / n;
            let le = o.iter().zip(&self.o).map(|(a, b)| (a - b - tb).abs()).sum::<f32>() / n;
            let nguong = f32::max(3., f32::min(8. * le, 12.));
            let khac = o.iter().zip(&self.o).filter(|(a, b)| (*a - *b - tb).abs() > nguong).count() as f32;
            ra = if khac > 0.25 * n || tb.abs() > 25. { 2 } else { (khac > 1. || tb.abs() > 10.) as u8 };
        }
        // cứ một giây lấy mốc mới: nắng lên từ từ thì không phải là đổi
        if ra > 0 || luc - self.luc > 1. {
            (self.o, self.luc) = (o, luc);
        }
        ra
    }
}
const O: usize = 16;
/// Độ sáng trung bình từng ô 16 x 16, lấy một phần tư số điểm.
fn cac_o(y: &Lop) -> Vec<f32> {
    let (bw, bh) = (y.w / O, y.h / O);
    let (mut o, mut t) = (Vec::with_capacity(bw * bh), vec![0u16; bw]);
    for j in 0..bh {
        t.fill(0);
        for i in (0..O).step_by(2) {
            for (h, t) in y.d[(j * O + i) * y.buoc..][..bw * O].chunks_exact(O).zip(&mut t) {
                *t += h.iter().step_by(2).map(|v| *v as u16).sum::<u16>();
            }
        }
        o.extend(t.iter().map(|t| *t as f32 / 64.));
    }
    o
}

/// Luồng của camera ngang.
pub fn luong_ngang(m: &Mat, chuong: &Chuong) {
    let ta = std::env::var("NGUON_NGANG").unwrap_or_default();
    let mut nv = match NguonVien::moi(&ta, 0, true) {
        Ok(n) => n,
        Err(e) => return m.hong(e),
    };
    while !DUNG.load(Ordering::Relaxed) {
        let (mut moc, mut le) = (Moc::default(), 0u32);
        let r = nv.nguon().mo().map(|_| ()).and_then(|_| {
            while !DUNG.load(Ordering::Relaxed) {
                nv.nguon().lay(&mut |y: Lop, uv: Lop, luc| {
                    // đang yên thì cứ hai khung xem một
                    le += 1;
                    let doi = if le % 2 == 0 && luc - m.xem().doi > 1. { 0 } else { moc.so(cac_o(&y), luc) };
                    m.nhan(luc, doi, chuong, || {
                        let mut d = Vec::with_capacity(RONG * CAO * 3 / 2);
                        (0..y.h).for_each(|j| d.extend_from_slice(&y.d[j * y.buoc..][..RONG]));
                        (0..uv.h).for_each(|j| d.extend_from_slice(&uv.d[j * uv.buoc..][..RONG]));
                        d
                    });
                })?;
            }
            Ok(())
        });
        nv.nguon().dong();
        if let Err(e) = r {
            m.hong(e);
            std::thread::sleep(Duration::from_secs(1));
        }
    }
}

/// Camera trên: đọc khung JPEG kế tiếp vào `b`, trả về giờ chụp (None: khung hỏng, bỏ).
enum Tren {
    Day(UnixStream),
    Usb(*mut Tho),
}
const CHO_JPG: usize = 4 * RT.0 * RT.1;
impl Tren {
    fn mo(ta: &str) -> Result<Tren, String> {
        if let Some(d) = ta.strip_prefix("ong:") {
            let s = UnixStream::connect(d).map_err(|e| format!("dây camera {d}: {e}"))?;
            s.set_read_timeout(Some(Duration::from_secs(5))).map_err(|e| e.to_string())?;
            return Ok(Tren::Day(s));
        }
        let d = match ta.split_once(':') {
            Some(("usb", d)) if !d.is_empty() && d != "auto" => d.to_string(),
            _ if ta == "usb" || ta.starts_with("usb:") => {
                let mut l: Vec<_> = std::fs::read_dir("/dev/v4l/by-id").into_iter().flatten().flatten().map(|p| p.path().to_string_lossy().into_owned()).filter(|p| p.contains("/usb-") && p.ends_with("-video-index0")).collect();
                l.sort();
                l.into_iter().next().ok_or("chưa cắm camera USB")?
            }
            _ => return Err(format!("NGUON_TREN=\"{ta}\" không hợp lệ: cần usb, usb:/dev/videoN hay ong:<đường>")),
        };
        let (t, mut loi) = (CString::new(d).map_err(|e| e.to_string())?, [0u8; 400]);
        // SAFETY: tên kết thúc bằng 0; loi đủ 400 byte
        let u = unsafe { usb_mo(t.as_ptr(), RT.0 as i32, RT.1 as i32, 30, loi.as_mut_ptr() as *mut c_char, 400) };
        if u.is_null() {
            return Err(String::from_utf8_lossy(&loi[..loi.iter().position(|c| *c == 0).unwrap_or(0)]).into_owned());
        }
        Ok(Tren::Usb(u))
    }
    fn doc(&mut self, b: &mut Vec<u8>) -> Result<Option<f64>, String> {
        let luc = match self {
            Tren::Day(s) => {
                let mut d = [0u8; DAU_KHUNG];
                s.read_exact(&mut d).map_err(|_| "dây camera bị rút")?;
                let (w, h, n) = (u16::from_le_bytes([d[4], d[5]]) as usize, u16::from_le_bytes([d[6], d[7]]) as usize, u32::from_le_bytes(d[12..16].try_into().unwrap()) as usize);
                if &d[..4] != b"MJPG" || (w, h) != RT || n > CHO_JPG {
                    return Err(format!("dây camera đưa hình {} {w}x{h}, cần MJPG {}x{}", String::from_utf8_lossy(&d[..4]), RT.0, RT.1));
                }
                b.resize(n, 0);
                s.read_exact(b).map_err(|_| "dây camera bị rút")?;
                f64::from_le_bytes(d[16..].try_into().unwrap())
            }
            Tren::Usb(u) => {
                b.resize(CHO_JPG, 0);
                // SAFETY: b đủ CHO_JPG byte; u còn mở
                let n = unsafe { usb_doc(*u, b.as_mut_ptr(), b.len(), 2000) };
                if n < 0 {
                    return Err("camera USB không đưa hình".into());
                }
                b.truncate(n as usize);
                bay_gio()
            }
        };
        let het = b.windows(2).rposition(|k| k == [0xff, 0xd9]);
        Ok(het.filter(|_| b.starts_with(&[0xff, 0xd8])).map(|k| { b.truncate(k + 2); luc }))
    }
}
impl Drop for Tren {
    fn drop(&mut self) {
        if let Tren::Usb(u) = self {
            // SAFETY: u do usb_mo cấp, chỉ đóng ở đây
            unsafe { usb_dong(*u) }
        }
    }
}
/// Luồng của camera trên.
pub fn luong_tren(m: &Mat, chuong: &Chuong) {
    let ta = std::env::var("NGUON_TREN").unwrap_or_else(|_| "usb".into());
    let (w, h) = (RT.0 / 8, RT.1 / 8);
    while !DUNG.load(Ordering::Relaxed) {
        let (mut moc, mut b, mut soi) = (Moc::default(), vec![], 0.);
        let r = Tren::mo(&ta).and_then(|mut c| {
            while !DUNG.load(Ordering::Relaxed) {
                let Some(luc) = c.doc(&mut b)? else { continue };
                let mut doi = 0;
                if luc - soi > if luc - m.xem().doi > 1. { 0.15 } else { 0.08 } {
                    soi = luc;
                    let mut x = vec![0u8; w * h];
                    // SAFETY: x đủ w * h byte
                    if unsafe { jpg_xam8(b.as_ptr(), b.len() as _, x.as_mut_ptr(), w as i32, h as i32) } == 0 {
                        continue; // khung hỏng
                    }
                    doi = moc.so(x.into_iter().map(|v| v as f32).collect(), luc);
                }
                m.nhan(luc, doi, chuong, || b.clone());
            }
            Ok(())
        });
        if let Err(e) = r {
            m.hong(e);
            std::thread::sleep(Duration::from_secs(1));
        }
    }
}

/// Dải hẹp của camera ngang (16 tới 235) ra dải đủ, giống hệt lúc nén JPEG (tam_go::tach::ba_lop).
fn sang(s: u8) -> u8 {
    ((s.saturating_sub(16) as u16 * 149 + 64) >> 7).min(255) as u8
}
fn mau(s: u8) -> u8 {
    ((s as u16 * 146 + 64) >> 7).saturating_sub(18).min(255) as u8
}
/// Trung bình từng ô 2 x 2.
fn nua(a: &[u8], buoc: usize, w: usize, h: usize, f: impl Fn(u8) -> u8) -> Vec<u8> {
    let mut ra = vec![0u8; w / 2 * (h / 2)];
    for (j, o) in ra.chunks_exact_mut(w / 2).enumerate() {
        let (p, q) = (&a[2 * j * buoc..][..w], &a[(2 * j + 1) * buoc..][..w]);
        o.iter_mut().zip(p.chunks_exact(2).zip(q.chunks_exact(2))).for_each(|(o, (p, q))| *o = f(((p[0] as u16 + p[1] as u16 + q[0] as u16 + q[1] as u16 + 2) >> 2) as u8));
    }
    ra
}
/// Chuẩn bị một cặp hình cho mạng và cho việc đọc mép. meo: K và số méo của từng camera (camera ngang: K theo phần `VUNG`).
pub fn chuan_bi(ngang: &Khung, tren: &Khung, meo: [(M3, [f64; 5]); 2]) -> Option<Anh> {
    let d = &ngang.d;
    let mut y = Vec::with_capacity(VUNG[2] * VUNG[3]);
    (0..VUNG[3]).for_each(|j| y.extend(d[(VUNG[1] + j) * RONG + VUNG[0]..][..VUNG[2]].iter().map(|s| sang(*s))));
    let [x0, y0, w, h] = LAY;
    let (mut u, mut v) = (Vec::with_capacity(w * h / 4), Vec::with_capacity(w * h / 4));
    for j in 0..h / 2 {
        for c in d[RONG * CAO + (y0 / 2 + j) * RONG + x0..][..w].chunks_exact(2) {
            u.push(mau(c[0]));
            v.push(mau(c[1]));
        }
    }
    let n = Nua { y: nua(&d[y0 * RONG + x0..], RONG, w, h, sang), u, v, w: w / 2 };
    let (w, h) = RT;
    let (mut ty, mut tu, mut tv, mut cw, mut ch) = (vec![0u8; w * h], vec![0u8; w * h], vec![0u8; w * h], 0, 0);
    // SAFETY: mỗi lớp đủ w * h byte
    if unsafe { jpg_ba_lop(tren.d.as_ptr(), tren.d.len() as _, w as i32, h as i32, ty.as_mut_ptr(), tu.as_mut_ptr(), tv.as_mut_ptr(), &mut cw, &mut ch) } == 0 {
        return None;
    }
    let (cw, ch) = (cw as usize, ch as usize);
    // lớp màu của JPEG có thể đủ nét hay đã nhỏ một nửa, tuỳ camera: đưa hết về nửa cỡ
    let nho = |c: &[u8]| {
        let (bx, by) = (2 * cw / w, 2 * ch / h);
        (0..h / 2).flat_map(|j| (0..w / 2).map(move |i| (i, j))).map(|(i, j)| ((0..by).map(|b| (0..bx).map(|a| c[(j * by + b) * cw + i * bx + a] as u32).sum::<u32>()).sum::<u32>() / (bx * by) as u32) as u8).collect::<Vec<u8>>()
    };
    let t = Nua { y: nua(&ty, w, w, h, |v| v), u: nho(&tu), v: nho(&tv), w: w / 2 };
    let ty = Arc::new(ty);
    let [m0, m1] = meo;
    Some(Anh {
        xam: [AnhXam { i: Arc::new(y), w: VUNG[2], h: VUNG[3], meo: Some(m0) }, AnhXam { i: ty.clone(), w, h, meo: Some(m1) }],
        nua: [n, t],
        tren: MauTren { y: ty, u: tu, v: tv, cw, ch },
    })
}
/// Độ sáng của hình camera trên, đủ cỡ.
pub fn sang_tren(k: &Khung) -> Option<Vec<u8>> {
    let (w, h) = RT;
    let (mut y, mut u, mut v, mut cw, mut ch) = (vec![0u8; w * h], vec![0u8; w * h], vec![0u8; w * h], 0, 0);
    // SAFETY: mỗi lớp đủ w * h byte
    (unsafe { jpg_ba_lop(k.d.as_ptr(), k.d.len() as _, w as i32, h as i32, y.as_mut_ptr(), u.as_mut_ptr(), v.as_mut_ptr(), &mut cw, &mut ch) } != 0).then_some(y)
}
