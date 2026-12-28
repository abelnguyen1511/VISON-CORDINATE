//! EdgeTAM trên GPU: nhớ từng vật đã khoanh, tìm lại đúng vật đó ở các khung hình sau dù nó dời đi, xoay đi, bị che bớt, và biết lúc nào nó bị che khuất hẳn.
//!
//! Ba engine: "nhin" xem khung hình, "dat" ghi nhớ một vật từ viền cho trước, "tim" tìm lại các vật đang nhớ. Mỗi lượt một số vật cố định. Cách dựng engine:
//! `thu_nghiem/xuat_edgetam.py`.
//!
//! Camera ở chế độ 60 hình/giây chỉ đưa phần giữa của khung hình, nên mạng cũng chỉ xem phần đó. Xem trọn khung thì hơn nửa số điểm là nền xám.
use crate::mang::sang_bgr;
use std::collections::VecDeque;
use std::ffi::{c_char, c_int, c_void, CString};
use std::path::Path;
use std::sync::{Arc, Mutex};
use tam_go::anh::{danh_so, to_da_giac};
use tam_go::tach::AnhYuv;

#[repr(C)]
struct Nhom([u8; 0]);

extern "C" {
    fn nhom_mo(tep: *const *const c_char, so: c_int, loi: *mut c_char, n: c_int) -> *mut Nhom;
    fn nhom_cong(m: *mut Nhom, may: c_int, ten: *const c_char, n: *mut usize, co: *mut c_int) -> *mut c_void;
    fn nhom_chay(m: *mut Nhom, may: c_int) -> c_int;
    fn nhom_dong(m: *mut Nhom);
}

pub const TEP: [&str; 3] = ["edgetam_nhin_768x512.engine", "edgetam_dat_768x512.engine", "edgetam_tim_768x512.engine"];
const NHIN: c_int = 0;
const DAT: c_int = 1;
const TIM: c_int = 2;

type Dau = Arc<[f32]>;

/// AI nhớ gì về một vật: lúc khoanh kỹ, và những lần thấy gần đây (mới nhất đứng đầu). Mỗi lần gồm hình dáng (nho) và một dấu gọn (tro).
#[derive(Clone)]
pub struct TriNho {
    goc: (Dau, Dau),
    nho: VecDeque<Dau>,
    tro: VecDeque<Dau>,
}

/// Mạng xem phần nào của khung hình (góc trái trên, rộng, cao), và thu phần đó về cỡ nào.
#[derive(Clone, Copy)]
struct Cua {
    vung: [f64; 4],
    w: usize,
    h: usize,
}

impl Cua {
    /// Một điểm trên khung hình thì nằm đâu trên ảnh của mạng.
    fn vao(&self, p: &(f64, f64)) -> (f64, f64) {
        ((p.0 - self.vung[0]) / self.vung[2] * self.w as f64, (p.1 - self.vung[1]) / self.vung[3] * self.h as f64)
    }
}

/// Kết quả tìm một vật ở khung hình mới.
pub struct Thay {
    /// Mặt nạ rong x cao trải khắp phần khung hình mà mạng xem, dương là vật
    pub m: Vec<f32>,
    rong: usize,
    cao: usize,
    vung: [f64; 4],
    /// Mạng tự tin tới đâu (0..1)
    pub tin: f32,
    /// Dương: có thấy vật. Âm: nó bị che khuất, hay đã ra khỏi hình
    pub co: f32,
    dau: (Dau, Dau),
}

/// Chỗ ghi vào, đọc ra của một cổng
#[derive(Clone, Copy)]
struct Cho<T> {
    p: *mut T,
    n: usize,
}

impl<T> Cho<T> {
    #[allow(clippy::mut_from_ref)]
    fn o(&self) -> &mut [T] {
        unsafe { std::slice::from_raw_parts_mut(self.p, self.n) }
    }
}

/// Dùng chung cho mọi camera. Ảnh thì mỗi bên tự chuẩn bị trước, tới lúc chạy GPU mới phải xếp hàng.
pub struct EdgeTam {
    cua: Cua,
    may: Mutex<May>,
}

/// Một lượt tìm: thấy gì, và mất bao nhiêu ms để chuẩn bị ảnh, để chờ tới lượt, để chạy GPU.
pub struct Luot {
    pub thay: Vec<Thay>,
    pub ms: [f64; 3],
}

impl EdgeTam {
    /// vung: phần khung hình cần xem (góc trái trên, rộng, cao).
    pub fn mo(muc: &Path, vung: [usize; 4]) -> Result<EdgeTam, String> {
        let m = May::mo(muc)?;
        Ok(EdgeTam { cua: Cua { vung: vung.map(|v| v as f64), w: m.w, h: m.h }, may: Mutex::new(m) })
    }

    fn san(&self, a: &AnhYuv) -> Vec<u8> {
        let mut r = vec![0; 3 * self.cua.w * self.cua.h];
        sang_bgr(a, self.cua.vung, self.cua.w, self.cua.h, &mut r);
        r
    }

    /// Ghi nhớ các vật có viền cho trước ở khung hình a.
    pub fn ghi_nho(&self, a: &AnhYuv, v: &[&[(f64, f64)]]) -> Result<Vec<TriNho>, String> {
        let (n, v) = (self.san(a), v.iter().map(|v| v.iter().map(|p| self.cua.vao(p)).collect()).collect::<Vec<_>>());
        let mut m = self.may.lock().unwrap();
        m.nhin(&n)?;
        m.ghi_nho(&v)
    }

    /// Tìm lại các vật đang nhớ ở khung hình a.
    pub fn tim(&self, a: &AnhYuv, v: &[&TriNho]) -> Result<Luot, String> {
        let t = std::time::Instant::now();
        let ms = |t: std::time::Instant| t.elapsed().as_secs_f64() * 1e3;
        let n = self.san(a);
        let (san, t) = (ms(t), std::time::Instant::now());
        let mut m = self.may.lock().unwrap();
        let (cho, t) = (ms(t), std::time::Instant::now());
        m.nhin(&n)?;
        let thay = m.tim(v, self.cua.vung)?;
        Ok(Luot { thay, ms: [san, cho, ms(t)] })
    }
}

struct May {
    m: *mut Nhom,
    /// Cỡ ảnh đưa vào; số vật mỗi lượt lúc ghi nhớ, lúc tìm; mỗi vật mấy lần nhớ, mấy dấu gọn; cỡ mặt nạ
    w: usize,
    h: usize,
    bd: usize,
    b: usize,
    k: usize,
    p: usize,
    rong: usize,
    cao: usize,
    anh: Cho<u8>,
    khoanh: Cho<u8>,
    dat: [Cho<f32>; 2],
    nho: Cho<f32>,
    luc: Cho<i32>,
    tro: Cho<f32>,
    mat: Cho<f32>,
    tin: Cho<f32>,
    co: Cho<f32>,
    moi: [Cho<f32>; 2],
}

// chỉ dùng sau khoá, mỗi lúc một luồng
unsafe impl Send for May {}

impl Drop for May {
    fn drop(&mut self) {
        unsafe { nhom_dong(self.m) }
    }
}

impl May {
    fn mo(muc: &Path) -> Result<May, String> {
        let tep: Vec<CString> = TEP.iter().map(|t| CString::new(muc.join(t).to_string_lossy().as_bytes()).map_err(|e| e.to_string())).collect::<Result<_, _>>()?;
        let p: Vec<*const c_char> = tep.iter().map(|t| t.as_ptr()).collect();
        let mut loi = vec![0u8; 400];
        let m = unsafe { nhom_mo(p.as_ptr(), p.len() as c_int, loi.as_mut_ptr() as *mut c_char, loi.len() as c_int) };
        if m.is_null() {
            let n = loi.iter().position(|&c| c == 0).unwrap_or(0);
            return Err(String::from_utf8_lossy(&loi[..n]).into_owned());
        }
        fn cong<T>(m: *mut Nhom, may: c_int, ten: &str) -> Result<(Cho<T>, [usize; 8]), String> {
            let (mut n, mut co, t) = (0usize, [0 as c_int; 8], CString::new(ten).unwrap());
            let p = unsafe { nhom_cong(m, may, t.as_ptr(), &mut n, co.as_mut_ptr()) };
            if p.is_null() || n != std::mem::size_of::<T>() * co.iter().take_while(|c| **c > 0).map(|c| *c as usize).product::<usize>() {
                return Err(format!("engine không đúng loại, sai ở \"{ten}\""));
            }
            Ok((Cho { p: p as *mut T, n: n / std::mem::size_of::<T>() }, co.map(|c| c as usize)))
        }
        let r = (|| {
            let (anh, a) = cong::<u8>(m, NHIN, "anh")?;
            let (khoanh, kh) = cong::<u8>(m, DAT, "khoanh")?;
            let dat = [cong(m, DAT, "nho")?.0, cong(m, DAT, "tro")?.0];
            let (nho, c) = cong::<f32>(m, TIM, "nho")?;
            let (tro, t) = cong::<f32>(m, TIM, "tro")?;
            let (mat, s) = cong::<f32>(m, TIM, "mat_na")?;
            let moi = [cong(m, TIM, "nho_moi")?.0, cong(m, TIM, "tro_moi")?.0];
            let r = May { m, w: a[2], h: a[1], bd: kh[0], b: c[0], k: c[1], p: t[1], rong: s[2], cao: s[1], anh, khoanh, dat, nho, luc: cong(m, TIM, "luc")?.0, tro, mat, tin: cong(m, TIM, "tin")?.0, co: cong(m, TIM, "co")?.0, moi };
            if kh[1..3] != [r.h, r.w] || r.dat[0].n / r.bd != r.moi[0].n / r.b || r.dat[1].n / r.bd != r.moi[1].n / r.b || r.nho.n != r.k * r.moi[0].n || r.tro.n != r.p * r.moi[1].n {
                std::mem::forget(r);
                return Err("ba engine không khớp nhau".to_string());
            }
            Ok(r)
        })();
        if r.is_err() {
            unsafe { nhom_dong(m) }
        }
        r
    }

    fn chay(&mut self, may: c_int) -> Result<(), String> {
        if unsafe { nhom_chay(self.m, may) } == 1 { Ok(()) } else { Err("GPU không chạy được mạng theo dõi vật".into()) }
    }

    /// Xem ảnh đã thu về đúng cỡ (`EdgeTam::san`). Sau đó `ghi_nho` và `tim` đều nói về ảnh này.
    fn nhin(&mut self, a: &[u8]) -> Result<(), String> {
        self.anh.o().copy_from_slice(a);
        self.chay(NHIN)
    }

    /// Cắt phần của vật thứ i trong một cổng gồm b vật.
    fn phan(&self, c: &Cho<f32>, b: usize, i: usize) -> Dau {
        let n = c.n / b;
        c.o()[i * n..(i + 1) * n].into()
    }

    /// Ghi nhớ các vật có viền cho trước (tính theo ảnh đưa vào mạng) ở ảnh vừa xem.
    fn ghi_nho(&mut self, v: &[Vec<(f64, f64)>]) -> Result<Vec<TriNho>, String> {
        let (w, h, mut ra) = (self.w, self.h, vec![]);
        for lo in v.chunks(self.bd) {
            for (i, v) in lo.iter().enumerate() {
                let m = &mut self.khoanh.o()[i * w * h..(i + 1) * w * h];
                m.fill(0);
                to_da_giac(std::slice::from_ref(v), w, h, 0, 0, |j, a, b| m[j * w + a..j * w + b].fill(1));
            }
            self.chay(DAT)?;
            ra.extend((0..lo.len()).map(|i| TriNho { goc: (self.phan(&self.dat[0], self.bd, i), self.phan(&self.dat[1], self.bd, i)), nho: VecDeque::new(), tro: VecDeque::new() }));
        }
        Ok(ra)
    }

    /// Tìm lại các vật đang nhớ ở ảnh vừa xem.
    fn tim(&mut self, v: &[&TriNho], vung: [f64; 4]) -> Result<Vec<Thay>, String> {
        let (mut ra, cn, ct) = (vec![], self.moi[0].n / self.b, self.moi[1].n / self.b);
        for lo in v.chunks(self.b) {
            for (i, t) in lo.iter().enumerate() {
                // thiếu thì lặp lại những lần đang có. Số thứ tự: lần khoanh kỹ là số cuối, lần thấy gần nhất là 0
                let nho: Vec<(&Dau, i32)> = std::iter::once((&t.goc.0, self.k as i32 - 1)).chain(t.nho.iter().take(self.k - 1).zip(0..)).collect();
                for (j, (d, l)) in nho.iter().cycle().take(self.k).enumerate() {
                    self.nho.o()[(i * self.k + j) * cn..][..cn].copy_from_slice(d);
                    self.luc.o()[i * self.k + j] = *l;
                }
                for (j, d) in std::iter::once(&t.goc.1).chain(&t.tro).cycle().take(self.p).enumerate() {
                    self.tro.o()[(i * self.p + j) * ct..][..ct].copy_from_slice(d);
                }
            }
            self.chay(TIM)?;
            ra.extend((0..lo.len()).map(|i| Thay {
                m: self.phan(&self.mat, self.b, i).to_vec(),
                rong: self.rong,
                cao: self.cao,
                vung,
                tin: self.tin.o()[i],
                co: self.co.o()[i],
                dau: (self.phan(&self.moi[0], self.b, i), self.phan(&self.moi[1], self.b, i)),
            }));
        }
        Ok(ra)
    }
}

impl TriNho {
    /// Nhớ thêm lần vừa thấy.
    pub fn them(&mut self, t: &Thay) {
        self.nho.push_front(t.dau.0.clone());
        self.tro.push_front(t.dau.1.clone());
        self.nho.truncate(6);
        self.tro.truncate(15);
    }
}

impl Thay {
    /// Mặt nạ trên khung hình, mỗi điểm 2 pixel, chỉ phần có vật: (góc trên trái, rộng, cao, mặt nạ). Bỏ những mẩu lẻ quá nhỏ.
    pub fn mat_na(&self) -> Option<((usize, usize), usize, usize, Vec<u8>)> {
        let (n, c, [vx, vy, vw, vh]) = (self.rong, self.cao, self.vung);
        let (gx, gy) = (vw / n as f64, vh / c as f64);
        let mut b = [n, c, 0, 0];
        for (q, _) in self.m.iter().enumerate().filter(|m| *m.1 > 0.0) {
            b = [b[0].min(q % n), b[1].min(q / n), b[2].max(q % n), b[3].max(q / n)];
        }
        if b[0] > b[2] {
            return None;
        }
        let chan = |v: f64, tu: f64, dai: f64| (tu + v.clamp(0.0, dai)) as usize / 4 * 4;
        let (x0, y0, x1, y1) = (chan((b[0] as f64 - 1.0) * gx, vx, vw), chan((b[1] as f64 - 1.0) * gy, vy, vh), chan((b[2] as f64 + 2.0) * gx, vx, vw), chan((b[3] as f64 + 2.0) * gy, vy, vh));
        let (bw, bh) = ((x1 - x0) / 2, (y1 - y0) / 2);
        // điểm thứ i kể từ `dau` trên khung hình thì nằm giữa hai điểm nào của mặt nạ
        let o = |i: usize, dau: usize, tu: f64, g: f64, n: usize| {
            let v = (((dau + 2 * i + 1) as f64 - tu) / g - 0.5).clamp(0.0, n as f64 - 1.0);
            let i = (v as usize).min(n - 2);
            (i, (v - i as f64) as f32)
        };
        let cot: Vec<_> = (0..bw).map(|i| o(i, x0, vx, gx, n)).collect();
        let mut m = vec![0u8; bw * bh];
        for (j, r) in m.chunks_exact_mut(bw.max(1)).enumerate() {
            let (k, q) = o(j, y0, vy, gy, c);
            let (tren, duoi) = (&self.m[k * n..][..n], &self.m[(k + 1) * n..][..n]);
            for (r, (i, p)) in r.iter_mut().zip(&cot) {
                let v = (1.0 - q) * (tren[*i] * (1.0 - p) + tren[i + 1] * p) + q * (duoi[*i] * (1.0 - p) + duoi[i + 1] * p);
                *r = (v > 0.0) as u8;
            }
        }
        let (nh, vg) = danh_so(&m, bw, bh, true);
        let to = vg.iter().map(|v| v.n).max()?;
        m.iter_mut().zip(&nh).for_each(|(m, s)| *m = (*s > 0 && vg[*s as usize - 1].n * 8 >= to) as u8);
        Some(((x0, y0), bw, bh, m))
    }
}

#[cfg(test)]
mod thu {
    use super::*;

    /// Một khối sáng trên nền tối: qua khâu chuẩn bị ảnh thì nằm đúng chỗ mà `Cua::vao` nói, và mặt nạ của nó thì về đúng chỗ cũ trên khung hình.
    #[test]
    fn di_ve_dung_cho() {
        let (w, h) = (1640, 1232);
        let cua = Cua { vung: [180.0, 256.0, 1280.0, 720.0], w: 768, h: 512 };
        for [x0, y0, x1, y1] in [[600usize, 500usize, 760usize, 620usize], [180, 256, 300, 330], [1300, 900, 1460, 976]] {
            let mut a = AnhYuv { w, h, y: vec![16; w * h], uv: vec![128; w * h / 2] };
            (y0..y1).for_each(|j| a.y[j * w + x0..j * w + x1].fill(235));
            let mut n = vec![0; 3 * cua.w * cua.h];
            sang_bgr(&a, cua.vung, cua.w, cua.h, &mut n);
            let goc = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)].map(|p| cua.vao(&(p.0 as f64 - 0.5, p.1 as f64 - 0.5)));
            let mut m = vec![0u8; cua.w * cua.h];
            to_da_giac(&[goc.to_vec()], cua.w, cua.h, 0, 0, |j, a, b| m[j * cua.w + a..j * cua.w + b].fill(1));
            let lech = n.chunks_exact(3).zip(&m).filter(|(n, m)| (n[1] > 127) != (**m > 0)).count();
            let vien = 2.0 * (goc[1].0 - goc[0].0 + goc[2].1 - goc[1].1);
            assert!(lech as f64 <= vien, "lệch {lech} điểm, chu vi {vien:.0}");

            let (rong, cao) = (cua.w / 4, cua.h / 4);
            let tho = (0..rong * cao).map(|q| (0..16).map(|k| m[(q / rong * 4 + k / 4) * cua.w + q % rong * 4 + k % 4] as f32).sum::<f32>() / 16.0 - 0.5).collect();
            let khong: Dau = Arc::new([]);
            let t = Thay { m: tho, rong, cao, vung: cua.vung, tin: 1.0, co: 1.0, dau: (khong.clone(), khong) };
            let ((mx, my), bw, bh, m) = t.mat_na().unwrap();
            assert!(mx % 4 == 0 && my % 4 == 0 && mx + 2 * bw <= 1460 && my + 2 * bh <= 976);
            let (mut chung, mut hop) = (0, 0);
            for j in 0..h / 2 {
                for i in 0..w / 2 {
                    let (x, y) = (2 * i, 2 * j);
                    let co = x >= mx && y >= my && (x - mx) / 2 < bw && (y - my) / 2 < bh && m[(y - my) / 2 * bw + (x - mx) / 2] > 0;
                    let that = (x0..x1).contains(&(x + 1)) && (y0..y1).contains(&(y + 1));
                    (chung, hop) = (chung + (co && that) as u32, hop + (co || that) as u32);
                }
            }
            assert!(chung as f64 > 0.93 * hop as f64, "chỉ trùng {chung}/{hop}");
        }
    }
}
