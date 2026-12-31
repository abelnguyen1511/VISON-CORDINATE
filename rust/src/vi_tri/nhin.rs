//! Một vật trên một hình: mặt nạ, đường khoanh, mép thật trên ảnh xám; và các hàm C đi kèm (cpp/vi_tri.cpp dùng OpenCV, cpp/giai6.c là bộ giải 6 bậc).
use super::toan::*;
use std::ffi::c_int;
use std::sync::Arc;

extern "C" {
    pub fn vt_mo();
    pub fn vt_mat_na(z: *const f32, mw: c_int, mh: c_int, sx: f64, sy: f64, o: *const c_int, w: c_int, h: c_int, m: *mut u8) -> c_int;
    fn vt_tam(m: *const u8, w: c_int, h: c_int, bb: *mut c_int, t: *mut f64) -> c_int;
    fn vt_nhin(m: *const u8, w: c_int, h: c_int, bb: *const c_int, so: c_int, o: *mut c_int, sd: *mut f32, v: *mut f64) -> c_int;
    fn vt_no(a: *const u8, w: c_int, h: c_int, r: *const c_int, k: c_int, ra: *mut u8);
    fn vt_da_giac(m: *mut u8, w: c_int, h: c_int, q: *const c_int, n: c_int, dich: c_int);
    fn vt_hop(q: *const f32, n: c_int, ra: *mut f64);
    pub fn vt_lab(bgr: *const u8, w: c_int, h: c_int, ra: *mut u8);

    fn sai(x: *const f64, cat: *const i32, sm: c_int, p: *const f64, v: *const f64, nv: c_int, sd: *const f32, w: c_int, h: c_int, ox: f64, oy: f64, rw: c_int, rh: c_int, nb: c_int, a: *mut f64, b: *mut f64, qo: *mut f64, no: *mut f64, day: *const f32) -> c_int;
    fn nhieu_lm(x: *const f64, cat: *const i32, sm: c_int, c: *const CamC, nc: c_int, r: *mut f64, t: *mut f64, n: c_int, dau: c_int, vong: c_int, buoc: c_int, nb: c_int, g: *mut f64, luong: c_int);
}
#[repr(C)]
struct CamC {
    r: [f64; 9],
    t: [f64; 3],
    k: [f64; 9],
    v: *const f64,
    nv: c_int,
    sd: *const f32,
    w: c_int,
    h: c_int,
    ox: f64,
    oy: f64,
    rw: c_int,
    rh: c_int,
    day: *const f32,
}
const NB: usize = 100;
/// Chỗ bị vật khác che thì số đo được đặt bằng số này trở lên
const BO: f64 = 1e5;

/// Mặt nạ 0/1 cỡ w x h, hộp bao (x y rộng cao), tâm và diện tích.
#[derive(Clone)]
pub struct MatNa {
    pub w: usize,
    pub h: usize,
    pub m: Arc<Vec<u8>>,
    pub bb: [i32; 4],
    pub tam: [f64; 2],
    pub dien: f64,
}
impl MatNa {
    pub fn moi(m: Vec<u8>, w: usize, h: usize) -> Option<MatNa> {
        assert_eq!(m.len(), w * h);
        let (mut bb, mut t) = ([0; 4], [0.; 3]);
        // SAFETY: m đủ w * h byte
        (unsafe { vt_tam(m.as_ptr(), w as i32, h as i32, bb.as_mut_ptr(), t.as_mut_ptr()) } != 0).then(|| MatNa { w, h, m: Arc::new(m), bb, tam: [t[0], t[1]], dien: t[2] })
    }
    /// Bóng của khối trên hình, dùng thay mặt nạ của mạng.
    pub fn cua_khoi(ten: usize, r: &M3, t: V3, cam: &Cam, w: usize, h: usize) -> Option<MatNa> {
        if hs().vat[ten].khoi.iter().any(|p| cam.vao(cong(mv(r, *p), t))[2] < 20.) {
            return None;
        }
        let mut m = vec![0u8; w * h];
        for q in ve(ten, r, t, cam, None, [0., 0.]) {
            let q: Vec<i32> = q.iter().flatten().map(|x| (x.clamp(-9999., 9999.) * 16.).round_ties_even() as i32).collect();
            // SAFETY: q có q.len() / 2 điểm, hình đủ w * h byte
            unsafe { vt_da_giac(m.as_mut_ptr(), w as i32, h as i32, q.as_ptr(), q.len() as i32 / 2, 4) };
        }
        MatNa::moi(m, w, h).filter(|m| m.dien >= 60.)
    }
    fn no(&self, vung: [i32; 4], k: i32) -> Vec<u8> {
        let mut ra = vec![0; self.w * self.h];
        // SAFETY: hai ảnh cùng cỡ w * h
        unsafe { vt_no(self.m.as_ptr(), self.w as i32, self.h as i32, vung.as_ptr(), k, ra.as_mut_ptr()) };
        ra
    }
}
fn noi(b: [i32; 4], k: i32) -> [i32; 4] {
    [b[0] - k, b[1] - k, b[2] + 2 * k, b[3] + 2 * k]
}
/// Các cột, hàng nằm trong hình của một hộp.
fn trong(b: [i32; 4], w: usize, h: usize) -> (std::ops::Range<usize>, std::ops::Range<usize>) {
    let c = |a: i32, d: i32, n: usize| a.clamp(0, n as i32) as usize..(a + d).clamp(0, n as i32) as usize;
    (c(b[0], b[2], w), c(b[1], b[3], h))
}
/// Gộp mặt nạ của các vật khác rồi bỏ phần thuộc vật này, chỉ trong vùng quanh vật này.
fn gop(khac: &[&MatNa], tru: &MatNa, vung: [i32; 4]) -> Option<MatNa> {
    let (w, h) = (tru.w, tru.h);
    let (xs, ys) = trong(vung, w, h);
    let khac: Vec<_> = khac.iter().filter(|k| (k.bb[0] < vung[0] + vung[2]) && (vung[0] < k.bb[0] + k.bb[2]) && (k.bb[1] < vung[1] + vung[3]) && (vung[1] < k.bb[1] + k.bb[3])).collect();
    if khac.is_empty() {
        return None;
    }
    let (mut m, mut co) = (vec![0u8; w * h], false);
    for y in ys {
        for v in &khac {
            for x in xs.clone() {
                let i = y * w + x;
                let k = v.m[i] & (1 - tru.m[i]);
                m[i] |= k;
                co |= k > 0;
            }
        }
    }
    co.then(|| MatNa { w, h, m: Arc::new(m), bb: vung, tam: [0.; 2], dien: 0. })
}

/// Một vật trên một hình: đường khoanh và bảng khoảng cách tới đường đó.
#[derive(Clone)]
pub struct Nhin {
    pub cam: Cam,
    w: usize,
    h: usize,
    /// Góc trên trái và cỡ của bảng khoảng cách
    o: [i32; 4],
    sd: Option<Arc<Vec<f32>>>,
    pub vien: Arc<Vec<[f64; 2]>>,
    pub tam: [f64; 2],
    /// Bao nhiêu phần đường khoanh chạm mép hình
    pub cham_mep: f64,
    /// Chỗ có vật khác nằm phía sau vật này
    sau: Option<Arc<Vec<u8>>>,
    /// Có mảng này: coi như chân vật bị che, khối được thò xuống dưới mép mặt nạ
    pub day: Option<Arc<Vec<f32>>>,
    m: MatNa,
}
/// Ảnh xám để đọc mép thật. meo: K và 5 số méo nếu ảnh chưa nắn.
#[derive(Clone)]
pub struct AnhXam {
    pub i: Arc<Vec<u8>>,
    pub w: usize,
    pub h: usize,
    pub meo: Option<(M3, [f64; 5])>,
}
impl AnhXam {
    fn goc(&self, p: [f64; 2]) -> [f64; 2] {
        let Some((k, d)) = &self.meo else { return p };
        let (u, v) = meo(d, (p[0] - k[0][2]) / k[0][0], (p[1] - k[1][2]) / k[1][1]);
        [u * k[0][0] + k[0][2], v * k[1][1] + k[1][2]]
    }
}
pub fn lay_mau(a: &[u8], w: usize, h: usize, x: f64, y: f64) -> f64 {
    let (x, y) = (x.clamp(0., w as f64 - 1.001), y.clamp(0., h as f64 - 1.001));
    let (i, f, g) = (y as usize * w + x as usize, x.fract(), y.fract());
    let o = |i: usize| a[i] as f64;
    (1. - g) * ((1. - f) * o(i) + f * o(i + 1)) + g * ((1. - f) * o(i + w) + f * o(i + w + 1))
}
/// Dò mép dọc theo pháp tuyến, từ trong vật ra ngoài: từ -9 tới 9 pixel, mỗi nửa pixel
const NV: usize = 37;
fn vet(i: usize) -> f64 {
    i as f64 * 0.5 - 9.
}
/// Điểm trên mép khối, pháp tuyến ra ngoài, và cách mép mặt nạ bao nhiêu pixel.
type Moc = ([f64; 2], [f64; 2], f64);

impl Nhin {
    /// truoc: các vật có thể che vật này (mép ở đó không tính); sau: các vật nằm phía sau.
    pub fn moi(m: &MatNa, cam: Cam, truoc: &[&MatNa], sau: &[&MatNa]) -> Nhin {
        let (w, h) = (m.w, m.h);
        let vung = noi(m.bb, 60);
        let (xs, ys) = trong(vung, w, h);
        let (mut o, mut sd, mut v) = ([0i32; 4], vec![0f32; xs.len() * ys.len()], vec![[0f64; 2]; 140]);
        // SAFETY: sd đủ chỗ cho vùng nới 60 pixel quanh hộp bao, v đủ 140 điểm
        let n = unsafe { vt_nhin(m.m.as_ptr(), w as i32, h as i32, m.bb.as_ptr(), 140, o.as_mut_ptr(), sd.as_mut_ptr(), v.as_mut_ptr() as *mut f64) };
        v.truncate(n as usize);
        let (rw, rh) = (w as f64, h as f64);
        let cham_mep = v.iter().filter(|p| p[0] < 3. || p[1] < 3. || p[0] > rw - 4. || p[1] > rh - 4.).count() as f64 / v.len().max(1) as f64;
        v.retain(|p| p[0] > 2.5 && p[1] > 2.5 && p[0] < rw - 3.5 && p[1] < rh - 3.5);
        if let Some(k) = gop(truoc, m, noi(m.bb, 66)) {
            let k = k.no(vung, 9);
            v.retain(|p| k[p[1].round_ties_even() as usize * w + p[0].round_ties_even() as usize] == 0);
            for (j, y) in ys.enumerate() {
                for (i, x) in xs.clone().enumerate() {
                    let d = &mut sd[j * xs.len() + i];
                    if k[y * w + x] > 0 && *d > -4. {
                        *d = 0.;
                    }
                }
            }
        }
        let sau = gop(sau, m, noi(m.bb, 70)).map(|k| Arc::new(k.no(vung, 13)));
        Nhin { cam, w, h, o, sd: Some(Arc::new(sd)), vien: Arc::new(v), tam: m.tam, cham_mep, sau, day: None, m: m.clone() }
    }
    /// Bản sao với giả thiết chân vật bị thứ đứng trước che mất.
    pub fn che_chan(&self) -> Nhin {
        let [x0, y0, w, h] = self.m.bb.map(|v| v as usize);
        let l = 4.min(w / 4);
        let d: Vec<f64> = (x0 + l..x0 + w - l).map(|x| (0..h).rev().find(|j| self.m.m[(y0 + j) * self.w + x] > 0).unwrap_or(h - 1) as f64 + y0 as f64).collect();
        let mut n = self.clone();
        n.day = Some(Arc::new((0..self.w).map(|x| d[x.saturating_sub(x0 + l).min(d.len() - 1)] as f32).collect()));
        n
    }
    /// Khối thò xuống dưới mép mặt nạ nhiều nhất mấy pixel.
    pub fn khuat(&self, ten: usize, r: &M3, t: V3) -> f64 {
        let Some(day) = &self.day else { return 0. };
        let mut v: Vec<f64> = hs().vat[ten].khoi.iter().map(|p| self.cam.chieu(cong(mv(r, *p), t), None)).map(|q| {
            let x = q[0].clamp(0., day.len() as f64 - 1.001);
            let (i, f) = (x as usize, x.fract());
            q[1] - (day[i] as f64 * (1. - f) + day[i + 1] as f64 * f)
        }).collect();
        v.sort_by(f64::total_cmp);
        let k = 0.95 * (v.len() - 1) as f64;
        v[k as usize] + (v[(k as usize + 1).min(v.len() - 1)] - v[k as usize]) * k.fract()
    }
    pub fn tia(&self) -> (V3, V3) {
        self.cam.tia(self.tam)
    }
    fn p(&self, r: &M3, t: V3) -> ([f64; 12], f64) {
        let (m, c) = (nhan(&self.cam.k, &nhan(&self.cam.r, r)), self.cam.vao(t));
        let kt = mv(&self.cam.k, c);
        (std::array::from_fn(|i| if i % 4 < 3 { m[i / 4][i % 4] } else { kt[i / 4] }), c[2])
    }
    /// a: từng điểm v cách bóng khối bao xa (ngoài là dương); b: từng điểm trên mép khối cách mép mặt nạ bao xa, kèm chính các điểm đó và pháp tuyến. None: khối ra sau camera.
    fn sai(&self, ten: usize, r: &M3, t: V3, v: &[[f64; 2]], nb: usize) -> Option<(Vec<f64>, Vec<Moc>)> {
        let (vat, (p, _)) = (&hs().vat[ten], self.p(r, t));
        let (mut a, mut b, mut q, mut n) = (vec![0.; v.len()], vec![0.; nb], vec![[0f64; 2]; nb], vec![[0f64; 2]; nb]);
        let sd = self.sd.as_ref().filter(|_| nb > 0).map_or(std::ptr::null(), |s| s.as_ptr());
        // SAFETY: cỡ các mảng đúng như số lượng đưa vào; o là góc và cỡ của bảng sd
        let ok = unsafe {
            sai(vat.khoi.as_ptr() as *const f64, vat.cat.as_ptr(), vat.cat.len() as i32 - 1, p.as_ptr(), v.as_ptr() as *const f64, v.len() as i32, sd, self.o[2], self.o[3], self.o[0] as f64, self.o[1] as f64, self.w as i32, self.h as i32, nb as i32,
                a.as_mut_ptr(), b.as_mut_ptr(), q.as_mut_ptr() as *mut f64, n.as_mut_ptr() as *mut f64, self.day.as_ref().map_or(std::ptr::null(), |d| d.as_ptr()))
        };
        (ok != 0).then(|| (a, q.into_iter().zip(n).zip(b).map(|((q, n), b)| (q, n, b)).collect()))
    }
    /// Mỗi pixel ở chỗ vật đứng là bao nhiêu mm.
    fn mm(&self, t: V3) -> f64 {
        self.cam.vao(t)[2] / self.cam.k[0][0]
    }
    /// Bao nhiêu phần đường khoanh và mép khối nằm sát nhau, trong 1,5 mm (0 tới 1).
    pub fn khop(&self, ten: usize, r: &M3, t: V3) -> f64 {
        if self.vien.len() < 20 {
            return 0.;
        }
        let Some((mut a, b)) = self.sai(ten, r, t, &self.vien, NB) else { return 0. };
        a.retain(|x| *x < BO); // bỏ chỗ bị che
        let b: Vec<f64> = b.into_iter().map(|b| b.2).filter(|x| *x < BO).collect();
        if a.len().min(b.len()) <= 25 {
            return 0.;
        }
        let f = |v: &[f64]| v.iter().filter(|x| x.abs() < 1.5 / self.mm(t)).count() as f64 / v.len() as f64;
        f(&a).min(f(&b))
    }
    /// Đường viền của khối trên hình, bỏ chỗ sát mép hình và chỗ bị che.
    fn vien_khoi(&self, ten: usize, r: &M3, t: V3, so: usize) -> Option<Vec<Moc>> {
        let (w, h) = (self.w as f64, self.h as f64);
        Some(self.sai(ten, r, t, &[], so)?.1.into_iter().filter(|(q, _, b)| q[0] > 12. && q[1] > 12. && q[0] < w - 13. && q[1] < h - 13. && *b < BO).collect())
    }
    /// Từ mỗi điểm trên mép khối, đi dọc pháp tuyến tới chỗ sáng tối đổi mạnh nhất: (cách bao nhiêu pixel, đổi mạnh cỡ nào).
    fn soi_mep(&self, anh: &AnhXam, l: &[Moc], tam: f64) -> Vec<(f64, f64)> {
        let w: [f64; NV] = std::array::from_fn(|i| if vet(i).abs() <= tam { (-0.5 * (vet(i) / (tam / 1.5)).powi(2)).exp() } else { 0. });
        let (mut d, mut c) = (vec![[0f64; NV]; l.len()], vec![0f64; l.len()]);
        for ((q, n, _), (d, c)) in l.iter().zip(d.iter_mut().zip(&mut c)) {
            let mut v = [0f64; NV];
            for k in [-1.5, 0., 1.5] {
                // trung bình dọc theo mép cho đỡ nhiễu
                let (x, y) = (q[0] - k * n[1], q[1] + k * n[0]);
                let (a, b) = (anh.goc([x - 9. * n[0], y - 9. * n[1]]), anh.goc([x + 9. * n[0], y + 9. * n[1]]));
                for (j, v) in v.iter_mut().enumerate() {
                    let s = j as f64 / (NV - 1) as f64;
                    *v += lay_mau(&anh.i, anh.w, anh.h, a[0] + (b[0] - a[0]) * s, a[1] + (b[1] - a[1]) * s) / 3.;
                }
            }
            for j in 2..NV - 2 {
                d[j] = v[j + 1] + v[j + 2] - v[j - 2] - v[j - 1];
                *c += d[j] * w[j];
            }
        }
        let dau = |x: f64| if x < 0. { -1. } else { 1. };
        // vật tối trên nền sáng hay ngược lại. Sau lưng chỗ mép này là vật khác chứ không phải giấy thì sáng hay tối hơn nó tuỳ chỗ: xem theo các điểm kề bên
        let ke: Vec<bool> = l.iter().map(|(q, _, _)| self.sau.as_ref().is_some_and(|s| s[q[1] as usize * self.w + q[0] as usize] > 0)).collect();
        let chung = dau(c.iter().zip(&ke).filter(|k| !k.1).map(|k| k.0).sum());
        let n = l.len();
        d.iter().enumerate().map(|(i, d)| {
            let u = if ke[i] { dau((0..15).map(|k| c[(i + n * 7 + k - 7) % n]).sum()) } else { chung };
            let e: [f64; NV] = std::array::from_fn(|j| (d[j] * u).max(0.) * w[j]);
            let m = (1..NV - 1).fold(1, |m, j| if e[j] > e[m] { j } else { m });
            let z = e[m - 1] - 2. * e[m] + e[m + 1];
            (vet(m) + if z < -1e-6 { 0.25 * (e[m - 1] - e[m + 1]) / z } else { 0. }, e[m])
        }).collect()
    }
    /// Mép thật của vật trên ảnh xám quanh chỗ khối đang nằm: chỗ sáng tối đổi mạnh nhất trong `tam` pixel hai bên mép khối. Chính xác hơn mặt nạ của mạng (mỗi ô 8 pixel).
    /// duoi: mép dưới (nhìn ngang) chỉ nhận nếu cách khối dưới chừng này pixel, vì bóng tối hay miếng kê dưới vật dễ bị nhầm là thân vật.
    fn do_mep(&self, anh: &AnhXam, ten: usize, r: &M3, t: V3, tam: f64, duoi: f64) -> Vec<[f64; 2]> {
        let Some(mut l) = self.vien_khoi(ten, r, t, 160) else { return vec![] };
        l.retain(|m| m.2.abs() < 12.); // xa hơn: chỗ đó mặt nạ nói khác hẳn (bị che)
        if l.len() < 25 {
            return vec![];
        }
        self.soi_mep(anh, &l, tam).into_iter().zip(&l).filter(|((s, y), (_, n, _))| *y > 14. && s.abs() < tam - 0.3 && (n[1] < 0.5 || s.abs() < duoi)).map(|((s, _), (q, n, _))| [q[0] + s * n[0], q[1] + s * n[1]]).collect()
    }
}
/// Bóng khối của `n` khớp đường khoanh tới đâu, lấy camera kém hơn.
pub fn khop2(n: &[Nhin; 2], ten: usize, r: &M3, t: V3) -> f64 {
    n[0].khop(ten, r, t).min(n[1].khop(ten, r, t))
}

/// Chỉnh nhiều chỗ đoán một lúc, trả về (giá, R, t) của từng chỗ. giu: giữ hướng, chỉ chỉnh chỗ.
pub fn lm(n: &[Nhin], ten: usize, dau: &[(M3, V3)], giu: bool, vong: i32, buoc: i32, nb: i32, luong: i32) -> Vec<(f64, M3, V3)> {
    let vat = &hs().vat[ten];
    let phang = |m: &M3| std::array::from_fn(|i| m[i / 3][i % 3]);
    let c: Vec<CamC> = n.iter().map(|n| CamC {
        r: phang(&n.cam.r), t: n.cam.t, k: phang(&n.cam.k), v: n.vien.as_ptr() as *const f64, nv: n.vien.len() as i32, sd: n.sd.as_ref().map_or(std::ptr::null(), |s| s.as_ptr()), w: n.o[2], h: n.o[3], ox: n.o[0] as f64, oy: n.o[1] as f64,
        rw: n.w as i32, rh: n.h as i32, day: n.day.as_ref().map_or(std::ptr::null(), |d| d.as_ptr()),
    }).collect();
    let mut r: Vec<M3> = dau.iter().map(|d| d.0).collect();
    let mut t: Vec<V3> = dau.iter().map(|d| d.1).collect();
    let mut g = vec![0.; dau.len()];
    // SAFETY: r, t, g cùng số phần tử; các con trỏ trong c trỏ vào n, còn sống suốt lần gọi
    unsafe { nhieu_lm(vat.khoi.as_ptr() as *const f64, vat.cat.as_ptr(), vat.cat.len() as i32 - 1, c.as_ptr(), c.len() as i32, r.as_mut_ptr() as *mut f64, t.as_mut_ptr() as *mut f64, dau.len() as i32, if giu { 3 } else { 0 }, vong, buoc, nb, g.as_mut_ptr(), luong) };
    g.into_iter().zip(r).zip(t).map(|((g, r), t)| (g, r, t)).collect()
}
/// Chỗ tốt nhất trong vài chỗ đoán.
pub fn lm1(n: &[Nhin], ten: usize, dau: &[(M3, V3)], giu: bool, vong: i32) -> (M3, V3) {
    let k = lm(n, ten, dau, giu, vong, 1, NB as i32, 1).into_iter().min_by(|a, b| a.0.total_cmp(&b.0)).unwrap();
    (k.1, k.2)
}

/// Kết quả chỉnh theo mép thật.
#[derive(Clone, Copy)]
pub struct Mep {
    pub r: M3,
    pub t: V3,
    /// Sai lệch còn lại (giữa) của camera ngang và camera trên, mm. None: camera ngang không đủ mép rõ
    pub e: [Option<f64>; 2],
    /// Phần mép khối có mép thật nằm sát
    pub phan: f64,
}
impl Mep {
    pub fn lech(&self) -> f64 {
        self.e.iter().flatten().fold(0., |a, b| f64::max(a, *b))
    }
}
/// (dò mấy pixel, mép dưới chỉ tin nếu lệch dưới chừng này, giữ hướng): đầu tiên chỉ tin mép trên và hai bên, sau cùng mới nhận mép dưới nếu nó hợp
pub const DAN: &[(f64, f64, bool)] = &[(8., 0., true), (5., 0., false), (3., 1.2, false)];
pub const DAN_TUA: &[(f64, f64, bool)] = &[(5., 0., true), (3., 1.2, true)];

/// Chỉnh tiếp chỗ của khối cho trùng mép thật trên cả hai ảnh. None: không đủ mép rõ, hay chỉnh ra xa quá.
pub fn tinh_chinh(n: &[Nhin; 2], anh: &[AnhXam; 2], ten: usize, r0: &M3, t0: V3, dan: &[(f64, f64, bool)]) -> Option<Mep> {
    let (mut r, mut t, mut l) = (*r0, t0, n.clone());
    for &(tam, duoi, giu) in dan {
        for i in 0..2 {
            let q = n[i].do_mep(&anh[i], ten, &r, t, tam, if i == 0 { duoi } else { 99. });
            if q.len() < 30 {
                return None;
            }
            (l[i].vien, l[i].sd, l[i].day) = (Arc::new(q), None, None); // chỉ dùng các điểm mép vừa đọc
        }
        (r, t) = lm1(&l, ten, &[(r, t)], giu, 12);
    }
    if dai(tru(t, t0)) > 6. || goc(&r, r0, ten) > 6. {
        return None;
    }
    let e = [0, 1].map(|i| l[i].sai(ten, &r, t, &l[i].vien, 0).map(|s| trung_vi(&mut s.0.iter().map(|x| x.abs()).collect::<Vec<_>>()) * l[i].mm(t)));
    (e[0].is_some() && e[1].is_some()).then(|| Mep { r, t, e, phan: l[0].vien.len().min(l[1].vien.len()) as f64 / 160. })
}

/// Camera ngang không đủ mép rõ (vật bị che): chỉ dùng mép thật trên hình camera trên để chỉnh x, y và hướng, giữ nguyên độ cao và độ nghiêng.
pub fn tinh_tren(n: &[Nhin; 2], anh: &[AnhXam; 2], ten: usize, r0: &M3, t0: V3, dan: &[f64]) -> Option<Mep> {
    let n = &n[1];
    // hướng tính bằng mm ở cách tâm 50 mm cho cùng cỡ với x, y
    let dat = |p: V3, r: &M3, t: V3| (nhan(&quay([0., 0., p[2] / 50.]), r), cong(t, [p[0], p[1], 0.]));
    let (mut r, mut t, mut q) = (*r0, t0, vec![]);
    let xa = |r: &M3, t: V3, q: &[[f64; 2]]| n.sai(ten, r, t, q, 0).map(|s| s.0);
    for &tam in dan {
        q = n.do_mep(&anh[1], ten, &r, t, tam, 99.);
        if q.len() < 40 {
            return None;
        }
        for _ in 0..5 {
            let e = xa(&r, t, &q)?;
            let mut j = [const { Vec::new() }; 3];
            for (k, j) in j.iter_mut().enumerate() {
                let (r2, t2) = dat(std::array::from_fn(|i| if i == k { 0.2 } else { 0. }), &r, t);
                *j = xa(&r2, t2, &q)?.iter().zip(&e).map(|(a, b)| (a - b) / 0.2).collect();
            }
            let m = (2. * trung_vi(&mut e.iter().map(|x| x.abs()).collect::<Vec<_>>())).max(0.5);
            let (mut a, mut b) = ([[0.; 3]; 3], [0.; 3]);
            for (i, e) in e.iter().enumerate() {
                let w = 1. / (1. + (e / m).powi(2));
                for u in 0..3 {
                    (0..3).for_each(|v| a[u][v] += w * j[u][i] * j[v][i]);
                    b[u] -= w * j[u][i] * e;
                }
            }
            (0..3).for_each(|u| a[u][u] += 1e-3);
            let p = giai3(&a, b).map(|x| x.clamp(-3., 3.));
            (r, t) = dat(p, &r, t);
            if p.iter().all(|x| x.abs() < 0.01) {
                break;
            }
        }
    }
    if dai(tru(t, t0)) > 8. || goc(&r, r0, ten) > 8. {
        return None;
    }
    let e = trung_vi(&mut xa(&r, t, &q)?.iter().map(|x| x.abs()).collect::<Vec<_>>()) * n.mm(t);
    Some(Mep { r, t, e: [None, Some(e)], phan: q.len() as f64 / 160. })
}

/// Hai chỗ đoán của cùng một vật (thường là hai chiều đầu đuôi), chỗ nào đúng hơn: chỉ xem những đoạn viền mà hai chỗ đó khác nhau, mép thật nằm cách bao xa (pixel, không thấy mép thì tính là 3).
/// Bút thì chỉ xem camera trên: hai đầu bút nhìn ngang gần như một. Trả về (độ lệch của p1, của p2, số điểm đã xem).
pub fn so_hai_cho(n: &[Nhin; 2], anh: &[AnhXam; 2], ten: usize, p1: (M3, V3), p2: (M3, V3)) -> (f64, f64, usize) {
    const TAM: f64 = 3.;
    let (mut ra, mut dem) = ([0f64; 2], [0usize; 2]);
    for i in (ten == BUT) as usize..2 {
        for (j, (p, kia)) in [(p1, p2), (p2, p1)].iter().enumerate() {
            let Some(l) = n[i].vien_khoi(ten, &p.0, p.1, 400).filter(|l| l.len() > 25) else { continue };
            let Some((k, _)) = n[i].sai(ten, &kia.0, kia.1, &l.iter().map(|m| m.0).collect::<Vec<_>>(), 0) else { continue };
            for ((s, y), _) in n[i].soi_mep(&anh[i], &l, TAM).into_iter().zip(k).filter(|k| k.1.abs() > 1.2) {
                ra[j] += if y > 8. && s.abs() < TAM - 0.3 { s.abs() } else { TAM };
                dem[j] += 1;
            }
        }
    }
    (ra[0] / dem[0].max(1) as f64, ra[1] / dem[1].max(1) as f64, dem[0].min(dem[1]))
}

/// Mép khối trên một hình: mỗi mảnh lồi một đa giác (pixel).
pub fn ve(ten: usize, r: &M3, t: V3, cam: &Cam, d: Option<&[f64; 5]>, dich: [f64; 2]) -> Vec<Vec<[f64; 2]>> {
    let v = &hs().vat[ten];
    v.cat.windows(2).map(|c| bao_loi(v.khoi[c[0] as usize..c[1] as usize].iter().map(|p| cam.chieu(cong(mv(r, *p), t), d)).map(|q| [q[0] + dich[0], q[1] + dich[1]]).collect())).collect()
}
/// Hình chữ nhật nhỏ nhất bao các điểm: tâm, hai cạnh, góc của cạnh dài (rad).
pub fn hop_nho(q: &[[f64; 2]]) -> ([f64; 2], f64, f64, f64) {
    let (f, mut r): (Vec<[f32; 2]>, _) = (q.iter().map(|p| p.map(|x| x as f32)).collect(), [0f64; 5]);
    // SAFETY: f có đúng f.len() điểm
    unsafe { vt_hop(f.as_ptr() as *const f32, f.len() as i32, r.as_mut_ptr()) };
    ([r[0], r[1]], r[2].max(r[3]), r[2].min(r[3]), (r[4] + if r[3] > r[2] { 90. } else { 0. }).to_radians())
}
