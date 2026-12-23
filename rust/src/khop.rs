//! Tìm khối 3D của một vật từ mặt nạ của nó, ở một hoặc nhiều góc nhìn, cộng với độ cao do mạng đo độ sâu ước lượng.
//!
//! Mỗi dáng khối (hộp, trụ, cầu, bầu dục, trụ nằm, nón cụt) được chỉnh cho tới khi bóng của nó trùng mặt nạ và mặt nhìn thấy của nó
//! khớp độ cao đo được; dáng nào còn lệch ít nhất thì nhận. Mạng đo độ cao hay sai theo một hệ số chung cho cả vật, nên chỉ dùng
//! hình dạng của bản đồ độ cao và cho hệ số đó xê dịch, chứ không tin thẳng từng con số.
use crate::hinh_hoc::{cham, TuThe, V3};
use crate::mat_na::{bao_loi, giao_loi, MatNa};

#[repr(i32)]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Dang {
    /// x, y, góc, dài, rộng, cao
    Hop = 0,
    /// x, y, bán kính, cao
    Tru = 1,
    /// x, y, bán kính
    Cau = 2,
    /// x, y, góc, dài, rộng, cao
    BauDuc = 3,
    /// x, y, góc, dài, bán kính (trụ nằm trên mặt gỗ)
    Nam = 4,
    /// x, y, bán kính đáy, bán kính đỉnh, cao
    Non = 5,
    /// x, y, góc, dài, rộng, cao (nửa trên của khối bầu dục, đáy phẳng)
    Vom = 6,
    /// x, y, bán kính, cao (trụ rỗng lòng, hở trên, thành dày THANH)
    Coc = 7,
    /// x, y, bán kính ngoài, cao, bán kính lỗ (thủng suốt, nhìn thấy mặt gỗ qua lỗ)
    Vong = 8,
}

/// Bề dày thành cốc (ô): từ một góc nhìn không đo được nên lấy cỡ thường gặp.
pub const THANH: f64 = 0.3;

pub const CAC_DANG: [Dang; 9] = [Dang::Hop, Dang::Tru, Dang::Cau, Dang::BauDuc, Dang::Nam, Dang::Non, Dang::Vom, Dang::Coc, Dang::Vong];

impl Dang {
    pub fn so_ts(self) -> usize {
        match self {
            Dang::Hop | Dang::BauDuc | Dang::Vom => 6,
            Dang::Tru | Dang::Coc => 4,
            Dang::Cau => 3,
            Dang::Nam | Dang::Non | Dang::Vong => 5,
        }
    }
    /// Tham số thứ i có phải là độ dài (phải dương) không.
    fn do_dai(self, i: usize) -> bool {
        match self {
            Dang::Hop | Dang::BauDuc | Dang::Nam | Dang::Vom => i >= 3,
            _ => i >= 2,
        }
    }
    /// Dáng nhiều tham số dễ khớp hơn nên phải lệch ít hơn hẳn mới được chọn.
    fn phat(self) -> f64 {
        match self {
            Dang::Hop => 0.012,
            Dang::Tru => 0.004,
            Dang::Cau => 0.0,
            Dang::BauDuc => 0.014,
            Dang::Nam => 0.008,
            Dang::Non => 0.012,
            Dang::Vom => 0.016,
            Dang::Coc => 0.010,
            Dang::Vong => 0.014,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Khoi {
    pub dang: Dang,
    pub p: [f64; 6],
    /// Mức không khớp còn lại (nhỏ là tốt).
    pub lech: f64,
    /// Độ cao mạng đo phải nhân với số này mới khớp khối.
    pub he: f64,
    /// Riêng phần bóng không trùng mặt nạ (1 - IoU), và riêng phần lệch độ cao (tính bằng số lần sai số cho phép).
    pub lech_bong: f64,
    pub lech_cao: f64,
}

const VONG: usize = 24;

/// cos, sin của các điểm chia đều vòng tròn
fn vong() -> &'static [(f64, f64); VONG] {
    use std::sync::OnceLock;
    static V: OnceLock<[(f64, f64); VONG]> = OnceLock::new();
    V.get_or_init(|| std::array::from_fn(|i| (std::f64::consts::TAU * i as f64 / VONG as f64).sin_cos()).map(|(s, c)| (c, s)))
}

impl Khoi {
    /// Nửa trục (dài, rộng, đứng), góc xoay và độ cao tâm của các khối cong.
    fn truc(&self) -> (f64, f64, f64, f64, f64) {
        let p = &self.p;
        match self.dang {
            Dang::Cau => (p[2], p[2], p[2], 0.0, p[2]),
            Dang::BauDuc => (p[3] / 2.0, p[4] / 2.0, p[5] / 2.0, p[2], p[5] / 2.0),
            _ => (p[3] / 2.0, p[4] / 2.0, p[5], p[2], 0.0),
        }
    }

    /// Bán kính phần rỗng bên trong (0 là đặc).
    pub fn lo(&self) -> f64 {
        match self.dang {
            Dang::Coc => (self.p[2] - THANH).max(0.0),
            Dang::Vong => self.p[4],
            _ => 0.0,
        }
    }

    pub fn cao(&self) -> f64 {
        match self.dang {
            Dang::Hop | Dang::BauDuc | Dang::Vom => self.p[5],
            Dang::Tru | Dang::Coc | Dang::Vong => self.p[3],
            Dang::Cau => 2.0 * self.p[2],
            Dang::Nam => 2.0 * self.p[4],
            Dang::Non => self.p[4],
        }
    }

    /// Các điểm mà bao lồi của hình chiếu là bóng của khối nhìn từ o.
    fn diem(&self, o: &V3, ra: &mut Vec<V3>) {
        let p = &self.p;
        ra.clear();
        match self.dang {
            Dang::Hop => {
                let (s, c) = p[2].sin_cos();
                for (i, j) in [(-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5)] {
                    let (a, b) = (i * p[3], j * p[4]);
                    let (x, y) = (p[0] + a * c - b * s, p[1] + a * s + b * c);
                    ra.push([x, y, 0.0]);
                    ra.push([x, y, p[5]]);
                }
            }
            Dang::Tru | Dang::Non | Dang::Coc | Dang::Vong => {
                let (r1, r2, h) = if self.dang == Dang::Non { (p[2], p[3], p[4]) } else { (p[2], p[2], p[3]) };
                for (c, s) in vong() {
                    ra.push([p[0] + r1 * c, p[1] + r1 * s, 0.0]);
                    ra.push([p[0] + r2 * c, p[1] + r2 * s, h]);
                }
            }
            Dang::Cau | Dang::BauDuc | Dang::Vom => {
                // đường viền nhìn thấy của khối bầu dục: đưa về hình cầu đơn vị thì nó là một vòng tròn
                let (a, b, h, g, zt) = self.truc();
                let (s, c) = g.sin_cos();
                let d = [o[0] - p[0], o[1] - p[1], o[2] - zt];
                let q = [(d[0] * c + d[1] * s) / a, (d[1] * c - d[0] * s) / b, d[2] / h];
                let n2 = cham(&q, &q).max(1.0001);
                let e = 1.0 / n2.sqrt();
                let n = [q[0] * e, q[1] * e, q[2] * e];
                let k = if n[0].abs() < 0.7 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
                let mut u = crate::hinh_hoc::tich_co_huong(&k, &n);
                let l = 1.0 / cham(&u, &u).sqrt();
                u = u.map(|v| v * l);
                let v = crate::hinh_hoc::tich_co_huong(&n, &u);
                let r = (1.0 - 1.0 / n2).sqrt();
                for (cc, ss) in vong() {
                    let t = [n[0] * e + r * (u[0] * cc + v[0] * ss), n[1] * e + r * (u[1] * cc + v[1] * ss), n[2] * e + r * (u[2] * cc + v[2] * ss)];
                    let (x, y) = (t[0] * a, t[1] * b);
                    if self.dang != Dang::Vom || t[2] > 0.0 {
                        ra.push([p[0] + x * c - y * s, p[1] + x * s + y * c, zt + t[2] * h]);
                    }
                    if self.dang == Dang::Vom {
                        let (x, y) = (cc * a, ss * b);
                        ra.push([p[0] + x * c - y * s, p[1] + x * s + y * c, 0.0]);
                    }
                }
            }
            Dang::Nam => {
                let (s, c) = p[2].sin_cos();
                let (l, r) = (p[3] / 2.0, p[4]);
                for (cc, ss) in vong() {
                    let (a, z) = (r * cc, r + r * ss);
                    for l in [-l, l] {
                        ra.push([p[0] + l * c - a * s, p[1] + l * s + a * c, z]);
                    }
                }
            }
        }
    }

    /// Độ cao của điểm đầu tiên tia (gốc o, hướng d) gặp trên khối. None nếu trượt.
    pub fn gap(&self, o: &V3, d: &V3) -> Option<f64> {
        let p = &self.p;
        match self.dang {
            Dang::Hop => {
                let (s, c) = p[2].sin_cos();
                let (x, y) = (o[0] - p[0], o[1] - p[1]);
                let f = [x * c + y * s, y * c - x * s, o[2] - p[5] / 2.0];
                let e = [d[0] * c + d[1] * s, d[1] * c - d[0] * s, d[2]];
                let nua = [p[3] / 2.0, p[4] / 2.0, p[5] / 2.0];
                let (mut a, mut b) = (f64::MIN, f64::MAX);
                for i in 0..3 {
                    let k = 1.0 / if e[i].abs() < 1e-12 { 1e-12 } else { e[i] };
                    let (t0, t1) = ((-nua[i] - f[i]) * k, (nua[i] - f[i]) * k);
                    a = a.max(t0.min(t1));
                    b = b.min(t0.max(t1));
                }
                (a < b).then(|| o[2] + a * d[2])
            }
            Dang::Cau | Dang::BauDuc | Dang::Vom => {
                let (a, b, h, g, zt) = self.truc();
                let (s, c) = g.sin_cos();
                let (x, y) = (o[0] - p[0], o[1] - p[1]);
                let f = [(x * c + y * s) / a, (y * c - x * s) / b, (o[2] - zt) / h];
                let e = [(d[0] * c + d[1] * s) / a, (d[1] * c - d[0] * s) / b, d[2] / h];
                let (aa, bb, cc) = (cham(&e, &e), cham(&e, &f), cham(&f, &f) - 1.0);
                let s = bb * bb - aa * cc;
                let z = o[2] + (-bb - s.max(0.0).sqrt()) / aa * d[2];
                (s > 0.0 && z >= -1e-6).then_some(z.max(0.0))
            }
            Dang::Tru | Dang::Non | Dang::Coc | Dang::Vong => {
                let (r1, r2, h) = if self.dang == Dang::Non { (p[2], p[3], p[4]) } else { (p[2], p[2], p[3]) };
                let (x, y) = (o[0] - p[0], o[1] - p[1]);
                // nắp trên
                let t = (h - o[2]) / d[2];
                let (a, b) = (x + t * d[0], y + t * d[1]);
                if t > 0.0 && a * a + b * b <= r2 * r2 {
                    let q = self.lo();
                    if a * a + b * b >= q * q {
                        return Some(h);
                    }
                    // chui qua miệng: gặp thành trong phía xa, hoặc đáy
                    let (aa, bb, cc) = (d[0] * d[0] + d[1] * d[1], x * d[0] + y * d[1], x * x + y * y - q * q);
                    let z = o[2] + (-bb + (bb * bb - aa * cc).max(0.0).sqrt()) / aa * d[2];
                    let day = if self.dang == Dang::Coc { THANH.min(0.3 * h) } else { 0.0 };
                    return if z > day { Some(z) } else { (day > 0.0).then_some(day) };
                }
                // mặt bên: bán kính giảm đều theo độ cao
                let k = (r2 - r1) / h;
                let (m, n) = (r1 + k * o[2], k * d[2]);
                let (aa, bb, cc) = (d[0] * d[0] + d[1] * d[1] - n * n, x * d[0] + y * d[1] - m * n, x * x + y * y - m * m);
                let s = bb * bb - aa * cc;
                if s <= 0.0 {
                    return None;
                }
                let z = o[2] + (-bb - s.sqrt()) / aa * d[2];
                (z >= -1e-6 && z <= h + 1e-6).then_some(z.max(0.0))
            }
            Dang::Nam => {
                let (s, c) = p[2].sin_cos();
                let (l, r) = (p[3] / 2.0, p[4]);
                let (x, y) = (o[0] - p[0], o[1] - p[1]);
                let (f, e) = ([x * c + y * s, y * c - x * s, o[2] - r], [d[0] * c + d[1] * s, d[1] * c - d[0] * s, d[2]]);
                let mut gan = f64::MAX;
                let (aa, bb, cc) = (e[1] * e[1] + e[2] * e[2], f[1] * e[1] + f[2] * e[2], f[1] * f[1] + f[2] * f[2] - r * r);
                let q = bb * bb - aa * cc;
                if q > 0.0 {
                    let t = (-bb - q.sqrt()) / aa;
                    if (f[0] + t * e[0]).abs() <= l {
                        gan = t;
                    }
                }
                if e[0].abs() > 1e-9 {
                    let t = (-l * e[0].signum() - f[0]) / e[0];
                    let (a, b) = (f[1] + t * e[1], f[2] + t * e[2]);
                    if t > 0.0 && a * a + b * b <= r * r {
                        gan = gan.min(t);
                    }
                }
                (gan < f64::MAX).then(|| o[2] + gan * d[2])
            }
        }
    }

    /// Khoảng [đáy, đỉnh] của khối trên cột đứng qua (x, y).
    pub fn cot(&self, x: f64, y: f64) -> Option<(f64, f64)> {
        let p = &self.p;
        let (dx, dy) = (x - p[0], y - p[1]);
        match self.dang {
            Dang::Hop => {
                let (s, c) = p[2].sin_cos();
                ((dx * c + dy * s).abs() <= p[3] / 2.0 && (dy * c - dx * s).abs() <= p[4] / 2.0).then_some((0.0, p[5]))
            }
            Dang::Tru | Dang::Coc | Dang::Vong => {
                let (r, q) = (dx.hypot(dy), self.lo());
                if r > p[2] {
                    None
                } else if r >= q {
                    Some((0.0, p[3]))
                } else {
                    (self.dang == Dang::Coc).then_some((0.0, THANH.min(0.3 * p[3])))
                }
            }
            Dang::Cau | Dang::BauDuc | Dang::Vom => {
                let (a, b, h, g, zt) = self.truc();
                let (s, c) = g.sin_cos();
                let (u, v) = ((dx * c + dy * s) / a, (dy * c - dx * s) / b);
                let q = 1.0 - u * u - v * v;
                (q >= 0.0).then(|| (if self.dang == Dang::Vom { 0.0 } else { zt - h * q.sqrt() }, zt + h * q.sqrt()))
            }
            Dang::Nam => {
                let (s, c) = p[2].sin_cos();
                let v = dy * c - dx * s;
                let q = p[4] * p[4] - v * v;
                ((dx * c + dy * s).abs() <= p[3] / 2.0 && q >= 0.0).then(|| (p[4] - q.sqrt(), p[4] + q.sqrt()))
            }
            Dang::Non => {
                let r = dx.hypot(dy);
                let (r1, r2, h) = (p[2], p[3], p[4]);
                if r <= r2.min(r1) {
                    Some((0.0, h))
                } else if r <= r1 {
                    Some((0.0, h * (r1 - r) / (r1 - r2)))
                } else if r <= r2 {
                    Some((h * (r - r1) / (r2 - r1), h))
                } else {
                    None
                }
            }
        }
    }
}

/// Một góc nhìn của vật.
pub struct GocNhin {
    pub tt: TuThe,
    pub m: MatNa,
    pub o: V3,
    /// Vài trăm tia rải đều trong mặt nạ (tránh mép): hướng, độ cao mạng đo được
    pub tia: Vec<(V3, f64)>,
    /// Độ cao mạng đo cho từng pixel của khung mặt nạ
    pub cao: Option<Vec<f32>>,
}

impl GocNhin {
    /// cao: độ cao mạng đo cho từng pixel của khung mặt nạ (theo hàng), nếu có.
    pub fn moi(tt: TuThe, m: MatNa, cao: Option<&[f32]>) -> GocNhin {
        let mut tia = vec![];
        if let Some(z) = cao {
            // chỉ lấy điểm cách mép vật ít nhất 2 pixel: sát mép mạng hay trộn vật với nền
            for le in [2i32, 1, 0] {
                let trong = |i: i32, j: i32| {
                    (-le..=le).all(|b| (-le..=le).all(|a| {
                        let (x, y) = (i + a, j + b);
                        x >= 0 && y >= 0 && (x as usize) < m.w && (y as usize) < m.h && m.m[y as usize * m.w + x as usize] > 0
                    }))
                };
                let buoc = ((m.dien_tich / 360.0).sqrt().floor() as usize).max(1);
                for j in (0..m.h).step_by(buoc) {
                    for i in (0..m.w).step_by(buoc) {
                        if trong(i as i32, j as i32) {
                            tia.push((tt.tia((m.x0 + i as i32) as f64, (m.y0 + j as i32) as f64), (z[j * m.w + i] as f64).max(0.0)));
                        }
                    }
                }
                if tia.len() >= 12 {
                    break;
                }
                tia.clear();
            }
        }
        GocNhin { o: tt.tam(), tt, m, tia, cao: cao.map(|z| z.to_vec()) }
    }

    pub fn phan_vi(&self, q: f64) -> Option<f64> {
        let mut z: Vec<f64> = self.tia.iter().map(|t| t.1).collect();
        if z.is_empty() {
            return None;
        }
        let k = ((z.len() - 1) as f64 * q) as usize;
        Some(*z.select_nth_unstable_by(k, f64::total_cmp).1)
    }
}

/// Trọng số của phần độ cao so với phần bóng.
#[derive(Clone, Copy, Debug)]
pub struct CaiDat {
    pub tin_cao: f64,
    /// Sai số tương đối của mạng đo độ cao sau khi đã chỉnh hệ số chung
    pub sai_cao: f64,
    /// Hệ số chung được phép xê dịch cỡ bao nhiêu (theo log)
    pub sai_he: f64,
    /// Ưu tiên khối cong tròn đều: phần khuất phía sau không thấy được nên bề sâu của nó rất nhập nhằng
    pub tron: f64,
    /// Lăng trụ đáy bất kỳ và trường độ cao lúc nào cũng khớp, nên chỉ nhận khi khối cơ bản lệch hơn chừng này
    pub phat_lang_tru: f64,
    pub phat_truong: f64,
}

impl CaiDat {
    /// Hệ số chung `he` khác thường tới mức nào với vật cao h. Đo trên 175 vật ảo: mạng hay cho dư khoảng 10%; vật cao thì hệ số ổn định,
    /// vật thấp thì tản rộng vì sai số cố định cỡ 1 mm của mạng.
    pub fn lech_he(&self, he: f64, h: f64) -> f64 {
        let s = 0.55 * self.sai_he + 0.25 / (h + 0.5);
        0.5 * ((he / 0.9).ln() / s).powi(2).min(9.0)
    }
}

impl Default for CaiDat {
    fn default() -> Self {
        CaiDat { tin_cao: 0.06, sai_cao: 0.08, sai_he: 0.18, tron: 0.012, phat_lang_tru: 0.035, phat_truong: 0.075 }
    }
}

struct Cham<'a> {
    goc: &'a [GocNhin],
    cd: CaiDat,
    diem: Vec<V3>,
    q: Vec<(f64, f64)>,
}

impl Cham<'_> {
    fn hop_le(dang: Dang, x: &[f64]) -> [f64; 6] {
        let mut p = [0.0; 6];
        for (i, v) in x.iter().enumerate() {
            p[i] = if dang.do_dai(i) { v.abs().max(0.05) } else { *v };
        }
        if dang == Dang::Non {
            p[3] = p[3].max(0.02);
        }
        if dang == Dang::Vong {
            p[4] = p[4].min(p[2] - 0.08).max(0.03);
        }
        p
    }

    fn tinh(&mut self, dang: Dang, x: &[f64]) -> (f64, f64, f64, f64) {
        let k = Khoi { dang, p: Self::hop_le(dang, x), lech: 0.0, he: 1.0, lech_bong: 0.0, lech_cao: 0.0 };
        let (mut e, mut he_ra, mut bong, mut cao) = (0.0, 1.0, 0.0, 0.0);
        for g in self.goc {
            if k.cao() > 0.9 * g.o[2] {
                return (9.0, 1.0, 1.0, 3.0);
            }
            k.diem(&g.o, &mut self.diem);
            self.q.clear();
            self.q.extend(self.diem.iter().map(|p| {
                let (u, v, _) = g.tt.chieu3(p);
                (u, v)
            }));
            let dg = bao_loi(&mut self.q);
            let l = if dang == Dang::Vong {
                // nhìn thấy mặt gỗ qua lỗ: chỗ miệng trên và miệng dưới của lỗ chồng lên nhau
                let mieng = |z: f64| -> Vec<(f64, f64)> {
                    let mut q = vong().iter().map(|(c, s)| g.tt.chieu3(&[k.p[0] + k.p[4] * c, k.p[1] + k.p[4] * s, z])).map(|t| (t.0, t.1)).collect();
                    bao_loi(&mut q)
                };
                let lo = giao_loi(&mieng(k.p[3]), &mieng(0.0));
                let ((a, b), (c, d)) = (g.m.trung(&dg), g.m.trung(&lo));
                1.0 - (a - c) / (b - d + g.m.dien_tich - (a - c)).max(1e-9)
            } else {
                g.m.lech(&dg)
            };
            e += l;
            bong += l;
            if g.tia.is_empty() {
                continue;
            }
            // hệ số chung của mạng: tỉ số giữa tổng độ cao của khối và tổng độ cao đo được
            let (mut a, mut b, mut truot) = (0.0, 0.0, 0usize);
            let mut z: [f64; 512] = [0.0; 512];
            let n = g.tia.len().min(512);
            for (i, (d, do_)) in g.tia[..n].iter().enumerate() {
                match k.gap(&g.o, d) {
                    Some(v) => {
                        z[i] = v;
                        a += v;
                        b += do_;
                    }
                    None => {
                        z[i] = f64::NAN;
                        truot += 1;
                    }
                }
            }
            let he = if b > 1e-6 { (a / b).clamp(0.4, 2.5) } else { 1.0 };
            let s = 0.06 + self.cd.sai_cao * k.cao();
            let mut r = 0.0;
            for (i, (_, do_)) in g.tia[..n].iter().enumerate() {
                if z[i].is_finite() {
                    r += ((z[i] - he * do_).abs() / s).min(3.0);
                }
            }
            r = (r + 3.0 * truot as f64) / n as f64;
            cao += r;
            e += self.cd.tin_cao * (r + self.cd.lech_he(he, k.cao()));
            he_ra = he;
        }
        e /= self.goc.len() as f64;
        if matches!(dang, Dang::BauDuc | Dang::Vom) {
            e += self.cd.tron * (k.p[3] / k.p[4]).ln().powi(2);
        }
        (e, he_ra, bong / self.goc.len() as f64, cao / self.goc.len() as f64)
    }
}

/// Tìm cực tiểu không cần đạo hàm (Nelder-Mead).
pub fn nelder_mead(mut f: impl FnMut(&[f64]) -> f64, x0: &[f64], buoc: &[f64], vong: usize, du: f64) -> (Vec<f64>, f64) {
    let n = x0.len();
    let mut s: Vec<(Vec<f64>, f64)> = (0..=n)
        .map(|i| {
            let mut x = x0.to_vec();
            if i > 0 {
                x[i - 1] += buoc[i - 1];
            }
            let v = f(&x);
            (x, v)
        })
        .collect();
    let mut giua = vec![0.0; n];
    for _ in 0..vong {
        s.sort_by(|a, b| a.1.total_cmp(&b.1));
        if s[n].1 - s[0].1 < du {
            break;
        }
        for (j, g) in giua.iter_mut().enumerate() {
            *g = s[..n].iter().map(|t| t.0[j]).sum::<f64>() / n as f64;
        }
        let di = |t: f64, xau: &[f64]| -> Vec<f64> { giua.iter().zip(xau).map(|(g, x)| g + t * (x - g)).collect() };
        let x = di(-1.0, &s[n].0);
        let v = f(&x);
        if v < s[0].1 {
            let x2 = di(-2.0, &s[n].0);
            let v2 = f(&x2);
            s[n] = if v2 < v { (x2, v2) } else { (x, v) };
        } else if v < s[n - 1].1 {
            s[n] = (x, v);
        } else {
            let t = if v < s[n].1 { -0.5 } else { 0.5 };
            let x2 = di(t, &s[n].0);
            let v2 = f(&x2);
            if v2 < s[n].1.min(v) {
                s[n] = (x2, v2);
            } else {
                let tot = s[0].0.clone();
                for t in s.iter_mut().skip(1) {
                    for (a, b) in t.0.iter_mut().zip(&tot) {
                        *a = b + 0.5 * (*a - b);
                    }
                    t.1 = f(&t.0);
                }
            }
        }
    }
    s.sort_by(|a, b| a.1.total_cmp(&b.1));
    s.swap_remove(0)
}

/// Phần mặt gỗ mà vật có chiều cao h phải đứng lên trên, tính từ góc nhìn đầu tiên: giao của mặt nạ chiếu xuống z = 0 và z = h.
/// Trả về (tâm x, tâm y, góc trục dài, dài, rộng, diện tích) theo ô.
pub fn chan_tho(g: &GocNhin, h: f64) -> Option<[f64; 6]> {
    let (h0, h1) = (g.tt.h_tai(0.0), g.tt.h_tai(h));
    // khung bao trên mặt gỗ của mặt nạ ở z = 0 và z = h
    let i0 = crate::hinh_hoc::nghich_dao(&h0);
    let i1 = crate::hinh_hoc::nghich_dao(&h1);
    let mut b = [[f64::MAX, f64::MAX, f64::MIN, f64::MIN]; 2];
    for j in 0..g.m.h {
        for i in 0..g.m.w {
            if g.m.m[j * g.m.w + i] == 0 {
                continue;
            }
            let trong = i > 0 && i + 1 < g.m.w && j > 0 && j + 1 < g.m.h && g.m.m[j * g.m.w + i - 1] > 0 && g.m.m[j * g.m.w + i + 1] > 0 && g.m.m[(j - 1) * g.m.w + i] > 0 && g.m.m[(j + 1) * g.m.w + i] > 0;
            if trong {
                continue;
            }
            let (u, v) = ((g.m.x0 + i as i32) as f64, (g.m.y0 + j as i32) as f64);
            for (b, t) in b.iter_mut().zip([&i0, &i1]) {
                let (x, y) = crate::hinh_hoc::chieu(t, u, v);
                b[0] = b[0].min(x);
                b[1] = b[1].min(y);
                b[2] = b[2].max(x);
                b[3] = b[3].max(y);
            }
        }
    }
    let (x0, y0, x1, y1) = (b[0][0].max(b[1][0]), b[0][1].max(b[1][1]), b[0][2].min(b[1][2]), b[0][3].min(b[1][3]));
    if x1 <= x0 || y1 <= y0 {
        return None;
    }
    let d = ((x1 - x0).max(y1 - y0) / 48.0).max(0.02);
    let (mut n, mut sx, mut sy, mut xx, mut xy, mut yy) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    let mut y = y0 + d / 2.0;
    while y < y1 {
        let mut x = x0 + d / 2.0;
        while x < x1 {
            let (a, c) = crate::hinh_hoc::chieu(&h0, x, y);
            let (e, f) = crate::hinh_hoc::chieu(&h1, x, y);
            if g.m.co(a, c) && g.m.co(e, f) {
                n += 1.0;
                sx += x;
                sy += y;
                xx += x * x;
                xy += x * y;
                yy += y * y;
            }
            x += d;
        }
        y += d;
    }
    if n < 4.0 {
        return None;
    }
    let (mx, my) = (sx / n, sy / n);
    let (a, b, c) = (xx / n - mx * mx, xy / n - mx * my, yy / n - my * my);
    let t = 0.5 * (2.0 * b).atan2(a - c);
    let k = ((a - c) * (a - c) / 4.0 + b * b).sqrt();
    let (l1, l2) = ((a + c) / 2.0 + k, ((a + c) / 2.0 - k).max(1e-5));
    Some([mx, my, t, (12.0 * l1).sqrt(), (12.0 * l2).sqrt(), n * d * d])
}

/// Khớp mọi dáng khối, trả về theo thứ tự lệch ít nhất trước.
pub fn khop(goc: &[GocNhin], cd: CaiDat, dangs: &[Dang]) -> Vec<Khoi> {
    let g = &goc[0];
    let hs: Vec<f64> = match g.phan_vi(0.92) {
        Some(h) => vec![(h * 0.92).max(0.08), (h * 1.12).max(0.12)],
        None => vec![0.3, 1.0, 2.5, 6.0],
    };
    let hs: Vec<f64> = hs.into_iter().map(|h| h.min(0.8 * g.o[2])).collect();
    let mut viec: Vec<(Dang, Vec<f64>)> = vec![];
    let co_lo = g.m.co_lo();
    for (i, &h0) in hs.iter().enumerate() {
        // vật mảnh mà chiều cao hơi dư là giao của hai mặt phẳng rỗng: hạ dần xuống
        let Some((h, [x, y, t, l, w, s])) = (0..7).map(|k| h0 * 0.8f64.powi(k)).find_map(|h| chan_tho(g, h).map(|c| (h, c))) else { continue };
        let (l, w, r) = (l.max(0.15), w.max(0.15), (s / std::f64::consts::PI).sqrt().max(0.08));
        for &d in dangs {
            match d {
                Dang::Hop => {
                    viec.push((d, vec![x, y, t, l, w, h]));
                    if l < 1.6 * w {
                        viec.push((d, vec![x, y, t + 0.78, l * 0.9, w * 0.9, h]));
                    } else if i == 0 {
                        viec.push((d, vec![x, y, t + 0.3, l * 0.95, w * 0.9, h]));
                    }
                }
                Dang::Tru => viec.push((d, vec![x, y, r, h])),
                Dang::Coc if r > 1.2 && h > 1.0 => viec.push((d, vec![x, y, r, h])),
                // chỉ thử vòng khi mặt nạ có lỗ thật
                Dang::Vong if co_lo => viec.push((d, vec![x, y, (0.5 * (l * w).sqrt()).max(r), h, 0.35 * (l * w).sqrt()])),
                Dang::Nam => viec.push((d, vec![x, y, t, l, (w.min(h) / 2.0).max(0.08)])),
                Dang::Non => viec.push((d, vec![x, y, r * 1.15, r * 0.4, h])),
                Dang::BauDuc if i == 0 => viec.push((d, vec![x, y, t, l * 1.1, w * 1.1, h])),
                Dang::Vom => viec.push((d, vec![x, y, t, l * 1.1, w * 1.1, h])),
                _ => {}
            }
        }
    }
    // tâm và cỡ của vật tròn suy thẳng từ bề ngang trên ảnh
    let (mut a, mut b) = (usize::MAX, 0);
    let (mut su, mut sv) = (0.0, 0.0);
    for j in 0..g.m.h {
        for i in 0..g.m.w {
            if g.m.m[j * g.m.w + i] > 0 {
                a = a.min(i);
                b = b.max(i);
                su += i as f64;
                sv += j as f64;
            }
        }
    }
    let rong = (b + 1).saturating_sub(a) as f64;
    let (u, v) = (su / g.m.dien_tich + g.m.x0 as f64, sv / g.m.dien_tich + g.m.y0 as f64);
    let (d, mut r) = (g.tt.tia(u, v), 1.0);
    let mut x = [0.0; 3];
    for _ in 0..8 {
        let t = (r - g.o[2]) / d[2];
        x = [g.o[0] + t * d[0], g.o[1] + t * d[1], r];
        r = (rong / 2.0 * t / g.tt.k[0]).min(0.4 * g.o[2]);
    }
    for &d in dangs {
        match d {
            Dang::Cau => viec.push((d, vec![x[0], x[1], r])),
            Dang::BauDuc => viec.push((d, vec![x[0], x[1], 0.3, 2.1 * r, 1.9 * r, hs[0]])),
            _ => {}
        }
    }
    use rayon::prelude::*;
    let mut kq: Vec<Khoi> = viec
        .par_iter()
        .map(|(dang, x0)| {
            let mut c = Cham { goc, cd, diem: Vec::with_capacity(2 * VONG), q: Vec::with_capacity(2 * VONG) };
            let buoc: Vec<f64> = x0.iter().enumerate().map(|(i, v)| if dang.do_dai(i) { 0.18 * v.abs() + 0.08 } else if i < 2 { 0.25 } else { 0.25 }).collect();
            let f = |c: &mut Cham, x: &[f64]| c.tinh(*dang, x).0;
            let (x, _) = nelder_mead(|x| f(&mut c, x), x0, &buoc, 220, 2e-5);
            let b2: Vec<f64> = buoc.iter().map(|b| -0.3 * b).collect();
            let (x, v) = nelder_mead(|x| f(&mut c, x), &x, &b2, 220, 5e-6);
            let (_, he, lech_bong, lech_cao) = c.tinh(*dang, &x);
            Khoi { dang: *dang, p: Cham::hop_le(*dang, &x), lech: v + dang.phat(), he, lech_bong, lech_cao }
        })
        .collect();
    kq.sort_by(|a, b| a.lech.total_cmp(&b.lech));
    // mỗi dáng chỉ giữ kết quả tốt nhất
    let mut co = vec![];
    kq.retain(|k| !co.contains(&k.dang) && {
        co.push(k.dang);
        true
    });
    kq
}

/// Tư thế camera gần giống máy thật, để thử.
#[cfg(test)]
pub fn camera_thu() -> TuThe {
    use crate::hinh_hoc::nhan;
    // gần giống máy thật: camera ở (9,6; -24,4; 16,6) nhìn xuống giữa tấm gỗ
    let c = [9.6, -24.4, 16.6];
    let z = {
        let d = [0.0, 13.0 - c[1], -c[2]];
        let l = cham(&d, &d).sqrt();
        d.map(|v| v / l)
    };
    let x = [1.0, 0.0, 0.0];
    let y = crate::hinh_hoc::tich_co_huong(&z, &x);
    let r = [x[0], x[1], x[2], y[0], y[1], y[2], z[0], z[1], z[2]];
    let t = crate::hinh_hoc::nhan_v(&r, &c).map(|v| -v);
    let k = nhan(&[1.0, 0.0, 580.0, 0.0, 1.0, 350.0, 0.0, 0.0, 1.0], &[1212.0, 0.0, 0.0, 0.0, 1212.0, 0.0, 0.0, 0.0, 1.0]);
    TuThe { k, r, t }
}

#[cfg(test)]
mod thu {
    use super::*;

    fn goc(k: &Khoi, tt: TuThe, sai: f64) -> GocNhin {
        let mut d = vec![];
        k.diem(&tt.tam(), &mut d);
        let mut q: Vec<_> = d.iter().map(|p| tt.chieu3(p)).map(|p| (p.0, p.1)).collect();
        let dg = bao_loi(&mut q);
        let (w, h) = (1160, 700);
        let trong = |x: f64, y: f64| (0..dg.len()).all(|i| {
            let (a, b) = (dg[i], dg[(i + 1) % dg.len()]);
            (b.0 - a.0) * (y - a.1) - (b.1 - a.1) * (x - a.0) >= 0.0
        });
        let o = tt.tam();
        let nhan: Vec<u8> = (0..w * h).map(|i| ((i % w) as f64, (i / w) as f64)).map(|(x, y)| (trong(x, y) && (k.lo() == 0.0 || k.gap(&o, &tt.tia(x, y)).is_some())) as u8).collect();
        let m = MatNa::tu_nhan(&nhan, w, h, 1, 4).unwrap();
        let cao: Vec<f32> = (0..m.w * m.h)
            .map(|i| k.gap(&o, &tt.tia((m.x0 + (i % m.w) as i32) as f64, (m.y0 + (i / m.w) as i32) as f64)).unwrap_or(0.0) as f32 * sai as f32)
            .collect();
        GocNhin::moi(tt, m, Some(&cao))
    }

    #[test]
    fn tim_lai_dung_khoi() {
        let tt = camera_thu();
        for (dang, p) in [
            (Dang::Hop, [6.0, 9.0, 0.5, 4.0, 2.5, 3.0]),
            (Dang::Tru, [12.0, 15.0, 1.8, 4.0, 0.0, 0.0]),
            (Dang::Cau, [9.0, 20.0, 1.4, 0.0, 0.0, 0.0]),
            (Dang::Nam, [5.0, 14.0, 0.7, 5.0, 0.7, 0.0]),
            (Dang::Non, [13.0, 8.0, 2.0, 0.6, 3.5, 0.0]),
            (Dang::BauDuc, [10.0, 11.0, 0.4, 4.0, 2.8, 1.8]),
            (Dang::Vom, [9.0, 12.0, 0.5, 7.0, 5.0, 2.6]),
            (Dang::Coc, [9.0, 12.0, 3.0, 7.0, 0.0, 0.0]),
            (Dang::Vong, [11.0, 9.0, 4.0, 1.5, 2.6, 0.0]),
        ] {
            let that = Khoi { dang, p, lech: 0.0, he: 1.0, lech_bong: 0.0, lech_cao: 0.0 };
            // mạng đo độ cao dư 20%: phải tự chỉnh lại được
            let g = goc(&that, tt, 1.2);
            let ds = khop(std::slice::from_ref(&g), CaiDat::default(), &CAC_DANG);
            let k = &ds[0];
            println!("{:?} -> {:?}", that, k);
            assert_eq!(k.dang, dang, "{ds:?}");
            assert!((k.p[0] - p[0]).abs() < 0.15 && (k.p[1] - p[1]).abs() < 0.25, "{k:?}");
            assert!((k.cao() - that.cao()).abs() < 0.25, "{k:?}");
            assert!((k.he - 1.0 / 1.2).abs() < 0.08, "{k:?}");
        }
    }
}
