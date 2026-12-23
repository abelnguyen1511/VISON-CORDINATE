//! Tìm khối 3D của một vật từ mặt nạ của nó, ở một hoặc nhiều góc nhìn, cộng với độ cao do mạng đo độ sâu ước lượng.
//!
//! Mỗi dáng khối (hộp, trụ, cầu, bầu dục, trụ nằm, nón cụt, vòm, cốc, vòng, nêm) được chỉnh cho tới khi bóng của nó trùng mặt nạ và mặt nhìn thấy của nó
//! khớp độ cao đo được; dáng nào còn lệch ít nhất thì nhận. Mạng đo độ cao hay sai theo một hệ số chung cho cả vật, nên chỉ dùng
//! hình dạng của bản đồ độ cao và cho hệ số đó xê dịch, chứ không tin thẳng từng con số.
use crate::hinh_hoc::{cham, TuThe, V3};
use crate::mat_na::{bao_loi, giao_loi, MatNa};
use crate::nep::Nep;
use crate::tia::{Loat, TOI_DA};
use std::sync::Arc;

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
    /// x, y, góc, dài, rộng, cao (mặt trên dốc từ 0 lên hết chiều cao theo chiều dài)
    Nem = 9,
}

/// Bề dày thành cốc (ô): từ một góc nhìn không đo được nên lấy cỡ thường gặp.
pub const THANH: f64 = 0.3;

pub const CAC_DANG: [Dang; 10] = [Dang::Hop, Dang::Tru, Dang::Cau, Dang::BauDuc, Dang::Nam, Dang::Non, Dang::Vom, Dang::Coc, Dang::Vong, Dang::Nem];

impl Dang {
    pub fn so_ts(self) -> usize {
        match self {
            Dang::Hop | Dang::BauDuc | Dang::Vom | Dang::Nem => 6,
            Dang::Tru | Dang::Coc => 4,
            Dang::Cau => 3,
            Dang::Nam | Dang::Non | Dang::Vong => 5,
        }
    }
    /// Tham số thứ i có phải là độ dài (phải dương) không.
    fn do_dai(self, i: usize) -> bool {
        match self {
            Dang::Hop | Dang::BauDuc | Dang::Nam | Dang::Vom | Dang::Nem => i >= 3,
            _ => i >= 2,
        }
    }
    /// Dáng nhiều tham số dễ khớp hơn nên phải khớp hơn hẳn mới được chọn. Chỉnh trên bộ đề, kiểm chéo theo cảnh.
    pub fn phat(self) -> f64 {
        match self {
            Dang::Hop => 0.7,
            Dang::Tru | Dang::Cau | Dang::Vong => 0.0,
            Dang::BauDuc => 3.2,
            Dang::Nam => 0.5,
            Dang::Non => 1.7,
            Dang::Vom => 3.4,
            Dang::Nem => 3.0,
            // cốc và trụ đặc có cùng một bóng: không thi chung mà xét riêng miệng cốc (xem `do_rong_long`)
            Dang::Coc => 0.0,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Khoi {
    pub dang: Dang,
    pub p: [f64; 6],
    /// Mức không khớp còn lại (nhỏ là tốt), tính bằng số lần sai số thường gặp.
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
    pub(crate) fn truc(&self) -> (f64, f64, f64, f64, f64) {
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
            Dang::Hop | Dang::BauDuc | Dang::Vom | Dang::Nem => self.p[5],
            Dang::Tru | Dang::Coc | Dang::Vong => self.p[3],
            Dang::Cau => 2.0 * self.p[2],
            Dang::Nam => 2.0 * self.p[4],
            Dang::Non => self.p[4],
        }
    }

    /// Bán kính vòng tròn quanh (x, y) chứa trọn chân khối.
    pub fn ban_kinh(&self) -> f64 {
        let p = &self.p;
        match self.dang {
            Dang::Hop | Dang::Nem => 0.5 * p[3].hypot(p[4]),
            Dang::BauDuc | Dang::Vom => 0.5 * p[3].max(p[4]),
            Dang::Tru | Dang::Coc | Dang::Vong | Dang::Cau => p[2],
            Dang::Nam => (0.5 * p[3]).hypot(p[4]),
            Dang::Non => p[2].max(p[3]),
        }
    }

    pub fn the_tich(&self) -> f64 {
        use std::f64::consts::PI;
        let p = &self.p;
        match self.dang {
            Dang::Hop => p[3] * p[4] * p[5],
            Dang::Nem => 0.5 * p[3] * p[4] * p[5],
            Dang::BauDuc => PI / 6.0 * p[3] * p[4] * p[5],
            Dang::Vom => PI / 6.0 * p[3] * p[4] * p[5],
            Dang::Tru => PI * p[2] * p[2] * p[3],
            Dang::Coc => PI * (p[2] * p[2] - self.lo().powi(2)) * p[3] + PI * self.lo().powi(2) * THANH.min(0.3 * p[3]),
            Dang::Vong => PI * (p[2] * p[2] - p[4] * p[4]) * p[3],
            Dang::Cau => 4.0 / 3.0 * PI * p[2].powi(3),
            Dang::Nam => PI * p[4] * p[4] * p[3],
            Dang::Non => PI * p[4] / 3.0 * (p[2] * p[2] + p[2] * p[3] + p[3] * p[3]),
        }
    }

    /// Các điểm mà bao lồi của hình chiếu là bóng của khối nhìn từ o.
    fn diem(&self, o: &V3, ra: &mut Vec<V3>) {
        let p = &self.p;
        ra.clear();
        match self.dang {
            Dang::Hop | Dang::Nem => {
                let (s, c) = p[2].sin_cos();
                for (i, j) in [(-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5)] {
                    let (a, b) = (i * p[3], j * p[4]);
                    let (x, y) = (p[0] + a * c - b * s, p[1] + a * s + b * c);
                    ra.push([x, y, 0.0]);
                    if self.dang == Dang::Hop || i > 0.0 {
                        ra.push([x, y, p[5]]);
                    }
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
            Dang::Nem => {
                let (s, c) = p[2].sin_cos();
                let (x, y) = (o[0] - p[0], o[1] - p[1]);
                let (f, e) = ([x * c + y * s, y * c - x * s, o[2]], [d[0] * c + d[1] * s, d[1] * c - d[0] * s, d[2]]);
                let (l, w, k) = (p[3] / 2.0, p[4] / 2.0, p[5] / p[3]);
                // sáu nửa không gian a + b·t <= 0
                let (mut v, mut r) = (f64::MIN, f64::MAX);
                for (a, b) in [(f[0] - l, e[0]), (-f[0] - l, -e[0]), (f[1] - w, e[1]), (-f[1] - w, -e[1]), (-f[2], -e[2]), (f[2] - k * (f[0] + l), e[2] - k * e[0])] {
                    if b < -1e-12 {
                        v = v.max(-a / b);
                    } else if b > 1e-12 {
                        r = r.min(-a / b);
                    } else if a > 0.0 {
                        return None;
                    }
                }
                (v < r).then(|| o[2] + v * d[2])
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
            Dang::Nem => {
                let (s, c) = p[2].sin_cos();
                let u = (dx * c + dy * s) / p[3] + 0.5;
                ((0.0..=1.0).contains(&u) && (dy * c - dx * s).abs() <= p[4] / 2.0).then_some((0.0, p[5] * u))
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
    /// Các tia đó, xếp để tính cả loạt
    pub loat: Loat,
    /// Độ cao mạng đo cho từng pixel của khung mặt nạ
    pub cao: Option<Vec<f32>>,
    /// Nếp gấp nhìn thấy trên vật, nếu có ảnh
    pub nep: Option<Arc<Nep>>,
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
        // cứ ba tia lấy một tia đứng trước: lấy n / 3 tia đầu vẫn rải đều khắp vật
        let n = tia.len().min(TOI_DA) / 4 * 4;
        let tia: Vec<(V3, f64)> = (0..3).flat_map(|i| tia[..n].iter().skip(i).step_by(3).copied()).collect();
        GocNhin { o: tt.tam(), tt, m, loat: Loat::moi(&tia), tia, cao: cao.map(|z| z.to_vec()), nep: None }
    }

    /// Kèm ảnh để tìm nếp gấp trên vật. mau(i, j): Y, U, V của pixel.
    pub fn voi_mau(mut self, mau: &dyn Fn(i32, i32) -> [f32; 3]) -> GocNhin {
        self.nep = Some(Arc::new(Nep::moi(&self.m, mau)));
        self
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

/// Mức không khớp của một khối = lệch bóng (tính bằng số lần sai số mép mặt nạ) + tin_cao x lệch độ cao + tin_he x hệ số chung khác thường.
#[derive(Clone, Copy, Debug)]
pub struct CaiDat {
    /// Mép mặt nạ sai cỡ bao nhiêu pixel
    pub sai_mep: f64,
    pub tin_cao: f64,
    /// Sai số tương đối của mạng đo độ cao sau khi đã chỉnh hệ số chung
    pub sai_cao: f64,
    pub tin_he: f64,
    /// Ưu tiên khối cong tròn đều: phần khuất phía sau không thấy được nên bề sâu của nó rất nhập nhằng
    pub tron: f64,
    /// Cạnh của khối trùng với nếp gấp trên ảnh thì được cộng điểm, không thấy nếp thì bị trừ; ranh giới giữa hai bên (0..1)
    pub tin_nep: f64,
    pub nep_giua: f64,
    /// Phạt hộp hình que (xem `Cham::tinh`)
    pub que: f64,
}

impl CaiDat {
    /// Hệ số chung `he` khác thường tới mức nào với vật cao h. Đo trên 175 vật ảo: mạng hay cho dư khoảng 10%; vật cao thì hệ số ổn định,
    /// vật thấp thì tản rộng vì sai số cố định cỡ 1 mm của mạng.
    pub fn lech_he(&self, he: f64, h: f64) -> f64 {
        0.5 * ((he / 0.9).ln() / (0.1 + 0.25 / (h + 0.5))).powi(2).min(9.0)
    }

    /// Phần lệch bóng: bình phương khi nhỏ, thẳng khi lớn.
    pub fn lech_bong(&self, l: f64, sai: f64) -> f64 {
        let x = l / sai;
        const G: f64 = 1.2;
        if x < G { 0.5 * x * x } else { G * x - 0.5 * G * G }
    }
}

impl Default for CaiDat {
    fn default() -> Self {
        CaiDat { sai_mep: 0.35, tin_cao: 1.7, sai_cao: 0.08, tin_he: 0.25, tron: 0.8, tin_nep: 1.0, nep_giua: 0.7, que: 1.5 }
    }
}

/// Tâm của vật được ra ngoài lưới tối đa chừng này ô (phần gỗ không có lưới).
const LE_GO: f64 = 3.0;

/// Các khối đã đứng sẵn, nhìn từ một góc: mặt nạ còn lại sau khi trừ bóng của chúng, phần chúng đã trùng, và độ cao chỗ gặp đầu tiên của từng
/// tia (NaN là trượt).
#[derive(Clone, Debug)]
pub struct San {
    pub m: MatNa,
    pub chung: f64,
    pub ro: f64,
    pub z: Vec<f64>,
    pub cao: f64,
}

impl San {
    pub fn moi(g: &GocNhin, ks: &[Khoi]) -> San {
        let dg: Vec<_> = ks.iter().map(|k| k.bong(g)).collect();
        let (m, chung, ro) = g.m.tru(&dg);
        let mut z = vec![f64::NAN; g.tia.len()];
        let mut t = z.clone();
        for k in ks {
            g.loat.gap(k, &g.o, &mut t);
            // tia đi xuống nên gặp trước là gặp ở chỗ cao hơn
            z.iter_mut().zip(&t).for_each(|(z, t)| *z = z.max(*t));
        }
        San { m, chung, ro, z, cao: ks.iter().map(|k| k.cao()).fold(0.0, f64::max) }
    }
}

impl Khoi {
    /// Đa giác bóng của khối trên ảnh của góc nhìn g.
    pub fn bong(&self, g: &GocNhin) -> Vec<(f64, f64)> {
        self.bong_tt(&g.tt, &g.o)
    }

    /// Đa giác bóng nhìn từ camera có tư thế tt, tâm o.
    pub fn bong_tt(&self, tt: &TuThe, o: &V3) -> Vec<(f64, f64)> {
        let mut d = Vec::with_capacity(2 * VONG);
        self.diem(o, &mut d);
        let mut q: Vec<(f64, f64)> = d.iter().map(|p| tt.chieu3(p)).map(|p| (p.0, p.1)).collect();
        bao_loi(&mut q)
    }

    /// Chỗ nhìn lọt qua lỗ của vòng thấy mặt gỗ: phần chung của miệng trên và miệng dưới.
    pub fn bong_lo(&self, tt: &TuThe) -> Vec<(f64, f64)> {
        let mieng = |z: f64| -> Vec<(f64, f64)> {
            let mut q = vong().iter().map(|(c, s)| tt.chieu3(&[self.p[0] + self.p[4] * c, self.p[1] + self.p[4] * s, z])).map(|t| (t.0, t.1)).collect();
            bao_loi(&mut q)
        };
        giao_loi(&mieng(self.p[3]), &mieng(0.0))
    }

    /// Dáng này có góc xoay không (vị trí của nó trong bộ tham số).
    pub fn co_goc(&self) -> bool {
        matches!(self.dang, Dang::Hop | Dang::BauDuc | Dang::Nam | Dang::Vom | Dang::Nem)
    }
}

pub struct Cham<'a> {
    pub goc: &'a [GocNhin],
    pub cd: CaiDat,
    /// Khối đứng sẵn, mỗi góc nhìn một phần tử (để trống nếu không có)
    pub san: &'a [San],
    /// Phần mặt nạ không được che nặng bằng mấy phần so với phần bóng thò ra ngoài. 1 là IoU; nhỏ hơn 1 thì chịu bỏ sót để không phủ lố
    pub sot: f64,
    /// Chấm thô để dò nhanh: chỉ dùng một phần ba số tia
    pub tho: bool,
}

/// (mức không khớp, hệ số độ cao, lệch bóng, lệch độ cao)
type Diem = (f64, f64, f64, f64);

impl<'a> Cham<'a> {
    pub fn moi(goc: &'a [GocNhin], cd: CaiDat) -> Cham<'a> {
        Cham { goc, cd, san: &[], sot: 1.0, tho: false }
    }

    pub fn hop_le(dang: Dang, x: &[f64]) -> [f64; 6] {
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

    pub fn tinh(&self, dang: Dang, x: &[f64]) -> Diem {
        let k = Khoi { dang, p: Self::hop_le(dang, x), lech: 0.0, he: 1.0, lech_bong: 0.0, lech_cao: 0.0 };
        let (mut e, mut he_ra, mut bong, mut cao) = (0.0, 1.0, 0.0, 0.0);
        for (i, g) in self.goc.iter().enumerate() {
            let san = self.san.get(i);
            if k.cao() > 0.9 * g.o[2] {
                return (999.0, 1.0, 1.0, 3.0);
            }
            let dg = k.bong(g);
            let (chung, ro) = if let Some(s) = san {
                let (c, r) = s.m.trung(&dg);
                (c + s.chung, r + s.ro)
            } else if dang == Dang::Vong {
                let ((a, b), (c, d)) = (g.m.trung(&dg), g.m.trung(&k.bong_lo(&g.tt)));
                // không thấy lỗ thì nó là trụ đặc, không phải vòng: phạt tăng dần để còn dò ngược lại được
                let thieu = 1.0 - (c + d) / (0.01 * g.m.dien_tich);
                if thieu > 0.0 {
                    let hut = (k.p[3] * (g.o[0] - k.p[0]).hypot(g.o[1] - k.p[1]) / g.o[2] / (2.0 * k.p[4]) - 1.0).max(0.0);
                    e += 6.0 * thieu + 20.0 * hut;
                }
                (a - c, b - d)
            } else {
                g.m.trung(&dg)
            };
            let l = (ro - chung + self.sot * (g.m.dien_tich - chung)) / (ro + g.m.dien_tich - chung).max(1e-9);
            e += self.cd.lech_bong(l, g.m.sai(self.cd.sai_mep));
            bong += l;
            if let (Some(n), None, true) = (&g.nep, san, self.cd.tin_nep > 0.0) {
                let (c, dai) = n.cham(&k, g);
                e += self.cd.tin_nep * (c - self.cd.nep_giua) * (dai / 30.0).min(1.0);
            }
            if g.tia.is_empty() {
                continue;
            }
            let mut z = [0.0; TOI_DA];
            let n = if self.tho && g.tia.len() > 60 { g.tia.len() / 12 * 4 } else { g.tia.len() };
            let z = &mut z[..n];
            g.loat.gap(&k, &g.o, z);
            if let Some(s) = san {
                z.iter_mut().zip(&s.z).for_each(|(z, t)| *z = z.max(*t));
            }
            let h = san.map_or(k.cao(), |s| s.cao.max(k.cao()));
            let (r, he) = g.loat.lech(z, h, self.cd.sai_cao, self.sot);
            cao += r;
            e += self.cd.tin_cao * r + self.cd.tin_he * self.cd.lech_he(he, h);
            he_ra = he;
        }
        e /= self.goc.len() as f64;
        // vật phải đứng trên tấm gỗ
        let ngoai = k.p[..2].iter().map(|v| (-LE_GO - v).max(v - crate::luoi::COT as f64 - LE_GO)).fold(0.0, f64::max);
        e += 4.0 * ngoai;
        if matches!(dang, Dang::BauDuc | Dang::Vom) {
            e += self.cd.tron * (k.p[3] / k.p[4]).ln().powi(2);
        }
        if dang == Dang::Nam {
            // đĩa mỏng dựng trên cạnh cho cùng một bóng với quả cầu, nhưng ngoài đời nó không tự đứng được
            e += 5.0 * (0.8 - 0.5 * k.p[3] / k.p[4]).max(0.0);
        }
        if dang == Dang::Hop {
            // thanh dài mà tiết diện gần vuông: ngoài đời phần lớn là bút, pin, que, tức là trụ nằm
            let (l, w) = (k.p[3].max(k.p[4]), k.p[3].min(k.p[4]));
            e += self.cd.que * ((l / w.max(k.p[5]) - 4.0) / 4.0).clamp(0.0, 1.0) * (1.2 - (w / k.p[5]).ln().abs()).clamp(0.0, 1.0);
        }
        (e, he_ra, bong / self.goc.len() as f64, cao / self.goc.len() as f64)
    }

    /// Chỉnh các số của một khối cho khớp nhất, bắt đầu từ x0. he: bước đầu to nhỏ. Kết quả chưa cộng phần phạt của dáng.
    pub fn chinh(&self, dang: Dang, x0: &[f64], he: f64, vong: usize) -> (Vec<f64>, f64) {
        let buoc: Vec<f64> = x0.iter().enumerate().map(|(i, v)| he * if dang.do_dai(i) { 0.18 * v.abs() + 0.08 } else { 0.25 }).collect();
        nelder_mead(|x| self.tinh(dang, x).0, x0, &buoc, vong, 4e-4)
    }

    pub fn xong(&self, dang: Dang, x: &[f64]) -> Khoi {
        let (e, he, lech_bong, lech_cao) = self.tinh(dang, x);
        Khoi { dang, p: Self::hop_le(dang, x), lech: e + dang.phat(), he, lech_bong, lech_cao }
    }
}

/// Khối trụ đứng này thật ra có rỗng lòng (cốc, hộp hở nắp) không: nhìn qua miệng thì phải thấy sâu xuống lòng cốc. Trả về độ cao mạng đo hụt
/// xuống trong miệng, tính theo phần của mức hụt mà một cái cốc phải có (0 là nắp phẳng, 1 là đúng như cốc).
pub fn do_rong_long(goc: &[GocNhin], k: &Khoi) -> f64 {
    let coc = Khoi { dang: Dang::Coc, ..*k };
    let (mut tu, mut mau) = (0.0, 0.0);
    for g in goc {
        // độ cao của vành và thành ngoài lấy từ trụ: chỉ so hình dạng nên trừ đi mức trung bình ở nắp
        let mut v: Vec<(f64, f64)> = vec![];
        for (d, z) in &g.tia {
            if let (Some(a), Some(b)) = (k.gap(&g.o, d), coc.gap(&g.o, d)) {
                if a > k.cao() - 1e-6 {
                    v.push((a - b, a - k.he * z));
                }
            }
        }
        let n = v.len() as f64;
        if n < 12.0 {
            continue;
        }
        let (mx, my) = (v.iter().map(|t| t.0).sum::<f64>() / n, v.iter().map(|t| t.1).sum::<f64>() / n);
        for (x, y) in v {
            tu += (x - mx) * (y - my);
            mau += (x - mx) * (x - mx);
        }
    }
    if mau < 1e-6 { 0.0 } else { tu / mau }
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
    khop_c(&Cham::moi(goc, cd), dangs, true)
}

/// Như `khop`, với cách chấm tuỳ chọn. ky = false: chỉ cần kết quả sơ bộ để làm điểm xuất phát cho bước sau.
pub fn khop_c(c: &Cham, dangs: &[Dang], ky: bool) -> Vec<Khoi> {
    let goc = c.goc;
    let g = &goc[0];
    let hs: Vec<f64> = match g.phan_vi(0.92) {
        Some(h) => vec![(h * 0.92).max(0.08), (h * 1.12).max(0.12)],
        None => vec![0.3, 1.0, 2.5, 6.0],
    };
    let hs: Vec<f64> = hs.into_iter().map(|h| h.min(0.8 * g.o[2])).collect();
    let mut viec: Vec<(Dang, Vec<f64>)> = vec![];
    let lo = g.m.lo();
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
                // Chỉ thử vòng khi mặt nạ có lỗ thật. Chỗ nhìn lọt qua lỗ là phần chung của miệng trên và miệng dưới, hai miệng này lệch nhau
                // h x (xa / cao của camera): từ bề ngang của phần chung suy ngược ra cỡ lỗ
                Dang::Vong if lo.is_some() => {
                    let xa = (g.o[0] - x).hypot(g.o[1] - y);
                    let (nua, lech) = (0.5 * lo.unwrap() * xa.hypot(g.o[2]) / g.tt.k[0], 0.5 * h * xa / g.o[2]);
                    let ngoai = (0.5 * (l * w).sqrt()).max(r);
                    for he in [1.0, 0.7] {
                        let q = nua.hypot(he * lech);
                        viec.push((d, vec![x, y, ngoai.max(q + 0.15), he * h, q]));
                    }
                }
                Dang::Nam => viec.push((d, vec![x, y, t, l, (w.min(h) / 2.0).max(0.08)])),
                Dang::Non => viec.push((d, vec![x, y, r * 1.15, r * 0.4, h])),
                Dang::BauDuc if i == 0 => viec.push((d, vec![x, y, t, l * 1.1, w * 1.1, h])),
                Dang::Vom => viec.push((d, vec![x, y, t, l * 1.1, w * 1.1, h])),
                Dang::Nem if i == 0 => {
                    for (k, (a, b)) in [(l, w), (w, l), (l, w), (w, l)].into_iter().enumerate() {
                        viec.push((d, vec![x, y, t + std::f64::consts::FRAC_PI_2 * k as f64, a * 1.1, b, h * 1.15]));
                    }
                }
                _ => {}
            }
        }
    }
    // Tâm và cỡ của vật tròn suy thẳng từ bề ngang trên ảnh
    let (mut a, mut b, mut tren, mut duoi) = (usize::MAX, 0, usize::MAX, 0);
    let (mut su, mut sv) = (0.0, 0.0);
    for j in 0..g.m.h {
        for i in 0..g.m.w {
            if g.m.m[j * g.m.w + i] > 0 {
                a = a.min(i);
                b = b.max(i);
                tren = tren.min(j);
                duoi = j;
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
    // Vật đứng có đáy sâu cỡ bề ngang: mép dưới của mặt nạ là chỗ chạm gỗ gần nhất, mép trên là vành xa của nắp. Tính ra được chỗ đứng và
    // chiều cao mà không cần mạng đo độ sâu. Vật cao rất cần điểm xuất phát này: độ cao sai 10% đã làm chỗ đứng lệch tới 5 ô
    let (gan, dinh) = (g.tt.tia(u, (g.m.y0 + duoi as i32) as f64 + 0.5), g.tt.tia(u, (g.m.y0 + tren as i32) as f64 - 0.5));
    if gan[2] < -1e-6 {
        let ng = |d: &V3| d[0].hypot(d[1]);
        let (d0, e) = (g.o[2] * ng(&gan) / -gan[2], [gan[0] / ng(&gan), gan[1] / ng(&gan)]);
        let mut q = 1.0;
        for _ in 0..6 {
            let z = g.tt.chieu3(&[g.o[0] + e[0] * (d0 + q), g.o[1] + e[1] * (d0 + q), 0.0]).2;
            q = (rong / 2.0 * z / g.tt.k[0]).clamp(0.08, 8.0);
        }
        let h = g.o[2] + dinh[2] / ng(&dinh) * (d0 + 2.0 * q);
        if h > 0.1 && h < 0.88 * g.o[2] {
            let (x, y, t) = (g.o[0] + e[0] * (d0 + q), g.o[1] + e[1] * (d0 + q), e[1].atan2(e[0]));
            for &d in dangs {
                match d {
                    Dang::Tru => viec.push((d, vec![x, y, q, h])),
                    Dang::Non => viec.push((d, vec![x, y, q, q * 0.6, h])),
                    Dang::Hop => {
                        viec.push((d, vec![x, y, t, 1.9 * q, 1.9 * q, h]));
                        viec.push((d, vec![x, y, t + 0.6, 1.6 * q, 1.4 * q, h]));
                    }
                    _ => {}
                }
            }
        }
    }
    for &d in dangs {
        match d {
            Dang::Cau => viec.push((d, vec![x[0], x[1], r])),
            Dang::BauDuc => viec.push((d, vec![x[0], x[1], 0.3, 2.1 * r, 1.9 * r, hs[0]])),
            _ => {}
        }
    }
    use rayon::prelude::*;
    // chặng 1: chỉnh sơ mọi khả năng bằng cách chấm thô; chặng 2: chỉnh kỹ những khả năng còn hy vọng
    let tho = Cham { tho: true, ..*c };
    let mut so: Vec<(Dang, Vec<f64>, f64)> = viec
        .par_iter()
        .map(|(dang, x0)| {
            let (x, v) = tho.chinh(*dang, x0, 1.0, 60);
            (*dang, x, v + dang.phat())
        })
        .collect();
    so.sort_by(|a, b| a.2.total_cmp(&b.2));
    if !ky {
        so.truncate(4);
        let mut kq: Vec<Khoi> = so.par_iter().map(|(dang, x, _)| c.xong(*dang, &tho.chinh(*dang, x, 0.6, 90).0)).collect();
        kq.sort_by(|a, b| a.lech.total_cmp(&b.lech));
        return kq;
    }
    let tran = so.first().map_or(0.0, |t| t.2) + 12.0;
    // dáng nào còn hy vọng cũng giữ ít nhất một bản: kẻo vài bản gần giống nhau của cùng một dáng chiếm hết chỗ
    let (mut dem, mut co) = (0, vec![]);
    so.retain(|t| {
        dem += 1;
        let moi = !co.contains(&t.0);
        co.push(t.0);
        dem <= 3 || (t.2 < tran && (moi || dem <= 7))
    });
    let mut kq: Vec<Khoi> = so
        .par_iter()
        .map(|(dang, x, _)| {
            let (x, _) = tho.chinh(*dang, x, 0.6, 120);
            let (x, _) = c.chinh(*dang, &x, -0.25, 200);
            c.xong(*dang, &x)
        })
        .collect();
    kq.sort_by(|a, b| a.lech.total_cmp(&b.lech));
    // chỉnh thêm mấy khối đứng đầu: cách tìm này đôi khi dừng sớm
    kq.truncate(6);
    let dau = kq.len().min(3);
    kq[..dau].par_iter_mut().for_each(|k| {
        for he in [0.5, -0.4] {
            let (x, _) = c.chinh(k.dang, &k.p[..k.dang.so_ts()], he, 160);
            let t = c.xong(k.dang, &x);
            if t.lech < k.lech {
                *k = t;
            }
        }
    });
    kq.sort_by(|a, b| a.lech.total_cmp(&b.lech));
    // mỗi dáng chỉ giữ kết quả tốt nhất
    let mut co = vec![];
    kq.retain(|k| !co.contains(&k.dang) && {
        co.push(k.dang);
        true
    });
    if dangs.contains(&Dang::Coc) {
        if let Some(k) = kq.first().and_then(|k| la_coc(goc, k)) {
            kq.insert(0, k);
        }
    }
    kq
}

/// Chưa dáng nào khớp thì có thể bộ tìm mắc kẹt: dò lại từng dáng bằng bước lớn. Trả về khối tốt nhất.
pub fn khop_lai(c: &Cham, ks: &[Khoi]) -> Option<Khoi> {
    use rayon::prelude::*;
    ks.par_iter().filter(|k| k.dang != Dang::Coc).map(|k| {
        let mut k = *k;
        let tho = Cham { tho: true, ..*c };
        for (he, vong) in [(1.5, 220), (-1.0, 220), (0.7, 220), (-0.35, 250)] {
            let (x, _) = if he > -0.5 && he < 0.0 { c } else { &tho }.chinh(k.dang, &k.p[..k.dang.so_ts()], he, vong);
            let t = c.xong(k.dang, &x);
            if t.lech < k.lech {
                k = t;
            }
        }
        k
    }).min_by(|a, b| a.lech.total_cmp(&b.lech))
}

/// Cốc và trụ đặc cho cùng một bóng, chỉ khác ở miệng: xét riêng miệng, nếu rỗng thì trả về khối cốc.
pub fn la_coc(goc: &[GocNhin], k: &Khoi) -> Option<Khoi> {
    if !matches!(k.dang, Dang::Tru | Dang::Non) || k.cao() < 1.2 || k.p[2] < 1.2 {
        return None;
    }
    let r = if k.dang == Dang::Non { 0.5 * (k.p[2] + k.p[3]) } else { k.p[2] };
    let tru = Khoi { dang: Dang::Tru, p: [k.p[0], k.p[1], r, k.cao(), 0.0, 0.0], ..*k };
    (do_rong_long(goc, &tru) > NGUONG_COC).then_some(Khoi { dang: Dang::Coc, ..tru })
}

/// Trong miệng hụt xuống từ chừng này phần của một cái cốc thật thì coi là rỗng lòng. Đo trên bộ đề: 14 trong 16 cốc được từ 0,57 trở lên,
/// 13 lon và nắp chai đặc đều dưới 0,48.
const NGUONG_COC: f64 = 0.5;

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

    /// Đo thời gian một lần chấm: cargo test --release do_toc_do_cham -- --ignored --nocapture
    #[test]
    #[ignore]
    fn do_toc_do_cham() {
        use std::hint::black_box;
        let tt = camera_thu();
        for (dang, p) in [
            (Dang::Hop, [6.0, 9.0, 0.5, 4.0, 2.5, 3.0]),
            (Dang::Tru, [12.0, 15.0, 1.8, 4.0, 0.0, 0.0]),
            (Dang::Cau, [9.0, 20.0, 1.4, 0.0, 0.0, 0.0]),
            (Dang::Nam, [5.0, 14.0, 0.7, 5.0, 0.7, 0.0]),
            (Dang::Non, [13.0, 8.0, 2.0, 0.6, 3.5, 0.0]),
            (Dang::BauDuc, [10.0, 11.0, 0.4, 4.0, 2.8, 1.8]),
            (Dang::Vom, [9.0, 12.0, 0.5, 7.0, 5.0, 2.6]),
            (Dang::Vong, [11.0, 9.0, 4.0, 1.5, 2.6, 0.0]),
            (Dang::Nem, [10.0, 12.0, 2.0, 5.0, 3.0, 2.5]),
        ] {
            let k = Khoi { dang, p, lech: 0.0, he: 1.0, lech_bong: 0.0, lech_cao: 0.0 };
            let g = [goc(&k, tt, 1.1).voi_mau(&|i, j| [(i * 3 + j) as f32 % 200.0, 0.0, 0.0])];
            let c = Cham::moi(&g, CaiDat::default());
            let us = |f: &mut dyn FnMut()| {
                let t = std::time::Instant::now();
                (0..2000).for_each(|_| f());
                t.elapsed().as_secs_f64() / 2000.0 * 1e6
            };
            let dg = k.bong(&g[0]);
            let ca = us(&mut || { black_box(c.tinh(dang, black_box(&p))); });
            let bong = us(&mut || { black_box(k.bong(black_box(&g[0]))); });
            let trung = us(&mut || { black_box(g[0].m.trung(black_box(&dg))); });
            let tia = us(&mut || { g[0].tia.iter().for_each(|(d, _)| { black_box(k.gap(&g[0].o, d)); }) });
            let nep = us(&mut || { black_box(g[0].nep.as_ref().unwrap().cham(&k, &g[0])); });
            println!("{dang:?}: cả lần {ca:.1} us | bóng {bong:.1}, trùng {trung:.1}, {} tia {tia:.1}, nếp {nep:.1}", g[0].tia.len());
        }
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
            (Dang::Tru, [9.0, 12.0, 3.0, 7.0, 0.0, 0.0]),
            (Dang::Vong, [11.0, 9.0, 4.0, 1.5, 2.6, 0.0]),
            (Dang::Nem, [10.0, 12.0, 2.0, 5.0, 3.0, 2.5]),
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
