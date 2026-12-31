//! Hai camera còn đứng đúng chỗ lúc cân chỉnh không: đọc nét kẻ của nền lưới và tường lưới chuẩn quanh chỗ chúng phải hiện ra. Bản Rust của do_troi trong he_thong/luoi_chuan.py.
use super::nhin::lay_mau;
use super::toan::*;
use std::sync::OnceLock;

const OC: f64 = 10.;
const Y0: f64 = 150.;
const NET: f64 = 0.5;
const NET_DAM: f64 = 1.5;

/// Điểm giữa một cạnh ô: chỗ đó, hướng nét, hướng sang nét bên cạnh, có dùng để đo không (nét ở chân tường thì không: nửa nằm trên nền, nửa trên tường).
struct Diem {
    x: V3,
    t: V3,
    n: V3,
    dung: bool,
}
fn luoi() -> &'static [Diem] {
    static L: OnceLock<Vec<Diem>> = OnceLock::new();
    L.get_or_init(|| {
        let mut ra = vec![];
        let day = |a: f64, b: f64| (0..=((b - a) / OC) as i32).map(move |i| a + i as f64 * OC);
        for (a0, a1, b0, b1, dung) in [(-100., 100., -130., 150., false), (-150., 150., 0., 200., true)] {
            let f = |u: f64, v: f64, y: f64| if dung { [u, y, v] } else { [u, v, 0.] };
            for a in day(a0, a1) {
                ra.extend(day(b0, b1 - OC).map(|b| Diem { x: f(a, b + 5., Y0), t: f(0., 1., 0.), n: f(1., 0., 0.), dung: true }));
            }
            for b in day(b0, b1) {
                ra.extend(day(a0, a1 - OC).map(|a| Diem { x: f(a + 5., b, Y0), t: f(1., 0., 0.), n: f(0., 1., 0.), dung: b != if dung { 0. } else { Y0 } }));
            }
        }
        ra
    })
}

pub struct Hinh<'a> {
    pub y: &'a [u8],
    pub w: usize,
    pub h: usize,
    /// Sáng ở dải hẹp 16 tới 235 (hình thô của camera ngang)
    pub hep: bool,
}
impl Hinh<'_> {
    fn lay(&self, x: f64, y: f64) -> f64 {
        let v = lay_mau(self.y, self.w, self.h, x, y);
        if self.hep { (v - 16.) * (255. / 219.) } else { v }
    }
    /// Điểm có thật sự nằm trước ống kính không. Công thức méo gập ngược lại khi ra quá xa, nên thử bằng góc nhìn chưa méo.
    fn trong_goc(&self, c: &Cam, x: V3) -> bool {
        let q = c.vao(x);
        q[2] > 20. && (q[0] / q[2]).abs() < 0.75 * self.w as f64 / c.k[0][0] && (q[1] / q[2]).abs() < 0.85 * self.h as f64 / c.k[0][0]
    }
}
/// Một nét trên hình: chỗ dự đoán, hướng nét, phương vuông góc, cách nét bên cạnh mấy pixel.
fn net(h: &Hinh, c: &Cam, d: &[f64; 5], x: V3, k: &Diem) -> Option<([f64; 2], [f64; 2], [f64; 2], f64)> {
    if !h.trong_goc(c, x) {
        return None;
    }
    let (p, a, b) = (c.chieu(x, Some(d)), c.chieu(cong(x, k.t), Some(d)), c.chieu(cong(x, lan(k.n, OC)), Some(d)));
    let l = (a[0] - p[0]).hypot(a[1] - p[1]);
    let t = [(a[0] - p[0]) / l.max(1e-9), (a[1] - p[1]) / l.max(1e-9)];
    let n = [-t[1], t[0]];
    (l > 0.15).then(|| (p, t, n, ((b[0] - p[0]) * n[0] + (b[1] - p[1]) * n[1]).abs()))
}
/// Nét thật nằm lệch chỗ dự đoán bao nhiêu pixel theo phương vuông góc. None: không thấy nét. tam: dò xa mấy pixel.
fn lech(h: &Hinh, (p, t, n, kc): ([f64; 2], [f64; 2], [f64; 2], f64), dam: bool, tam: f64) -> Option<f64> {
    let rong = (if dam { NET_DAM } else { NET } * kc / OC).clamp(1.2, 14.); // nét rộng mấy pixel trên hình
    let xa = (0.12 * kc).clamp(tam, 12.).min(0.4 * kc); // nét thưa thì dò xa hơn: không sợ nhầm sang nét bên cạnh
    let le = (xa + rong / 2. + 4.).ceil();
    let so = (4. * le) as usize + 1;
    let (mut v, mut c) = ([0f64; 160], [0f64; 161]);
    let so = so.min(160);
    let cho = |i: usize| i as f64 * 0.5 - le;
    for i in 0..so {
        for k in [-1.2, 0., 1.2] {
            v[i] += h.lay(p[0] + k * t[0] + cho(i) * n[0], p[1] + k * t[1] + cho(i) * n[1]) / 3.;
        }
        c[i + 1] = c[i] + v[i] * 0.5;
    }
    // nét = chỗ tối hơn cả hai bên. Hai bên lấy cách tâm nét (rộng / 2 + 2) pixel
    let o = |a: f64| ((a + le) / 0.5 + 0.5).floor().clamp(0., so as f64) as usize;
    let tb = |a: f64, b: f64| (c[o(b)] - c[o(a)]) / ((o(b) as f64 - o(a) as f64) * 0.5).max(0.25);
    let g = rong / 2. + 0.5;
    let (mut hay, mut e, mut tr, mut ph) = (f64::MIN, 0., 0., 0.);
    for i in 0..so {
        let b = cho(i);
        if b.abs() > xa {
            continue;
        }
        let (giua, x, y) = (tb(b - g, b + g), tb(b - g - 2.5, b - g - 0.5), tb(b + g + 0.5, b + g + 2.5));
        if x.min(y) - giua > hay {
            (hay, e, tr, ph) = (x.min(y) - giua, b, x, y);
        }
    }
    // tâm nét: trọng tâm của phần tối, chính xác hơn chỗ tối nhất
    let nen = tr.min(ph);
    for _ in 0..3 {
        let (mut a, mut b) = (0., 0.);
        for i in 0..so {
            let k = (nen - v[i]).max(0.) * (rong / 2. + 2.2 - (cho(i) - e).abs()).clamp(0., 1.);
            a += k * cho(i);
            b += k;
        }
        e = a / b.max(1e-6);
    }
    let can = (0.16 * rong / (rong + 2.)).clamp(0.03, 0.1); // nét mảnh bị nhoè nên nhạt: đòi ít hơn
    (hay / nen.max(20.) > can && e.abs() <= xa && (tr - ph).abs() < 0.3 * nen).then_some(e)
}
/// Nét đậm nhất đang nằm ở đường kẻ x bằng mấy ô: 0 là đúng, None là không thấy nét nào đậm hẳn (đang bị che).
/// so: từng điểm trên các nét x không đổi: (số ô, phần tối gom lại rộng bằng mấy phần khoảng cách hai nét). Hầu hết là nét thường nên biết ngay nét đậm phải đậm cỡ nào.
fn tim_dam(so: &[(i32, f64)]) -> Option<i32> {
    let t = trung_vi(&mut so.iter().map(|s| s.1).collect::<Vec<_>>()) * NET_DAM / NET;
    let mut m = std::collections::BTreeMap::<i32, (f64, f64)>::new();
    for (i, d) in so {
        let e = m.entry(*i).or_default();
        e.0 += (*d > 0.72 * t && *d < 1.7 * t) as i32 as f64;
        e.1 += 1.;
    }
    let mut o: Vec<_> = m.into_iter().collect();
    o.sort_by(|a, b| b.1 .0.total_cmp(&a.1 .0));
    (o.len() > 3 && o[0].1 .0 >= (0.22 * o[0].1 .1).max(8.) && o[0].1 .0 > 2. * o[1].1 .0).then(|| o[0].0)
}
fn do_dam(h: &Hinh, (p, t, n, kc): ([f64; 2], [f64; 2], [f64; 2], f64)) -> f64 {
    const N: usize = 25;
    let v: [f64; N] = std::array::from_fn(|i| {
        let b = (-0.32 + 0.64 * i as f64 / (N - 1) as f64) * kc;
        [-1.5, 0., 1.5].iter().map(|k| h.lay(p[0] + k * t[0] + b * n[0], p[1] + k * t[1] + b * n[1])).sum::<f64>() / 3.
    });
    let nen = (v[..3].iter().sum::<f64>() / 3.).min(v[N - 3..].iter().sum::<f64>() / 3.);
    v.iter().map(|v| (nen - v).max(0.)).sum::<f64>() * 0.64 / (N - 1) as f64 / nen.max(20.)
}

/// Từ lúc cân chỉnh tới giờ camera xoay đi bao nhiêu (rad, trong hệ của nó). None: không thấy đủ nét ở đúng chỗ, tức là camera đã bị dời xa hoặc đang bị che.
/// h: hình gốc chưa nắn. Vật che một phần cũng được vì có cả nét trên tường.
pub fn do_troi(h: &Hinh, c: &Cam, d: &[f64; 5], w: V3) -> Option<V3> {
    let (cw, ch) = (h.w as f64, h.h as f64);
    let trong = |p: [f64; 2], m: f64| p[0] > m && p[1] > m && p[0] < cw - 1. - m && p[1] < ch - 1. - m;
    let (mut do_, mut dam, mut tong) = (vec![], vec![], 0);
    for k in luoi() {
        // tường lệch chỗ đúng bao nhiêu thì đã đo lúc cân chỉnh
        let mut x = k.x;
        if x[1] > Y0 - 1e-6 {
            x[1] += w[0] + w[1] * x[0] + w[2] * x[2];
        }
        let Some(n) = net(h, c, d, x, k) else { continue };
        let doc = k.n[0] > 0.5;
        if doc && n.3 > 8. && trong(n.0, 4.) {
            dam.push(((k.x[0] / OC).round() as i32, do_dam(h, n)));
        }
        if k.dung && n.3 > 5. && trong(n.0, 10.) {
            tong += 1;
            if let Some(e) = lech(h, n, doc && x[0].abs() < 0.1, 4.) {
                do_.push((c.vao(x), n.2, e));
            }
        }
    }
    // đủ nét mà nét đậm lại nằm chỗ khác: camera đã dời đúng một ô
    if do_.len() < 120 || dam.len() > 20 && tim_dam(&dam).is_some_and(|i| i != 0) {
        return None;
    }
    // xoay camera thêm góc nhỏ thì nét dời bao nhiêu
    let f = c.k[0][0];
    let j: Vec<(V3, f64)> = do_.iter().map(|(q, n, e)| {
        let (x, y) = (q[0] / q[2], q[1] / q[2]);
        ([f * (-x * y * n[0] - (1. + y * y) * n[1]), f * ((1. + x * x) * n[0] + x * y * n[1]), f * (-y * n[0] + x * n[1])], *e)
    }).collect();
    let mut a = [0.; 3];
    for _ in 0..6 {
        let r: Vec<f64> = j.iter().map(|(j, e)| e - cham(*j, a)).collect();
        let m = (1.5 * trung_vi(&mut r.iter().map(|x| x.abs()).collect::<Vec<_>>())).max(0.4);
        let (mut t, mut b) = ([[0.; 3]; 3], [0.; 3]);
        for ((j, e), r) in j.iter().zip(&r) {
            let w = 1. / (1. + (r / m).powi(2)).powi(2);
            for u in 0..3 {
                (0..3).for_each(|v| t[u][v] += w * j[u] * j[v]);
                b[u] += w * j[u] * e;
            }
        }
        (0..3).for_each(|u| t[u][u] += 1e-6);
        a = giai3(&t, b);
    }
    let dung = j.iter().filter(|(j, e)| (e - cham(*j, a)).abs() < 1.).count() as f64 / tong as f64;
    (dung > 0.15 && a.iter().all(|x| x.abs() * f < 4.)).then_some(a)
}
