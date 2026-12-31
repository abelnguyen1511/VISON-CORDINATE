//! Phép tính 3 x 3, camera, và các số cố định của ba vật (hang_so.json, do he_thong/tao_hang_so.py tính sẵn). Đơn vị ở phần này là mm.
use serde_json::Value;
use std::sync::OnceLock;

pub type V3 = [f64; 3];
pub type M3 = [[f64; 3]; 3];
pub const E3: M3 = [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]];
pub const NUA_VONG: M3 = [[-1., 0., 0.], [0., -1., 0.], [0., 0., 1.]];

pub fn nhan(a: &M3, b: &M3) -> M3 {
    std::array::from_fn(|i| std::array::from_fn(|j| (0..3).map(|k| a[i][k] * b[k][j]).sum()))
}
pub fn mv(a: &M3, v: V3) -> V3 {
    std::array::from_fn(|i| cham(a[i], v))
}
pub fn cv(a: &M3) -> M3 {
    std::array::from_fn(|i| std::array::from_fn(|j| a[j][i]))
}
pub fn cham(a: V3, b: V3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
pub fn cheo(a: V3, b: V3) -> V3 {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
pub fn cong(a: V3, b: V3) -> V3 {
    std::array::from_fn(|i| a[i] + b[i])
}
pub fn tru(a: V3, b: V3) -> V3 {
    std::array::from_fn(|i| a[i] - b[i])
}
pub fn lan(a: V3, k: f64) -> V3 {
    a.map(|x| x * k)
}
pub fn dai(a: V3) -> f64 {
    cham(a, a).sqrt()
}
pub fn don_vi(a: V3) -> V3 {
    lan(a, 1. / dai(a).max(1e-12))
}
pub fn cot(a: &M3, j: usize) -> V3 {
    [a[0][j], a[1][j], a[2][j]]
}
pub fn tu_cot(x: V3, y: V3, z: V3) -> M3 {
    cv(&[x, y, z])
}
/// Ma trận xoay của một véc-tơ xoay (rad).
pub fn quay(w: V3) -> M3 {
    let t = dai(w);
    let (a, b) = if t < 1e-9 { (1., 0.5) } else { (t.sin() / t, if t < 1e-6 { 0.5 } else { (1. - t.cos()) / (t * t) }) };
    let [x, y, z] = w;
    [[1. - b * (y * y + z * z), b * x * y - a * z, b * x * z + a * y], [b * x * y + a * z, 1. - b * (x * x + z * z), b * y * z - a * x], [b * x * z - a * y, b * y * z + a * x, 1. - b * (x * x + y * y)]]
}
pub fn nghich(a: &M3) -> M3 {
    let c = [cheo(a[1], a[2]), cheo(a[2], a[0]), cheo(a[0], a[1])];
    let d = 1. / cham(a[0], c[0]);
    std::array::from_fn(|i| std::array::from_fn(|j| c[j][i] * d))
}
/// Giải A x = b, 3 ẩn.
pub fn giai3(a: &M3, b: V3) -> V3 {
    mv(&nghich(a), b)
}
pub fn trung_vi(v: &mut [f64]) -> f64 {
    let n = v.len();
    if n == 0 {
        return f64::NAN;
    }
    let (_, &mut b, _) = v.select_nth_unstable_by(n / 2, f64::total_cmp);
    if n % 2 == 1 {
        return b;
    }
    (b + v[..n / 2].iter().copied().fold(f64::MIN, f64::max)) / 2.
}
pub fn tron(x: f64, n: i32) -> f64 {
    let k = 10f64.powi(n);
    (x * k).round_ties_even() / k
}

/// Đúng thứ tự lớp của mạng.
pub const TEN: [&str; 3] = ["camera_mount", "but", "hop_tai_nghe"];
pub const NHAN: [&str; 3] = ["Camera mount", "Bút", "Hộp tai nghe"];
pub const BUT: usize = 1;
pub const HOP: usize = 2;

pub struct Kep {
    pub tam: V3,
    pub goc: f64,
    pub rong: f64,
}
pub struct Vat {
    /// Các đỉnh của khối, và mảnh lồi thứ m gồm các đỉnh cat[m]..cat[m + 1]
    pub khoi: Vec<V3>,
    pub cat: Vec<i32>,
    /// Các mặt tựa: hướng ra ngoài, tâm cao hơn mặt đó bao nhiêu
    pub tua: Vec<(V3, f64)>,
    pub co: V3,
    pub sai: f64,
    pub sai_doc: f64,
    pub sai_goc: f64,
    pub gap: Vec<Kep>,
    /// Khối đã thưa bớt: các mảnh lồi (đáy ở z = 0)
    pub manh: Vec<Vec<V3>>,
}
pub struct HangSo {
    pub vat: [Vat; 3],
    pub mau_but: Vec<f64>,
    /// Trục bút cao hơn mặt tựa bao nhiêu
    pub co_but: f64,
    pub hinh_3d: String,
}
pub fn hs() -> &'static HangSo {
    static HS: OnceLock<HangSo> = OnceLock::new();
    HS.get_or_init(|| {
        let j: Value = serde_json::from_str(include_str!("hang_so.json")).expect("hang_so.json hỏng");
        let vat = TEN.map(|t| {
            let v = &j["vat"][t];
            let bo = |v: &Value| so(v).chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect::<Vec<V3>>();
            let (mut khoi, mut cat) = (vec![], vec![0]);
            for m in v["khoi"].as_array().into_iter().flatten() {
                khoi.extend(bo(m));
                cat.push(khoi.len() as i32);
            }
            let s = |k: &str| v[k].as_f64().expect("hang_so.json thiếu số");
            Vat {
                khoi, cat, co: v3(&v["co"]).expect("hang_so.json thiếu cỡ vật"), sai: s("sai"), sai_doc: s("sai_doc"), sai_goc: s("sai_goc"),
                tua: v["tua"].as_array().into_iter().flatten().filter_map(|m| Some((v3(&m[0])?, m[1].as_f64()?))).collect(),
                gap: v["gap"].as_array().into_iter().flatten().map(|g| { let t = so(&g["tam"]); Kep { tam: [t[0], t[1], g["z"].as_f64().unwrap_or(0.)], goc: g["goc"].as_f64().unwrap_or(0.), rong: g["rong"].as_f64().unwrap_or(0.) } }).collect(),
                manh: v["manh"].as_array().into_iter().flatten().map(bo).collect(),
            }
        });
        let co_but = -vat[BUT].khoi.iter().map(|p| p[2]).fold(f64::MAX, f64::min);
        HangSo { vat, mau_but: so(&j["mau_but"]), co_but, hinh_3d: j["hinh_3d"].to_string() }
    })
}
pub fn so(v: &Value) -> Vec<f64> {
    match v {
        Value::Array(a) => a.iter().flat_map(so).collect(),
        Value::Number(n) => vec![n.as_f64().unwrap_or(f64::NAN)],
        _ => vec![],
    }
}
pub fn m3(v: &Value) -> Option<M3> {
    let s = so(v);
    (s.len() == 9).then(|| std::array::from_fn(|i| std::array::from_fn(|j| s[3 * i + j])))
}
pub fn v3(v: &Value) -> Option<V3> {
    so(v).try_into().ok()
}

#[derive(Clone, Copy)]
pub struct Cam {
    pub k: M3,
    pub r: M3,
    pub t: V3,
}
impl Cam {
    pub fn tam(&self) -> V3 {
        lan(mv(&cv(&self.r), self.t), -1.)
    }
    /// Toạ độ trong hệ của camera
    pub fn vao(&self, x: V3) -> V3 {
        cong(mv(&self.r, x), self.t)
    }
    /// Tia nhìn qua một pixel: từ đâu, hướng nào
    pub fn tia(&self, p: [f64; 2]) -> (V3, V3) {
        (self.tam(), don_vi(mv(&cv(&self.r), mv(&nghich(&self.k), [p[0], p[1], 1.]))))
    }
    pub fn chieu(&self, x: V3, d: Option<&[f64; 5]>) -> [f64; 2] {
        let c = self.vao(x);
        let (u, v) = (c[0] / c[2], c[1] / c[2]);
        let (u, v) = d.map_or((u, v), |d| meo(d, u, v));
        [self.k[0][0] * u + self.k[0][2], self.k[1][1] * v + self.k[1][2]]
    }
    /// Pixel rọi xuống mặt phẳng cao chừng đó
    pub fn roi(&self, p: [f64; 2], cao: f64) -> [f64; 2] {
        let (o, d) = self.tia(p);
        let k = (cao - o[2]) / d[2];
        [o[0] + k * d[0], o[1] + k * d[1]]
    }
    /// Camera xoay thêm một góc nhỏ w (trong hệ của nó), chỗ đứng giữ nguyên
    pub fn xoay(&self, w: V3) -> Cam {
        let r = nhan(&quay(w), &self.r);
        Cam { k: self.k, r, t: mv(&r, mv(&cv(&self.r), self.t)) }
    }
}
/// Méo ống kính theo mô hình của OpenCV: k1 k2 p1 p2 k3.
pub fn meo(d: &[f64; 5], u: f64, v: f64) -> (f64, f64) {
    let r = u * u + v * v;
    let k = 1. + r * (d[0] + r * (d[1] + r * d[4]));
    (u * k + 2. * d[2] * u * v + d[3] * (r + 2. * u * u), v * k + d[2] * (r + 2. * v * v) + 2. * d[3] * u * v)
}
/// Hai hướng của một vật lệch nhau bao nhiêu độ. Bút tròn xoay: chỉ so trục dọc.
pub fn goc(a: &M3, b: &M3, ten: usize) -> f64 {
    let c = if ten == BUT { cham(cot(a, 0), cot(b, 0)) } else { ((0..3).map(|j| cham(cot(a, j), cot(b, j))).sum::<f64>() - 1.) / 2. };
    c.clamp(-1., 1.).acos().to_degrees()
}
/// Chỗ hai tia gần nhau nhất, và hai tia còn cách chỗ đó bao nhiêu mm.
pub fn giao(t: &[(V3, V3); 2]) -> (V3, f64) {
    let (mut a, mut b) = ([[0.; 3]; 3], [0.; 3]);
    for (o, d) in t {
        let p: M3 = std::array::from_fn(|i| std::array::from_fn(|j| E3[i][j] - d[i] * d[j]));
        (0..3).for_each(|i| (0..3).for_each(|j| a[i][j] += p[i][j]));
        b = cong(b, mv(&p, *o));
    }
    let x = giai3(&a, b);
    (x, t.iter().map(|(o, d)| dai(cheo(tru(x, *o), *d))).fold(0., f64::max))
}
pub fn bao_loi(mut u: Vec<[f64; 2]>) -> Vec<[f64; 2]> {
    u.sort_by(|a, b| a[0].total_cmp(&b[0]).then(a[1].total_cmp(&b[1])));
    let mut h: Vec<[f64; 2]> = vec![];
    for vong in 0..2 {
        let dau = h.len() + 1;
        for p in &u {
            while h.len() > dau && { let (a, b) = (h[h.len() - 2], h[h.len() - 1]); (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]) <= 0. } {
                h.pop();
            }
            h.push(*p);
        }
        h.pop();
        if vong == 0 {
            u.reverse();
        }
    }
    h
}
