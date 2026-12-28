//! Tìm lưới ô vuông in trên tấm gỗ và gắn hệ toạ độ cho nó, chỉ từ một ảnh đã khử méo.
//!
//! Toạ độ tính bằng ô, trục đặt theo hình camera: (0, 0) là góc lưới dưới bên trái, x sang phải, y ra xa. H (3x3) đổi toạ độ ô sang pixel.
//! Chép từ bản Python (luoi.py); riêng bước tìm đoạn thẳng thì viết lại, vì bản cũ gọi OpenCV.
use crate::hinh_hoc::{cham, chieu, nghich_dao, nhan, nhan_v, tich_co_huong, M3, V3};
use rayon::prelude::*;

/// Lưới in trên tấm gỗ có 26 x 19 ô, mỗi ô 1 cm.
pub const COT: i32 = 26;
pub const HANG: i32 = 19;

/// Ảnh xám, 0..255.
#[derive(Clone)]
pub struct Xam {
    pub w: usize,
    pub h: usize,
    pub d: Vec<f32>,
}

impl Xam {
    /// Nội suy tại (x, y); None nếu ra ngoài ảnh.
    #[inline]
    fn tai(&self, x: f64, y: f64) -> Option<f32> {
        if !(x >= 0.0 && y >= 0.0 && x < (self.w - 1) as f64 && y < (self.h - 1) as f64) {
            return None;
        }
        let (i, j) = (x as usize, y as usize);
        let (p, q) = ((x - i as f64) as f32, (y - j as f64) as f32);
        let (a, b) = (&self.d[j * self.w + i..][..2], &self.d[(j + 1) * self.w + i..][..2]);
        Some((a[0] * (1.0 - p) + a[1] * p) * (1.0 - q) + (b[0] * (1.0 - p) + b[1] * p) * q)
    }
}

/// Lưới đã tìm được: H đổi ô sang pixel, số cột (theo x), số hàng (theo y).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Luoi {
    pub h: M3,
    pub cot: i32,
    pub hang: i32,
}

/// Vùng ô [x0, x1] x [y0, y1].
pub type VungO = [i32; 4];

// ================================================================ TOÁN NHỎ
fn dv(v: V3) -> V3 {
    let l = 1.0 / cham(&v, &v).sqrt().max(1e-12);
    v.map(|x| x * l)
}

pub(crate) fn giua(v: &mut [f64]) -> f64 {
    if v.is_empty() {
        return 0.0;
    }
    let (k, le) = (v.len() / 2, v.len() % 2 == 1);
    let (duoi, &mut g, _) = v.select_nth_unstable_by(k, f64::total_cmp);
    if le {
        g
    } else {
        0.5 * (g + duoi.iter().copied().fold(f64::MIN, f64::max))
    }
}

/// Giải hệ N ẩn, khử Gauss có chọn trụ.
pub(crate) fn giai<const N: usize>(mut a: [[f64; N]; N], mut b: [f64; N]) -> Option<[f64; N]> {
    for c in 0..N {
        let p = (c..N).max_by(|&i, &j| a[i][c].abs().total_cmp(&a[j][c].abs()))?;
        if a[p][c].abs() < 1e-14 {
            return None;
        }
        a.swap(p, c);
        b.swap(p, c);
        for r in c + 1..N {
            let k = a[r][c] / a[c][c];
            for j in c..N {
                a[r][j] -= k * a[c][j];
            }
            b[r] -= k * b[c];
        }
    }
    for c in (0..N).rev() {
        let s: f64 = (c + 1..N).map(|j| a[c][j] * b[j]).sum();
        b[c] = (b[c] - s) / a[c][c];
    }
    Some(b)
}

/// Pixel và ma trận đạo hàm 2x2 (pixel theo ô) tại một điểm lưới: [dx/dx, dx/dy, dy/dx, dy/dy].
pub(crate) fn dao_ham(h: &M3, x: f64, y: f64) -> ((f64, f64), [f64; 4]) {
    let w = 1.0 / (h[6] * x + h[7] * y + h[8]);
    let p = ((h[0] * x + h[1] * y + h[2]) * w, (h[3] * x + h[4] * y + h[5]) * w);
    (p, [(h[0] - p.0 * h[6]) * w, (h[1] - p.0 * h[7]) * w, (h[3] - p.1 * h[6]) * w, (h[4] - p.1 * h[7]) * w])
}

// ================================================================ BƯỚC 1: TÌM THÔ TỪ CÁC ĐOẠN THẲNG
/// Các đoạn thẳng trên ảnh (mỗi đường kẻ cho hai đoạn, ở hai mép): loang vùng có cùng hướng đổi sáng rồi khớp thành đoạn, như LSD.
pub fn doan_thang(a: &Xam, ngan: f64) -> Vec<[f64; 4]> {
    let (w, h) = (a.w, a.h);
    const NGUONG: f32 = 5.2;
    // hướng đổi sáng (vectơ đơn vị) và độ mạnh, đo ở giữa bốn pixel
    let mut huong = vec![[0f32; 3]; w * h];
    huong.par_chunks_mut(w).enumerate().take(h - 1).for_each(|(y, o)| {
        let (p, q) = (&a.d[y * w..][..w], &a.d[(y + 1) * w..][..w]);
        for x in 0..w - 1 {
            let (s, t) = (q[x + 1] - p[x], p[x + 1] - q[x]);
            let (gx, gy) = (0.5 * (s + t), 0.5 * (s - t));
            let m = (gx * gx + gy * gy).sqrt();
            if m > NGUONG {
                o[x] = [gx / m, gy / m, m];
            }
        }
    });
    // chỗ đổi mạnh xét trước
    let mut thung: Vec<Vec<u32>> = vec![vec![]; 256];
    for (k, v) in huong.iter().enumerate() {
        if v[2] > 0.0 {
            thung[(v[2] * 2.0).min(255.0) as usize].push(k as u32);
        }
    }
    let mut dung = vec![false; w * h];
    let mut vung: Vec<u32> = vec![];
    let mut kq = vec![];
    for &k in thung.iter().rev().flatten() {
        if dung[k as usize] {
            continue;
        }
        for cos in [0.924f32, 0.978] {
            // loang: góc lệch không quá 22,5 độ (lần hai: 12 độ)
            vung.clear();
            vung.push(k);
            dung[k as usize] = true;
            let g = huong[k as usize];
            let (mut sx, mut sy) = (g[0], g[1]);
            let mut i = 0;
            while i < vung.len() {
                let p = vung[i] as usize;
                i += 1;
                let (x, y) = (p % w, p / w);
                if x == 0 || y == 0 || x + 1 >= w || y + 1 >= h {
                    continue;
                }
                for q in [p - w - 1, p - w, p - w + 1, p - 1, p + 1, p + w - 1, p + w, p + w + 1] {
                    let v = huong[q];
                    if dung[q] || v[2] == 0.0 {
                        continue;
                    }
                    let d = v[0] * sx + v[1] * sy;
                    if d > 0.0 && d * d > cos * cos * (sx * sx + sy * sy) {
                        dung[q] = true;
                        vung.push(q as u32);
                        sx += v[0];
                        sy += v[1];
                    }
                }
            }
            if vung.len() < 10 {
                break;
            }
            let (mut n, mut mx, mut my) = (0.0, 0.0, 0.0);
            for &p in &vung {
                let g = huong[p as usize][2] as f64;
                n += g;
                mx += g * (p as usize % w) as f64;
                my += g * (p as usize / w) as f64;
            }
            (mx, my) = (mx / n, my / n);
            let (mut xx, mut xy, mut yy) = (0.0, 0.0, 0.0);
            for &p in &vung {
                let g = huong[p as usize][2] as f64;
                let (x, y) = ((p as usize % w) as f64 - mx, (p as usize / w) as f64 - my);
                xx += g * x * x;
                xy += g * x * y;
                yy += g * y * y;
            }
            let t = 0.5 * (2.0 * xy).atan2(xx - yy);
            let (s, c) = t.sin_cos();
            let (mut l0, mut l1, mut r0, mut r1) = (0f64, 0f64, 0f64, 0f64);
            for &p in &vung {
                let (x, y) = ((p as usize % w) as f64 - mx, (p as usize / w) as f64 - my);
                let (l, r) = (x * c + y * s, y * c - x * s);
                (l0, l1, r0, r1) = (l0.min(l), l1.max(l), r0.min(r), r1.max(r));
            }
            let (dai, rong) = (l1 - l0, r1 - r0 + 1.0);
            if vung.len() as f64 >= 0.62 * (dai + 1.0) * rong {
                if dai > ngan {
                    kq.push([mx + l0 * c + 0.5, my + l0 * s + 0.5, mx + l1 * c + 0.5, my + l1 * s + 0.5]);
                }
                break;
            }
            if cos > 0.95 {
                break;
            }
            // vùng cong hoặc loang lan man: loang lại chặt hơn từ cùng một chỗ
            vung.iter().for_each(|&p| dung[p as usize] = false);
        }
    }
    kq
}

/// Hai vectơ đơn vị vuông góc nhau, nằm trong mặt phẳng có pháp tuyến n.
fn co_so(n: &V3) -> (V3, V3) {
    let k = if n[0].abs() < 0.7 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
    let a = dv(tich_co_huong(&k, n));
    (a, tich_co_huong(n, &a))
}

struct Tia {
    r1: V3,
    r2: V3,
    /// Pháp tuyến của mặt phẳng qua camera và đoạn thẳng
    m: V3,
    w: f64,
}

/// Nhìn thẳng góc vào mặt phẳng có pháp tuyến n thì có bao nhiêu đoạn thẳng xếp thành 2 họ vuông góc? (điểm, góc của họ thứ nhất)
/// Lấy họ yếu hơn làm điểm: nhìn quá xiên thì mọi đoạn dồn về một hướng.
fn cham_huong(n: &V3, ds: &[&Tia], rong: i32) -> (f64, f64) {
    diem_huong(n, ds, rong).iter().enumerate().map(|(k, d)| (*d, k as f64 + 0.5)).max_by(|a, b| a.0.total_cmp(&b.0)).unwrap()
}

/// Điểm của từng góc xoay, từ 0 tới 89 độ.
fn diem_huong(n: &V3, ds: &[&Tia], rong: i32) -> [f64; 90] {
    let (a, b) = co_so(n);
    let mut h = [0f64; 180];
    for t in ds {
        if cham(n, &t.r1) > 0.02 && cham(n, &t.r2) > 0.02 {
            let g = cham(&t.m, &a).atan2(-cham(&t.m, &b)).to_degrees().rem_euclid(180.0);
            h[(g as usize).min(179)] += t.w;
        }
    }
    let s: Vec<f64> = (0..180).map(|i| (-rong..=rong).map(|k| h[(i + k).rem_euclid(180) as usize]).sum()).collect();
    std::array::from_fn(|k| s[k].min(s[k + 90]))
}

/// Các pháp tuyến cách đều nhau `buoc` độ quanh `tam`, trong `rong` độ.
fn huong_quanh(tam: &V3, buoc: f64, rong: f64) -> Vec<V3> {
    let (a, b) = co_so(tam);
    let n = (rong / buoc).round() as i32;
    let g = |i: i32| (i as f64 * buoc).to_radians().tan();
    (-n..=n).flat_map(|i| (-n..=n).map(move |j| (i, j))).map(|(i, j)| dv([0, 1, 2].map(|k| tam[k] + g(i) * a[k] + g(j) * b[k]))).collect()
}

/// Độ khớp của các vị trí q với những răng lược cách đều 1/f, f = f0 + i·df.
fn luoc(q: &[(f64, f64)], f0: f64, df: f64, n: usize) -> Vec<f64> {
    let mut z = vec![(0f64, 0f64); n];
    let tong: f64 = q.iter().map(|t| t.1).sum();
    for &(x, w) in q {
        let (s, c) = (std::f64::consts::TAU * f0 * x).sin_cos();
        let (ds, dc) = (std::f64::consts::TAU * df * x).sin_cos();
        let (mut a, mut b) = (w * c, w * s);
        for z in z.iter_mut() {
            z.0 += a;
            z.1 += b;
            (a, b) = (a * dc - b * ds, a * ds + b * dc);
        }
    }
    z.iter().map(|z| z.0.hypot(z.1) / tong.max(1e-9)).collect()
}

fn pha(q: &[(f64, f64)], f: f64) -> f64 {
    let (a, b) = q.iter().fold((0.0, 0.0), |(a, b), &(x, w)| {
        let (s, c) = (std::f64::consts::TAU * f * x).sin_cos();
        (a + w * c, b + w * s)
    });
    b.atan2(a) / std::f64::consts::TAU
}

/// Các đoạn thẳng của một ảnh, để tìm lưới thô từ đó.
pub struct TimTho {
    ds: Vec<Tia>,
    k: M3,
}

/// Tìm lưới từ đầu, không cần biết camera đặt ở đâu. Trả về (điểm, H, mảng lưới rõ nhất), tốt nhất trước. H ở bước này chưa biết ô nào là ô
/// (0, 0): chỉ đúng tới một phép dời nguyên ô và xoay 90 độ.
pub fn tim_tho(a: &Xam, k: &M3) -> Vec<(f64, M3, VungO)> {
    TimTho::moi(a, k, 8.0).moi_huong()
}

impl TimTho {
    /// ngan: đoạn ngắn hơn chừng này pixel thì bỏ.
    pub fn moi(a: &Xam, k: &M3, ngan: f64) -> TimTho {
        let ki = nghich_dao(k);
        let ds = doan_thang(a, ngan).iter().map(|s| {
            let (r1, r2) = (nhan_v(&ki, &[s[0], s[1], 1.0]), nhan_v(&ki, &[s[2], s[3], 1.0]));
            // cạnh ô thường ngắn; đừng để vài đoạn dài của đồ vật khác lấn át
            Tia { r1, r2, m: dv(tich_co_huong(&r1, &r2)), w: (s[2] - s[0]).hypot(s[3] - s[1]).min(30.0) }
        }).collect();
        TimTho { ds, k: *k }
    }

    /// Như `tim_tho`, nhưng đã biết mặt bàn: n là hướng vuông góc với mặt bàn, chỉ ra xa camera, còn cao là camera cách mặt bàn mấy ô. Giá camera có thể đã
    /// ngả đi vài độ. Trong hình còn bàn phím, máy tính với cạnh song song mặt bàn, nên lấy vài hướng xoay khác nhau chứ không chỉ hướng tốt nhất.
    pub fn tren_mat(&self, n: &V3, cao: f64) -> Vec<(f64, M3, VungO)> {
        if self.ds.len() < 60 {
            return vec![];
        }
        let ca: Vec<&Tia> = self.ds.iter().collect();
        let tho: Vec<([f64; 90], V3)> = huong_quanh(n, 1.0, 5.0).into_par_iter().map(|m| (diem_huong(&m, &ca, 2), m)).collect();
        // góc xoay đo từ `co_so`, mà pháp tuyến đổi vài độ thì gốc đo hầu như không đổi: gộp theo góc được
        let mut goc: Vec<(f64, usize, V3)> = (0..90).map(|g| {
            let t = tho.iter().max_by(|a, b| a.0[g].total_cmp(&b.0[g])).unwrap();
            (t.0[g], g, t.1)
        }).collect();
        goc.sort_by(|a, b| b.0.total_cmp(&a.0));
        let mut ung: Vec<(f64, usize, V3)> = vec![];
        for g in goc {
            let xa = |a: usize, b: usize| a.abs_diff(b).min(90 - a.abs_diff(b));
            if ung.len() < 4 && ung.iter().all(|u| xa(u.1, g.1) > 6) && g.0 > 0.15 * ung.first().map_or(0.0, |u| u.0) {
                ung.push(g);
            }
        }
        let mut kq: Vec<(f64, M3, VungO)> = ung.into_par_iter().flat_map_iter(|(_, g, n)| {
            let (_, g, n) = huong_quanh(&n, 0.3, 1.2).iter().map(|m| {
                let d = diem_huong(m, &ca, 1);
                let k = (g + 86..=g + 94).map(|i| i % 90).max_by(|&a, &b| d[a].total_cmp(&d[b])).unwrap();
                (d[k], k, *m)
            }).max_by(|a, b| a.0.total_cmp(&b.0)).unwrap();
            khop_luoc(&n, g as f64 + 0.5, &self.ds, &self.k, Some((0.85 * cao, 1.18 * cao)))
        }).collect();
        kq.sort_by(|a, b| b.0.total_cmp(&a.0));
        kq
    }

    /// Chưa biết gì về mặt phẳng: thử cả nửa cầu.
    pub fn moi_huong(&self) -> Vec<(f64, M3, VungO)> {
        let (ds, k) = (&self.ds, &self.k);
        if ds.len() < 60 {
            return vec![];
        }
        // quét cả nửa cầu thì một phần các đoạn là đủ: lấy cách quãng, không theo thứ tự
        let n = ds.len();
        let chinh: Vec<&Tia> = (0..n.min(900)).map(|i| &ds[(i * 7919 + i / n) % n]).collect();
        let mut huong: Vec<V3> = vec![];
        for i in 0..27 {
            let t = (i as f64 * 4.0).to_radians();
            let n = ((360.0 * t.sin() / 4.0).round() as usize).max(1);
            huong.extend((0..n).map(|j| {
                let (s, c) = (std::f64::consts::TAU * j as f64 / n as f64).sin_cos();
                [t.sin() * c, t.sin() * s, t.cos()]
            }));
        }
        let mut diem: Vec<(f64, V3)> = huong.par_iter().map(|n| (cham_huong(n, &chinh, 2).0, *n)).collect();
        diem.sort_by(|a, b| b.0.total_cmp(&a.0));
        // vài hướng tốt nhất, cách nhau ít nhất 12 độ
        let mut ung: Vec<V3> = vec![];
        for (_, n) in &diem {
            if ung.iter().all(|m| cham(n, m) < 12f64.to_radians().cos()) {
                ung.push(*n);
            }
            if ung.len() == 4 {
                break;
            }
        }
        let ca: Vec<&Tia> = ds.iter().collect();
        let mut kq: Vec<(f64, M3, VungO)> = ung.iter().flat_map(|n| {
            let (mut n, mut g) = (*n, 0.0);
            for (buoc, rong, r) in [(1.0, 4.0, 2), (0.3, 1.2, 1)] {
                let t = huong_quanh(&n, buoc, rong).into_par_iter().map(|m| (cham_huong(&m, &ca, r), m)).max_by(|a, b| a.0 .0.total_cmp(&b.0 .0)).unwrap();
                (n, g) = (t.1, t.0 .1);
            }
            khop_luoc(&n, g, ds, k, None)
        }).collect();
        kq.sort_by(|a, b| b.0.total_cmp(&a.0));
        kq
    }
}

/// cao: camera cách mặt phẳng từ mấy tới mấy ô, nếu đã biết.
fn khop_luoc(n: &V3, goc: f64, ds: &[Tia], k: &M3, cao: Option<(f64, f64)>) -> Vec<(f64, M3, VungO)> {
    let (a, b) = co_so(n);
    let (s, c) = goc.to_radians().sin_cos();
    let ea = [0, 1, 2].map(|i| c * a[i] + s * b[i]); // hướng của họ thứ nhất
    let eb = tich_co_huong(n, &ea);
    // từng đoạn: (vị trí theo ea, vị trí theo eb, nặng) của hai họ
    let (mut pa, mut pb) = (vec![], vec![]);
    for t in ds {
        if cham(&t.r1, n) <= 0.02 || cham(&t.r2, n) <= 0.02 {
            continue;
        }
        let h = dv(tich_co_huong(n, &t.m));
        let r = [0, 1, 2].map(|i| 0.5 * (t.r1[i] + t.r2[i]));
        let z = 1.0 / cham(&r, n).max(1e-6);
        let p = (cham(&r, &ea) * z, cham(&r, &eb) * z, t.w);
        if cham(&h, &ea).abs() > 3.5f64.to_radians().cos() {
            pa.push(p);
        } else if cham(&h, &eb).abs() > 3.5f64.to_radians().cos() {
            pb.push(p);
        }
    }
    if pa.len().min(pb.len()) < 25 {
        return vec![];
    }
    // chỗ có nhiều đoạn nhất thường là giữa lưới: khớp quanh đó trước, vì pháp tuyến lệch chút xíu thì ra xa sẽ lệch pha
    let ca = || pa.iter().chain(&pb);
    let tam = (giua(&mut ca().map(|p| p.0).collect::<Vec<_>>()), giua(&mut ca().map(|p| p.1).collect::<Vec<_>>()));
    let xa = |p: &(f64, f64, f64)| (p.0 - tam.0).hypot(p.1 - tam.1);
    let ban_kinh = giua(&mut ca().map(xa).collect::<Vec<_>>());
    let mut kq = vec![];
    for he in [0.8, 1.6] {
        // họ dọc theo ea nằm cách đều nhau theo phương eb, và ngược lại
        let qa: Vec<(f64, f64)> = pa.iter().filter(|p| xa(p) < he * ban_kinh).map(|p| (p.1, p.2)).collect();
        let qb: Vec<(f64, f64)> = pb.iter().filter(|p| xa(p) < he * ban_kinh).map(|p| (p.0, p.2)).collect();
        if qa.len().min(qb.len()) < 20 {
            continue;
        }
        const DF: f64 = 0.05;
        // 1/bước chính là số ô từ camera tới mặt phẳng
        let (f0, so) = cao.map_or((6.0, 2480), |(a, b)| (a, ((b - a) / DF) as usize + 1));
        let d: Vec<f64> = luoc(&qa, f0, DF, so).iter().zip(luoc(&qb, f0, DF, so)).map(|(a, b)| a * b).collect();
        let lon = |tu: usize, den: usize| (tu..den).max_by(|&a, &b| d[a].total_cmp(&d[b]));
        let mut i = lon(0, so).unwrap();
        // lược dày gấp đôi, gấp ba cũng khớp nên lấy bước thưa nhất còn khớp tốt
        for chia in if cao.is_none() { vec![4.0, 3.0, 2.0] } else { vec![] } {
            let f = (f0 + i as f64 * DF) / chia;
            let o = |f: f64| (((f - f0) / DF).ceil().max(0.0) as usize).min(so);
            if let Some(g) = lon(o(0.98 * f), o(1.02 * f)) {
                if d[g] > 0.55 * d[i] {
                    i = g;
                    break;
                }
            }
        }
        if d[i] < 0.12 {
            continue;
        }
        let f = f0 + i as f64 * DF;
        let (s, y0, x0) = (1.0 / f, pha(&qa, f) / f, pha(&qb, f) / f);
        let h = nhan(k, &[0, 1, 2].map(|i| [s * ea[i], s * eb[i], x0 * ea[i] + y0 * eb[i] + n[i]]).concat().try_into().unwrap());
        // mảng 5x5 ô có nhiều cạnh ô nằm đúng vị trí nhất: nơi bắt đầu dò kỹ
        const R: i32 = 150;
        const D: usize = 2 * R as usize + 1;
        let mut dem = vec![0f32; D * D];
        let mut co = 0;
        for (p, la_a) in pa.iter().map(|p| (p, true)).chain(pb.iter().map(|p| (p, false))) {
            let g = ((p.0 - x0) / s, (p.1 - y0) / s);
            let le = if la_a { g.1 } else { g.0 };
            let (i, j) = (g.0.floor() as i32, g.1.floor() as i32);
            if (le - le.round()).abs() < 0.15 && i.abs() < R && j.abs() < R {
                let o = &mut dem[(j + R) as usize * D + (i + R) as usize];
                *o = (*o + 1.0).min(4.0);
                co += 1;
            }
        }
        if co < 20 {
            continue;
        }
        let mut tot = (0f32, 0, 0);
        for y in 2..D - 2 {
            for x in 2..D - 2 {
                let t: f32 = (y - 2..=y + 2).map(|y| dem[y * D + x - 2..=y * D + x + 2].iter().sum::<f32>()).sum();
                if t > tot.0 {
                    tot = (t, x as i32 - R, y as i32 - R);
                }
            }
        }
        let (_, x, y) = tot;
        kq.push((d[i] * qa.len().min(qb.len()) as f64, h, [x - 2, x + 3, y - 2, y + 3]));
    }
    kq
}

// ================================================================ BƯỚC 2: ĐO ĐƯỜNG KẺ DƯỚI MỘT PIXEL
/// Một cạnh ô đã đo.
#[derive(Clone, Copy, Debug)]
pub struct Canh {
    /// Điểm giữa, theo ô
    pub g: (f64, f64),
    /// Pixel dự đoán, pháp tuyến, lệch bao nhiêu pixel theo pháp tuyến
    pub p: (f64, f64),
    pub nu: (f64, f64),
    pub e: f64,
    /// Khoảng cách tới đường kế bên, pixel
    pub cach: f64,
    pub tot: bool,
}

/// Đo vị trí thật của đường kẻ ở từng cạnh ô, so với chỗ H dự đoán. Mỗi cạnh lấy 7 lát cắt ngang (tránh 2 đầu, nơi có đường kẻ khác cắt qua),
/// tìm chỗ tối nhất tới phần lẻ của pixel.
pub fn do_canh(a: &Xam, h: &M3, v: VungO, xa: f64) -> Vec<Canh> {
    do_canh_ro(a, h, v, xa, |_, _| true).0
}

/// Như trên, chỉ đo những cạnh mà chỗ của nó được `ro` nhận. Kèm tổng số cạnh của vùng.
fn do_canh_ro(a: &Xam, h: &M3, v: VungO, xa: f64, ro: impl Fn(f64, f64) -> bool) -> (Vec<Canh>, usize) {
    let mut ds: Vec<(f64, f64, usize)> = vec![];
    for y in v[2]..=v[3] {
        ds.extend((v[0]..v[1]).map(|x| (x as f64 + 0.5, y as f64, 0)));
    }
    for y in v[2]..v[3] {
        ds.extend((v[0]..=v[1]).map(|x| (x as f64, y as f64 + 0.5, 1)));
    }
    let tong = ds.len();
    ds.retain(|t| {
        let (p, q) = chieu(h, t.0, t.1);
        ro(p, q)
    });
    (ds.par_iter().with_min_len(64).map(|&(x, y, d)| mot_canh(a, h, x, y, d, xa)).collect(), tong)
}

/// Trung vị của bảy hàng, tính cho mọi cột cùng lúc bằng mạng so sánh đổi chỗ.
fn giua_bay<const S: usize>(mut p: [[f64; S]; 7]) -> [f64; S] {
    for (a, b) in [(0, 5), (0, 3), (1, 6), (2, 4), (0, 1), (3, 5), (2, 6), (2, 3), (3, 6), (4, 5), (1, 4), (1, 3), (3, 4)] {
        for i in 0..S {
            let (u, v) = (p[a][i], p[b][i]);
            (p[a][i], p[b][i]) = (if u < v { u } else { v }, if u < v { v } else { u });
        }
    }
    p[3]
}

fn mot_canh(a: &Xam, h: &M3, x: f64, y: f64, d: usize, xa: f64) -> Canh {
    const MAU: usize = 7;
    const S: usize = 17;
    let (p, j) = dao_ham(h, x, y);
    // 1 ô dọc theo cạnh, và 1 ô sang đường kẻ kế bên, tính bằng pixel
    let (t, ngang) = ((j[d], j[2 + d]), (j[1 - d], j[3 - d]));
    let dai = t.0.hypot(t.1);
    let mut nu = (-t.1 / dai.max(1e-9), t.0 / dai.max(1e-9));
    if nu.0 * ngang.0 + nu.1 * ngang.1 < 0.0 {
        nu = (-nu.0, -nu.1);
    }
    let cach = (nu.0 * ngang.0 + nu.1 * ngang.1).abs();
    let ban = xa.min(0.42 * cach);
    let mut kq = Canh { g: (x, y), p, nu, e: 0.0, cach, tot: false };
    let mut v = [[0f64; S]; MAU];
    for (m, v) in v.iter_mut().enumerate() {
        let le = -0.33 + 0.66 * m as f64 / (MAU - 1) as f64;
        let q = if d == 0 { chieu(h, x + le, y) } else { chieu(h, x, y + le) };
        for (i, v) in v.iter_mut().enumerate() {
            let s = ban * (i as f64 / 8.0 - 1.0);
            let Some(z) = a.tai(q.0 + s * nu.0, q.1 + s * nu.1) else { return kq };
            *v = z as f64;
        }
    }
    // lát cắt trung vị: vết bẩn, bụi không ảnh hưởng
    let c = giua_bay(v);
    let (n0, n1) = (giua(&mut c[..4].to_vec()), giua(&mut c[S - 4..].to_vec()));
    let nen = n0.min(n1);
    let toi = c.map(|c| (nen - c).max(0.0));
    let k = (2..S - 2).fold(2, |b, i| if toi[i] > toi[b] { i } else { b });
    let sau = toi[k];
    // trọng tâm của phần tối hơn nửa độ sâu, quanh chỗ tối nhất
    let r = (1.6 / (ban / 8.0).max(1e-9)).max(2.0);
    let (mut s0, mut s1) = (0.0, 0.0);
    for (i, t) in toi.iter().enumerate() {
        if i.abs_diff(k) as f64 <= r {
            let w = (t - 0.35 * sau).max(0.0);
            s0 += w;
            s1 += w * (i as f64 / 8.0 - 1.0);
        }
    }
    kq.e = s1 / s0.max(1e-9) * ban;
    // đường kẻ phải tối suốt chiều dài cạnh: lát nào cũng thấy
    let deu = v.iter().filter(|v| nen - v[k] > 0.4 * sau).count() as f64 / MAU as f64;
    kq.tot = sau > 2.5 && (n0 - n1).abs() < 0.6 * sau + 3.0 && deu > 0.8 && kq.e.abs() < 0.8 * ban && cach > 4.0 && dai > 5.0;
    kq
}

/// Bình phương tối thiểu có loại điểm lạc: chỉnh H cho mọi đường kẻ đi qua đúng chỗ đo được.
/// Trả về (H, căn trung bình bình phương lệch của các điểm giữ, tỉ lệ điểm giữ).
pub fn khop_h(h: &M3, m: &[Canh]) -> Option<(M3, f64, f64)> {
    let mut h = h.map(|v| v / h[8]);
    let tot: Vec<&Canh> = m.iter().filter(|c| c.tot).collect();
    if tot.len() < 12 {
        return None;
    }
    let dich: Vec<(f64, f64)> = tot.iter().map(|c| (c.p.0 + c.nu.0 * c.e, c.p.1 + c.nu.1 * c.e)).collect();
    let mut s = 0.0;
    for _ in 0..6 {
        let mut a: Vec<([f64; 8], f64)> = Vec::with_capacity(tot.len());
        for (c, d) in tot.iter().zip(&dich) {
            let w = 1.0 / (h[6] * c.g.0 + h[7] * c.g.1 + h[8]);
            let p = ((h[0] * c.g.0 + h[1] * c.g.1 + h[2]) * w, (h[3] * c.g.0 + h[4] * c.g.1 + h[5]) * w);
            let x = [c.g.0 * w, c.g.1 * w, w];
            let q = c.nu.0 * p.0 + c.nu.1 * p.1;
            a.push(([c.nu.0 * x[0], c.nu.0 * x[1], c.nu.0 * x[2], c.nu.1 * x[0], c.nu.1 * x[1], c.nu.1 * x[2], -q * x[0], -q * x[1]], (d.0 - p.0) * c.nu.0 + (d.1 - p.1) * c.nu.1));
        }
        s = (1.4826 * giua(&mut a.iter().map(|t| t.1.abs()).collect::<Vec<_>>())).max(0.03);
        let nang: Vec<f64> = a.iter().map(|t| (1.0 - (t.1 / (4.5 * s)).powi(2)).max(0.0).powi(2)).collect();
        let co: [f64; 8] = std::array::from_fn(|i| a.iter().zip(&nang).map(|(t, w)| w * t.0[i] * t.0[i]).sum::<f64>().sqrt() + 1e-12);
        let (mut n, mut b) = ([[0.0; 8]; 8], [0.0; 8]);
        for ((x, e), w) in a.iter().zip(&nang) {
            let x: [f64; 8] = std::array::from_fn(|i| x[i] / co[i]);
            for i in 0..8 {
                for j in 0..8 {
                    n[i][j] += w * x[i] * x[j];
                }
                b[i] += w * x[i] * e;
            }
        }
        (0..8).for_each(|i| n[i][i] += 1e-9);
        let d = giai(n, b)?;
        (0..8).for_each(|i| h[i] += d[i] / co[i]);
    }
    let e: Vec<f64> = tot.iter().zip(&dich).map(|(c, d)| {
        let p = chieu(&h, c.g.0, c.g.1);
        (d.0 - p.0) * c.nu.0 + (d.1 - p.1) * c.nu.1
    }).filter(|e| e.abs() < 2.5 * s).collect();
    Some((h, (e.iter().map(|e| e * e).sum::<f64>() / e.len().max(1) as f64).sqrt(), e.len() as f64 / m.len() as f64))
}

// ================================================================ BƯỚC 3: LƯỚI NẰM TỪ ĐÂU TỚI ĐÂU
fn ti_le<'a>(ds: impl Iterator<Item = &'a Canh>, f: impl Fn(&Canh) -> bool) -> f64 {
    let (mut n, mut t) = (0, 0);
    for c in ds {
        n += 1;
        t += f(c) as i32;
    }
    t as f64 / n.max(1) as f64
}

/// Từ một mảng lưới đã khớp, lan dần ra tới khi hết đường kẻ. nguong: đường kế tiếp phải thấy được chừng này phần mới lan tiếp.
fn lan_ra(a: &Xam, h: &M3, v0: VungO, nguong: f64) -> Option<(M3, VungO, Vec<Canh>)> {
    const TOI_DA: i32 = 45;
    let (mut h, mut v) = (*h, v0);
    for _ in 0..30 {
        let m = do_canh(a, &h, v, 4.0);
        if m.iter().filter(|c| c.tot).count() < 25 {
            return None;
        }
        let r = khop_h(&h, &m)?;
        h = r.0;
        if r.2 * (m.len() as f64) < 20.0 {
            return None;
        }
        let mut them = false;
        for c in 0..4 {
            if v[c / 2 * 2 + 1] - v[c / 2 * 2] >= TOI_DA {
                continue;
            }
            // dải mới gồm đường kẻ kế tiếp và các cạnh ngắn nối tới nó
            let (d, bien) = match c {
                0 => ([v[0] - 1, v[0], v[2], v[3]], v[0] - 1),
                1 => ([v[1], v[1] + 1, v[2], v[3]], v[1] + 1),
                2 => ([v[0], v[1], v[2] - 1, v[2]], v[2] - 1),
                _ => ([v[0], v[1], v[3], v[3] + 1], v[3] + 1),
            };
            let k = do_canh(a, &h, d, 4.0);
            let o_bien = |t: &Canh| if c < 2 { t.g.0 == bien as f64 } else { t.g.1 == bien as f64 };
            let ok = |t: &Canh| t.tot && t.e.abs() < 1.5 + 0.12 * t.cach;
            if ti_le(k.iter().filter(|t| o_bien(t)), ok) > nguong && ti_le(k.iter().filter(|t| !o_bien(t)), ok) > nguong {
                v[c] += if c % 2 == 0 { -1 } else { 1 };
                them = true;
            }
        }
        if !them {
            break;
        }
    }
    let m = do_canh(a, &h, v, 4.0);
    Some((h, v, m))
}

// ================================================================ BƯỚC 4: GẮN TRỤC
/// Gốc ở góc lưới dưới bên trái của hình, x sang phải, y ra xa. v: lưới nằm từ đâu tới đâu.
fn gan_truc(h: &M3, v: VungO) -> Luoi {
    let [x0, x1, y0, y1] = v.map(|v| v as f64);
    let (rong, cao) = (x1 - x0, y1 - y0);
    let mut kq: Option<(f64, Luoi)> = None;
    for (gx, gy, sx, sy) in [(x0, y0, 1.0, 1.0), (x1, y0, -1.0, 1.0), (x1, y1, -1.0, -1.0), (x0, y1, 1.0, -1.0)] {
        for (a, c, r) in [([sx, 0.0, gx, 0.0, sy, gy, 0.0, 0.0, 1.0], rong, cao), ([0.0, sx, gx, sy, 0.0, gy, 0.0, 0.0, 1.0], cao, rong)] {
            let m = nhan(h, &a);
            let (_, j) = dao_ham(&m, c / 2.0, r / 2.0);
            let phai = j[0] / j[0].hypot(j[2]);
            // nhìn từ mặt trên thì không thể lật gương
            if j[0] * j[3] - j[1] * j[2] < 0.0 && kq.is_none_or(|k| phai > k.0) {
                kq = Some((phai, Luoi { h: m.map(|v| v / m[8]), cot: c as i32, hang: r as i32 }));
            }
        }
    }
    kq.unwrap().1
}

/// Vật che mất nhiều đường kẻ nên lan chưa tới nơi, hoặc lan lố sang một vệt giống đường kẻ. Đã biết lưới có đúng 26 x 19 ô thì thử mọi cách đặt khung ấy quanh phần đã thấy: khung đúng có
/// đường kẻ ở cả bốn mép (chỗ không bị che), còn ngoài mép thì không còn đường kế tiếp cùng các cạnh nối tới nó (vạch thước in ngoài mép chỉ có cạnh
/// nối, không có đường kế tiếp).
fn dien_not(a: &Xam, h: &M3, v: VungO) -> Option<VungO> {
    // thiếu và lố tối đa bao nhiêu ô mỗi phía
    const THIEU: i32 = 9;
    const LO: i32 = 2;
    let mut kq: Vec<(f64, VungO)> = vec![];
    let g = [v[0] - THIEU - 1, v[1] + THIEU + 1, v[2] - THIEU - 1, v[3] + THIEU + 1];
    let (w, cao) = ((g[1] - g[0] + 1) as usize, (g[3] - g[2] + 1) as usize);
    // cạnh nào thấy được: [ngang, dọc], đánh số theo đầu nhỏ của cạnh
    let mut tot = vec![[false; 2]; w * cao];
    for t in do_canh(a, h, g, 4.0) {
        let dung = t.g.1.fract() != 0.0;
        let k = (t.g.1.floor() as i32 - g[2]) as usize * w + (t.g.0.floor() as i32 - g[0]) as usize;
        tot[k][dung as usize] = t.tot && t.e.abs() < 1.5 + 0.12 * t.cach;
    }
    let o = |x: i32, y: i32, d: usize| tot[(y - g[2]) as usize * w + (x - g[0]) as usize][d] as i32 as f64;
    // tỉ lệ cạnh thấy được trên đường ngang y (hay dọc x), và trên dải cạnh vuông góc nằm giữa hai đường kề nhau
    let ngang = |x0: i32, x1: i32, y: i32| (x0..x1).map(|x| o(x, y, 0)).sum::<f64>() / (x1 - x0) as f64;
    let doc = |x: i32, y0: i32, y1: i32| (y0..y1).map(|y| o(x, y, 1)).sum::<f64>() / (y1 - y0) as f64;
    let dai_doc = |x0: i32, x1: i32, y: i32| (x0..=x1).map(|x| o(x, y, 1)).sum::<f64>() / (x1 - x0 + 1) as f64;
    let dai_ngang = |x: i32, y0: i32, y1: i32| (y0..=y1).map(|y| o(x, y, 0)).sum::<f64>() / (y1 - y0 + 1) as f64;
    for (nc, nr) in [(COT, HANG), (HANG, COT)] {
        for x0 in (v[0] - THIEU).max(v[1] - LO - nc)..=(v[0] + LO).min(v[1] + THIEU - nc) {
            for y0 in (v[2] - THIEU).max(v[3] - LO - nr)..=(v[2] + LO).min(v[3] + THIEU - nr) {
                let (x1, y1) = (x0 + nc, y0 + nr);
                let mep = [ngang(x0, x1, y0), ngang(x0, x1, y1), doc(x0, y0, y1), doc(x1, y0, y1)];
                let ngoai = [
                    ngang(x0, x1, y0 - 1).min(dai_doc(x0, x1, y0 - 1)), ngang(x0, x1, y1 + 1).min(dai_doc(x0, x1, y1)),
                    doc(x0 - 1, y0, y1).min(dai_ngang(x0 - 1, y0, y1)), doc(x1 + 1, y0, y1).min(dai_ngang(x1, y0, y1)),
                ];
                if mep.iter().all(|m| *m > 0.2) && ngoai.iter().all(|m| *m < 0.35) {
                    kq.push((mep.iter().sum::<f64>() - ngoai.iter().sum::<f64>(), [x0, x1, y0, y1]));
                }
            }
        }
    }
    kq.sort_by(|a, b| b.0.total_cmp(&a.0));
    // còn hai cách đặt gần như nhau thì không đoán bừa
    (kq.len() == 1 || kq.len() > 1 && kq[0].0 > kq[1].0 + 0.3).then(|| kq[0].1)
}

/// Lan từ mảng v0 ra hết lưới. Chỉ nhận khi đủ 26 x 19 ô: nhờ vậy biết chắc góc lưới ở đâu, không lệch đi một ô.
fn tron_luoi(a: &Xam, h: &M3, v0: VungO) -> Option<Luoi> {
    let (mut h, mut v, mut m) = lan_ra(a, h, v0, 0.35)?;
    let (c, r) = (v[1] - v[0], v[3] - v[2]);
    let du = (c.min(r), c.max(r)) == (HANG, COT);
    if !du {
        if c.min(r) > HANG || c.max(r) > COT {
            return None;
        }
        (h, v, _) = lan_ra(a, &h, v, 0.2)?;
        v = dien_not(a, &h, v)?;
        // phần vừa thêm được ngoại suy: chỉnh lại rồi đo lại
        for _ in 0..2 {
            m = do_canh(a, &h, v, 4.0);
            h = khop_h(&h, &m)?.0;
        }
        m = do_canh(a, &h, v, 4.0);
    }
    let (h, rms, _) = khop_h(&h, &m)?;
    if ti_le(m.iter(), |c| c.tot) < if du { 0.5 } else { 0.4 } || rms > 0.6 {
        return None;
    }
    Some(gan_truc(&h, v))
}

/// Tìm lưới từ đầu.
pub fn tim(a: &Xam, k: &M3) -> Option<Luoi> {
    tim_tho(a, k).into_iter().find_map(|(_, h, v)| tron_luoi(a, &h, v))
}

/// Tấm gỗ vừa bị xê dịch: camera và mặt bàn vẫn thế, nên chỉ cần thử xoay và dời lưới cũ ngay trên mặt bàn. Nhanh hơn tìm từ đầu.
pub fn tim_lai(a: &Xam, l: &Luoi) -> Option<Luoi> {
    let (x, y) = (l.cot as f64 / 2.0, l.hang as f64 / 2.0);
    // giữa lưới có thể đang có vật, nên thử cả bốn góc phần tư
    let mang: Vec<VungO> = [(2, 2), (1, 1), (3, 1), (1, 3), (3, 3)].iter().map(|&(i, j)| {
        let c = (l.cot * i / 4, l.hang * j / 4);
        [c.0 - 3, c.0 + 3, c.1 - 3, c.1 + 3]
    }).collect();
    let mut thu: Vec<(i32, f64, f64, VungO)> = vec![];
    for g in (-15..=15).map(|k| 3 * k) {
        for (dx, dy) in [(0.0, 0.0), (0.5, 0.0), (0.0, 0.5), (0.5, 0.5)] {
            thu.extend(mang.iter().map(|&v| (g, dx, dy, v)));
        }
    }
    // đường kẻ lặp lại từng ô nên nhiều cách đặt cùng khớp như nhau: chấm nhanh tất cả rồi mới lan ra từ cách khớp nhất, xoay ít thử trước
    let mut kha: Vec<(f64, M3, VungO)> = thu.par_iter().filter_map(|&(g, dx, dy, v)| {
        let (s, k) = (g as f64).to_radians().sin_cos();
        let m = nhan(&l.h, &[k, -s, x + dx - k * x + s * y, s, k, y + dy - s * x - k * y, 0.0, 0.0, 1.0]);
        let d = do_canh(a, &m, v, 99.0);
        let t = ti_le(d.iter(), |c| c.tot);
        (t > 0.5).then(|| khop_h(&m, &d).map(|r| (t - 0.004 * g.abs() as f64, r.0, v))).flatten()
    }).collect();
    kha.sort_by(|a, b| b.0.total_cmp(&a.0));
    kha.iter().take(12).find_map(|t| tron_luoi(a, &t.1, t.2))
}

/// Chỉnh nhẹ H theo ảnh mới. Trả về (H, dời bao nhiêu pixel ở góc lưới) hoặc None nếu không còn thấy lưới ở chỗ cũ.
pub fn bam(a: &Xam, l: &Luoi) -> Option<(M3, f64)> {
    let m = do_canh(a, &l.h, [0, l.cot, 0, l.hang], 4.0);
    if ti_le(m.iter(), |c| c.tot) < 0.3 {
        return None;
    }
    let (h, rms, giu) = khop_h(&l.h, &m)?;
    if giu < 0.25 || rms > 0.6 {
        return None;
    }
    Some((h, doi_goc(&h, l)))
}

/// Kết quả xem lưới còn ở chỗ cũ không.
#[derive(Clone, Copy, Debug)]
pub enum Con {
    /// Còn thấy đường kẻ: H chỉnh lại, và lưới dời bao nhiêu pixel
    Thay(M3, f64),
    /// Chỗ gỗ trống nhìn rõ lại không có đường kẻ như cũ
    Mat,
    /// Thấy quá ít gỗ trống nên chưa kết luận được
    KhongRo,
}

/// Xem lưới còn ở chỗ cũ không, chỉ xét những cạnh ô mà `ro` cho là đang nhìn rõ gỗ trống. Nhờ vậy tay hay vật che lưới không bị tưởng là lưới đã dời.
pub fn con_do(a: &Xam, l: &Luoi, ro: impl Fn(f64, f64) -> bool) -> Con {
    let (m, tong) = do_canh_ro(a, &l.h, [0, l.cot, 0, l.hang], 4.0, ro);
    if m.len() < tong / 10 {
        return Con::KhongRo;
    }
    if ti_le(m.iter(), |c| c.tot) < 0.35 {
        return Con::Mat;
    }
    let e = giua(&mut m.iter().filter(|c| c.tot).map(|c| c.e.abs()).collect::<Vec<_>>());
    if m.len() < tong / 2 {
        // thấy một góc thì không suy ra được cả tấm: chỉ dám nói là nó chưa dời
        return if e < 0.5 { Con::Thay(l.h, 0.0) } else { Con::KhongRo };
    }
    match khop_h(&l.h, &m) {
        Some((h, rms, giu)) if giu >= 0.3 && rms <= 0.6 => Con::Thay(h, doi_goc(&h, l)),
        _ => Con::Mat,
    }
}

/// Bốn góc lưới dời nhiều nhất bao nhiêu pixel theo mỗi chiều.
fn doi_goc(h: &M3, l: &Luoi) -> f64 {
    let (c, r) = (l.cot as f64, l.hang as f64);
    [(0.0, 0.0), (c, 0.0), (0.0, r), (c, r)].iter().map(|&(x, y)| {
        let (p, q) = (chieu(h, x, y), chieu(&l.h, x, y));
        (p.0 - q.0).abs().max((p.1 - q.1).abs())
    }).fold(0.0, f64::max)
}

#[cfg(test)]
mod thu {
    use super::*;

    #[test]
    fn mang_trung_vi_dung_voi_moi_dau_vao() {
        // mạng so sánh đúng với mọi dãy 0/1 thì đúng với mọi dãy số
        for k in 0..128u32 {
            let p: [[f64; 1]; 7] = std::array::from_fn(|i| [(k >> i & 1) as f64]);
            assert_eq!(giua_bay(p)[0], (k.count_ones() >= 4) as u32 as f64, "{k:07b}");
        }
    }

    /// Vẽ lưới 26 x 19 lên ảnh, nhìn xiên.
    fn ve(h: &M3, cot: i32, hang: i32) -> Xam {
        let (w, cao) = (1640, 1232);
        let hi = nghich_dao(h);
        let d = (0..w * cao).map(|k| {
            // trung bình 3x3 điểm con cho đường kẻ mịn như ảnh thật
            let mut s = 0.0;
            for i in 0..9 {
                let (u, v) = ((k % w) as f64 + (i % 3) as f64 / 3.0 - 1.0 / 3.0, (k / w) as f64 + (i / 3) as f64 / 3.0 - 1.0 / 3.0);
                let (x, y) = chieu(&hi, u, v);
                let trong = x > -0.06 && y > -0.06 && x < cot as f64 + 0.06 && y < hang as f64 + 0.06;
                let ke = trong && ((x - x.round()).abs() < 0.04 || (y - y.round()).abs() < 0.04);
                let go = x > -1.5 && y > -1.5 && x < cot as f64 + 1.5 && y < hang as f64 + 1.5;
                s += if ke { 70.0 } else if go { 140.0 } else { 40.0 };
            }
            let nhieu = ((k as u64).wrapping_mul(0x9E3779B97F4A7C15) >> 58) as f32 / 16.0 - 2.0;
            s / 9.0 + nhieu
        }).collect();
        Xam { w, h: cao, d }
    }

    #[test]
    fn tim_dung_luoi() {
        let k = [1212.0, 0.0, 820.0, 0.0, 1212.0, 616.0, 0.0, 0.0, 1.0];
        let tt = crate::khop::camera_thu();
        let h = crate::hinh_hoc::TuThe { k, ..tt }.h_tai(0.0);
        let a = ve(&h, 19, 26);
        let l = tim(&a, &k).expect("phải thấy lưới");
        assert_eq!((l.cot, l.hang), (19, 26));
        let lech = |l: &Luoi, h: &M3| [(0.0, 0.0), (19.0, 0.0), (0.0, 26.0), (19.0, 26.0)].iter().map(|&(x, y)| {
            let (p, q) = (chieu(&l.h, x, y), chieu(h, x, y));
            (p.0 - q.0).hypot(p.1 - q.1)
        }).fold(0.0, f64::max);
        assert!(lech(&l, &h) < 0.15, "lệch {} px", lech(&l, &h));
        let (m, doi) = bam(&a, &l).unwrap();
        assert!(doi < 0.05 && lech(&Luoi { h: m, ..l }, &h) < 0.15);
        // vật cao che mất góc xa và một phần mép xa
        let mut c = a.clone();
        let hi = nghich_dao(&h);
        for k in 0..c.w * c.h {
            let (x, y) = chieu(&hi, (k % c.w) as f64, (k / c.w) as f64);
            if (9.0..17.0).contains(&x) && y > 17.5 || (2.0..6.0).contains(&x) && (4.0..12.0).contains(&y) {
                c.d[k] = 90.0;
            }
        }
        let l3 = tim(&c, &k).expect("bị che một phần vẫn phải thấy lưới");
        // góc xa bị che hẳn nên phải suy ra từ phần còn lại
        assert!((l3.cot, l3.hang) == (19, 26) && lech(&l3, &h) < 0.8, "lệch {} px", lech(&l3, &h));
        // xoay và đẩy tấm gỗ
        let (s, c) = 7f64.to_radians().sin_cos();
        let h2 = nhan(&h, &[c, -s, 1.7, s, c, -1.2, 0.0, 0.0, 1.0]);
        let b = ve(&h2, 19, 26);
        assert!(bam(&b, &l).is_none_or(|t| t.1 > 1.5));
        let l2 = tim_lai(&b, &l).expect("phải tìm lại được");
        assert!(lech(&l2, &h2) < 0.15, "lệch {} px", lech(&l2, &h2));
    }
}
