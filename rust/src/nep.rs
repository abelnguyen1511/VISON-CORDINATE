//! Nếp gấp: những đường bên trong vật nơi màu hay độ sáng đổi đột ngột, thường là cạnh giữa hai mặt của khối.
//!
//! Hộp nhìn thẳng mặt trước và trụ nằm ngang có bóng gần như nhau, còn độ sâu do mạng đo thì trơn quá nên không phân biệt nổi. Nhưng hộp có
//! cạnh, trụ thì không; và chỗ của cạnh trên ảnh cho biết chiều cao hộp chính xác hơn nhiều so với mạng.
use crate::hinh_hoc::V3;
use crate::khop::{Dang, GocNhin, Khoi};
use crate::mat_na::MatNa;

/// Số hướng của nếp, chia đều nửa vòng.
const HUONG: usize = 6;
/// Sát mép vật chừng này pixel thì không xét: đó là viền chứ không phải nếp.
const LE: usize = 4;
/// Khoảng cách tối đa ghi lại (pixel), và số nấc trong một pixel.
const XA: usize = 12;
const NAC: usize = 16;

pub struct Nep {
    x0: i32,
    y0: i32,
    w: usize,
    h: usize,
    /// Khoảng cách tới nếp gần nhất gần cùng hướng, 1/NAC pixel
    xa: Vec<[u8; HUONG]>,
    trong: Vec<u8>,
}

/// Bên trong mặt nạ, cách mép ít nhất r pixel.
fn trong(m: &MatNa, r: usize) -> Vec<u8> {
    let (w, h) = (m.w, m.h);
    let qua = |a: &[u8], ngang: bool| -> Vec<u8> {
        let (n, d, b, q) = if ngang { (w, h, 1, w) } else { (h, w, w, 1) };
        let mut o = vec![0u8; w * h];
        for i in 0..d {
            // số pixel liền nhau thuộc vật tính từ hai phía
            let mut c = 0;
            for j in 0..n {
                let k = i * q + j * b;
                c = if a[k] > 0 { c + 1 } else { 0 };
                o[k] = (c > r) as u8;
            }
            c = 0;
            for j in (0..n).rev() {
                let k = i * q + j * b;
                c = if a[k] > 0 { c + 1 } else { 0 };
                o[k] &= (c > r) as u8;
            }
        }
        o
    };
    qua(&qua(&m.m, true), false)
}

impl Nep {
    /// mau(i, j): Y, U, V của pixel (i, j).
    pub fn moi(m: &MatNa, mau: &dyn Fn(i32, i32) -> [f32; 3]) -> Nep {
        let (w, h) = (m.w, m.h);
        let mut n = Nep { x0: m.x0, y0: m.y0, w, h, xa: vec![[(XA * NAC) as u8; HUONG]; w * h], trong: trong(m, LE) };
        if !n.trong.contains(&1) {
            return n;
        }
        // làm mịn nhẹ cho bớt nhiễu; ngoài vật thì lấy màu pixel gần nhất trong hàng để viền không lan vào
        let mut a: Vec<[f32; 3]> = vec![[0.0; 3]; w * h];
        for j in 0..h {
            let mut cuoi: Option<[f32; 3]> = None;
            for i in 0..w {
                if m.m[j * w + i] > 0 {
                    let c = mau(m.x0 + i as i32, m.y0 + j as i32);
                    let c = [c[0], 1.5 * c[1], 1.5 * c[2]];
                    if cuoi.is_none() {
                        a[j * w..j * w + i].fill(c);
                    }
                    cuoi = Some(c);
                }
                if let Some(c) = cuoi {
                    a[j * w + i] = c;
                }
            }
        }
        for b in [1, w] {
            let t = a.clone();
            for k in 2 * b..(w * h).saturating_sub(2 * b) {
                for c in 0..3 {
                    a[k][c] = (t[k - 2 * b][c] + t[k + 2 * b][c] + 4.0 * (t[k - b][c] + t[k + b][c]) + 6.0 * t[k][c]) / 16.0;
                }
            }
        }
        // độ dốc theo lớp dốc nhất
        let mut g = vec![(0f32, 0f32, 0f32); w * h];
        let mut ds = vec![];
        for j in 1..h - 1 {
            for i in 1..w - 1 {
                let k = j * w + i;
                if m.m[k] == 0 {
                    continue;
                }
                for c in 0..3 {
                    let (x, y) = ((a[k + 1][c] - a[k - 1][c]) / 2.0, (a[k + w][c] - a[k - w][c]) / 2.0);
                    let d = x.hypot(y);
                    if d > g[k].0 {
                        g[k] = (d, x / d, y / d);
                    }
                }
                if n.trong[k] > 0 {
                    ds.push(g[k].0);
                }
            }
        }
        // mức nhiễu lấy ở phân vị thấp: nhãn dán, hoa văn chiếm nửa vật cũng không đẩy ngưỡng lên
        let k = ds.len() / 4;
        let nen = *ds.select_nth_unstable_by(k, f32::total_cmp).1;
        let nguong = (4.5 * nen).max(1.5);
        let tai = |x: f32, y: f32| -> f32 {
            let (i, j) = (x.max(0.0) as usize, y.max(0.0) as usize);
            if i + 1 >= w || j + 1 >= h {
                return 0.0;
            }
            let (p, q, k) = (x - i as f32, y - j as f32, j * w + i);
            (g[k].0 * (1.0 - p) + g[k + 1].0 * p) * (1.0 - q) + (g[k + w].0 * (1.0 - p) + g[k + w + 1].0 * p) * q
        };
        for j in 0..h {
            for i in 0..w {
                let k = j * w + i;
                let (d, x, y) = g[k];
                if n.trong[k] == 0 || d < nguong {
                    continue;
                }
                let (u, v) = (i as f32, j as f32);
                // đỉnh nhọn: dốc hơn hẳn hai bên, chứ không phải mặt cong sáng dần
                if d < tai(u + x, v + y) || d <= tai(u - x, v - y) || d < 0.8 * (tai(u + 4.0 * x, v + 4.0 * y) + tai(u - 4.0 * x, v - 4.0 * y)) {
                    continue;
                }
                // hướng của nếp vuông góc với hướng dốc
                let t = (x.atan2(-y) / std::f32::consts::PI).rem_euclid(1.0) * HUONG as f32;
                for q in 0..HUONG {
                    let e = (t - q as f32).abs();
                    if e.min(HUONG as f32 - e) < 0.9 {
                        n.xa[k][q] = 0;
                    }
                }
            }
        }
        // lan khoảng cách ra xung quanh, hai lượt
        const D: u8 = NAC as u8;
        const C: u8 = (NAC as f32 * 1.4142) as u8;
        let (iw, ih) = (w as isize, h as isize);
        for luot in 0..2 {
            for t in 0..w * h {
                let k = if luot == 0 { t } else { w * h - 1 - t };
                let (i, j) = ((k % w) as isize, (k / w) as isize);
                let s = if luot == 0 { -1 } else { 1 };
                for (x, y, b) in [(i + s, j, D), (i, j + s, D), (i + s, j + s, C), (i - s, j + s, C)] {
                    if x >= 0 && y >= 0 && x < iw && y < ih {
                        let q = n.xa[(y * iw + x) as usize];
                        for (o, q) in n.xa[k].iter_mut().zip(q) {
                            *o = (*o).min(q.saturating_add(b));
                        }
                    }
                }
            }
        }
        n
    }

    /// Các cạnh nhìn thấy của khối có nằm trên nếp không: (0 là trùng khít, 1 là không có nếp nào gần đó; tổng số pixel cạnh xét được).
    pub fn cham(&self, k: &Khoi, g: &GocNhin) -> (f64, f64) {
        let (mut tong, mut dai) = (0.0, 0.0);
        let mut cu: Option<(f64, f64)> = None;
        k.canh(&g.o, &mut |p, noi| {
            let (u, v, _) = g.tt.chieu3(p);
            if let (Some((a, b)), true) = (cu, noi) {
                let l = (u - a).hypot(v - b);
                let (x, y) = (0.5 * (u + a) - self.x0 as f64, 0.5 * (v + b) - self.y0 as f64);
                if l > 1e-6 && x >= 0.0 && y >= 0.0 && x + 1.0 < self.w as f64 && y + 1.0 < self.h as f64 && self.trong[(y + 0.5) as usize * self.w + (x + 0.5) as usize] > 0 {
                    let q = (((v - b).atan2(u - a) / std::f64::consts::PI).rem_euclid(1.0) * HUONG as f64 + 0.5) as usize % HUONG;
                    let (i, j) = (x as usize, y as usize);
                    let (s, t, k) = (x - i as f64, y - j as f64, j * self.w + i);
                    let f = |k: usize| self.xa[k][q] as f64;
                    let d = ((f(k) * (1.0 - s) + f(k + 1) * s) * (1.0 - t) + (f(k + self.w) * (1.0 - s) + f(k + self.w + 1) * s) * t) / NAC as f64;
                    tong += l * (1.0 - (-d / 4.0).exp());
                    dai += l;
                }
            }
            cu = Some((u, v));
        });
        (if dai > 0.0 { tong / dai } else { 0.0 }, dai)
    }
}

impl Khoi {
    /// Đi dọc các cạnh nhìn thấy nằm bên trong bóng (viền ngoài thì không kể). f(điểm, nối với điểm trước hay không).
    fn canh(&self, o: &V3, f: &mut dyn FnMut(&V3, bool)) {
        let p = &self.p;
        let mut doan = |a: V3, b: V3| {
            for i in 0..=8 {
                let t = i as f64 / 8.0;
                f(&[a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]), a[2] + t * (b[2] - a[2])], i > 0);
            }
        };
        match self.dang {
            Dang::Hop | Dang::Nem => {
                let (s, c) = p[2].sin_cos();
                let goc = [(-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5)].map(|(i, j)| {
                    let (a, b) = (i * p[3], j * p[4]);
                    [p[0] + a * c - b * s, p[1] + a * s + b * c]
                });
                // nêm: đầu thấp là cạnh 3-0
                let cao = |i: usize| if self.dang == Dang::Hop || i == 1 || i == 2 { p[5] } else { 0.0 };
                let thay = [0, 1, 2, 3].map(|i| {
                    let (a, b) = (goc[i], goc[(i + 1) % 4]);
                    (o[0] - a[0]) * (b[1] - a[1]) - (o[1] - a[1]) * (b[0] - a[0]) > 0.0 && cao(i).max(cao((i + 1) % 4)) > 0.0
                });
                for i in 0..4 {
                    let j = (i + 1) % 4;
                    if thay[i] {
                        doan([goc[i][0], goc[i][1], cao(i)], [goc[j][0], goc[j][1], cao(j)]);
                    }
                    if thay[i] && thay[(i + 3) % 4] && cao(i) > 0.0 {
                        doan([goc[i][0], goc[i][1], 0.0], [goc[i][0], goc[i][1], cao(i)]);
                    }
                }
            }
            Dang::Tru | Dang::Non | Dang::Coc | Dang::Vong => {
                // nửa vành trên phía gần camera
                let (r, h) = if self.dang == Dang::Non { (p[3], p[4]) } else { (p[2], p[3]) };
                let g = (o[1] - p[1]).atan2(o[0] - p[0]);
                if r > 0.12 {
                    for i in 0..=10 {
                        let t = g + (i as f64 / 10.0 - 0.5) * 2.6;
                        f(&[p[0] + r * t.cos(), p[1] + r * t.sin(), h], i > 0);
                    }
                }
            }
            Dang::Nam => {
                // vành của đầu nhìn thấy, phần giáp với mặt bên cũng nhìn thấy
                let (s, c) = p[2].sin_cos();
                let (x, y) = (o[0] - p[0], o[1] - p[1]);
                let (doc, ngang) = (x * c + y * s, y * c - x * s);
                let (l, r) = (0.5 * p[3] * doc.signum(), p[4]);
                if doc.abs() > 0.5 * p[3] {
                    let g = (o[2] - r).atan2(ngang);
                    for i in 0..=10 {
                        let t = g + (i as f64 / 10.0 - 0.5) * 2.6;
                        let (b, z) = (r * t.cos(), r + r * t.sin());
                        f(&[p[0] + l * c - b * s, p[1] + l * s + b * c, z], i > 0);
                    }
                }
            }
            Dang::Cau | Dang::BauDuc | Dang::Vom => {}
        }
    }
}

#[cfg(test)]
mod thu {
    use super::*;
    use crate::khop::{camera_thu, khop, CaiDat, CAC_DANG};

    /// Ảnh một khối mà mỗi mặt một độ sáng: tính từ hướng mặt tại điểm tia gặp trước.
    fn canh(k: &Khoi, sang: impl Fn(&V3) -> f32) -> GocNhin {
        let tt = camera_thu();
        let o = tt.tam();
        let (w, h) = (1160usize, 700usize);
        let gap = |i: usize| {
            let d = tt.tia((i % w) as f64, (i / w) as f64);
            k.gap(&o, &d).map(|z| {
                let t = (z - o[2]) / d[2];
                [o[0] + t * d[0], o[1] + t * d[1], z]
            })
        };
        let diem: Vec<Option<V3>> = (0..w * h).map(gap).collect();
        let nhan: Vec<u8> = diem.iter().map(|d| d.is_some() as u8).collect();
        let m = MatNa::tu_nhan(&nhan, w, h, 1, 4).unwrap();
        // độ sâu kiểu mạng: trơn, không thấy cạnh
        let cao: Vec<f32> = (0..m.w * m.h).map(|i| if m.m[i] > 0 { 0.5 * k.cao() as f32 } else { 0.0 }).collect();
        let mau = |i: i32, j: i32| [diem[j as usize * w + i as usize].map_or(90.0, |p| sang(&p)), 0.0, 0.0];
        GocNhin::moi(tt, m, Some(&cao)).voi_mau(&mau)
    }

    #[test]
    fn canh_hop_nam_tren_nep() {
        let hop = Khoi { dang: Dang::Hop, p: [6.0, 15.0, 0.0, 5.0, 3.0, 4.0], lech: 0.0, he: 1.0, lech_bong: 0.0, lech_cao: 0.0 };
        let g = canh(&hop, |p| if p[2] > 3.999 { 150.0 } else if p[1] < 13.501 { 110.0 } else { 80.0 });
        let n = g.nep.as_ref().unwrap();
        let (c, l) = n.cham(&hop, &g);
        assert!(c < 0.2 && l > 60.0, "{c} {l}");
        let sai = Khoi { p: [6.0, 14.0, 0.0, 5.0, 4.0, 3.0], ..hop };
        assert!(n.cham(&sai, &g).0 > 0.6, "{:?}", n.cham(&sai, &g));
        // trụ sáng dần, không có nếp
        let nam = Khoi { dang: Dang::Nam, p: [6.0, 15.0, 0.0, 5.0, 2.0, 0.0], ..hop };
        let g2 = canh(&nam, |p| 60.0 + 25.0 * p[2] as f32);
        let n = g2.nep.as_ref().unwrap();
        assert!(n.cham(&Khoi { p: [6.0, 14.8, 0.0, 5.0, 3.0, 3.5], ..hop }, &g2).0 > 0.8);
    }

    #[test]
    fn nep_phan_biet_hop_voi_tru_nam() {
        let hop = Khoi { dang: Dang::Hop, p: [6.0, 15.0, 0.0, 5.0, 3.0, 4.0], lech: 0.0, he: 1.0, lech_bong: 0.0, lech_cao: 0.0 };
        let g = canh(&hop, |p| if p[2] > 3.999 { 150.0 } else if p[1] < 13.501 { 110.0 } else { 80.0 });
        let k = khop(std::slice::from_ref(&g), CaiDat::default(), &CAC_DANG)[0];
        assert_eq!(k.dang, Dang::Hop, "{k:?}");
        assert!((k.p[5] - 4.0).abs() < 0.2 && (k.p[1] - 15.0).abs() < 0.2, "{k:?}");
    }
}
