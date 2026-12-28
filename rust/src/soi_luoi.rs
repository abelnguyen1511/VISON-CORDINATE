//! Soi lưới giấy: đoạn kẻ nào còn thấy đúng chỗ của nó. Trong lòng một viền mà vạch kẻ còn thấy nhiều thì đó là tờ giấy, không phải vật.
//!
//! Mỗi vạch chỉ so với giấy sát hai bên nó, nên phòng sáng hay tối, có bóng đổ hay không thì cũng vậy, và không cần ảnh giấy trống.
use crate::hinh_hoc::{TuThe, V3};
use crate::tach::AnhYuv;
use std::collections::BTreeMap;

/// Mỗi đoạn kẻ (giữa hai giao điểm liền nhau) soi chừng này chỗ, thấy vạch ở ít nhất chừng này chỗ thì coi là còn thấy.
const CHO: usize = 8;
const DU: usize = 5;
/// Vạch phải tối hơn giấy hai bên ít nhất chừng này phần, và hai bên phải sáng gần như nhau (không thì là mép vật hay mép bóng).
const TOI: f32 = 0.04;
const DEU: f32 = 0.12;
/// Dò ngang vạch ở những chỗ này (pixel): vạch kẻ tay và số đo camera lệch chút ít.
const NGANG: [f64; 7] = [-2.4, -1.6, -0.8, 0.0, 0.8, 1.6, 2.4];

struct Doan {
    /// Giữa đoạn, trên ảnh
    giua: (f64, f64),
    /// Ở mỗi chỗ soi: bảy điểm ngang vạch, rồi hai điểm trên giấy ở hai bên
    q: [[(f32, f32); 9]; CHO],
}

pub struct SoiLuoi {
    doan: Vec<Doan>,
}

impl SoiLuoi {
    /// diem: các giao điểm đã đo trên giấy. hop_le: pixel này của ảnh có hình thật không.
    pub fn moi(tt: &TuThe, diem: &[V3], hop_le: impl Fn(f64, f64) -> bool) -> SoiLuoi {
        let o: BTreeMap<(i32, i32), &V3> = diem.iter().map(|p| ((p[0].round() as i32, p[1].round() as i32), p)).collect();
        let mut doan = vec![];
        for (&(x, y), a) in &o {
            // vạch ngang chạy theo x, vạch dọc chạy theo y; dò theo chiều còn lại
            for (kia, ngang) in [((x + 1, y), [0.0, 0.02, 0.0]), ((x, y + 1), [0.02, 0.0, 0.0])] {
                let Some(b) = o.get(&kia) else { continue };
                let tai = |t: f64, l: f64| tt.chieu3(&std::array::from_fn(|i| a[i] + t * (b[i] - a[i]) + l * ngang[i]));
                let q: Option<Vec<[(f32, f32); 9]>> = (0..CHO).map(|i| {
                    let t = 0.1 + 0.8 * (i as f64 + 0.5) / CHO as f64;
                    let ((u, v, z), (u1, v1, _)) = (tai(t, 0.0), tai(t, 1.0));
                    let o = (u1 - u).hypot(v1 - v);
                    // một ô ở đó phải rộng hơn 8 pixel thì mới tách được vạch với giấy
                    if z <= 0.0 || o < 8.0 * 0.02 {
                        return None;
                    }
                    let (dx, dy, xa) = ((u1 - u) / o, (v1 - v) / o, (0.3 * o / 0.02).clamp(3.2, 12.0));
                    let p: [(f64, f64); 9] = std::array::from_fn(|k| {
                        let l = if k < 7 { NGANG[k] } else if k == 7 { xa } else { -xa };
                        (u + l * dx, v + l * dy)
                    });
                    p.iter().all(|p| hop_le(p.0, p.1)).then(|| p.map(|p| (p.0 as f32, p.1 as f32)))
                }).collect();
                if let Some(q) = q {
                    let (u, v, _) = tai(0.5, 0.0);
                    doan.push(Doan { giua: (u, v), q: q.try_into().unwrap() });
                }
            }
        }
        SoiLuoi { doan }
    }

    /// Từng đoạn kẻ: giữa đoạn nằm đâu trên ảnh, và có còn thấy vạch không.
    pub fn soi(&self, a: &AnhYuv) -> Vec<(f64, f64, bool)> {
        let tai = |(x, y): (f32, f32)| {
            let (x, y) = (x.clamp(0.0, a.w as f32 - 2.0), y.clamp(0.0, a.h as f32 - 2.0));
            let (i, j) = (x as usize, y as usize);
            let (p, q, k) = (x - i as f32, y - j as f32, j * a.w + i);
            let f = |k: usize| a.y[k] as f32;
            (f(k) * (1.0 - p) + f(k + 1) * p) * (1.0 - q) + (f(k + a.w) * (1.0 - p) + f(k + a.w + 1) * p) * q - 16.0
        };
        self.doan.iter().map(|d| {
            let n = d.q.iter().filter(|q| {
                let (b, c) = (tai(q[7]), tai(q[8]));
                let giay = b.min(c);
                let vach = q[..7].iter().map(|q| tai(*q)).fold(f32::MAX, f32::min);
                giay > 4.0 && giay - vach > TOI * giay && (b - c).abs() < DEU * giay
            }).count();
            (d.giua.0, d.giua.1, n >= DU)
        }).collect()
    }

    /// Những pixel chắc chắn là giấy trống: hai bên các vạch còn thấy. vach: kết quả của `soi`.
    pub fn cho_giay(&self, vach: &[(f64, f64, bool)]) -> Vec<(f32, f32)> {
        self.doan.iter().zip(vach).filter(|t| t.1 .2).flat_map(|(d, _)| d.q.iter().flat_map(|q| [q[7], q[8]])).collect()
    }

    /// Những chỗ chắc chắn đang thấy giấy trống, vì vạch kẻ còn đúng chỗ của nó: giữa đoạn kẻ trên ảnh, và giấy ngay hai bên vạch sáng bao nhiêu (đen là 0),
    /// màu U, V bao nhiêu.
    pub fn mau_giay(&self, a: &AnhYuv) -> Vec<((f64, f64), [f32; 3])> {
        self.doan.iter().zip(self.soi(a)).filter(|t| t.1 .2).map(|(d, _)| {
            let mut m = [0f32; 3];
            for q in d.q.iter().flat_map(|q| &q[7..]) {
                let (x, y) = ((q.0.max(0.0) as usize).min(a.w - 1), (q.1.max(0.0) as usize).min(a.h - 1));
                let k = y / 2 * a.w + x / 2 * 2;
                m = [m[0] + a.y[y * a.w + x] as f32 - 16.0, m[1] + a.uv[k] as f32, m[2] + a.uv[k + 1] as f32];
            }
            (d.giua, m.map(|m| m / (2 * CHO) as f32))
        }).collect()
    }
}

/// Trong vùng `trong` còn thấy bao nhiêu phần vạch kẻ (0..1), và có bao nhiêu đoạn kẻ ở đó.
pub fn con_vach(ds: &[(f64, f64, bool)], trong: impl Fn(f64, f64) -> bool) -> (f64, usize) {
    let (thay, tong) = ds.iter().filter(|d| trong(d.0, d.1)).fold((0, 0), |s, d| (s.0 + d.2 as usize, s.1 + 1));
    (thay as f64 / f64::max(tong as f64, 1.0), tong)
}

#[cfg(test)]
mod thu {
    use super::*;
    use crate::giay::{thu::camera_giay, CAO, RONG};
    use crate::hinh_hoc::{chieu, nghich_dao};

    /// Giấy kẻ ô, đèn sáng `sang` phần và tối dần sang một bên, thêm nhiễu. Một vật trắng trơn đè lên vùng x 6..10, y 8..14.
    fn ve(tt: &TuThe, sang: f64, nhieu: f64) -> AnhYuv {
        let hi = nghich_dao(&tt.h_tai(0.0));
        let mut n = 12345u32;
        let y = (0..RONG * CAO).map(|k| {
            let (x, y) = chieu(&hi, (k % RONG) as f64, (k / RONG) as f64);
            n ^= n << 13;
            n ^= n >> 17;
            n ^= n << 5;
            let e = nhieu * ((n % 1000) as f64 / 500.0 - 1.0);
            let vach = [x, y].iter().any(|v| (v - v.round()).abs() < 0.04);
            let v = if (6.0..10.0).contains(&x) && (8.0..14.0).contains(&y) { 150.0 } else if vach { 105.0 } else { 160.0 };
            (16.0 + v * sang * (1.0 - 0.02 * x) + e).clamp(16.0, 235.0) as u8
        }).collect();
        AnhYuv { w: RONG, h: CAO, y, uv: vec![128; RONG * CAO / 2] }
    }

    #[test]
    fn giay_con_vach_vat_thi_khong_du_sang_hay_toi() {
        let tt = camera_giay();
        let diem: Vec<V3> = (0..28).flat_map(|y| (0..20).map(move |x| [x as f64, y as f64, 0.0])).collect();
        let s = SoiLuoi::moi(&tt, &diem, |u, v| u > 4.0 && v > 4.0 && u < RONG as f64 - 5.0 && v < CAO as f64 - 5.0);
        assert!(s.doan.len() > 500, "{}", s.doan.len());
        let hi = nghich_dao(&tt.h_tai(0.0));
        let vung = |x0: f64, x1: f64, y0: f64, y1: f64| move |u: f64, v: f64| {
            let (x, y) = chieu(&hi, u, v);
            x > x0 && x < x1 && y > y0 && y < y1
        };
        for (sang, nhieu) in [(1.0, 2.0), (0.35, 2.0)] {
            let ds = s.soi(&ve(&tt, sang, nhieu));
            let (giay, n) = con_vach(&ds, vung(11.0, 18.0, 6.0, 16.0));
            assert!(giay > 0.9 && n > 80, "đèn {sang}: giấy còn {giay:.2} vạch trên {n} đoạn");
            let (vat, n) = con_vach(&ds, vung(6.2, 9.8, 8.2, 13.8));
            assert!(vat < 0.05 && n > 20, "đèn {sang}: trên vật còn {vat:.2} vạch, {n} đoạn");
        }
    }
}
