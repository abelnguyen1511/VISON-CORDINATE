//! Dựng lại ảnh tờ giấy trống nhìn từ một chỗ đứng mới.
//!
//! Ảnh giấy trống chụp hôm hiệu chuẩn chỉ có phần giấy lọt vào khung hình hôm đó, dưới ánh đèn hôm đó. Giấy dời đi thì lộ ra phần chưa từng chụp, và chỗ sáng
//! chỗ tối cũng khác. Ở đây tách nét kẻ khỏi sáng tối: phần đã chụp thì lấy nét thật, phần chưa chụp thì kẻ lại theo các giao điểm đã đo, rồi phủ lên đó độ
//! sáng của chính tờ giấy đang thấy.
use crate::anh::mo_hop;
use crate::canh::{Canh, GoTrong};
use crate::giay::{hop_le, BoMau, CamGiay, CAO, MEP, RONG};
use crate::hinh_hoc::{chieu, nghich_dao, nhan, TuThe, V3};
use crate::luoi::{giai, giua, Luoi};
use crate::soi_luoi::SoiLuoi;
use crate::tach::AnhYuv;
use crate::tim_giay::cuc_tri;
use rayon::prelude::*;
use std::collections::BTreeMap;

/// Trên ảnh nét, giấy trắng có giá trị này, nét kẻ thì nhỏ hơn.
const TRANG: f32 = 200.0;
/// Nét bút rộng chừng này ô, ống kính làm nhoè thêm chừng kia pixel.
const RONG_NET: f64 = 0.05;
const NHOE: f64 = 0.8;
/// Thấy ít hơn chừng này đoạn kẻ thì không đủ để biết giấy đang sáng tối thế nào.
const DU_DOAN: usize = 40;

/// Các đoạn kẻ nối hai giao điểm liền nhau, kèm chiều ngang của nét.
fn cac_doan(diem: &[V3]) -> Vec<(V3, V3, V3)> {
    let o: BTreeMap<(i32, i32), V3> = diem.iter().map(|p| ((p[0].round() as i32, p[1].round() as i32), *p)).collect();
    o.iter().flat_map(|(&(x, y), a)| [((x + 1, y), [0.0, 1.0, 0.0]), ((x, y + 1), [1.0, 0.0, 0.0])].map(|(k, n)| o.get(&k).map(|b| (*a, *b, n)))).flatten().collect()
}

/// Một đoạn kẻ trên ảnh: hai đầu, hướng dọc (dài 1), và một ô theo chiều ngang nét dài bao nhiêu pixel.
fn tren_anh(tt: &TuThe, (a, b, n): &(V3, V3, V3)) -> Option<((f64, f64), (f64, f64), (f64, f64), f64)> {
    let (p, q) = (tt.chieu3(a), tt.chieu3(b));
    let giua: V3 = std::array::from_fn(|i| 0.5 * (a[i] + b[i]));
    let (g, l) = (tt.chieu3(&giua), tt.chieu3(&std::array::from_fn(|i| giua[i] + 0.02 * n[i])));
    let dai = (q.0 - p.0).hypot(q.1 - p.1);
    if p.2 <= 0.0 || q.2 <= 0.0 || dai < 1.0 {
        return None;
    }
    let d = ((q.0 - p.0) / dai, (q.1 - p.1) / dai);
    Some(((p.0, p.1), (q.0, q.1), d, ((l.0 - g.0) * d.1 - (l.1 - g.1) * d.0).abs() / 0.02))
}

fn doc(y: &[u8], u: f64, v: f64) -> f32 {
    let (u, v) = (u.clamp(0.0, RONG as f64 - 2.0) as f32, v.clamp(0.0, CAO as f64 - 2.0) as f32);
    let (i, j) = (u as usize, v as usize);
    let (p, q, k) = (u - i as f32, v - j as f32, j * RONG + i);
    let f = |k: usize| y[k] as f32;
    (f(k) * (1.0 - p) + f(k + 1) * p) * (1.0 - q) + (f(k + RONG) * (1.0 - p) + f(k + RONG + 1) * p) * q
}

/// Tách ảnh giấy trống thành ảnh nét (giấy trắng đều một mức) và độ đậm của nét: phần tối cộng dồn theo chiều ngang nét, tính bằng ô.
pub(crate) fn tach_net(a: &AnhYuv, tt: &TuThe, diem: &[V3], co: impl Fn(f64, f64) -> bool) -> (Vec<u8>, f64) {
    let (w, h) = (a.w, a.h);
    let kin: Vec<f32> = cuc_tri(&cuc_tri(&a.y, w, h, 7, true), w, h, 7, false).iter().map(|v| *v as f32 - 16.0).collect();
    // làm mờ mấy lượt cửa sổ nhỏ thay cho một lượt cửa sổ lớn
    let nen = (0..4).fold(kin, |a, _| {
        let mut r = vec![];
        mo_hop(&a, w, h, 3, &mut r);
        r
    });
    let net = |he: f32| -> Vec<u8> { a.y.par_iter().zip(&nen).with_min_len(4096).map(|(y, n)| ((*y as f32 - 16.0) / n.max(4.0) * he + 0.5).clamp(0.0, 255.0) as u8).collect() };
    let tho = net(TRANG);
    // nhiễu làm nền ước lượng hơi sáng quá: chỉnh cho giấy trắng ở giữa các ô đúng bằng TRANG
    let mut tam: Vec<f64> = diem.iter().map(|p| tt.chieu3(&[p[0] + 0.5, p[1] + 0.5, p[2]])).filter(|p| p.2 > 0.0 && co(p.0, p.1)).map(|p| {
        (0..25).map(|k| doc(&tho, p.0 + (k % 5) as f64 - 2.0, p.1 + (k / 5) as f64 - 2.0) as f64).sum::<f64>() / 25.0
    }).collect();
    if tam.len() < 20 {
        return (tho, 0.0);
    }
    let y = net(TRANG * TRANG / (giua(&mut tam) as f32).max(1.0));
    let mut dam: Vec<f64> = cac_doan(diem).iter().filter_map(|d| {
        let (p, q, d, s) = tren_anh(tt, d)?;
        if s < 14.0 || !co(p.0, p.1) || !co(q.0, q.1) {
            return None;
        }
        let n = (0.22 * s / 0.5) as i32;
        let t: Vec<f64> = (-n..=n).map(|i| (3..=7).map(|t| {
            let (t, l) = (t as f64 / 10.0, 0.5 * i as f64);
            doc(&y, p.0 + t * (q.0 - p.0) - l * d.1, p.1 + t * (q.1 - p.1) + l * d.0) as f64
        }).sum::<f64>() / 5.0).collect();
        let nen = giua(&mut t.clone());
        Some(t.iter().map(|t| (nen - t) / nen.max(1.0)).sum::<f64>() * 0.5 / s)
    }).collect();
    let dam = if dam.is_empty() { 0.0 } else { giua(&mut dam) };
    (y, dam)
}

/// Ảnh nét của tờ giấy nhìn từ một chỗ đứng.
struct Net {
    y: Vec<u8>,
    /// 1: lấy từ ảnh giấy trống thật; 0: nét kẻ lại (nửa độ phân giải)
    that: Vec<u8>,
}

impl CamGiay {
    /// Pixel (u, v) của ảnh có hình thật không, cách mép ít nhất `le` pixel.
    fn co(&self, u: f64, v: f64, le: f64) -> bool {
        hop_le(&self.k, &self.d, u, v, le)
    }

    fn net(&self, tt: &TuThe) -> Net {
        let h = tt.h_tai(0.0);
        let ve = nhan(&self.go.luoi.h, &nghich_dao(&h));
        let mut y = self.phang.nhin_y(&h, RONG, CAO);
        let nw = RONG / 2;
        let mut that = vec![0u8; nw * (CAO / 2)];
        that.par_chunks_mut(nw).enumerate().for_each(|(j, o)| o.iter_mut().enumerate().for_each(|(i, o)| {
            let (a, b) = chieu(&ve, 2.0 * i as f64 + 0.5, 2.0 * j as f64 + 0.5);
            *o = self.co(a, b, MEP) as u8;
        }));
        y.par_chunks_mut(RONG).enumerate().for_each(|(j, o)| o.iter_mut().enumerate().filter(|(i, _)| that[j / 2 * nw + i / 2] == 0).for_each(|(_, o)| *o = TRANG as u8));
        // chỗ chưa từng chụp thì kẻ lại nét
        for d in &cac_doan(&self.diem) {
            let Some((p, q, d, s)) = tren_anh(tt, d) else { continue };
            let nhoe = (NHOE * NHOE + (RONG_NET * s).powi(2) / 12.0).sqrt();
            let (cao, xa, dai) = (self.dam * s / (nhoe * std::f64::consts::TAU.sqrt()), 3.5 * nhoe, (q.0 - p.0).hypot(q.1 - p.1));
            let (x0, x1) = ((p.0.min(q.0) - xa).max(0.0) as usize, (p.0.max(q.0) + xa + 1.0).clamp(0.0, RONG as f64) as usize);
            let (y0, y1) = ((p.1.min(q.1) - xa).max(0.0) as usize, (p.1.max(q.1) + xa + 1.0).clamp(0.0, CAO as f64) as usize);
            for j in y0..y1 {
                for i in x0..x1 {
                    if that[j / 2 * nw + i / 2] > 0 {
                        continue;
                    }
                    let (a, b) = (i as f64 - p.0, j as f64 - p.1);
                    let (doc, l) = (a * d.0 + b * d.1, a * d.1 - b * d.0);
                    if doc >= 0.0 && doc < dai && l.abs() < xa {
                        let k = j * RONG + i;
                        y[k] = (y[k] as f64 * (1.0 - (cao * (-0.5 * (l / nhoe).powi(2)).exp()).min(0.7))) as u8;
                    }
                }
            }
        }
        Net { y, that }
    }

    /// Mẫu của tờ giấy nhìn từ chỗ đứng `tt`, để bám khi giấy đã dời xa chỗ đã đo.
    pub fn mau_tu(&self, tt: &TuThe) -> BoMau {
        let tt = TuThe { k: self.k, ..*tt };
        let Net { y, that } = self.net(&tt);
        let di = nhan(&tt.h_tai(0.0), &nghich_dao(&self.go.luoi.h));
        BoMau::cat(&self.k, &AnhYuv { w: RONG, h: CAO, y, uv: vec![] }, &self.diem, |p| {
            let (u, v, z) = tt.chieu3(p);
            if z <= 0.0 || !self.co(u, v, crate::giay::R as f64 + 4.0) || !crate::giay::o_du_to(&tt, p) {
                return None;
            }
            // giấy hơi cong nên giao điểm không nằm đúng mặt phẳng: chỗ có ảnh thật thì đi theo chính chỗ nó hiện ra trên ảnh đó
            let t = self.tt.chieu3(p);
            Some(if that[v as usize / 2 * (RONG / 2) + u as usize / 2] > 0 && t.2 > 0.0 { chieu(&di, t.0, t.1) } else { (u, v) })
        })
    }

    /// Cảnh trên trọn khung hình khi camera đứng ở `tt`, với giấy trống dựng lại theo ánh sáng đang có trên `a`. None nếu thấy quá ít giấy.
    pub fn canh_moi(&self, tt: &TuThe, soi: &SoiLuoi, a: &AnhYuv) -> Option<Canh> {
        let tt = TuThe { k: self.k, ..*tt };
        let l = self.go.luoi;
        let hi = nghich_dao(&tt.h_tai(0.0));
        // sáng tối trên giấy đi đều đều: một mặt cong bậc hai là đủ, bóng đổ quanh vật thì phần so giấy tự lo
        let co_so = |u: f64, v: f64| {
            let (x, y) = chieu(&hi, u, v);
            let (x, y) = (2.0 * x / l.cot as f64 - 1.0, 2.0 * y / l.hang as f64 - 1.0);
            [1.0, x, y, x * x, x * y, y * y]
        };
        let ds: Vec<([f64; 6], [f64; 3])> = soi.mau_giay(a).iter().map(|(p, m)| (co_so(p.0, p.1), m.map(|v| v as f64))).collect();
        if ds.len() < DU_DOAN {
            return None;
        }
        let mat = [0, 1, 2].map(|c| khop_mat(&ds.iter().map(|d| (d.0, d.1[c])).collect::<Vec<_>>()));
        let tb = [0, 1, 2].map(|c| giua(&mut ds.iter().map(|d| d.1[c]).collect::<Vec<_>>()));
        let tai = |c: usize, b: &[f64; 6]| mat[c].map_or(tb[c], |m| (0..6).map(|i| m[i] * b[i]).sum::<f64>());
        let mut y = self.net(&tt).y;
        // mặt cong đổi chậm: tính ở mỗi ô 8 pixel là đủ
        y.par_chunks_mut(RONG).enumerate().for_each(|(j, o)| o.chunks_mut(8).enumerate().for_each(|(i, o)| {
            let s = (tai(0, &co_so(8.0 * i as f64 + 3.5, j as f64)).clamp(0.4 * tb[0], 1.8 * tb[0]) / TRANG as f64) as f32;
            o.iter_mut().for_each(|o| *o = (16.5 + s * *o as f32).min(255.0) as u8);
        }));
        let mut uv = vec![0u8; RONG * CAO / 2];
        uv.par_chunks_mut(RONG).enumerate().for_each(|(j, o)| o.chunks_mut(8).enumerate().for_each(|(i, o)| {
            let b = co_so(8.0 * i as f64 + 3.5, 2.0 * j as f64 + 0.5);
            let m = [1, 2].map(|c| (tai(c, &b).clamp(tb[c] - 12.0, tb[c] + 12.0) + 0.5) as u8);
            o.chunks_mut(2).for_each(|o| o.copy_from_slice(&m[..o.len()]));
        }));
        Some(Canh::co_san(self.luoi(&tt, 0, 0), &self.k, AnhYuv { w: RONG, h: CAO, y, uv }, |u, v| self.co(u, v, MEP)))
    }
}

/// Mặt cong bậc hai khớp với phần lớn các mẫu, bỏ những mẫu lệch hẳn.
fn khop_mat(ds: &[([f64; 6], f64)]) -> Option<[f64; 6]> {
    let mut nang = vec![1.0; ds.len()];
    let mut kq = None;
    for _ in 0..8 {
        let (mut m, mut t) = ([[0f64; 6]; 6], [0f64; 6]);
        for ((b, v), w) in ds.iter().zip(&nang) {
            for i in 0..6 {
                (0..6).for_each(|j| m[i][j] += w * b[i] * b[j]);
                t[i] += w * b[i] * v;
            }
        }
        // chỗ không có mẫu nào thì để phẳng, đừng cong vọt lên
        (1..6).for_each(|i| m[i][i] += 0.01 * m[0][0]);
        let h = giai(m, t)?;
        let e: Vec<f64> = ds.iter().map(|(b, v)| ((0..6).map(|i| h[i] * b[i]).sum::<f64>() - v).abs()).collect();
        let c = (4.0 * giua(&mut e.clone())).max(1.0);
        nang = e.iter().map(|e| if *e < c { (1.0 - (e / c).powi(2)).powi(2) } else { 0.0 }).collect();
        kq = Some(h);
    }
    kq
}

/// Ảnh nét để bám và để dựng cảnh, dùng chung lưới với ảnh giấy trống.
pub(crate) fn anh_net(y: Vec<u8>, luoi: Luoi) -> GoTrong {
    GoTrong { anh: AnhYuv { w: RONG, h: CAO, y, uv: vec![] }, luoi }
}
