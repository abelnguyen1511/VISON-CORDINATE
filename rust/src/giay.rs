//! Camera gắn cố định nhìn tờ giấy kẻ ô bằng tay.
//!
//! Nét kẻ tay lệch tới hơn 1 mm nên không lấy đường kẻ làm thước được. Toạ độ của tờ giấy và chỗ đứng của từng camera đã đo kỹ một lần
//! (`hieu_chuan_giay.py`, ghi ở `du_lieu/hai_cam.json`). Lúc chạy chỉ so ảnh với ảnh giấy trống hôm đo: từng mảng nhỏ quanh các giao điểm dời đi đâu thì
//! suy ra camera đã nghiêng bao nhiêu. Nhờ vậy giá bìa có rung hay ngả đi một chút thì toạ độ vẫn đúng.
use crate::canh::{Canh, GoTrong};
use crate::giay_trong::{anh_net, tach_net};
use crate::hinh_hoc::{chieu, nhan, TuThe, M3, V3};
use crate::luoi::Luoi;
use crate::meo::{lam_meo, Meo};
use crate::soi_luoi::SoiLuoi;
use crate::tach::AnhYuv;
use rayon::prelude::*;
use std::path::Path;

/// Cỡ ảnh gốc của camera.
pub const RONG: usize = 1640;
pub const CAO: usize = 1232;

/// Mảng mẫu: vuông cạnh 2 R + 1.
pub(crate) const R: i32 = 16;
/// Dò quanh chỗ dự đoán xa chừng này pixel.
const DO: i32 = 8;
/// Dò thô trên ảnh thu nhỏ 4 lần: nửa cạnh mẫu, và dò xa bao nhiêu (pixel của ảnh nhỏ).
const R4: i32 = 12;
const DO4: i32 = 12;
/// Sát mép ảnh gốc chừng này pixel thì không dùng: chỗ đó phần khử méo và các bộ lọc trộn với chỗ không có hình.
pub(crate) const MEP: f64 = 8.0;
/// Giữ nhiều nhất chừng này mảng cho nhanh.
const NHIEU_MAU: usize = 160;

/// Mẫu đã trừ trung bình và chia độ lớn, để nhân thẳng là ra hệ số tương quan.
struct Mau {
    p: V3,
    /// Phần lẻ: giao điểm thật nằm lệch tâm mẫu bao nhiêu pixel
    le: (f64, f64),
    d: Vec<f32>,
    /// Mẫu trên ảnh thu nhỏ 4 lần, rỗng nếu quá sát mép
    d4: Vec<f32>,
    le4: (f64, f64),
}

/// Tờ lưới kẻ bằng máy ("kieu": "chuan" trong hai_cam.json). Ô nào cũng giống ô nào nên không tự dò xa được: dò là nhầm sang ô bên cạnh. Chỉ theo khi giấy nhích ít,
/// còn tìm lại từ đầu là việc của phần cân chỉnh (he_thong/can_chinh.py), nó biết ô nào là ô nào nhờ mép tờ lưới và bức tường.
pub static CHUAN: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub fn luoi_chuan() -> bool {
    CHUAN.load(std::sync::atomic::Ordering::Relaxed)
}

/// Lưới chuẩn: chỉ lấy mẫu ở chỗ các ô trên hình đủ to (12 pixel), kẻo khớp nhầm sang hàng bên cạnh trong tầm dò.
pub(crate) fn o_du_to(tt: &TuThe, p: &V3) -> bool {
    !luoi_chuan() || {
        let (u, v, _) = tt.chieu3(p);
        [[1.0, 0.0], [0.0, 1.0]].iter().all(|d| {
            let (a, b, z) = tt.chieu3(&[p[0] + d[0], p[1] + d[1], p[2]]);
            z > 0.0 && (a - u).hypot(b - v) >= 12.0
        })
    }
}

/// Một camera đã đo.
pub struct CamGiay {
    pub so: i32,
    pub k: M3,
    pub d: Meo,
    /// Chỗ đứng của camera khi chụp ảnh giấy trống
    pub tt: TuThe,
    /// Ảnh giấy trống (trọn khung, đã khử méo) và lưới trên đó
    pub go: GoTrong,
    /// Ảnh đó tách riêng nét kẻ, giấy trắng đều một mức; và nét kẻ đậm chừng nào (`giay_trong`)
    pub(crate) phang: GoTrong,
    pub(crate) dam: f64,
    /// Các giao điểm đã đo trên giấy (x, y, z)
    pub diem: Vec<V3>,
    /// Mẫu cắt từ ảnh giấy trống
    pub mau: BoMau,
}

/// Các mảng mẫu cắt từ ảnh giấy trống, nhìn từ một chỗ đứng. Giấy dời xa thì hình trong mảng co lại, xoay đi, nên phải cắt lại (`CamGiay::mau_tu`).
pub struct BoMau {
    k: M3,
    mau: Vec<Mau>,
}

/// Bám được: camera giờ đứng đâu.
#[derive(Clone, Copy, Debug)]
pub struct Bam {
    pub tt: TuThe,
    /// Các mảng còn lệch chỗ dự đoán bao nhiêu pixel (trung vị)
    pub sai: f64,
    /// Số mảng khớp, trên tổng số mảng nhìn được
    pub khop: usize,
    pub xet: usize,
    /// Tờ giấy trên ảnh dời bao nhiêu pixel so với chỗ đoán ban đầu (trung vị)
    pub doi: f64,
}

#[derive(Clone, Copy, Debug)]
pub enum KetBam {
    Duoc(Bam),
    /// Bị che gần hết, chưa kết luận được
    Thieu,
    /// Nhìn rõ mà không khớp: giấy hay camera đã dời xa, hoặc là tờ giấy khác
    Truot,
}

/// Toạ độ trên lớp sáng của một ảnh đã khử méo, có thể là phần cắt bắt đầu ở (x0, y0) của trọn khung.
#[derive(Clone, Copy)]
pub struct LopSang<'a> {
    pub d: &'a [u8],
    pub w: usize,
    pub h: usize,
    pub x0: i32,
    pub y0: i32,
}

impl<'a> LopSang<'a> {
    pub fn cua(a: &'a AnhYuv, x0: usize, y0: usize) -> LopSang<'a> {
        LopSang { d: &a.y, w: a.w, h: a.h, x0: x0 as i32, y0: y0 as i32 }
    }
}

/// Lấy mảng vuông nửa cạnh r quanh (x, y), trừ trung bình rồi chia độ lớn. None nếu thò ra ngoài ảnh hoặc quá trơn.
fn lay_mau(a: &LopSang, x: i32, y: i32, r: i32) -> Option<Vec<f32>> {
    let (i, j) = (x - a.x0, y - a.y0);
    if i < r || j < r || i + r >= a.w as i32 || j + r >= a.h as i32 {
        return None;
    }
    let mut v: Vec<f32> = (j - r..=j + r).flat_map(|j| a.d[j as usize * a.w + (i - r) as usize..][..(2 * r + 1) as usize].iter().map(|v| *v as f32)).collect();
    let n = v.len() as f32;
    let tb = v.iter().sum::<f32>() / n;
    v.iter_mut().for_each(|v| *v -= tb);
    let l = v.iter().map(|v| v * v).sum::<f32>();
    // lệch chuẩn dưới 2,5 nấc: chỉ thấy nhiễu
    (l > n * 6.25).then(|| {
        let l = 1.0 / l.sqrt();
        v.iter_mut().for_each(|v| *v *= l);
        v
    })
}

/// Hệ số tương quan của mẫu với mảng quanh (i, j) (toạ độ trong lớp ảnh).
#[inline]
fn tuong_quan(a: &LopSang, m: &[f32], i: i32, j: i32, r: i32) -> f32 {
    let c = (2 * r + 1) as usize;
    let (mut s, mut q, mut t) = (0f32, 0f32, 0f32);
    for (k, m) in m.chunks_exact(c).enumerate() {
        let d = &a.d[(j - r + k as i32) as usize * a.w + (i - r) as usize..][..c];
        let (mut a1, mut a2, mut a3) = ([0f32; 8], [0f32; 8], [0f32; 8]);
        let (dn, dd) = d.as_chunks_8();
        let (mn, md) = m.split_at(dn.len() * 8);
        for (d, m) in dn.iter().zip(mn.chunks_exact(8)) {
            for k in 0..8 {
                let v = d[k] as f32;
                a1[k] += v * m[k];
                a2[k] += v;
                a3[k] += v * v;
            }
        }
        for (d, m) in dd.iter().zip(md) {
            let v = *d as f32;
            a1[0] += v * m;
            a2[0] += v;
            a3[0] += v * v;
        }
        s += a1.iter().sum::<f32>();
        q += a2.iter().sum::<f32>();
        t += a3.iter().sum::<f32>();
    }
    let n = (c * c) as f32;
    s / (t - q * q / n).max(n * 1.0).sqrt()
}

/// Cắt dãy byte thành từng nhóm 8.
trait Nhom8 {
    fn as_chunks_8(&self) -> (&[[u8; 8]], &[u8]);
}

impl Nhom8 for [u8] {
    #[inline(always)]
    fn as_chunks_8(&self) -> (&[[u8; 8]], &[u8]) {
        let n = self.len() / 8;
        let (a, b) = self.split_at(n * 8);
        // SAFETY: a dài đúng n * 8 byte, mảng [u8; 8] không đòi căn lề
        (unsafe { std::slice::from_raw_parts(a.as_ptr() as *const [u8; 8], n) }, b)
    }
}

/// Tìm mẫu quanh (u, v), xa nhất `xa` pixel. Trả về chỗ khớp nhất (tới phần lẻ, toạ độ trọn khung) và hệ số tương quan.
fn tim_mau(a: &LopSang, m: &[f32], u: f64, v: f64, r: i32, xa: i32) -> Option<(f64, f64, f32)> {
    let (i, j) = (u.round() as i32 - a.x0, v.round() as i32 - a.y0);
    let le = r + xa;
    if i < le || j < le || i + le >= a.w as i32 || j + le >= a.h as i32 {
        return None;
    }
    let c = (2 * xa + 1) as usize;
    let mut t = vec![0f32; c * c];
    for (k, t) in t.iter_mut().enumerate() {
        *t = tuong_quan(a, m, i - xa + (k % c) as i32, j - xa + (k / c) as i32, r);
    }
    let k = (0..c * c).max_by(|&a, &b| t[a].total_cmp(&t[b]))?;
    let (x, y) = (k % c, k / c);
    if x == 0 || y == 0 || x == c - 1 || y == c - 1 {
        return None;
    }
    let f = |l: f32, g: f32, p: f32| {
        let d = l - 2.0 * g + p;
        if d < -1e-6 { (0.5 * (l - p) / d).clamp(-0.5, 0.5) as f64 } else { 0.0 }
    };
    let (dx, dy) = (f(t[k - 1], t[k], t[k + 1]), f(t[k - c], t[k], t[k + c]));
    Some(((i - xa + x as i32 + a.x0) as f64 + dx, (j - xa + y as i32 + a.y0) as f64 + dy, t[k]))
}

/// Thu nhỏ lớp sáng 4 lần. Tâm pixel nhỏ (i, j) là (4 i + 1,5; 4 j + 1,5) của ảnh lớn.
fn nho4(a: &LopSang) -> (Vec<u8>, usize, usize) {
    let (w, h) = (a.w / 4, a.h / 4);
    let mut r = vec![0u8; w * h];
    r.par_chunks_mut(w).enumerate().for_each(|(j, o)| {
        let mut s = vec![0u16; w];
        for k in 0..4 {
            let d = &a.d[(4 * j + k) * a.w..][..4 * w];
            s.iter_mut().zip(d.chunks_exact(4)).for_each(|(s, d)| *s += d.iter().map(|v| *v as u16).sum::<u16>());
        }
        o.iter_mut().zip(s).for_each(|(o, s)| *o = ((s + 8) >> 4) as u8);
    });
    (r, w, h)
}

/// Giải hệ 6 ẩn bằng khử Gauss.
fn giai6(mut a: [[f64; 7]; 6]) -> Option<[f64; 6]> {
    for i in 0..6 {
        let p = (i..6).max_by(|&x, &y| a[x][i].abs().total_cmp(&a[y][i].abs()))?;
        if a[p][i].abs() < 1e-12 {
            return None;
        }
        a.swap(i, p);
        for k in 0..6 {
            if k != i {
                let f = a[k][i] / a[i][i];
                for c in i..7 {
                    a[k][c] -= f * a[i][c];
                }
            }
        }
    }
    Some(std::array::from_fn(|i| a[i][6] / a[i][i]))
}

/// Ma trận xoay của véc tơ góc w.
fn xoay(w: [f64; 3]) -> M3 {
    let g = (w[0] * w[0] + w[1] * w[1] + w[2] * w[2]).sqrt();
    if g < 1e-12 {
        return [1.0, -w[2], w[1], w[2], 1.0, -w[0], -w[1], w[0], 1.0];
    }
    let [x, y, z] = w.map(|v| v / g);
    let (s, c) = g.sin_cos();
    let t = 1.0 - c;
    [t * x * x + c, t * x * y - s * z, t * x * z + s * y, t * x * y + s * z, t * y * y + c, t * y * z - s * x, t * x * z - s * y, t * y * z + s * x, t * z * z + c]
}

/// Chỗ đứng của camera sao cho các điểm p hiện ra đúng ở q, bỏ dần những cặp lệch quá `c` pixel. Trả về chỗ đứng và độ lệch của từng cặp.
pub(crate) fn dat_camera(dau: &TuThe, ds: &[(V3, (f64, f64))], c: f64) -> Option<(TuThe, Vec<f64>)> {
    let mut tt = *dau;
    let lech = |tt: &TuThe| -> Vec<(f64, f64)> { ds.iter().map(|(p, q)| { let (u, v, _) = tt.chieu3(p); (u - q.0, v - q.1) }).collect() };
    let mut ban = {
        // lúc đầu còn lệch xa: bán kính theo chính độ lệch lúc này
        let mut e: Vec<f64> = lech(&tt).iter().map(|e| e.0.hypot(e.1)).collect();
        let k = e.len() / 2;
        (3.0 * *e.select_nth_unstable_by(k, f64::total_cmp).1).max(3.0 * c)
    };
    for lan in 0..14 {
        let e = lech(&tt);
        let mut a = [[0f64; 7]; 6];
        for ((p, _), e) in ds.iter().zip(&e) {
            let r = e.0.hypot(e.1) / ban;
            if r >= 1.0 {
                continue;
            }
            let w = (1.0 - r * r).powi(2);
            let x = crate::hinh_hoc::nhan_v(&tt.r, p);
            let (z, y, xx) = (x[2] + tt.t[2], x[1] + tt.t[1], x[0] + tt.t[0]);
            let (fx, fy) = (tt.k[0] / z, tt.k[4] / z);
            // xoay thêm góc nhỏ g quanh gốc của tờ giấy rồi dời d: điểm đi g x x + d
            let du = [fx, 0.0, -fx * xx / z];
            let dv = [0.0, fy, -fy * y / z];
            let day = |g: [f64; 3]| [g[1] * x[2] - g[2] * x[1], g[2] * x[0] - g[0] * x[2], g[0] * x[1] - g[1] * x[0], g[0], g[1], g[2]];
            for (j, b) in [(day(du), e.0), (day(dv), e.1)] {
                // du · (g x x) = g · (x x du)
                let j = [-j[0], -j[1], -j[2], j[3], j[4], j[5]];
                for i in 0..6 {
                    for k in 0..6 {
                        a[i][k] += w * j[i] * j[k];
                    }
                    a[i][6] -= w * j[i] * b;
                }
            }
        }
        (0..6).for_each(|i| a[i][i] += 1e-9 * (1.0 + a[i][i]));
        let d = giai6(a)?;
        tt.r = nhan(&xoay([d[0], d[1], d[2]]), &tt.r);
        (0..3).for_each(|i| tt.t[i] += d[3 + i]);
        if lan > 8 && d.iter().all(|v| v.abs() < 1e-8) {
            break;
        }
        ban = (0.55 * ban).max(3.0 * c);
    }
    let e = lech(&tt).iter().map(|e| e.0.hypot(e.1)).collect();
    Some((tt, e))
}

/// Cảnh có còn đủ rộng để suy ra thế của cả tờ giấy không: các mảng khớp phải trải trên một vùng, không dồn vào một góc.
fn du_rong(ds: &[V3]) -> bool {
    let n = ds.len() as f64;
    let (mx, my) = (ds.iter().map(|p| p[0]).sum::<f64>() / n, ds.iter().map(|p| p[1]).sum::<f64>() / n);
    let (a, b, c) = ds.iter().fold((0.0, 0.0, 0.0), |t, p| (t.0 + (p[0] - mx).powi(2), t.1 + (p[0] - mx) * (p[1] - my), t.2 + (p[1] - my).powi(2)));
    let (a, b, c) = (a / n, b / n, c / n);
    // độ lệch chuẩn theo chiều hẹp nhất, tính bằng ô
    (0.5 * (a + c) - (0.25 * (a - c).powi(2) + b * b).sqrt()).max(0.0).sqrt() > 2.0
}

impl CamGiay {
    /// diem: các giao điểm trên giấy (x, y, z).
    pub fn moi(so: i32, tt: TuThe, d: Meo, anh: AnhYuv, (cot, hang): (i32, i32), diem: &[V3]) -> CamGiay {
        let k = tt.k;
        let mau = BoMau::cat(&k, &anh, diem, |p| {
            let (u, v, z) = tt.chieu3(p);
            (z > 0.0 && hop_le(&k, &d, u, v, R as f64 + 4.0) && o_du_to(&tt, p)).then_some((u, v))
        });
        let luoi = Luoi { h: tt.h_tai(0.0), cot, hang };
        let (net, dam) = tach_net(&anh, &tt, diem, |u, v| hop_le(&k, &d, u, v, R as f64));
        CamGiay { so, k, d, tt, go: GoTrong { anh, luoi }, phang: anh_net(net, luoi), dam, diem: diem.to_vec(), mau }
    }

    /// Lưới của tờ giấy khi camera đứng ở `tt`, trên phần ảnh cắt từ (x0, y0).
    pub fn luoi(&self, tt: &TuThe, x0: usize, y0: usize) -> Luoi {
        Luoi { h: nhan(&[1.0, 0.0, -(x0 as f64), 0.0, 1.0, -(y0 as f64), 0.0, 0.0, 1.0], &TuThe { k: self.k, ..*tt }.h_tai(0.0)), ..self.go.luoi }
    }

    /// Cảnh trên trọn khung hình khi camera đứng ở `tt`.
    pub fn canh(&self, tt: &TuThe) -> Canh {
        let hop = |u: f64, v: f64| hop_le(&self.k, &self.d, u, v, MEP);
        Canh::co_dinh(self.luoi(tt, 0, 0), &self.k, (RONG, CAO), &self.go, |doi, u, v| hop(u, v) && {
            let (a, b) = chieu(doi, u, v);
            hop(a, b)
        })
    }

    /// Để soi vạch kẻ nào còn thấy khi camera đứng ở `tt`.
    pub fn soi_luoi(&self, tt: &TuThe) -> SoiLuoi {
        SoiLuoi::moi(&TuThe { k: self.k, ..*tt }, &self.diem, |u, v| hop_le(&self.k, &self.d, u, v, MEP))
    }

    /// Bám từ chỗ đứng `doan` (lệch không quá chục pixel), bằng mẫu nhìn từ chỗ đứng lúc đo. ro(u, v): chỗ đó (toạ độ trọn khung) có đang nhìn rõ giấy trống không.
    pub fn bam(&self, a: &LopSang, doan: &TuThe, ro: impl Fn(f64, f64) -> bool + Sync) -> KetBam {
        self.mau.bam(a, doan, ro)
    }

    /// Tìm lại tờ giấy khi camera có thể đã lệch tới khoảng 45 pixel so với `doan`.
    pub fn tim(&self, a: &LopSang, doan: &TuThe, ro: impl Fn(f64, f64) -> bool + Sync) -> KetBam {
        self.mau.tim(a, doan, ro)
    }

    pub fn doi(&self, a: &TuThe, b: &TuThe) -> f64 {
        self.mau.doi(a, b)
    }
}

impl BoMau {
    /// cho(p): giao điểm p nằm ở pixel nào của `anh`; None nếu quanh đó không có hình thật.
    pub(crate) fn cat(k: &M3, anh: &AnhYuv, diem: &[V3], cho: impl Fn(&V3) -> Option<(f64, f64)> + Sync) -> BoMau {
        let a = LopSang::cua(anh, 0, 0);
        let (n4, w4, h4) = nho4(&a);
        let a4 = LopSang { d: &n4, w: w4, h: h4, x0: 0, y0: 0 };
        let mut mau: Vec<Mau> = diem.par_iter().filter_map(|p| {
            let (u, v) = cho(p)?;
            let (i, j) = (u.round() as i32, v.round() as i32);
            let m = lay_mau(&a, i, j, R)?;
            let (u4, v4) = ((u - 1.5) / 4.0, (v - 1.5) / 4.0);
            Some(Mau { p: *p, le: (u - i as f64, v - j as f64), d: m, d4: lay_mau(&a4, u4.round() as i32, v4.round() as i32, R4).unwrap_or_default(), le4: (u4 - u4.round(), v4 - v4.round()) })
        }).collect();
        if mau.len() > NHIEU_MAU {
            // giữ rải đều
            let n = mau.len();
            let mut i = 0;
            mau.retain(|_| {
                i += 1;
                (i * NHIEU_MAU) / n != ((i - 1) * NHIEU_MAU) / n
            });
        }
        BoMau { k: *k, mau }
    }

    /// Thêm mẫu của những giao điểm chưa có.
    pub fn them(&mut self, kia: BoMau) {
        let da: Vec<V3> = self.mau.iter().map(|m| m.p).collect();
        self.mau.extend(kia.mau.into_iter().filter(|m| !da.contains(&m.p)));
    }

    /// Có bao nhiêu mảng.
    pub fn so(&self) -> usize {
        self.mau.len()
    }

    /// Soát nhanh: tờ giấy còn nằm đúng ở `tt` không. Chỉ xem vài chục mảng, và chỉ dò quanh chỗ cũ ba pixel. Không chắc thì trả về false, lúc đó hãy `bam`.
    pub fn con_dung(&self, a: &LopSang, tt: &TuThe) -> bool {
        let tt = TuThe { k: self.k, ..*tt };
        let buoc = (self.mau.len() / 48).max(1);
        let kq: Vec<Option<(f64, f64)>> = self.mau.par_iter().step_by(buoc).filter_map(|m| {
            let (u, v, z) = tt.chieu3(&m.p);
            let le = (R + 5) as f64;
            (z > 0.0 && u > le && v > le && u < a.w as f64 - le && v < a.h as f64 - le).then(|| tim_mau(a, &m.d, u - m.le.0, v - m.le.1, R, 3).filter(|t| t.2 > 0.75).map(|t| (t.0 + m.le.0 - u, t.1 + m.le.1 - v)))
        }).collect();
        let mut d: Vec<(f64, f64)> = kq.iter().flatten().copied().collect();
        if d.len() < 16 || d.len() * 5 < 2 * kq.len() {
            return false;
        }
        let k = d.len() / 2;
        let x = d.select_nth_unstable_by(k, |a, b| a.0.total_cmp(&b.0)).1 .0;
        let y = d.select_nth_unstable_by(k, |a, b| a.1.total_cmp(&b.1)).1 .1;
        // cả đám cùng dời, hay mỗi mảng dời một kiểu (giấy xoay), đều là không còn đúng chỗ
        x.hypot(y) < 0.8 && d.iter().filter(|d| d.0.hypot(d.1) < 1.5).count() * 4 > 3 * d.len()
    }

    /// Bám từ chỗ đứng `doan` (lệch không quá chục pixel). ro(u, v): chỗ đó (toạ độ trọn khung) có đang nhìn rõ giấy trống không.
    pub fn bam(&self, a: &LopSang, doan: &TuThe, ro: impl Fn(f64, f64) -> bool + Sync) -> KetBam {
        match self.bam_mot(a, doan, &ro) {
            // dời nhiều thì có mảng chạy ra ngoài tầm dò: làm lại từ chỗ vừa tìm được, vừa đủ mảng hơn vừa để kiểm lại
            KetBam::Duoc(b) if b.doi > 2.0 => match self.bam_mot(a, &b.tt, &ro) {
                KetBam::Duoc(c) => KetBam::Duoc(Bam { doi: self.doi(doan, &c.tt), ..c }),
                k => k,
            },
            k => k,
        }
    }

    /// Tờ giấy trên ảnh dời bao nhiêu pixel khi camera đi từ a sang b (trung vị).
    pub fn doi(&self, a: &TuThe, b: &TuThe) -> f64 {
        let (a, b) = (TuThe { k: self.k, ..*a }, TuThe { k: self.k, ..*b });
        let mut e: Vec<f64> = self.mau.iter().map(|m| {
            let (p, q) = (a.chieu3(&m.p), b.chieu3(&m.p));
            (p.0 - q.0).hypot(p.1 - q.1)
        }).collect();
        let k = e.len() / 2;
        if e.is_empty() { 0.0 } else { *e.select_nth_unstable_by(k, f64::total_cmp).1 }
    }

    fn bam_mot(&self, a: &LopSang, doan: &TuThe, ro: &(impl Fn(f64, f64) -> bool + Sync)) -> KetBam {
        let doan = TuThe { k: self.k, ..*doan };
        let nua = R as f64;
        let thay: Vec<(&Mau, f64, f64)> = self.mau.iter().filter_map(|m| {
            let (u, v, z) = doan.chieu3(&m.p);
            let le = (R + DO + 1) as f64;
            let trong = u - a.x0 as f64 > le && v - a.y0 as f64 > le && u - (a.x0 as f64) < a.w as f64 - le && v - (a.y0 as f64) < a.h as f64 - le;
            (z > 0.0 && trong && [(0.0, 0.0), (-nua, -nua), (nua, -nua), (-nua, nua), (nua, nua)].iter().all(|d| ro(u + d.0, v + d.1))).then_some((m, u, v))
        }).collect();
        if thay.len() < 20 {
            return KetBam::Thieu;
        }
        let kq: Vec<Option<(V3, (f64, f64))>> = thay.par_iter().map(|(m, u, v)| {
            tim_mau(a, &m.d, u - m.le.0, v - m.le.1, R, DO).filter(|t| t.2 > 0.75).map(|t| (m.p, (t.0 + m.le.0, t.1 + m.le.1)))
        }).collect();
        self.chot(&doan, &kq, 1.0)
    }

    /// Từ các mảng tìm được, suy ra chỗ đứng của camera. c: lệch bao nhiêu pixel thì coi là khớp nhầm.
    fn chot(&self, doan: &TuThe, kq: &[Option<(V3, (f64, f64))>], c: f64) -> KetBam {
        let ds: Vec<_> = kq.iter().flatten().copied().collect();
        if ds.len() < 16 || ds.len() * 5 < kq.len() {
            return KetBam::Truot;
        }
        let Some((tt, e)) = dat_camera(doan, &ds, c) else { return KetBam::Truot };
        let tot: Vec<usize> = (0..ds.len()).filter(|&i| e[i] < 2.0 * c).collect();
        if tot.len() < 16 || tot.len() * 5 < kq.len() {
            return KetBam::Truot;
        }
        if !du_rong(&tot.iter().map(|&i| ds[i].0).collect::<Vec<_>>()) {
            return KetBam::Thieu;
        }
        let giua = |mut v: Vec<f64>| {
            let k = v.len() / 2;
            *v.select_nth_unstable_by(k, f64::total_cmp).1
        };
        let doi = giua(tot.iter().map(|&i| {
            let (a, b) = (tt.chieu3(&ds[i].0), doan.chieu3(&ds[i].0));
            (a.0 - b.0).hypot(a.1 - b.1)
        }).collect());
        KetBam::Duoc(Bam { tt, sai: giua(tot.iter().map(|&i| e[i]).collect()), khop: tot.len(), xet: kq.len(), doi })
    }

    /// Tìm lại tờ giấy khi camera có thể đã lệch tới khoảng 45 pixel so với `doan`.
    pub fn tim(&self, a: &LopSang, doan: &TuThe, ro: impl Fn(f64, f64) -> bool + Sync) -> KetBam {
        // lệch ít thì bám thẳng
        match self.bam(a, doan, &ro) {
            KetBam::Duoc(b) if b.khop * 2 > b.xet && b.sai < 0.6 => return KetBam::Duoc(b),
            // bị che gần hết thì tìm xa hơn cũng không thêm được gì
            KetBam::Thieu => return KetBam::Thieu,
            _ => {}
        }
        let doan = TuThe { k: self.k, ..*doan };
        let (n4, w4, h4) = nho4(a);
        let a4 = LopSang { d: &n4, w: w4, h: h4, x0: 0, y0: 0 };
        let ve4 = |u: f64, v: f64| ((u - a.x0 as f64 - 1.5) / 4.0, (v - a.y0 as f64 - 1.5) / 4.0);
        let ds: Vec<(V3, (f64, f64), (f64, f64))> = self.mau.par_iter().filter(|m| !m.d4.is_empty()).filter_map(|m| {
            let (u, v, z) = doan.chieu3(&m.p);
            if !ro(u, v) {
                return None;
            }
            let (u4, v4) = ve4(u, v);
            let t = tim_mau(&a4, &m.d4, u4 - m.le4.0, v4 - m.le4.1, R4, DO4).filter(|t| z > 0.0 && t.2 > 0.6)?;
            let (x, y) = (4.0 * (t.0 + m.le4.0) + 1.5 + a.x0 as f64, 4.0 * (t.1 + m.le4.1) + 1.5 + a.y0 as f64);
            Some((m.p, (x, y), (x - u, y - v)))
        }).collect();
        if ds.len() < 16 {
            return KetBam::Truot;
        }
        // ô lưới lặp đi lặp lại nên nhiều mảng khớp nhầm sang ô bên cạnh, nhưng ô xa ô gần to nhỏ khác nhau nên mỗi mảng nhầm một kiểu. Độ dời nào được nhiều
        // mảng đồng ý nhất mới là thật
        let gan = |i: usize| ds.iter().filter(|d| (d.2 .0 - ds[i].2 .0).hypot(d.2 .1 - ds[i].2 .1) < 9.0).count();
        let i = (0..ds.len()).max_by_key(|&i| gan(i)).unwrap();
        let chon: Vec<Option<(V3, (f64, f64))>> = ds.iter().filter(|d| (d.2 .0 - ds[i].2 .0).hypot(d.2 .1 - ds[i].2 .1) < 14.0).map(|d| Some((d.0, d.1))).collect();
        if chon.len() * 4 < ds.len() {
            return KetBam::Truot;
        }
        match self.chot(&doan, &chon, 3.0) {
            KetBam::Duoc(b) => match self.bam(a, &b.tt, &ro) {
                KetBam::Duoc(b) if b.sai < 0.6 => KetBam::Duoc(Bam { doi: self.doi(&doan, &b.tt), ..b }),
                KetBam::Duoc(_) => KetBam::Truot,
                k => k,
            },
            k => k,
        }
    }
}

/// Phần ảnh gốc mà camera thật sự đưa ra: x0, y0, x1, y1. Đặt một lần lúc mở chương trình.
pub static KHUNG_THAT: std::sync::OnceLock<[f64; 4]> = std::sync::OnceLock::new();

/// Pixel (u, v) của ảnh đã khử méo có lấy được từ ảnh gốc không (cách mép ít nhất `le` pixel).
pub fn hop_le(k: &M3, d: &Meo, u: f64, v: f64, le: f64) -> bool {
    // ở quá xa khung hình thì công thức méo gập ngược vào trong, trông như có hình
    if !(u >= -0.5 && v >= -0.5 && u <= RONG as f64 - 0.5 && v <= CAO as f64 - 0.5) {
        return false;
    }
    let (x, y) = lam_meo(k, d, u, v);
    let k = KHUNG_THAT.get().copied().unwrap_or([0.0, 0.0, RONG as f64, CAO as f64]);
    x >= k[0] + le && y >= k[1] + le && x <= k[2] - 1.0 - le && y <= k[3] - 1.0 - le
}

/// Hai camera cùng nhìn một tờ giấy.
pub struct HaiCam {
    pub ngay: String,
    /// Camera chính (theo dõi) đứng đầu
    pub cam: Vec<CamGiay>,
}

impl HaiCam {
    /// dl: thư mục `du_lieu`. Ảnh giấy trống nằm ở `rieng/nen_giay_cam<số>.png`.
    pub fn doc(dl: &Path) -> Result<HaiCam, String> {
        let t = dl.join("hai_cam.json");
        let j: serde_json::Value = serde_json::from_slice(&std::fs::read(&t).map_err(|e| format!("{}: {e}", t.display()))?).map_err(|e| format!("{}: {e}", t.display()))?;
        let hong = |s: &str| format!("{}: thiếu hoặc sai \"{s}\"", t.display());
        let so = |v: &serde_json::Value| -> Option<Vec<f64>> { v.as_array()?.iter().flat_map(|v| v.as_array().map_or_else(|| vec![v.as_f64()], |a| a.iter().map(|v| v.as_f64()).collect())).collect() };
        let co = (j["cot"].as_i64().ok_or_else(|| hong("cot"))? as i32, j["hang"].as_i64().ok_or_else(|| hong("hang"))? as i32);
        let diem: Vec<V3> = so(&j["diem"]).filter(|v| v.len() % 3 == 0 && v.len() >= 60).ok_or_else(|| hong("diem"))?.chunks_exact(3).map(|p| [p[0], p[1], p[2]]).collect();
        let chinh = j["chinh"].as_i64().unwrap_or(1) as i32;
        CHUAN.store(j["kieu"].as_str() == Some("chuan"), std::sync::atomic::Ordering::Relaxed);
        let mut cam = vec![];
        for (ten, c) in j["cam"].as_object().ok_or_else(|| hong("cam"))? {
            let s: i32 = ten.parse().map_err(|_| hong("cam"))?;
            let m = |k: &str, n: usize| so(&c[k]).filter(|v| v.len() == n).ok_or_else(|| hong(k));
            let (k, r): (M3, M3) = (m("K", 9)?.try_into().unwrap(), m("R", 9)?.try_into().unwrap());
            let (t, d): (V3, Meo) = (m("t", 3)?.try_into().unwrap(), m("D", 5)?.try_into().unwrap());
            let nen = dl.join(format!("rieng/nen_giay_cam{s}.png"));
            // lưới chỉ để cho có: `CamGiay::moi` đặt lại theo chỗ đứng của camera
            let a = GoTrong::doc(&nen, Some(Luoi { h: k, cot: co.0, hang: co.1 }), &k)?.anh;
            if (a.w, a.h) != (RONG, CAO) {
                return Err(format!("{}: ảnh phải là {RONG} x {CAO}", nen.display()));
            }
            cam.push(CamGiay::moi(s, TuThe { k, r, t }, d, a, co, &diem));
        }
        cam.sort_by_key(|c| (c.so != chinh, c.so));
        if cam.is_empty() {
            return Err(hong("cam"));
        }
        Ok(HaiCam { ngay: j["ngay"].as_str().unwrap_or("").into(), cam })
    }
}

#[cfg(test)]
pub(crate) mod thu {
    use super::*;
    use crate::hinh_hoc::nghich_dao;

    /// Camera gần giống máy thật: cao 13,5 ô, đứng sau tờ giấy 6,7 ô, nhìn xuống 40 độ.
    pub(crate) fn camera_giay() -> TuThe {
        let k = [1220.0, 0.0, 800.0, 0.0, 1220.0, 610.0, 0.0, 0.0, 1.0];
        let r = [0.99575, -0.08408, -0.03761, -0.08311, -0.64415, -0.76037, 0.03971, 0.76026, -0.6484];
        let c = [4.9, -6.65, 13.6];
        let q = crate::hinh_hoc::nhan_v(&r, &c);
        // làm tròn các số ở trên khiến r hơi lệch trực giao: đi vòng qua H cho chuẩn
        TuThe::tu_h(&TuThe { k, r, t: [-q[0], -q[1], -q[2]] }.h_tai(0.0), &k)
    }

    /// Lưới kẻ tay: mỗi đường lệch một chút, đậm nhạt khác nhau.
    fn ve(tt: &TuThe, sang: f64) -> AnhYuv {
        let hi = nghich_dao(&tt.h_tai(0.0));
        let ngau = |k: i64| ((k as u64).wrapping_mul(0x9E3779B97F4A7C15) >> 40) as f64 / (1u64 << 24) as f64 - 0.5;
        let ke = |x: f64, y: f64, lech: i64| {
            let i = x.round();
            let d = (x - i - 0.16 * ngau(i as i64 + lech) - 0.004 * ngau(i as i64 + lech + 50) * (y - 13.0)).abs();
            (1.0 - (d / 0.045).min(1.0)) * (45.0 + 40.0 * ngau(i as i64 + lech + 90))
        };
        let mut n = 77u32;
        let y = (0..RONG * CAO).map(|k| {
            let (x, y) = chieu(&hi, (k % RONG) as f64, (k / RONG) as f64);
            n ^= n << 13;
            n ^= n >> 17;
            n ^= n << 5;
            let nhieu = (n % 5) as f64 - 2.0;
            let v = if (-1.0..20.0).contains(&x) && (-1.3..28.5).contains(&y) { 150.0 - ke(x, y, 0).max(ke(y, x, 400)) } else { 95.0 + 12.0 * (x * 0.9).sin() * (y * 0.7).cos() };
            (v * sang + nhieu).clamp(16.0, 235.0) as u8
        }).collect();
        AnhYuv { w: RONG, h: CAO, y, uv: vec![128; RONG * CAO / 2] }
    }

    fn diem() -> Vec<V3> {
        (0..28).flat_map(|y| (0..20).map(move |x| [x as f64, y as f64, 0.0])).collect()
    }

    fn lech(a: &TuThe, b: &TuThe) -> f64 {
        [(2.0, 2.0), (17.0, 8.0), (2.0, 26.0), (17.0, 26.0)].iter().map(|&(x, y)| {
            let (p, q) = (a.chieu3(&[x, y, 3.0]), b.chieu3(&[x, y, 3.0]));
            (p.0 - q.0).hypot(p.1 - q.1)
        }).fold(0.0, f64::max)
    }

    #[test]
    fn camera_nga_di_van_bam_duoc() {
        let tt = camera_giay();
        let c = CamGiay::moi(1, tt, [0.0; 5], ve(&tt, 1.0), (19, 27), &diem());
        assert!(c.mau.so() > 100, "{}", c.mau.so());
        // giá bìa ngả 0,6 độ và phòng tối đi: 6 pixel
        let t = [tt.t[0] + 0.01, tt.t[1] - 0.05, tt.t[2] + 0.08];
        let moi = TuThe { r: nhan(&xoay([0.0085, 0.002, -0.001]), &tt.r), t, ..tt };
        let a = ve(&moi, 0.8);
        let KetBam::Duoc(b) = c.bam(&LopSang::cua(&a, 0, 0), &tt, |_, _| true) else { panic!("phải bám được") };
        assert!(b.sai < 0.15 && b.khop * 10 > b.xet * 9 && lech(&b.tt, &moi) < 0.12, "{b:?} lệch {}", lech(&b.tt, &moi));
        assert!((3.0..16.0).contains(&b.doi), "{}", b.doi);
        // cắt ảnh ra một phần thì vẫn ra đúng chỗ đó
        let (x0, y0, w, h) = (100, 60, 1400, 1100);
        let p = AnhYuv { w, h, y: (0..h).flat_map(|j| a.y[(y0 + j) * RONG + x0..][..w].iter().copied()).collect(), uv: vec![] };
        let KetBam::Duoc(b) = c.bam(&LopSang::cua(&p, x0, y0), &moi, |_, _| true) else { panic!() };
        assert!(b.doi < 0.1 && lech(&b.tt, &moi) < 0.12, "{b:?}");
        // vật che nửa tờ giấy: chỉ nhìn phần còn lại
        let mut q = a.clone();
        (0..q.y.len()).filter(|k| k % RONG > 900).for_each(|k| q.y[k] = 60);
        let KetBam::Duoc(b) = c.tim(&LopSang::cua(&q, 0, 0), &tt, |u, _| u < 890.0) else { panic!() };
        assert!(lech(&b.tt, &moi) < 1.0, "{b:?} lệch {}", lech(&b.tt, &moi));
        // chỉ còn hở một dải hẹp thì không đủ để suy ra thế của cả tờ giấy
        assert!(matches!(c.tim(&LopSang::cua(&q, 0, 0), &tt, |u, _| u < 600.0), KetBam::Thieu));
    }

    #[test]
    fn camera_lech_xa_thi_tim_lai() {
        let tt = camera_giay();
        let c = CamGiay::moi(1, tt, [0.0; 5], ve(&tt, 1.0), (19, 27), &diem());
        // camera ngả tại chỗ 1,6 độ: hơn 30 pixel, quá nửa ô lưới ở phía xa
        let q = xoay([0.022, -0.016, 0.004]);
        let moi = TuThe { r: nhan(&q, &tt.r), t: crate::hinh_hoc::nhan_v(&q, &tt.t), ..tt };
        let a = ve(&moi, 1.0);
        let KetBam::Duoc(b) = c.tim(&LopSang::cua(&a, 0, 0), &tt, |_, _| true) else { panic!("phải tìm lại được") };
        assert!(b.doi > 28.0 && lech(&b.tt, &moi) < 0.15, "{b:?} lệch {}", lech(&b.tt, &moi));
        // không có tờ giấy nào thì không được nhận bừa
        let trong = AnhYuv { w: RONG, h: CAO, y: (0..RONG * CAO).map(|k| (100.0 + 30.0 * ((k % RONG) as f64 * 0.05).sin() * ((k / RONG) as f64 * 0.04).cos()) as u8).collect(), uv: vec![] };
        assert!(!matches!(c.tim(&LopSang::cua(&trong, 0, 0), &tt, |_, _| true), KetBam::Duoc(_)));
    }

    #[test]
    fn mep_anh_khu_meo() {
        let k = [1220.0, 0.0, 795.0, 0.0, 1220.0, 609.0, 0.0, 0.0, 1.0];
        let d = [0.0567, -0.081, 0.0006, -0.0038, 0.0];
        assert!(hop_le(&k, &d, 800.0, 600.0, 2.0) && !hop_le(&k, &d, 1.0, 600.0, 2.0));
    }
}
