//! Tách vật khỏi mặt gỗ: so ảnh lúc này với ảnh mặt gỗ trống, rồi kéo đường viền về đúng mép vật.
//!
//! Bóng đổ chỉ làm gỗ tối đi (giảm Y), còn U, V thì camera giữ gần như nguyên: đo trên ảnh thật, gỗ sáng 136 xuống 64 mà U, V chỉ xê dịch
//! 1 đến 3 nấc. Nên U, V lệch khỏi gỗ là vật, chỉ tối đi thôi thì là bóng. Đường kẻ phải còn đúng chỗ: mất đường kẻ là có vật che, kể cả
//! vật cùng màu gỗ.
use crate::anh::{co, danh_so, dao, dong, mo, mo_hop, no, vien, Vung};
use rayon::prelude::*;

/// Ảnh Y đủ nét, U V xen kẽ một nửa độ phân giải (như NV12), đã khử méo và cắt quanh tấm gỗ.
#[derive(Clone, Debug, Default)]
pub struct AnhYuv {
    pub w: usize,
    pub h: usize,
    pub y: Vec<u8>,
    pub uv: Vec<u8>,
}

#[derive(Clone, Copy, Debug)]
pub struct Nguong {
    /// Lệch màu, tính theo độ đậm của màu gỗ. Trắng, đen, xám lệch khoảng 1.
    pub mau: f32,
    /// Đỏ hơn gỗ chừng này là da tay hoặc vật đỏ, gỗ không bao giờ tới mức đó
    pub do_: f32,
    pub sang: f32,
    pub toi: f32,
    /// Sai nét (đường kẻ, vân gỗ) so với ảnh mặt gỗ, theo phần trăm độ sáng
    pub net: f32,
}

impl Default for Nguong {
    fn default() -> Self {
        Nguong { mau: 0.55, do_: 0.28, sang: 1.35, toi: 0.42, net: 0.16 }
    }
}

/// Một vật tìm được.
#[derive(Clone, Debug)]
pub struct Manh {
    /// Đường viền ngoài rồi các lỗ, toạ độ pixel của ảnh đủ nét
    pub vien: Vec<Vec<(f64, f64)>>,
    pub khung: Vung,
    /// Chạm mép vùng gỗ
    pub cham_mep: bool,
    /// Phần diện tích giống màu da tay
    pub da: f32,
}

/// Các lớp đặc trưng ở nửa độ phân giải.
pub struct DacTrung {
    pub w: usize,
    pub h: usize,
    pub mau: Vec<f32>,
    pub do_: Vec<f32>,
    pub sang: Vec<f32>,
    pub net: Vec<f32>,
    /// Cả tấm gỗ lệch màu bao nhiêu so với ảnh chuẩn
    pub lech_uv: (f32, f32),
}

fn nua(y: &[u8], w: usize, h: usize) -> Vec<f32> {
    let (hw, hh) = (w / 2, h / 2);
    let mut r = vec![0f32; hw * hh];
    r.par_chunks_mut(hw).enumerate().for_each(|(j, o)| {
        let (a, b) = (&y[2 * j * w..][..w], &y[(2 * j + 1) * w..][..w]);
        for (i, o) in o.iter_mut().enumerate() {
            *o = (a[2 * i] as f32 + a[2 * i + 1] as f32 + b[2 * i] as f32 + b[2 * i + 1] as f32) * 0.25 - 16.0;
        }
    });
    r
}

fn giua(v: impl Iterator<Item = f32>, a: f32, b: f32) -> f32 {
    let mut dem = [0u32; 512];
    let k = 512.0 / (b - a);
    let mut n = 0;
    for x in v {
        dem[((x - a) * k).clamp(0.0, 511.0) as usize] += 1;
        n += 1;
    }
    let mut s = 0;
    for (i, d) in dem.iter().enumerate() {
        s += d;
        if 2 * s >= n {
            return a + (i as f32 + 0.5) / k;
        }
    }
    0.0
}

/// Ảnh mặt gỗ trống, đã đưa về đúng góc nhìn lúc này, và vùng được phép tìm vật.
pub struct Chuan {
    pub anh: AnhYuv,
    /// 1: mặt gỗ (nửa độ phân giải)
    pub vung: Vec<u8>,
    y: Vec<f32>,
    ym: Vec<f32>,
    u: Vec<f32>,
    v: Vec<f32>,
    /// Độ dốc sáng của ảnh chuẩn: chỗ có đường kẻ thì lệch nửa pixel cũng đã sai nhiều
    doc: Vec<f32>,
    dam: f32,
}

impl Chuan {
    pub fn moi(anh: AnhYuv, vung: Vec<u8>) -> Chuan {
        let (w, h) = (anh.w / 2, anh.h / 2);
        let y = nua(&anh.y, anh.w, anh.h);
        let mut ym = vec![];
        mo_hop(&y, w, h, 1, &mut ym);
        let (u, v) = mau_uv(&anh.uv, w, h);
        let mut doc = vec![0f32; w * h];
        for j in 1..h - 1 {
            for i in 1..w - 1 {
                let k = j * w + i;
                doc[k] = (y[k + 1] - y[k - 1]).abs().max((y[k + w] - y[k - w]).abs()) * 0.5;
            }
        }
        let trong = || (0..w * h).filter(|&k| vung[k] > 0);
        let dam = giua(trong().map(|k| u[k].hypot(v[k])), 0.0, 64.0).max(4.0);
        Chuan { anh, vung, y, ym, u, v, doc, dam }
    }
}

/// U, V quanh số 0, đã làm mờ nhẹ.
fn mau_uv(uv: &[u8], w: usize, h: usize) -> (Vec<f32>, Vec<f32>) {
    let mut kq = [0, 1].map(|c| {
        let a: Vec<f32> = (0..w * h).map(|k| uv[2 * k + c] as f32 - 128.0).collect();
        let mut m = vec![];
        mo_hop(&a, w, h, 1, &mut m);
        m
    });
    (std::mem::take(&mut kq[0]), std::mem::take(&mut kq[1]))
}

/// Màu lệch khỏi gỗ bao nhiêu (tính theo độ đậm của màu gỗ). (a, b): U, V lúc này trừ U, V của gỗ; (gu, gv): U, V của gỗ; r: sáng bằng
/// mấy phần gỗ. Trong bóng, camera làm màu gỗ đậm thêm tới 15% khi còn nửa sáng: phần đậm thêm cùng hướng màu đó không tính là lệch.
#[inline]
fn lech_mau(a: f32, b: f32, gu: f32, gv: f32, r: f32, dam: f32) -> f32 {
    let l = gu.hypot(gv).max(4.0);
    let (p, q) = ((a * gu + b * gv) / l, (a * gv - b * gu) / l);
    let p = if p > 0.0 { (p - 0.6 * (1.0 - r).max(0.0) * dam).max(0.0) } else { p };
    p.hypot(q) / dam
}

pub fn dac_trung(a: &AnhYuv, c: &Chuan) -> DacTrung {
    let (w, h) = (a.w / 2, a.h / 2);
    let y = nua(&a.y, a.w, a.h);
    let mut ym = vec![];
    mo_hop(&y, w, h, 1, &mut ym);
    let (mut u, mut v) = mau_uv(&a.uv, w, h);
    let trong = || (0..w * h).step_by(3).filter(|&k| c.vung[k] > 0);
    // đèn đổi màu, đổi sáng làm cả tấm gỗ lệch đi một lượng như nhau
    let (du, dv) = (giua(trong().map(|k| u[k] - c.u[k]), -32.0, 32.0), giua(trong().map(|k| v[k] - c.v[k]), -32.0, 32.0));
    let mut sang: Vec<f32> = ym.iter().zip(&c.ym).map(|(a, b)| a.max(0.0) / b.max(6.0)).collect();
    // độ sáng chung quanh từng chỗ: trung bình rộng, chỉ tính những điểm còn giống gỗ
    let g0 = giua(trong().map(|k| sang[k]), 0.0, 4.0).max(0.05);
    let (r, k0) = (40, 1.0 / c.dam);
    let mut tr = vec![0f32; w * h];
    let mut gt = vec![0f32; w * h];
    for k in 0..w * h {
        let q = sang[k] / g0;
        if c.vung[k] > 0 && (0.7..1.25).contains(&q) && ((u[k] - c.u[k] - du).hypot(v[k] - c.v[k] - dv)) * k0 < 0.3 {
            tr[k] = 1.0;
            gt[k] = sang[k];
        }
    }
    let (mut tm, mut gm) = (vec![], vec![]);
    mo_hop(&tr, w, h, r, &mut tm);
    mo_hop(&gt, w, h, r, &mut gm);
    let mut net = vec![0f32; w * h];
    {
        let mut ganh = vec![];
        mo_hop(&ym, w, h, 3, &mut ganh);
        let mut gb = vec![];
        mo_hop(&c.ym, w, h, 3, &mut gb);
        net.par_chunks_mut(w).enumerate().for_each(|(j, o)| {
            for (i, o) in o.iter_mut().enumerate() {
                let k = j * w + i;
                let g = ganh[k].max(1.0) / gb[k].max(6.0);
                let e = y[k] - g * c.y[k];
                let du = e.abs() - g * 0.55 * c.doc[k] - 2.0;
                // sát chân vật bóng đậm nhạt rất gấp nên cũng lệch nét. Ở chỗ đang tối đi thì chỉ tin khi mất một đường kẻ
                let ke = c.y[k] < 0.86 * gb[k] && e > 0.0;
                let toi = ym[k] < 0.92 * g0 * c.ym[k];
                *o = if toi && !ke { 0.0 } else { du.max(0.0) / (g * gb[k]).max(12.0) };
            }
        });
    }
    let mut nm = vec![];
    mo_hop(&net, w, h, 1, &mut nm);
    for k in 0..w * h {
        let g = if tm[k] > 0.02 { gm[k] / tm[k] } else { g0 };
        sang[k] /= g;
        let (a, b) = (u[k] - c.u[k] - du, v[k] - c.v[k] - dv);
        u[k] = lech_mau(a, b, c.u[k], c.v[k], sang[k], c.dam);
        v[k] = b * k0;
    }
    DacTrung { w, h, mau: u, do_: v, sang, net: nm, lech_uv: (du, dv) }
}

/// Mặt nạ thô ở nửa độ phân giải: (vật, chắc chắn là vật).
///
/// Vật cao từ khoảng 4 ô trở lên thò khỏi mép xa của tấm gỗ, mà ở đó không có mặt gỗ để so. `cao` nhận mặt nạ tìm được trong vùng gỗ, trả về
/// độ cao của từng điểm theo mạng đo độ sâu (âm: thứ đó không đứng trên tấm gỗ); nhờ vậy nối tiếp được phần thò ra ngoài.
pub fn tho(d: &DacTrung, c: &Chuan, n: &Nguong, cao: impl FnOnce(&[u8]) -> Option<Vec<f32>>) -> (Vec<u8>, Vec<u8>) {
    let (w, h) = (d.w, d.h);
    let mut chac = vec![0u8; w * h];
    let mut hoi = vec![0u8; w * h];
    for k in 0..w * h {
        if c.vung[k] == 0 {
            continue;
        }
        let (m, r, s, t) = (d.mau[k], d.do_[k], d.sang[k], d.net[k]);
        chac[k] = (m > n.mau || r > n.do_ || s > n.sang || s < n.toi || t > n.net) as u8;
        // quanh chỗ chắc chắn thì hạ ngưỡng. Vừa tối đi vừa chỉ hơi lệch màu là bóng, không lấy
        hoi[k] = (m > 0.36 || (m > 0.2 && s > 0.87) || r > 0.17 || s > 1.14 || s < 0.5 || t > 0.6 * n.net) as u8;
    }
    let chac = mo(&chac, w, h, 1);
    let quanh = no(&chac, w, h, 12, 10);
    let mut m: Vec<u8> = chac.iter().zip(&quanh).zip(&hoi).map(|((a, b), c)| a | (b & c)).collect();
    m = dong(&m, w, h, 2, 2);
    let mut vung = c.vung.clone();
    if let Some(z) = cao(&m) {
        for k in 0..w * h {
            if vung[k] == 0 && z[k] > CAO_NGOAI {
                m[k] = 1;
                vung[k] = 1;
            }
        }
    }
    m = mo(&m, w, h, 1);
    // chỉ giữ vùng có đủ điểm chắc chắn
    let (nh, vg) = danh_so(&m, w, h, true);
    let mut dem = vec![0u32; vg.len() + 1];
    nh.iter().zip(&chac).for_each(|(s, c)| dem[*s as usize] += *c as u32);
    m.iter_mut().zip(&nh).for_each(|(m, s)| *m = (*s > 0 && dem[*s as usize] >= 5) as u8);
    // lấp lỗ nhỏ: lỗ to mới là lỗ thật (cuộn băng dính)
    let (nh, vg) = danh_so(&dao(&m), w, h, false);
    m.iter_mut().zip(&nh).for_each(|(m, s)| {
        if *s > 0 && vg[*s as usize - 1].n < 40 {
            *m = 1;
        }
    });
    (m.iter().zip(&vung).map(|(a, b)| a & b).collect(), chac)
}

/// Ngoài vùng gỗ: cao hơn mặt gỗ chừng này (ô) mới tính là phần thò ra của vật.
const CAO_NGOAI: f32 = 0.4;

/// Đọc mặt nạ nửa độ phân giải tại pixel (u, v) của ảnh đủ nét.
#[inline]
pub fn tai_nua(m: &[u8], w: usize, h: usize, u: f64, v: f64) -> bool {
    let (i, j) = ((u * 0.5 + 0.25) as isize, (v * 0.5 + 0.25) as isize);
    i >= 0 && j >= 0 && i < w as isize && j < h as isize && m[j as usize * w + i as usize] > 0
}

/// Đọc ảnh u8 tại toạ độ lẻ.
#[inline]
fn doc(a: &[u8], w: usize, h: usize, x: f32, y: f32, buoc: usize, lop: usize) -> f32 {
    let (x, y) = (x.clamp(0.0, w as f32 - 1.001), y.clamp(0.0, h as f32 - 1.001));
    let (i, j) = (x as usize, y as usize);
    let (p, q) = (x - i as f32, y - j as f32);
    let f = |i: usize, j: usize| a[(j * w + i) * buoc + lop] as f32;
    (f(i, j) * (1.0 - p) + f(i + 1, j) * p) * (1.0 - q) + (f(i, j + 1) * (1.0 - p) + f(i + 1, j + 1) * p) * q
}

/// Kéo đường viền thô về đúng mép vật. Dọc mỗi pháp tuyến, chọn chỗ ảnh đổi mạnh nhất mà ảnh mặt gỗ không giải thích được, sao cho phía trong
/// toàn điểm giống vật, phía ngoài toàn điểm giống gỗ hay bóng; các điểm kề nhau không được nhảy khác nhau quá. Lời giải tốt nhất cho cả
/// vòng tìm bằng quy hoạch động. m: mặt nạ thô; ngoài vùng gỗ không có ảnh chuẩn để so nên chỉ dựa vào nó và chỗ ảnh đổi mạnh.
pub fn keo_mep(a: &AnhYuv, c: &Chuan, lech_uv: (f32, f32), m: &[u8], vien: &[(f64, f64)], lo: bool) -> Vec<(f64, f64)> {
    // chia đều đường viền, cách nhau khoảng 1,5 pixel
    let n0 = vien.len();
    let mut dai = vec![0.0; n0 + 1];
    for i in 0..n0 {
        let (p, q) = (vien[i], vien[(i + 1) % n0]);
        dai[i + 1] = dai[i] + (q.0 - p.0).hypot(q.1 - p.1);
    }
    let n = ((dai[n0] / 1.5) as usize).clamp(12, 1200);
    let mut p: Vec<(f64, f64)> = Vec::with_capacity(n);
    let mut k = 0;
    for i in 0..n {
        let s = dai[n0] * i as f64 / n as f64;
        while dai[k + 1] < s {
            k += 1;
        }
        let t = (s - dai[k]) / (dai[k + 1] - dai[k]).max(1e-9);
        let (a, b) = (vien[k], vien[(k + 1) % n0]);
        p.push((a.0 + t * (b.0 - a.0), a.1 + t * (b.1 - a.1)));
    }
    // làm trơn bậc thang của lưới pixel
    let r = (n / 24).clamp(1, 2);
    let tron = |p: &[(f64, f64)], r: usize| -> Vec<(f64, f64)> {
        (0..n).map(|i| {
            let (mut x, mut y, mut t) = (0.0, 0.0, 0.0);
            for k in 0..=2 * r {
                let w = (r + 1 - k.abs_diff(r)) as f64;
                let q = p[(i + n + k - r) % n];
                x += w * q.0;
                y += w * q.1;
                t += w;
            }
            (x / t, y / t)
        }).collect()
    };
    let p = tron(&p, r);
    // pháp tuyến hướng ra ngoài vật
    let dt: f64 = (0..n).map(|i| p[i].0 * p[(i + 1) % n].1 - p[(i + 1) % n].0 * p[i].1).sum();
    let dau = if (dt > 0.0) != lo { 1.0 } else { -1.0 };
    const R: usize = 13; // số chỗ đứng thử mỗi bên
    const B: f32 = 0.5; // cách nhau nửa pixel
    const M: usize = 2 * R + 1;
    let (hw, hh) = (a.w / 2, a.h / 2);
    let mut ngoai = vec![false; n];
    let (e, mut giong): (Vec<[f32; M]>, Vec<[f32; M]>) = ngoai.iter_mut().enumerate()
        .map(|(i, ngoai)| {
            let (a0, b0) = (p[(i + n - 2) % n], p[(i + 2) % n]);
            let l = (b0.0 - a0.0).hypot(b0.1 - a0.1).max(1e-6);
            let (nx, ny) = ((dau * (b0.1 - a0.1) / l) as f32, (-dau * (b0.0 - a0.0) / l) as f32);
            let (px, py) = (p[i].0 as f32, p[i].1 as f32);
            // lát cắt: ảnh lúc này và ảnh mặt gỗ, thò thêm mỗi bên 2 nấc để lấy đạo hàm
            let mut f = [[0f32; 3]; M + 4];
            let mut g = [[0f32; 3]; M + 4];
            // 0: trong vùng gỗ; 1, -1: ngoài vùng gỗ, mặt nạ thô bảo là vật hay không
            let mut ng = [0f32; M + 4];
            for k in 0..M + 4 {
                let t = (k as f32 - (R + 2) as f32) * B;
                let (x, y) = (px + t * nx, py + t * ny);
                let (hx, hy) = (x * 0.5 - 0.25, y * 0.5 - 0.25);
                f[k] = [doc(&a.y, a.w, a.h, x, y, 1, 0) - 16.0, doc(&a.uv, a.w / 2, a.h / 2, hx, hy, 2, 0) - 128.0, doc(&a.uv, a.w / 2, a.h / 2, hx, hy, 2, 1) - 128.0];
                let b = &c.anh;
                g[k] = [doc(&b.y, b.w, b.h, x, y, 1, 0) - 16.0, doc(&b.uv, b.w / 2, b.h / 2, hx, hy, 2, 0) - 128.0, doc(&b.uv, b.w / 2, b.h / 2, hx, hy, 2, 1) - 128.0];
                let q = (hy.round().clamp(0.0, hh as f32 - 1.0) as usize) * hw + hx.round().clamp(0.0, hw as f32 - 1.0) as usize;
                if c.vung[q] == 0 {
                    ng[k] = if m[q] > 0 { 1.0 } else { -1.0 };
                }
            }
            *ngoai = ng[R + 2] != 0.0;
            // độ sáng của gỗ ngay phía ngoài
            let s = f[M..M + 4].iter().map(|v| v[0]).sum::<f32>() / g[M..M + 4].iter().map(|v| v[0]).sum::<f32>().max(8.0);
            let s = if ng[M] != 0.0 { 1.0 } else { s.clamp(0.25, 2.0) };
            let doi = std::array::from_fn(|k| {
                let sg = if ng[k] != 0.0 || ng[k + 4] != 0.0 { 0.0 } else { s };
                let d = |c: usize, h: f32| ((f[k + 4][c] - f[k][c]) - sg * (g[k + 4][c] - g[k][c])).abs() * h;
                (d(0, 1.0) + d(1, 2.0) + d(2, 2.0)).min(90.0)
            });
            // giống vật (+1) hay giống gỗ, bóng (-1): lệch màu, hoặc sáng hơn gỗ ngay bên ngoài (bóng thì không thể sáng hơn)
            let gv = std::array::from_fn(|k| {
                if ng[k + 2] != 0.0 {
                    return 0.5 * ng[k + 2];
                }
                let (f, g) = (&f[k + 2], &g[k + 2]);
                let r = f[0].max(1.0) / (s * g[0]).max(8.0);
                let m = lech_mau(f[1] - g[1] - lech_uv.0, f[2] - g[2] - lech_uv.1, g[1], g[2], r, c.dam);
                let v = ((m - 0.26) / 0.12).max((r - 1.14) / 0.08).max((0.36 - r) / 0.08);
                v.clamp(-1.0, 1.0)
            });
            (doi, gv)
        })
        .unzip();
    // cộng dồn phần giống vật ở phía trong trừ phía ngoài
    for g in giong.iter_mut() {
        let tong: f32 = g.iter().sum();
        let mut s = 0.0;
        for v in g.iter_mut() {
            s += *v;
            *v = 2.0 * s - tong - *v;
        }
    }
    // phần thưởng: độ đổi (đã chia cho mức mạnh nhất quanh đó) cộng bằng chứng vùng, trừ tiền xa chỗ thô
    let manh: Vec<f32> = e.iter().map(|v| v.iter().copied().fold(0.0, f32::max)).collect();
    let mut diem = vec![[0f32; M]; n];
    for i in 0..n {
        let m = (0..9).map(|k| manh[(i + n + k - 4) % n]).fold(12.0, f32::max);
        for k in 0..M {
            let x = (k as f32 - R as f32) * B;
            diem[i][k] = e[i][k] / m + 0.05 * giong[i][k] - if ngoai[i] { 0.015 } else { 0.004 } * x * x;
        }
    }
    // quy hoạch động trên vòng kín: chạy hai vòng rồi lấy vòng sau
    let phat = [0.0f32, 0.10, 0.45];
    let mut tot = diem[0];
    let mut vet: Vec<[u8; M]> = Vec::with_capacity(2 * n);
    vet.push([0; M]);
    for i in 1..2 * n {
        let mut moi = [0f32; M];
        let mut v = [0u8; M];
        for k in 0..M {
            let mut b = (f32::MIN, 0);
            for q in k.saturating_sub(2)..(k + 3).min(M) {
                let t = tot[q] - phat[q.abs_diff(k)];
                if t > b.0 {
                    b = (t, q);
                }
            }
            moi[k] = b.0 + diem[i % n][k];
            v[k] = b.1 as u8;
        }
        tot = moi;
        vet.push(v);
    }
    let mut k = (0..M).max_by(|&a, &b| tot[a].total_cmp(&tot[b])).unwrap();
    let mut chon = vec![0usize; n];
    for i in (n / 2..2 * n).rev() {
        if i >= n / 2 && i < n / 2 + n {
            chon[i % n] = k;
        }
        k = vet[i][k] as usize;
    }
    // tinh chỉnh tới phần lẻ bằng parabol qua ba điểm
    let q: Vec<(f64, f64)> = (0..n)
        .map(|i| {
            let k = chon[i];
            let mut t = k as f32;
            if k > 0 && k + 1 < M {
                let (a, b, c) = (e[i][k - 1], e[i][k], e[i][k + 1]);
                let d = a - 2.0 * b + c;
                if d < -1e-3 {
                    t += (0.5 * (a - c) / d).clamp(-0.5, 0.5);
                }
            }
            let t = ((t - R as f32) * B) as f64;
            let (a0, b0) = (p[(i + n - 2) % n], p[(i + 2) % n]);
            let l = (b0.0 - a0.0).hypot(b0.1 - a0.1).max(1e-6);
            (p[i].0 + t * dau * (b0.1 - a0.1) / l, p[i].1 - t * dau * (b0.0 - a0.0) / l)
        })
        .collect();
    tron(&q, 1)
}

/// Tìm mọi vật trên mặt gỗ. nho_nhat: số pixel nửa độ phân giải ít nhất của một vật. cao: xem `tho`; không có độ sâu thì trả về None.
pub fn tim(a: &AnhYuv, c: &Chuan, n: &Nguong, nho_nhat: usize, cao: impl FnOnce(&[u8]) -> Option<Vec<f32>>) -> (Vec<Manh>, DacTrung) {
    let d = dac_trung(a, c);
    let (m, _) = tho(&d, c, n, cao);
    let (w, h) = (d.w, d.h);
    let (nh, vg) = danh_so(&m, w, h, true);
    let trong_go = co(&c.vung, w, h, 1, 1);
    let ds: Vec<Manh> = vg
        .par_iter()
        .enumerate()
        .filter(|(_, v)| v.n >= nho_nhat)
        .map(|(i, v)| {
            let s = i as u32 + 1;
            let la = |x: i32, y: i32| x >= 0 && y >= 0 && x < w as i32 && y < h as i32 && nh[y as usize * w + x as usize] == s;
            let x0 = (0..w).find(|&x| la(x as i32, v.y0 as i32)).unwrap() as i32;
            let len = |p: Vec<(i32, i32)>| -> Vec<(f64, f64)> { p.into_iter().map(|(x, y)| (2.0 * x as f64 + 0.5, 2.0 * y as f64 + 0.5)).collect() };
            let ngoai = vien(la, x0, v.y0 as i32);
            // chạm mép vùng gỗ bao nhiêu điểm
            let cham = ngoai.iter().filter(|p| c.vung[p.1 as usize * w + p.0 as usize] > 0 && trong_go[p.1 as usize * w + p.0 as usize] == 0).count();
            let mut vs = vec![if ngoai.len() >= 6 { keo_mep(a, c, d.lech_uv, &m, &len(ngoai.clone()), false) } else { len(ngoai.clone()) }];
            // các lỗ bên trong
            let (bw, bh) = (v.x1 - v.x0 + 2, v.y1 - v.y0 + 2);
            let khong: Vec<u8> = (0..bw * bh).map(|k| !la((v.x0 + k % bw) as i32 - 1, (v.y0 + k / bw) as i32 - 1) as u8).collect();
            let (ln, lv) = danh_so(&khong, bw, bh, false);
            for (j, l) in lv.iter().enumerate() {
                if l.x0 == 0 || l.y0 == 0 || l.x1 == bw || l.y1 == bh || l.n < 30 {
                    continue;
                }
                let t = j as u32 + 1;
                let la = |x: i32, y: i32| x >= 0 && y >= 0 && x < bw as i32 && y < bh as i32 && ln[y as usize * bw + x as usize] == t;
                let x0 = (0..bw).find(|&x| la(x as i32, l.y0 as i32)).unwrap() as i32;
                let p: Vec<_> = vien(la, x0, l.y0 as i32).into_iter().map(|(x, y)| (x + v.x0 as i32 - 1, y + v.y0 as i32 - 1)).collect();
                if p.len() >= 8 {
                    vs.push(keo_mep(a, c, d.lech_uv, &m, &len(p), true));
                }
            }
            let mut da = 0;
            for y in v.y0..v.y1 {
                for x in v.x0..v.x1 {
                    let k = y * w + x;
                    da += (nh[k] == s && d.do_[k] > 0.17 && d.mau[k] < 0.95) as usize;
                }
            }
            Manh { vien: vs, khung: *v, cham_mep: cham > 4.max(ngoai.len() / 25), da: da as f32 / v.n as f32 }
        })
        .collect();
    (ds, d)
}
