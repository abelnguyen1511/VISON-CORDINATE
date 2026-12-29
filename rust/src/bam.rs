//! Bám viền của vật theo từng khung hình, không cần AI: nhớ các mép của vật (chỗ sáng tối đổi gấp, và đổi về phía nào), khung sau xem mép nào còn thấy, ở đâu.
//!
//! Vật bị che thì mất bớt mép, nhưng mép còn hở vẫn nằm đúng chỗ cũ; vật dời đi thật thì cả đám mép cùng sang chỗ mới. Nhờ vậy mà phân biệt được, và khi bị che
//! thì viền đứng yên chờ chứ không bám sang thứ đang che nó. Chỉ xét hướng của mép nên bóng tay phủ lên, đèn sáng tối đi cũng không ảnh hưởng.
use crate::anh::to_da_giac;
use crate::hinh_hoc::{chieu, nghich_dao, M3};
use crate::tach::AnhYuv;
use std::sync::OnceLock;

/// Ảnh thu nhỏ bốn lần
pub const Q: usize = 4;
pub const W: usize = 1640 / Q;
pub const H: usize = 1232 / Q;
/// Mỗi vật nhớ nhiều nhất chừng này điểm mép, và chừng này điểm trong lòng để so màu
const SO_MEP: usize = 140;
/// Mép ở viền mà được chừng này điểm thì khỏi cần mép hoa văn trong lòng: vật lăn đi thì hoa văn đổi, còn viền thì không
const DU_VIEN: usize = 60;
const SO_LONG: usize = 60;
/// Sáng tối chênh nhau quá chừng này (qua hai pixel ảnh nhỏ) mới là mép: lúc nhớ, và lúc tìm lại (bóng phủ lên làm mép mờ đi)
const RO: f32 = 12.0;
const RO_TIM: f32 = 5.0;
/// Độ sáng lệch trung bình dưới chừng này là không có gì đổi: nhiễu của camera
const YEN: f32 = 2.5;
/// Còn thấy hơn chừng này phần số mép ở chỗ cũ thì vật vẫn nằm đó, khỏi tìm chỗ khác
const CON: f32 = 0.9;
/// Còn thấy ít nhất chừng này mới nhích viền theo từng chút
const NHICH: f32 = 0.7;
/// Muốn dời viền thì ở chỗ mới phải thấy ít nhất chừng này phần số mép, và nhiều hơn chỗ cũ chừng này. Thứ khác đi ngang chỉ trùng được 0,2 tới 0,5 (đo trên phim thật)
const DU: f32 = 0.55;
const HON: f32 = 0.2;
/// Mép phải còn gắt bằng chừng này phần lúc nhớ (bóng tay phủ lên làm nó nhạt đi)
const GAT: f32 = 0.4;
/// Mép nằm khít là lệch không quá chừng này pixel ảnh nhỏ
const KHIT: f32 = 0.8;
/// Dưới chừng này thì coi là đang bị che
const CHE: f32 = 0.6;
/// Màu U, V trong lòng vật lệch dưới chừng này là còn đúng màu
const MAU: i32 = 14;

type Huong = [i8; 3];

/// Ảnh nhỏ của một khung hình, và hướng của mép ở từng điểm (chỉ tính khi cần).
#[derive(Default)]
pub struct Nho {
    pub y: Vec<u8>,
    uv: Vec<[u8; 2]>,
    /// Mép ở từng điểm: hướng (hai số), và sáng tối chênh bao nhiêu (chia đôi). Bản nét, và bản nhoè (cho phép lệch chừng hai pixel, để dò thưa)
    huong: OnceLock<[Vec<Huong>; 2]>,
}

/// Trung bình bốn điểm ở góc mỗi khối 4 x 4 của lớp sáng: hai hàng p, q cách nhau hai hàng. Trả về đã làm được mấy điểm.
#[cfg(target_arch = "aarch64")]
fn thu_y(p: &[u8], q: &[u8], o: &mut [u8]) -> usize {
    use std::arch::aarch64::*;
    let n = o.len().min(p.len() / 4).min(q.len() / 4) / 16 * 16;
    for i in (0..n).step_by(16) {
        // SAFETY: i + 16 <= n, nên đọc 64 byte ở p, q và ghi 16 byte ở o đều nằm trong
        unsafe {
            let (a, b) = (vld4q_u8(p.as_ptr().add(4 * i)), vld4q_u8(q.as_ptr().add(4 * i)));
            let d = vaddq_u16(vaddl_u8(vget_low_u8(a.0), vget_low_u8(a.2)), vaddl_u8(vget_low_u8(b.0), vget_low_u8(b.2)));
            let c = vaddq_u16(vaddl_high_u8(a.0, a.2), vaddl_high_u8(b.0, b.2));
            vst1q_u8(o.as_mut_ptr().add(i), vcombine_u8(vrshrn_n_u16::<2>(d), vrshrn_n_u16::<2>(c)));
        }
    }
    n
}

/// Như `thu_y` cho lớp màu: hai hàng p, q liền nhau, mỗi điểm ra gộp hai cặp U V của mỗi hàng.
#[cfg(target_arch = "aarch64")]
fn thu_uv(p: &[u8], q: &[u8], o: &mut [[u8; 2]]) -> usize {
    use std::arch::aarch64::*;
    let n = o.len().min(p.len() / 4).min(q.len() / 4) / 16 * 16;
    for i in (0..n).step_by(16) {
        // SAFETY: như thu_y; mỗi điểm của o là 2 byte liền nhau
        unsafe {
            let (a, b) = (vld4q_u8(p.as_ptr().add(4 * i)), vld4q_u8(q.as_ptr().add(4 * i)));
            let g = |a0, a1, b0, b1| {
                let d = vaddq_u16(vaddl_u8(vget_low_u8(a0), vget_low_u8(a1)), vaddl_u8(vget_low_u8(b0), vget_low_u8(b1)));
                let c = vaddq_u16(vaddl_high_u8(a0, a1), vaddl_high_u8(b0, b1));
                vcombine_u8(vrshrn_n_u16::<2>(d), vrshrn_n_u16::<2>(c))
            };
            vst2q_u8(o.as_mut_ptr().add(i) as *mut u8, uint8x16x2_t(g(a.0, a.2, b.0, b.2), g(a.1, a.3, b.1, b.3)));
        }
    }
    n
}

/// Hướng mép của một đoạn hàng: tren, duoi là hàng trên và dưới, trai, phai là hàng này lệch một điểm. Trả về đã làm được mấy điểm.
#[cfg(target_arch = "aarch64")]
fn huong_hang(tren: &[f32], duoi: &[f32], trai: &[f32], phai: &[f32], r: &mut [Huong]) -> usize {
    use std::arch::aarch64::*;
    let n = r.len().min(tren.len()).min(duoi.len()).min(trai.len()).min(phai.len()) / 8 * 8;
    for i in (0..n).step_by(8) {
        // SAFETY: i + 8 <= n, nên đọc 8 số ở mỗi hàng và ghi 24 byte ở r đều nằm trong
        unsafe {
            let g = |i: usize| {
                let x = vsubq_f32(vld1q_f32(phai.as_ptr().add(i)), vld1q_f32(trai.as_ptr().add(i)));
                let y = vsubq_f32(vld1q_f32(duoi.as_ptr().add(i)), vld1q_f32(tren.as_ptr().add(i)));
                let d = vsqrtq_f32(vaddq_f32(vmulq_f32(x, x), vmulq_f32(y, y)));
                let ro = vcgtq_f32(d, vdupq_n_f32(RO_TIM));
                let k = vreinterpretq_f32_u32(vandq_u32(vreinterpretq_u32_f32(vdivq_f32(vdupq_n_f32(100.0), d)), ro));
                let z = vminq_f32(vmulq_n_f32(d, 0.5), vdupq_n_f32(127.0));
                [vmulq_f32(x, k), vmulq_f32(y, k), z].map(|v| vmovn_s32(vcvtq_s32_f32(v)))
            };
            let (a, b) = (g(i), g(i + 4));
            let c = |k: usize| vmovn_s16(vcombine_s16(a[k], b[k]));
            vst3_s8(r.as_mut_ptr().add(i) as *mut i8, int8x8x3_t(c(0), c(1), c(2)));
        }
    }
    n
}

#[cfg(not(target_arch = "aarch64"))]
fn thu_y(_: &[u8], _: &[u8], _: &mut [u8]) -> usize {
    0
}
#[cfg(not(target_arch = "aarch64"))]
fn thu_uv(_: &[u8], _: &[u8], _: &mut [[u8; 2]]) -> usize {
    0
}
#[cfg(not(target_arch = "aarch64"))]
fn huong_hang(_: &[f32], _: &[f32], _: &[f32], _: &[f32], _: &mut [Huong]) -> usize {
    0
}

thread_local! {
    /// Chỗ làm nháp của `huong`: xin mới cho từng khung thì tốn hơn cả phép tính
    static NHAP: std::cell::RefCell<[Vec<f32>; 3]> = const { std::cell::RefCell::new([vec![], vec![], vec![]]) };
}

impl Nho {
    pub fn moi(a: &AnhYuv) -> Nho {
        let (mut y, mut uv) = (vec![0u8; W * H], vec![[0u8; 2]; W * H]);
        for (j, (o, m)) in y.chunks_exact_mut(W).zip(uv.chunks_exact_mut(W)).enumerate() {
            let h: [&[u8]; 2] = [0, 2].map(|d| &a.y[(j * Q + d) * a.w..][..W * Q]);
            for i in thu_y(h[0], h[1], o)..W {
                o[i] = ((h[0][i * Q] as u16 + h[0][i * Q + 2] as u16 + h[1][i * Q] as u16 + h[1][i * Q + 2] as u16 + 2) / 4) as u8;
            }
            let t: [&[u8]; 2] = [0, 1].map(|d| &a.uv[(j * 2 + d) * a.w..][..W * Q]);
            for i in thu_uv(t[0], t[1], m)..W {
                m[i] = std::array::from_fn(|c| ((t[0][i * 4 + c] as u16 + t[0][i * 4 + 2 + c] as u16 + t[1][i * 4 + c] as u16 + t[1][i * 4 + 2 + c] as u16 + 2) / 4) as u8);
            }
        }
        Nho { y, uv, huong: OnceLock::new() }
    }

    /// Tính sẵn hướng của các mép, để luồng khác lấy là có.
    pub fn san(&self) {
        self.huong();
    }

    /// Đã có ai cần tới hướng của các mép ở khung này chưa.
    pub fn da_can(&self) -> bool {
        self.huong.get().is_some()
    }

    /// Phần ảnh có hình: hàng j0..j1, cột i0..i1. Ngoài đó mọi điểm bằng nhau (camera chỉ đưa phần giữa khung), nên không có mép nào.
    fn co_hinh(&self) -> (usize, usize, usize, usize) {
        let n = self.y[0];
        let khac = |h: &[u8]| h.iter().fold(0u8, |s, v| s | (*v ^ n)) != 0;
        let hang = |j: &usize| khac(&self.y[j * W..][..W]);
        let (Some(j0), Some(j1)) = ((0..H).find(hang), (0..H).rev().find(hang)) else { return (0, 0, 0, 0) };
        let mut gop = [0u8; W];
        self.y[j0 * W..(j1 + 1) * W].chunks_exact(W).for_each(|h| gop.iter_mut().zip(h).for_each(|(g, v)| *g |= *v ^ n));
        let (i0, i1) = (gop.iter().position(|g| *g != 0).unwrap_or(0), gop.iter().rposition(|g| *g != 0).unwrap_or(W - 1));
        (j0, j1 + 1, i0, i1 + 1)
    }

    fn huong(&self) -> &[Vec<Huong>; 2] {
        self.huong.get_or_init(|| NHAP.with_borrow_mut(|[a, b, t]| {
            let (j0, j1, i0, i1) = self.co_hinh();
            // bốn lần làm nhoè, mỗi lần lan ra một điểm; so hai bên thêm một điểm; và hàng cột ngoài cùng của khung thì `huong_cua` bỏ qua
            let k = [j0.saturating_sub(6), (j1 + 6).min(H), i0.saturating_sub(6), (i1 + 6).min(W)];
            for v in [&mut *a, &mut *b, &mut *t] {
                v.resize(W * H, 0.0);
            }
            for j in k[0]..k[1] {
                a[j * W + k[2]..j * W + k[3]].iter_mut().zip(&self.y[j * W + k[2]..]).for_each(|(o, v)| *o = *v as f32);
            }
            nhoe_vao(a, t, b, k);
            let net = huong_cua(b, k);
            nhoe_vao(b, t, a, k);
            nhoe_vao(a, t, b, k);
            nhoe_vao(b, t, a, k);
            [net, huong_cua(a, k)]
        }))
    }
}

/// Hướng mép ở mọi điểm bên trong khung k (hàng k0..k1, cột k2..k3), từ mép khung trở ra là không có.
fn huong_cua(b: &[f32], [j0, j1, i0, i1]: [usize; 4]) -> Vec<Huong> {
    let mut r = vec![[0i8; 3]; W * H];
    if j0 + 2 >= j1 || i0 + 2 >= i1 {
        return r;
    }
    let (i0, i1) = (i0 + 1, i1 - 1);
    for j in j0 + 1..j1 - 1 {
        let hang = |j: usize, d: usize| &b[j * W + i0 + d - 1..j * W + i1 + d - 1];
        let (tren, duoi, trai, phai) = (hang(j - 1, 1), hang(j + 1, 1), hang(j, 0), hang(j, 2));
        let r = &mut r[j * W + i0..j * W + i1];
        for i in huong_hang(tren, duoi, trai, phai, r)..r.len() {
            let (x, y) = (phai[i] - trai[i], duoi[i] - tren[i]);
            let d = (x * x + y * y).sqrt();
            let k = if d > RO_TIM { 100.0 / d } else { 0.0 };
            r[i] = [(x * k) as i8, (y * k) as i8, (d * 0.5).min(127.0) as i8];
        }
    }
    r
}

/// Như `nhoe`, chỉ trong khung k của ảnh; ở mép khung mà chưa phải mép ảnh thì hai bên bằng nhau nên giữ nguyên cũng đúng. t: chỗ làm nháp.
fn nhoe_vao(a: &[f32], t: &mut [f32], r: &mut [f32], [j0, j1, i0, i1]: [usize; 4]) {
    if j0 >= j1 || i1 < i0 + 3 {
        return;
    }
    for j in j0..j1 {
        let (a, t) = (&a[j * W + i0..j * W + i1], &mut t[j * W + i0..j * W + i1]);
        let n = a.len();
        (t[0], t[n - 1]) = (a[0], a[n - 1]);
        for ((o, g), (p, q)) in t[1..n - 1].iter_mut().zip(&a[1..n - 1]).zip(a[..n - 2].iter().zip(&a[2..])) {
            *o = 0.25 * (p + q) + 0.5 * g;
        }
    }
    for j in j0..j1 {
        let h = |j: usize| &t[j * W + i0..j * W + i1];
        let r = &mut r[j * W + i0..j * W + i1];
        if j == j0 || j + 1 == j1 {
            r.copy_from_slice(h(j));
            continue;
        }
        for ((o, g), (p, d)) in r.iter_mut().zip(h(j)).zip(h(j - 1).iter().zip(h(j + 1))) {
            *o = 0.25 * (p + d) + 0.5 * g;
        }
    }
}

/// Làm nhoè nhẹ: 1 2 1 theo hai chiều.
fn nhoe(a: &[f32]) -> Vec<f32> {
    let (mut t, mut r) = (vec![0.0; W * H], vec![0.0; W * H]);
    nhoe_vao(a, &mut t, &mut r, [0, H, 0, W]);
    r
}

/// Tâm vật dời trên ảnh bao nhiêu (pixel của ảnh đủ nét), và vật xoay bao nhiêu trên mặt giấy (radian).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct The {
    pub x: f64,
    pub y: f64,
    pub g: f64,
}

/// Một điểm mép: chỗ trên mặt giấy so với tâm vật, hướng của mép trên ảnh lúc nhớ, và mép lệch khỏi điểm bao nhiêu (pixel ảnh nhỏ) theo hướng đó.
#[derive(Clone, Copy)]
struct Mep {
    x: f32,
    y: f32,
    nx: f32,
    ny: f32,
    le: f32,
    /// Nặng bao nhiêu khi tính phần mép còn thấy
    w: f32,
    /// Mép phải gắt ít nhất chừng này (cỡ của `Huong`) ở bản nét, bản nhoè: vạch kẻ mờ trên giấy không được thế chỗ cho mép đậm của vật
    gat: [i8; 2],
}

/// Vật trượt và xoay trên mặt giấy, nên lại gần camera thì to ra, xoay đi thì đổi dáng: mọi điểm đều tính qua mặt giấy.
#[derive(Clone)]
pub struct Bam {
    /// Tâm vật trên ảnh lúc nhớ
    pub tam: (f64, f64),
    /// Từ ảnh xuống mặt giấy, từ mặt giấy lên ảnh
    hi: M3,
    h: M3,
    /// Tâm vật trên mặt giấy lúc nhớ
    goc: (f64, f64),
    /// Trên ảnh dời bao nhiêu khi dời trên giấy một đơn vị, ở chỗ lúc nhớ
    j0: [f64; 4],
    mep: Vec<Mep>,
    /// Điểm trong lòng vật: chỗ so với tâm, độ sáng, U, V
    long: Vec<(f32, f32, [u8; 3])>,
    pub the: The,
    /// Đang bị thứ khác che gần hết: viền giữ nguyên chỗ cũ mà chờ
    pub che: bool,
    /// Khung trước dời đi bao nhiêu: đoán khung sau dời tiếp chừng đó
    da: (f64, f64),
}

/// Vật đang nằm ở một chỗ: từ toạ độ trên giấy so với tâm vật ra điểm trên ảnh nhỏ.
struct Cho {
    h: [f32; 9],
    p: (f32, f32),
    s: f32,
    c: f32,
    /// Xoay hướng của mép theo; và trên ảnh nhỏ dời bao nhiêu khi dời trên giấy một đơn vị
    n: [f32; 4],
    j: [f32; 4],
}

impl Cho {
    #[inline]
    fn diem(&self, x: f32, y: f32) -> (f32, f32) {
        let (x, y) = (self.p.0 + x * self.c - y * self.s, self.p.1 + x * self.s + y * self.c);
        let h = &self.h;
        let w = 1.0 / (h[6] * x + h[7] * y + h[8]);
        ((h[0] * x + h[1] * y + h[2]) * w, (h[3] * x + h[4] * y + h[5]) * w)
    }

    #[inline]
    fn huong(&self, m: &Mep) -> (f32, f32) {
        let (x, y) = (self.n[0] * m.nx + self.n[1] * m.ny, self.n[2] * m.nx + self.n[3] * m.ny);
        let k = 1.0 / (x * x + y * y).sqrt().max(1e-9);
        (x * k, y * k)
    }
}

/// Đạo hàm của phép chiếu h ở (x, y).
fn dao_ham(h: &M3, x: f64, y: f64) -> [f64; 4] {
    let w = h[6] * x + h[7] * y + h[8];
    let (u, v) = ((h[0] * x + h[1] * y + h[2]) / w, (h[3] * x + h[4] * y + h[5]) / w);
    [(h[0] - u * h[6]) / w, (h[1] - u * h[7]) / w, (h[3] - v * h[6]) / w, (h[4] - v * h[7]) / w]
}

#[inline]
fn lay(q: &[u8], x: f32, y: f32) -> Option<f32> {
    if !(x >= 0.0 && y >= 0.0 && x < (W - 1) as f32 && y < (H - 1) as f32) {
        return None;
    }
    let (i, j) = (x as usize, y as usize);
    let (p, r, k) = (x - i as f32, y - j as f32, j * W + i);
    let v = |k: usize| q[k] as f32;
    Some((1.0 - r) * (v(k) * (1.0 - p) + v(k + 1) * p) + r * (v(k + W) * (1.0 - p) + v(k + W + 1) * p))
}

/// Ở (x, y) có mép đổi về phía n và đủ gắt không.
#[inline]
fn thay_mep(h: &[Huong], x: f32, y: f32, nx: f32, ny: f32, gat: i8) -> bool {
    let (x, y) = (x + 0.5, y + 0.5);
    x >= 0.0 && y >= 0.0 && (x as usize) < W && (y as usize) < H && {
        let a = h[y as usize * W + x as usize];
        a[2] >= gat && a[0] as f32 * nx + a[1] as f32 * ny > 78.0
    }
}

/// Dò dọc theo hướng n quanh (x, y): chỗ sáng tối đổi gấp nhất, trong vòng hai pixel, đúng tới phần lẻ.
fn cho_mep(q: &[u8], x: f32, y: f32, nx: f32, ny: f32) -> Option<f32> {
    let mut v = [0f32; 7];
    for (k, v) in v.iter_mut().enumerate() {
        let t = k as f32 - 3.0;
        *v = lay(q, x + t * nx, y + t * ny)?;
    }
    let d: [f32; 5] = std::array::from_fn(|k| v[k + 2] - v[k]);
    let k = (0..5).max_by(|a, b| d[*a].total_cmp(&d[*b]))?;
    if d[k] < RO_TIM {
        return None;
    }
    let le = if k == 0 || k == 4 {
        0.0
    } else {
        let c = d[k - 1] - 2.0 * d[k] + d[k + 1];
        if c < -1e-3 { (0.5 * (d[k - 1] - d[k + 1]) / c).clamp(-0.5, 0.5) } else { 0.0 }
    };
    Some(k as f32 - 2.0 + le)
}

/// Rải lại các điểm của viền cho cách đều nhau một pixel.
fn rai_deu(p: &[(f64, f64)]) -> Vec<(f64, f64)> {
    let (mut ra, mut du) = (vec![], 0.0);
    for i in 0..p.len() {
        let (a, b) = (p[i], p[(i + 1) % p.len()]);
        let d = (b.0 - a.0).hypot(b.1 - a.1);
        while du < d {
            ra.push((a.0 + (b.0 - a.0) * du / d, a.1 + (b.1 - a.1) * du / d));
            du += 1.0;
        }
        du -= d;
    }
    if ra.is_empty() { p.to_vec() } else { ra }
}

/// Vật dài thì hầu hết mép chạy dọc thân, mà trượt dọc thân thì các mép ấy vẫn trùng: chỉ vài mép ở hai đầu mới cho biết nó đã đi. Nên cho tổng sức nặng của hai
/// chiều bằng nhau.
fn can_bang(mep: &mut [Mep]) {
    let n = mep.len().max(1) as f32;
    let (a, b, c) = mep.iter().fold((0.0, 0.0, 0.0), |s, m| (s.0 + m.nx * m.nx / n, s.1 + m.nx * m.ny / n, s.2 + m.ny * m.ny / n));
    let g = 0.5 * (2.0 * b).atan2(a - c);
    let (co, si) = (g.cos(), g.sin());
    let l = (a * co * co + 2.0 * b * co * si + c * si * si).clamp(0.05, 0.95);
    for m in mep {
        let (p, q) = (m.nx * co + m.ny * si, m.ny * co - m.nx * si);
        m.w = p * p / l + q * q / (1.0 - l);
    }
}

impl Bam {
    /// v: viền trên ảnh đủ nét; q: ảnh nhỏ của đúng khung hình đó; hi: từ ảnh xuống mặt giấy.
    pub fn moi(v: &[(f64, f64)], q: &Nho, hi: &M3) -> Bam {
        let n = v.len().max(1) as f64;
        let tam = v.iter().fold((0.0, 0.0), |s, p| (s.0 + p.0 / n, s.1 + p.1 / n));
        let (h, goc) = (nghich_dao(hi), chieu(hi, tam.0, tam.1));
        let giay = |i: usize, j: usize| {
            let p = chieu(hi, (i * Q) as f64, (j * Q) as f64);
            ((p.0 - goc.0) as f32, (p.1 - goc.1) as f32)
        };
        let p: Vec<(f64, f64)> = v.iter().map(|p| (p.0 / Q as f64, p.1 / Q as f64)).collect();
        let mut m = vec![0u8; W * H];
        to_da_giac(&[p.clone()], W, H, 0, 0, |j, a, b| m[j * W + a..j * W + b].fill(2));
        // sát viền thì nhớ hướng của viền: ở đó chỉ nhận mép chạy dọc theo viền, kẻo nhận cả vạch kẻ trên giấy bên cạnh vật
        let deu = rai_deu(&p);
        let mut gan = vec![(9f32, 0f32, 0f32); W * H];
        for i in 0..deu.len() {
            let (a, b) = (deu[(i + deu.len() - 3) % deu.len()], deu[(i + 3) % deu.len()]);
            let d = (b.0 - a.0).hypot(b.1 - a.1).max(1e-6);
            let (nx, ny) = (((b.1 - a.1) / d) as f32, ((a.0 - b.0) / d) as f32);
            let (x, y) = (deu[i].0.round() as isize, deu[i].1.round() as isize);
            for (v, u) in (-2..=2isize).flat_map(|b| (-2..=2isize).map(move |a| (y + b, x + a))) {
                if u > 2 && v > 2 && u < W as isize - 3 && v < H as isize - 3 {
                    let o = &mut gan[v as usize * W + u as usize];
                    let xa = (u as f64 - deu[i].0).hypot(v as f64 - deu[i].1) as f32;
                    if xa < o.0 {
                        *o = (xa, nx, ny);
                    }
                }
            }
        }
        let y: Vec<f32> = nhoe(&q.y.iter().map(|v| *v as f32).collect::<Vec<_>>());
        let doc = |i: usize, j: usize| -> (f32, f32, f32) {
            let k = j * W + i;
            let (x, y) = (y[k + 1] - y[k - 1], y[k + W] - y[k - W]);
            (x, y, (x * x + y * y).sqrt())
        };
        let (mut mep, mut hoa, mut long) = (vec![], vec![], vec![]);
        for j in 3..H - 3 {
            for i in 3..W - 3 {
                let k = j * W + i;
                let vien = gan[k];
                if m[k] == 0 && vien.0 > 2.0 {
                    continue;
                }
                if m[k] == 2 {
                    let (x, y) = giay(i, j);
                    long.push((x, y, [q.y[k], q.uv[k][0], q.uv[k][1]]));
                }
                let (x, y, d) = doc(i, j);
                if d < RO {
                    continue;
                }
                // chỉ giữ chỗ gấp nhất, theo hướng của mép
                let (nx, ny) = (x / d, y / d);
                if vien.0 <= 2.0 && (nx * vien.1 + ny * vien.2).abs() < 0.75 {
                    continue;
                }
                let (a, b) = (nx.round() as isize, ny.round() as isize);
                let o = |s: isize| doc((i as isize + s * a) as usize, (j as isize + s * b) as usize).2;
                if o(1) > d || o(-1) >= d {
                    continue;
                }
                if let Some(le) = cho_mep(&q.y, i as f32, j as f32, nx, ny) {
                    let ds = if vien.0 <= 2.0 { &mut mep } else { &mut hoa };
                    let (x, y) = giay(i, j);
                    ds.push(Mep { x, y, nx, ny, le, w: 1.0, gat: [0, 1].map(|l| (GAT * q.huong()[l][k][2] as f32) as i8) });
                }
            }
        }
        // rải đều khắp vật, để phần mép còn thấy cũng là phần vật còn hở
        let thua = |n: usize, giu: usize| (0..n.min(giu)).map(move |i| i * n / n.min(giu));
        let mut mep: Vec<Mep> = thua(mep.len(), SO_MEP).map(|i| mep[i]).collect();
        if mep.len() < DU_VIEN {
            mep.extend(thua(hoa.len(), DU_VIEN - mep.len()).map(|i| hoa[i]));
        }
        can_bang(&mut mep);
        Bam { tam, hi: *hi, h, goc, j0: dao_ham(&h, goc.0, goc.1), mep, long: thua(long.len(), SO_LONG).map(|i| long[i]).collect(), the: The::default(), che: false, da: (0.0, 0.0) }
    }

    fn o(&self, t: &The) -> Cho {
        let p = chieu(&self.hi, self.tam.0 + t.x, self.tam.1 + t.y);
        let ((s, c), j, k) = (t.g.sin_cos(), dao_ham(&self.h, p.0, p.1), &self.j0);
        // hướng của mép đổi theo nghịch đảo chuyển vị của phép dời
        let d = j[0] * j[3] - j[1] * j[2];
        let v = [j[3] / d, -j[2] / d, -j[1] / d, j[0] / d];
        let r = [v[0] * c + v[1] * s, v[1] * c - v[0] * s, v[2] * c + v[3] * s, v[3] * c - v[2] * s];
        let n = [r[0] * k[0] + r[1] * k[1], r[0] * k[2] + r[1] * k[3], r[2] * k[0] + r[3] * k[1], r[2] * k[2] + r[3] * k[3]];
        let q = 1.0 / Q as f64;
        let h = &self.h;
        Cho {
            h: [h[0] * q, h[1] * q, h[2] * q, h[3] * q, h[4] * q, h[5] * q, h[6], h[7], h[8]].map(|v| v as f32),
            p: (p.0 as f32, p.1 as f32),
            s: s as f32,
            c: c as f32,
            n: n.map(|v| v as f32),
            j: j.map(|v| (v * q) as f32),
        }
    }

    /// Phần số mép còn thấy đúng chỗ, đúng hướng nếu vật nằm ở t. muc: h là bản nét (0) hay nhoè (1). buoc: chỉ xét cách chừng này điểm.
    fn khop(&self, h: &[Huong], muc: usize, t: &The, buoc: usize) -> f32 {
        let o = self.o(t);
        let (mut n, mut dung) = (0.0, 0.0);
        for m in self.mep.iter().step_by(buoc) {
            n += m.w;
            let ((x, y), (nx, ny)) = (o.diem(m.x, m.y), o.huong(m));
            if thay_mep(h, x, y, nx, ny, m.gat[muc]) {
                dung += m.w;
            }
        }
        dung / f32::max(n, 1.0)
    }

    /// Như `khop` ở bản nét, nhưng mép phải nằm khít chỗ: vật nằm yên thì mép còn hở khít tới phần lẻ của pixel, nhích đi một chút là hết khít.
    fn khit(&self, q: &Nho, h: &[Huong], t: &The) -> f32 {
        let o = self.o(t);
        let (mut n, mut dung) = (0.0, 0.0);
        for m in &self.mep {
            n += m.w;
            let ((x, y), (nx, ny)) = (o.diem(m.x, m.y), o.huong(m));
            if thay_mep(h, x, y, nx, ny, m.gat[0]) && cho_mep(&q.y, x, y, nx, ny).is_some_and(|l| (l - m.le).abs() < KHIT) {
                dung += m.w;
            }
        }
        dung / f32::max(n, 1.0)
    }

    /// Phần trong lòng vật còn đúng màu.
    fn mau(&self, q: &Nho, t: &The) -> f32 {
        let o = self.o(t);
        let dung = self.long.iter().filter(|l| {
            let (x, y) = o.diem(l.0, l.1);
            let (x, y) = (x + 0.5, y + 0.5);
            x >= 0.0 && y >= 0.0 && (x as usize) < W && (y as usize) < H && {
                let a = q.uv[y as usize * W + x as usize];
                (a[0] as i32 - l.2[1] as i32).abs().max((a[1] as i32 - l.2[2] as i32).abs()) < MAU
            }
        }).count();
        dung as f32 / self.long.len().max(1) as f32
    }

    /// Độ sáng trong lòng và ở mép vật lệch trung bình bao nhiêu so với lúc nhớ.
    fn lech(&self, q: &Nho, t: &The) -> f32 {
        let o = self.o(t);
        let (mut tong, mut n) = (0.0, 0);
        for l in &self.long {
            let (x, y) = o.diem(l.0, l.1);
            if let Some(v) = lay(&q.y, x, y) {
                tong += (v - l.2[0] as f32).abs();
                n += 1;
            }
        }
        tong / n.max(1) as f32
    }

    /// Kéo vật về cho mép khớp tới phần lẻ của pixel. Mỗi mép chỉ cho biết lệch theo hướng của nó; mép bị che thì tự rơi ra.
    fn chinh(&self, q: &Nho, h: &[Huong], mut t: The) -> The {
        for _ in 0..4 {
            let o = self.o(&t);
            let mut r: Vec<([f64; 3], f64)> = vec![];
            let mut ban = 0.0;
            for m in &self.mep {
                let ((x, y), (nx, ny)) = (o.diem(m.x, m.y), o.huong(m));
                // xoay thêm một chút trên giấy thì điểm này dời về đâu
                let (u, v) = (-(m.x * o.s + m.y * o.c), m.x * o.c - m.y * o.s);
                let (du, dv) = (o.j[0] * u + o.j[1] * v, o.j[2] * u + o.j[3] * v);
                ban += (du * du + dv * dv) as f64 / self.mep.len() as f64;
                if !(x >= 1.0 && y >= 1.0 && x < (W - 2) as f32 && y < (H - 2) as f32) {
                    continue;
                }
                let a = h[(y + 0.5) as usize * W + (x + 0.5) as usize];
                if a[0] as f32 * nx + a[1] as f32 * ny < 60.0 {
                    continue;
                }
                if let Some(l) = cho_mep(&q.y, x, y, nx, ny) {
                    r.push(([nx as f64, ny as f64, (du * nx + dv * ny) as f64], (l - m.le) as f64));
                }
            }
            if r.len() < 6 {
                return t;
            }
            let (mut a, mut b) = ([[0f64; 3]; 3], [0f64; 3]);
            for (n, l) in &r {
                // còn lệch xa thì nhẹ cân: hay là mép nhận nhầm
                let w = 1.0 / (1.0 + (l / 1.5).powi(2));
                for i in 0..3 {
                    b[i] += w * n[i] * l;
                    (0..3).for_each(|j| a[i][j] += w * n[i] * n[j]);
                }
            }
            // chiều nào ít mép cho biết (vật dài và thẳng thì là chiều dọc) thì ghì lại, khỏi trôi
            let ghi = 0.02 * r.len() as f64;
            (a[0][0], a[1][1], a[2][2]) = (a[0][0] + ghi, a[1][1] + ghi, a[2][2] + ghi * ban.max(1.0));
            let Some(d) = giai3(a, b) else { return t };
            let d = [d[0].clamp(-2.0, 2.0), d[1].clamp(-2.0, 2.0), d[2].clamp(-0.1, 0.1)];
            t = The { x: t.x + d[0] * Q as f64, y: t.y + d[1] * Q as f64, g: t.g + d[2] };
            if d[0].hypot(d[1]) < 0.03 && d[2].abs() < 0.002 {
                break;
            }
        }
        t
    }

    /// Tìm vật ở khung hình mới. true: nó đã dời đi, hay vừa bị che, vừa hiện lại.
    pub fn theo(&mut self, q: &Nho) -> bool {
        self.di(q, 4)
    }

    /// Như `theo` mà tìm rộng hơn: dùng khi khung hình này cách khung trước khá lâu.
    pub fn theo_xa(&mut self, q: &Nho) -> bool {
        self.di(q, 16)
    }

    fn di(&mut self, q: &Nho, ban: i32) -> bool {
        let truoc = self.che;
        self.da = if self.mep.len() < 12 || self.lech(q, &self.the) < YEN {
            self.che = false;
            (0.0, 0.0)
        } else {
            self.tim(q, ban)
        };
        self.da != (0.0, 0.0) || truoc != self.che
    }

    fn tim(&mut self, q: &Nho, ban: i32) -> (f64, f64) {
        let [net, mo] = q.huong();
        // đang che thì phải thấy rõ hơn hẳn mới thôi, kẻo nhấp nháy
        let nguong = if self.che { CHE + 0.12 } else { CHE };
        // ba khả năng: nằm yên đúng chỗ cũ (có khi bị che bớt), nhích đi chút ít, hay đã sang chỗ khác
        let cu = self.khit(q, net, &self.the);
        let gan = self.chinh(q, net, self.the);
        let nhich = self.khit(q, net, &gan);
        let xa = if cu.max(nhich) > CON { None } else { self.do_quanh(q, net, mo, ban) };
        let (k, t) = xa.filter(|x| x.0 > nhich + 0.03).unwrap_or((nhich, gan));
        let da = (t.x - self.the.x, t.y - self.the.y);
        // vật nằm yên mà bị che thì phần còn hở vẫn khít chỗ cũ, nên chỗ mới phải hơn hẳn. Chỗ cũ mà còn thấy vật (phần chỗ mới không phủ lên) thì thứ vừa tìm
        // thấy là vật khác trông giống nó
        if k > DU && k > cu + HON && self.mau(q, &t) > 0.4 && self.con_o_cu(net, &t) < 0.5 {
            self.che = k < nguong;
            self.the = t;
            return da;
        }
        self.che = cu.max(nhich) < nguong;
        // nhích từng chút: phải thấy gần đủ mép mới tin. Dưới một pixel khi đang nằm yên thì chỉ là nhiễu
        let d = (gan.x - self.the.x, gan.y - self.the.y);
        if nhich < NHICH || nhich < cu || d.0.hypot(d.1) < 1.0 && (gan.g - self.the.g).abs() < 0.01 && self.da == (0.0, 0.0) {
            return (0.0, 0.0);
        }
        self.the = gan;
        d
    }

    /// Dò thưa quanh chỗ cũ và quanh chỗ đoán, rồi chỉnh mấy chỗ khớp nhất cho khít: (phần mép thấy được, chỗ đó).
    fn do_quanh(&self, q: &Nho, net: &[Huong], mo: &[Huong], ban: i32) -> Option<(f32, The)> {
        let buoc = (self.mep.len() / 50).max(1);
        let mut ung: Vec<(f32, The)> = vec![];
        for (dx, dy) in if self.da == (0.0, 0.0) { vec![(0.0, 0.0)] } else { vec![(0.0, 0.0), self.da] } {
            for (j, i) in (-ban..=ban).flat_map(|j| (-ban..=ban).map(move |i| (j, i))) {
                for g in [-0.09, 0.0, 0.09] {
                    let t = The { x: self.the.x + dx + i as f64 * 8.0, y: self.the.y + dy + j as f64 * 8.0, g: self.the.g + g };
                    ung.push((self.khop(mo, 1, &t, buoc), t));
                }
            }
        }
        ung.sort_by(|a, b| b.0.total_cmp(&a.0));
        let mut chon: Vec<The> = vec![];
        for (_, t) in &ung {
            if chon.len() < 5 && chon.iter().all(|c| (c.x - t.x).hypot(c.y - t.y) > 12.0) {
                chon.push(*t);
            }
        }
        chon.iter().map(|t| {
            let t = self.chinh(q, net, *t);
            (self.khit(q, net, &t), t)
        }).max_by(|a, b| a.0.total_cmp(&b.0))
    }

    /// Giả sử vật đã sang chỗ `moi`: những mép ở chỗ cũ mà chỗ mới không phủ lên còn thấy bao nhiêu phần.
    fn con_o_cu(&self, h: &[Huong], moi: &The) -> f32 {
        let (o, m) = (self.o(&self.the), self.o(moi));
        let phu: Vec<(f32, f32)> = self.mep.iter().map(|e| m.diem(e.x, e.y)).chain(self.long.iter().map(|l| m.diem(l.0, l.1))).collect();
        let (mut n, mut dung) = (0, 0);
        for m in &self.mep {
            let ((x, y), (nx, ny)) = (o.diem(m.x, m.y), o.huong(m));
            // gần một mép hay một điểm trong lòng của chỗ mới thì không tính
            if phu.iter().any(|p| (p.0 - x).abs() < 2.5 && (p.1 - y).abs() < 2.5) {
                continue;
            }
            n += 1;
            dung += thay_mep(h, x, y, nx, ny, m.gat[0]) as usize;
        }
        // hai chỗ gần trùng nhau thì phần hở ra ít quá, chẳng nói lên gì
        if n * 10 < self.mep.len() * 3 { 0.0 } else { dung as f32 / n as f32 }
    }

    /// Phần số mép của vật còn thấy ở chỗ đang bám.
    pub fn con_thay(&self, q: &Nho) -> f32 {
        self.khit(q, &q.huong()[0], &self.the)
    }

    /// Điểm p của viền lúc đầu giờ ở đâu.
    pub fn dat(&self, p: (f64, f64)) -> (f64, f64) {
        if self.the == The::default() {
            return p;
        }
        let (a, t, (s, c)) = (chieu(&self.hi, p.0, p.1), chieu(&self.hi, self.tam.0 + self.the.x, self.tam.1 + self.the.y), self.the.g.sin_cos());
        let (x, y) = (a.0 - self.goc.0, a.1 - self.goc.1);
        chieu(&self.h, t.0 + x * c - y * s, t.1 + x * s + y * c)
    }

    /// Vật cũ đã dời từ `luc_do` tới `gio` trong lúc AI còn đang khoanh khung cũ: viền mới cũng phải dời theo chừng đó.
    pub fn duoi_kip(&mut self, luc_do: &Bam, gio: &Bam) {
        let [a, b] = [luc_do, gio].map(|v| chieu(&self.hi, v.tam.0 + v.the.x, v.tam.1 + v.the.y));
        let ((s, c), x, y) = ((gio.the.g - luc_do.the.g).sin_cos(), self.goc.0 - a.0, self.goc.1 - a.1);
        let t = chieu(&self.h, b.0 + x * c - y * s, b.1 + x * s + y * c);
        self.the = The { x: t.0 - self.tam.0, y: t.1 - self.tam.1, g: gio.the.g - luc_do.the.g };
        self.da = gio.da;
    }
}

fn giai3(mut a: [[f64; 3]; 3], mut b: [f64; 3]) -> Option<[f64; 3]> {
    for i in 0..3 {
        let p = (i..3).max_by(|x, y| a[*x][i].abs().total_cmp(&a[*y][i].abs()))?;
        if a[p][i].abs() < 1e-9 {
            return None;
        }
        a.swap(i, p);
        b.swap(i, p);
        for j in i + 1..3 {
            let k = a[j][i] / a[i][i];
            (i..3).for_each(|c| a[j][c] -= k * a[i][c]);
            b[j] -= k * b[i];
        }
    }
    for i in (0..3).rev() {
        b[i] = (b[i] - (i + 1..3).map(|c| a[i][c] * b[c]).sum::<f64>()) / a[i][i];
    }
    Some(b)
}

#[cfg(test)]
mod thu {
    use super::*;

    /// Nền giấy kẻ ô, trên đó là các hình chữ nhật có vân, vẽ sau thì đè lên trước: (tâm, nửa dài, nửa rộng, góc, độ sáng, [U, V]).
    type Hinh = ((f64, f64), f64, f64, f64, f64, [u8; 2]);
    fn ve(ds: &[Hinh], sang: f64) -> Nho {
        let (w, h) = (1640usize, 1232usize);
        let mut a = AnhYuv { w, h, y: vec![0; w * h], uv: vec![128; w * h / 2] };
        for j in 0..h {
            for i in 0..w {
                let mut v = if i % 50 < 3 || j % 50 < 3 { 120.0 } else { 170.0 };
                for (t, d, r, g, s, m) in ds {
                    let ((sn, c), x, y) = (g.sin_cos(), i as f64 - t.0, j as f64 - t.1);
                    let (p, q) = (x * c + y * sn, y * c - x * sn);
                    if p.abs() < *d && q.abs() < *r {
                        v = s + 25.0 * (p * 0.05).sin();
                        if i % 2 == 0 && j % 2 == 0 {
                            a.uv[j / 2 * w + i..][..2].copy_from_slice(m);
                        }
                    }
                }
                a.y[j * w + i] = (v * sang) as u8;
            }
        }
        Nho::moi(&a)
    }

    /// Ảnh nhỏ và hướng mép phải bằng đúng định nghĩa, dù chỉ tính ở phần có hình và mỗi lần nhiều điểm.
    #[test]
    fn anh_nho_va_huong_dung_dinh_nghia() {
        let (w, h) = (1640usize, 1232usize);
        let mut t = 5u32;
        let mut nhieu = || { t ^= t << 13; t ^= t >> 17; t ^= t << 5; (t >> 9) as u8 };
        // cả khung, phần giữa như camera thật, sát góc, một mẩu nhỏ, và không có gì
        for (x0, y0, x1, y1, mo) in [(0, 0, w, h, false), (182, 258, 1459, 975, false), (182, 258, 1459, 975, true), (1300, 0, w, 200, true), (800, 600, 806, 606, false), (0, 0, 0, 0, false)] {
            let mut a = AnhYuv { w, h, y: vec![110; w * h], uv: vec![128; w * h / 2] };
            for j in y0..y1 {
                for i in x0..x1 {
                    // mo: sáng tối đổi rất ít, để có cả những mép quanh ngưỡng
                    a.y[j * w + i] = if mo { 100 + nhieu() % 24 } else { nhieu() };
                    a.uv[j / 2 * w + i] = nhieu();
                }
            }
            let q = Nho::moi(&a);
            let hoi = |k: usize| { let (x, y) = (k % W * 4, k / W * 4); (x, y) };
            for k in 0..W * H {
                let (x, y) = hoi(k);
                let s = [(0, 0), (2, 0), (0, 2), (2, 2)].iter().map(|d| a.y[(y + d.1) * w + x + d.0] as u32).sum::<u32>();
                assert_eq!(q.y[k] as u32, (s + 2) / 4);
                for c in 0..2 {
                    let s = [(0, 0), (2, 0), (0, 1), (2, 1)].iter().map(|d| a.uv[(y / 2 + d.1) * w + x + d.0 + c] as u32).sum::<u32>();
                    assert_eq!(q.uv[k][c] as u32, (s + 2) / 4);
                }
            }
            let nhoe1 = |a: &[f32]| {
                let mut t = a.to_vec();
                (0..W * H).filter(|k| k % W > 0 && k % W < W - 1).for_each(|k| t[k] = 0.25 * (a[k - 1] + a[k + 1]) + 0.5 * a[k]);
                let mut r = t.clone();
                (W..W * (H - 1)).for_each(|k| r[k] = 0.25 * (t[k - W] + t[k + W]) + 0.5 * t[k]);
                r
            };
            let net = nhoe1(&q.y.iter().map(|v| *v as f32).collect::<Vec<_>>());
            let mo = nhoe1(&nhoe1(&nhoe1(&net)));
            for (b, r) in [&net, &mo].iter().zip(q.huong()) {
                for k in 0..W * H {
                    let trong = k % W > 0 && k % W < W - 1 && k / W > 0 && k / W < H - 1;
                    let dung = if trong {
                        let (x, y) = (b[k + 1] - b[k - 1], b[k + W] - b[k - W]);
                        let d = (x * x + y * y).sqrt();
                        let g = if d > RO_TIM { 100.0 / d } else { 0.0 };
                        [(x * g) as i8, (y * g) as i8, (d * 0.5).min(127.0) as i8]
                    } else {
                        [0; 3]
                    };
                    assert_eq!(r[k], dung, "khung {x0},{y0} điểm {},{}", k % W, k / W);
                }
            }
        }
    }

    const BUT: [u8; 2] = [126, 130];
    const TAY: [u8; 2] = [110, 152];

    fn but(x: f64, y: f64, g: f64) -> Hinh {
        ((x, y), 150.0, 30.0, g, 60.0, BUT)
    }

    const PHANG: M3 = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];

    fn vien_cua(x: f64, y: f64) -> Vec<(f64, f64)> {
        vec![(x - 150.0, y - 30.0), (x, y - 30.0), (x + 150.0, y - 30.0), (x + 150.0, y + 30.0), (x, y + 30.0), (x - 150.0, y + 30.0)]
    }

    #[test]
    fn bam_theo_vat_dang_dich_va_xoay() {
        let v = vien_cua(700.0, 600.0);
        let mut b = Bam::moi(&v, &ve(&[but(700.0, 600.0, 0.0)], 1.0), &PHANG);
        assert!(b.mep.len() > 60, "{}", b.mep.len());
        assert!(!b.theo(&ve(&[but(700.0, 600.0, 0.0)], 1.0)));
        // mỗi khung dời hơn 20 pixel và xoay hơn một độ, đèn thì tối dần
        for k in 1..=12 {
            let k = k as f64;
            assert!(b.theo(&ve(&[but(700.0 + 18.0 * k, 600.0 + 11.0 * k, 0.025 * k)], 1.0 - 0.03 * k)));
            let sai = (b.the.x - 18.0 * k).hypot(b.the.y - 11.0 * k);
            assert!(sai < 3.0 && (b.the.g - 0.025 * k).abs() < 0.015, "khung {k}: lệch {sai:.2} {:?}", b.the);
        }
        // AI khoanh xong khung thứ 4 khi vật đã ở khung thứ 12
        let mut cu = Bam::moi(&v, &ve(&[but(700.0, 600.0, 0.0)], 1.0), &PHANG);
        (1..=4).for_each(|k| { cu.theo(&ve(&[but(700.0 + 18.0 * k as f64, 600.0 + 11.0 * k as f64, 0.025 * k as f64)], 1.0)); });
        let moi_v: Vec<_> = v.iter().map(|p| cu.dat(*p)).collect();
        let mut n = Bam::moi(&moi_v, &ve(&[but(772.0, 644.0, 0.1)], 1.0), &PHANG);
        n.duoi_kip(&cu, &b);
        for (p, q) in v.iter().zip(&moi_v) {
            let (p, q) = (b.dat(*p), n.dat(*q));
            assert!((p.0 - q.0).hypot(p.1 - q.1) < 1e-6);
        }
    }

    /// Vật nằm yên, thứ khác lướt ngang qua: viền không được đi theo, che hết thì biết là đang bị che, hở ra thì hết.
    #[test]
    fn bi_che_thi_dung_yen() {
        let but0 = but(700.0, 600.0, 0.3);
        let v: Vec<_> = {
            let (s, c) = 0.3f64.sin_cos();
            vien_cua(0.0, 0.0).iter().map(|p| (700.0 + p.0 * c - p.1 * s, 600.0 + p.0 * s + p.1 * c)).collect()
        };
        // bàn tay to phủ kín vật, và một cây bút y hệt đi ngang phía trên
        for (thu, che_het) in [(((0.0, 0.0), 260.0, 170.0, 0.1, 120.0, TAY), true), (((0.0, 0.0), 150.0, 30.0, 0.35, 62.0, BUT), false)] {
            let mut b = Bam::moi(&v, &ve(&[but0], 1.0), &PHANG);
            let mut da_che = false;
            for k in 0..=44 {
                let x = 150.0 + 25.0 * k as f64;
                let mut t: Hinh = thu;
                t.0 = (x, 560.0 + 2.0 * k as f64);
                b.theo(&ve(&[but0, t], 1.0));
                da_che |= b.che;
                assert!(b.the.x.hypot(b.the.y) < 8.0, "khung {k}: viền trôi theo {:?}", b.the);
            }
            assert!(!b.che && da_che >= che_het);
        }
    }

    /// Tay cầm vật mà kéo đi, ngón tay che mất một phần ba: vẫn phải theo được.
    #[test]
    fn tay_cam_vat_keo_di() {
        let v = vien_cua(700.0, 600.0);
        let mut b = Bam::moi(&v, &ve(&[but(700.0, 600.0, 0.0)], 1.0), &PHANG);
        for k in 0..=20 {
            let k = k as f64;
            let (x, y, g) = (700.0 + 12.0 * k, 600.0 - 6.0 * k, 0.02 * k);
            b.theo(&ve(&[but(x, y, g), ((x - 10.0, y - 60.0), 45.0, 95.0, g, 130.0, TAY)], 1.0));
            assert!((b.the.x - 12.0 * k).hypot(b.the.y + 6.0 * k) < 6.0 && (b.the.g - g).abs() < 0.04, "khung {k}: {:?}", b.the);
        }
    }
}
