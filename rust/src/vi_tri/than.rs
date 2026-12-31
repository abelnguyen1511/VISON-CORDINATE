//! Đầu nào của bút là đầu kim, đọc theo màu dọc thân trên hình camera trên. Bản Rust của he_thong/doc_than.py (giải thích ở đó).
use super::bo::{MauTren, RT};
use super::nhin::{lay_mau, vt_lab};
use super::toan::*;

const BUOC: f64 = 0.5;
const LECH: f64 = 0.12;
const HON: f64 = 1.15;

/// Mẫu của bút khớp với hình dọc theo trục của khối tới đâu, theo cả hai chiều, chiều khớp hơn đứng trước: (lệch mẫu, trượt dọc mm, có quay đầu không, chỗ khớp có nằm hẳn trong khoảng tìm không).
fn do_lech(a: &MauTren, cam: &Cam, d: &[f64; 5], r: &M3, t: V3) -> [(f64, f64, bool, bool); 2] {
    let mau = &hs().mau_but;
    let (n, cao) = (mau.len() + 112, 39);
    let (k, c) = r[1][0].atan2(r[0][0]).sin_cos();
    let mut bgr = Vec::with_capacity(n * cao * 3);
    let (tx, ty) = (a.cw as f64 / RT.0 as f64, a.ch as f64 / RT.1 as f64);
    for j in 0..cao {
        for i in 0..n {
            let (s, g) = ((i as f64 - (n - 1) as f64 / 2.) * BUOC, j as f64 - 19.);
            let q = cam.chieu([t[0] + s * c - g * k, t[1] + s * k + g * c, t[2]], Some(d));
            let m = |l: &[u8]| lay_mau(l, a.cw, a.ch, (q[0] + 0.5) * tx - 0.5, (q[1] + 0.5) * ty - 0.5) - 128.;
            let (y, u, v) = (lay_mau(&a.y, RT.0, RT.1, q[0], q[1]), m(&a.u), m(&a.v));
            bgr.extend([y + 1.772 * u, y - 0.344136 * u - 0.714136 * v, y + 1.402 * v].map(|x| (x + 0.5).clamp(0., 255.) as u8));
        }
    }
    let mut lab = vec![0u8; bgr.len()];
    // SAFETY: hai mảng cùng cỡ n * cao * 3
    unsafe { vt_lab(bgr.as_ptr(), n as i32, cao as i32, lab.as_mut_ptr()) };
    // nền: số giữa của giấy hai bên thân, riêng cho từng cột dọc thân
    let mut v: Vec<f64> = (0..n).map(|i| {
        let o = |j: usize, q: usize| lab[(j * n + i) * 3 + q] as f64;
        let nen: [f64; 3] = std::array::from_fn(|q| trung_vi(&mut std::array::from_fn::<f64, 18, _>(|j| o(if j < 9 { j } else { j + 21 }, q))));
        (14..25).map(|j| (0..3).map(|q| ((o(j, q) - nen[q]) * [0.7, 1.5, 1.5][q]).powi(2)).sum::<f64>().sqrt()).sum::<f64>() / 11.
    }).collect();
    let mut s = v.clone();
    s.sort_by(f64::total_cmp);
    let m = (0.6 * trung_vi(&mut s[n / 2..])).max(12.);
    v.iter_mut().for_each(|x| *x = (*x / m).min(1.));
    let l = mau.len();
    let [a, b] = [false, true].map(|dao| {
        let e: Vec<f64> = v.windows(l).map(|w| (w.iter().enumerate().map(|(i, x)| (x - mau[if dao { l - 1 - i } else { i }]).powi(2)).sum::<f64>() / l as f64).sqrt()).collect();
        let i = (0..e.len()).min_by(|a, b| e[*a].total_cmp(&e[*b])).unwrap();
        (e[i], (i as f64 - (e.len() - 1) as f64 / 2.) * BUOC, dao, i > 0 && i < e.len() - 1)
    });
    if a.0 <= b.0 { [a, b] } else { [b, a] }
}

/// Trả về (còn phải dời dọc trục +x của khối bao nhiêu mm, có phải quay đầu không), hoặc None khi không chắc (bị che, có vật sát bên).
pub fn chinh(a: &MauTren, cam: &Cam, d: &[f64; 5], r: &M3, t: V3) -> Option<(f64, bool)> {
    let [hay, kem] = do_lech(a, cam, d, r, t);
    (kem.0 >= HON * hay.0 && hay.3 && hay.0 <= LECH).then_some((hay.1, hay.2))
}
