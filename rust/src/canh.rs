//! Cảnh đang nhìn: lưới nằm đâu trên ảnh, ảnh mặt gỗ trống đưa về đúng góc nhìn này, và bộ lọc nhiễu theo thời gian.
use crate::anh::{no, to_da_giac};
use crate::hinh_hoc::{chieu, nghich_dao, nhan, TuThe, M3};
use crate::luoi::{Luoi, Xam};
use crate::tach::{AnhYuv, Chuan, Manh, MatNen};
use rayon::prelude::*;
use std::path::Path;

/// Vùng tìm vật rộng ra ngoài lưới chừng này ô.
pub const LE: f64 = 0.35;

/// Ảnh mặt gỗ lúc trống và lưới trên chính ảnh đó.
pub struct GoTrong {
    pub anh: AnhYuv,
    pub luoi: Luoi,
}

/// Toạ độ trên gỗ sau khi trục được đặt lại theo hướng nhìn (cot x hang ô) đổi sang toạ độ của ảnh gỗ trống, khi tấm gỗ đã xoay n góc vuông.
fn xoay_vuong(n: usize, cot: f64, hang: f64) -> M3 {
    match n % 4 {
        0 => [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        1 => [0.0, 1.0, 0.0, -1.0, 0.0, cot, 0.0, 0.0, 1.0],
        2 => [-1.0, 0.0, cot, 0.0, -1.0, hang, 0.0, 0.0, 1.0],
        _ => [0.0, -1.0, hang, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0],
    }
}

/// Bộ lọc Catmull-Rom.
#[inline]
fn cr(t: f32) -> [f32; 4] {
    let (t2, t3) = (t * t, t * t * t);
    [-0.5 * t + t2 - 0.5 * t3, 1.0 - 2.5 * t2 + 1.5 * t3, 0.5 * t + 2.0 * t2 - 1.5 * t3, -0.5 * t2 + 0.5 * t3]
}

impl GoTrong {
    /// Tệp PNG ba lớp Y, U, V (đủ nét). luoi: lưới trên ảnh; chưa biết thì tìm bằng ma trận camera k.
    pub fn doc(tep: &Path, luoi: Option<Luoi>, k: &M3) -> Result<GoTrong, String> {
        let d = png::Decoder::new(std::fs::File::open(tep).map_err(|e| format!("{}: {e}", tep.display()))?);
        let mut r = d.read_info().map_err(|e| e.to_string())?;
        let mut b = vec![0; r.output_buffer_size()];
        let i = r.next_frame(&mut b).map_err(|e| e.to_string())?;
        if i.color_type != png::ColorType::Rgb || i.bit_depth != png::BitDepth::Eight {
            return Err("ảnh mặt gỗ phải có 3 lớp 8 bit".into());
        }
        let (w, hh) = (i.width as usize & !1, i.height as usize & !1);
        // OpenCV ghi lớp theo thứ tự ngược: V, U, Y
        let lay = |x: usize, y: usize, c: usize| b[(y * i.width as usize + x) * 3 + 2 - c];
        let y: Vec<u8> = (0..w * hh).map(|k| lay(k % w, k / w, 0)).collect();
        let uv: Vec<u8> = (0..w * hh / 2).map(|k| {
            let (x, y, c) = ((k % w) / 2 * 2, k / w * 2, 1 + (k % w) % 2);
            ((lay(x, y, c) as u16 + lay(x + 1, y, c) as u16 + lay(x, y + 1, c) as u16 + lay(x + 1, y + 1, c) as u16 + 2) / 4) as u8
        }).collect();
        let anh = AnhYuv { w, h: hh, y, uv };
        let luoi = match luoi {
            Some(l) => l,
            None => crate::luoi::tim(&xam(&anh), k).ok_or("không thấy lưới trên ảnh mặt gỗ trống")?,
        };
        Ok(GoTrong { anh, luoi })
    }

    pub fn ghi(&self, tep: &Path) -> Result<(), String> {
        let a = &self.anh;
        let f = std::fs::File::create(tep).map_err(|e| e.to_string())?;
        let mut e = png::Encoder::new(std::io::BufWriter::new(f), a.w as u32, a.h as u32);
        e.set_color(png::ColorType::Rgb);
        e.set_depth(png::BitDepth::Eight);
        let d: Vec<u8> = (0..a.w * a.h).flat_map(|k| {
            let q = (k / a.w / 2) * a.w + (k % a.w) / 2 * 2;
            [a.uv[q + 1], a.uv[q], a.y[k]]
        }).collect();
        e.write_header().and_then(|mut w| w.write_image_data(&d)).map_err(|e| e.to_string())
    }

    /// Tấm gỗ đang nằm xoay mấy góc vuông so với ảnh gỗ trống? Lưới xoay thế nào trông cũng vậy, nên phải so phần chữ in trên gỗ.
    /// Trả về ma trận đổi toạ độ trên lưới `l` sang toạ độ trên lưới của ảnh gỗ trống, kèm ảnh gỗ trống nhìn từ thế này.
    pub fn huong(&self, l: &Luoi, anh: &AnhYuv) -> (M3, AnhYuv) {
        let (c, r) = (l.cot as f64, l.hang as f64);
        let dau = if (l.cot, l.hang) == (self.luoi.cot, self.luoi.hang) { 0 } else { 1 };
        let mut cac = [dau, dau + 2].map(|n| {
            let q = xoay_vuong(n, c, r);
            // toạ độ trên ảnh gỗ trống = q · toạ độ trên l, nên lưới nhìn từ thế này là l.h · q⁻¹
            (q, self.nhin(&nhan(&l.h, &nghich_dao(&q)), anh.w, anh.h))
        });
        let hi = nghich_dao(&l.h);
        let (a, b) = (&cac[0].1, &cac[1].1);
        // chỉ xét những chỗ mà hai hướng trông khác nhau rõ
        let ds: Vec<usize> = (0..anh.w * anh.h).step_by(3).filter(|&k| {
            (a.y[k] as i32 - b.y[k] as i32).abs() > 25 && {
                let (x, y) = chieu(&hi, (k % anh.w) as f64, (k / anh.w) as f64);
                x > -LE && y > -LE && x < c + LE && y < r + LE
            }
        }).collect();
        if ds.len() > 60 {
            let lech = |t: &AnhYuv| {
                // đèn sáng tối khác nhau: so theo tỉ lệ sáng chung
                let mut g: Vec<f32> = ds.iter().map(|&k| (anh.y[k] as f32 - 15.0) / (t.y[k] as f32 - 15.0).max(1.0)).collect();
                let n = g.len() / 2;
                let g = *g.select_nth_unstable_by(n, f32::total_cmp).1;
                ds.iter().map(|&k| (anh.y[k] as f32 - 15.0 - g * (t.y[k] as f32 - 15.0)).abs().min(40.0)).sum::<f32>()
            };
            if lech(b) < 0.9 * lech(a) {
                cac.swap(0, 1);
            }
        }
        let [t, _] = cac;
        t
    }

    /// Riêng lớp sáng của `nhin`.
    pub fn nhin_y(&self, h: &M3, w: usize, hh: usize) -> Vec<u8> {
        let g = nhan(&self.luoi.h, &nghich_dao(h));
        let a = &self.anh;
        let lay = |i: f64, j: f64| {
            let (u, v) = chieu(&g, i, j);
            let (u, v) = (u.clamp(1.0, a.w as f64 - 3.0) as f32, v.clamp(1.0, a.h as f64 - 3.0) as f32);
            let (x, z) = (u as usize, v as usize);
            let (p, q) = (cr(u - x as f32), cr(v - z as f32));
            let mut s = 0.0;
            for (r, q) in q.iter().enumerate() {
                let d = &a.y[(z + r - 1) * a.w + x - 1..][..4];
                s += q * (p[0] * d[0] as f32 + p[1] * d[1] as f32 + p[2] * d[2] as f32 + p[3] * d[3] as f32);
            }
            s
        };
        let mut y = vec![0u8; w * hh];
        y.par_chunks_mut(w).enumerate().for_each(|(j, o)| {
            for (k, o) in o.chunks_mut(32).enumerate() {
                let (i0, j) = (k * 32, j as f64);
                // nhìn từ xa hơn thì một pixel ở đây gom nhiều pixel của ảnh trống: lấy trung bình, không thì nét kẻ mảnh bị răng cưa
                let co = self.co_lai(&g, i0 as f64 + 16.0, j);
                if co == (1, 1) {
                    o.iter_mut().enumerate().for_each(|(i, o)| *o = (lay((i0 + i) as f64, j) + 0.5).clamp(0.0, 255.0) as u8);
                    continue;
                }
                let (nx, ny) = (co.0 as f64, co.1 as f64);
                for (i, o) in o.iter_mut().enumerate() {
                    let mut s = 0.0;
                    for b in 0..co.1 {
                        for a in 0..co.0 {
                            s += lay((i0 + i) as f64 + (a as f64 + 0.5) / nx - 0.5, j + (b as f64 + 0.5) / ny - 0.5);
                        }
                    }
                    *o = (s / (nx * ny) as f32 + 0.5).clamp(0.0, 255.0) as u8;
                }
            }
        });
        y
    }

    /// Quanh pixel (i, j) của góc nhìn mới, ảnh trống bị co lại mấy lần theo chiều ngang và chiều dọc; gần như không co thì (1, 1). g: góc nhìn mới sang ảnh trống.
    fn co_lai(&self, g: &M3, i: f64, j: f64) -> (usize, usize) {
        let (a, w) = (&self.anh, g[6] * i + g[7] * j + g[8]);
        let (o, p, q) = (chieu(g, i, j), chieu(g, i + 1.0, j), chieu(g, i, j + 1.0));
        // ngoài ảnh trống thì không có gì để lấy
        if w.abs() < 1e-9 || !(o.0 > -64.0 && o.1 > -64.0 && o.0 < a.w as f64 + 64.0 && o.1 < a.h as f64 + 64.0) {
            return (1, 1);
        }
        let n = |p: (f64, f64)| {
            let t = (p.0 - o.0).hypot(p.1 - o.1);
            if t > 1.3 { (t.ceil() as usize).min(5) } else { 1 }
        };
        (n(p), n(q))
    }

    /// Mặt gỗ trống nhìn từ thế mới: lưới của ảnh gỗ trống nằm ở h, ảnh cỡ w x hh.
    pub fn nhin(&self, h: &M3, w: usize, hh: usize) -> AnhYuv {
        let y = self.nhin_y(h, w, hh);
        let g = nhan(&self.luoi.h, &nghich_dao(h));
        let a = &self.anh;
        let mut uv = vec![0u8; w * hh / 2];
        let (cw, ch) = (a.w / 2, a.h / 2);
        let lay = |i: f64, j: f64| {
            let (u, v) = chieu(&g, i, j);
            let (u, v) = (((u - 0.5) / 2.0).clamp(0.0, cw as f64 - 1.001) as f32, ((v - 0.5) / 2.0).clamp(0.0, ch as f64 - 1.001) as f32);
            let (x, z) = (u as usize, v as usize);
            let (p, q) = (u - x as f32, v - z as f32);
            [0, 1].map(|c| {
                let f = |x: usize, z: usize| a.uv[z * a.w + 2 * x + c] as f32;
                (f(x, z) * (1.0 - p) + f(x + 1, z) * p) * (1.0 - q) + (f(x, z + 1) * (1.0 - p) + f(x + 1, z + 1) * p) * q
            })
        };
        uv.par_chunks_mut(w).enumerate().for_each(|(j, o)| {
            for (k, o) in o.chunks_mut(32).enumerate() {
                let (i0, j) = ((k * 32) as f64 + 0.5, 2.0 * j as f64 + 0.5);
                let (nx, ny) = self.co_lai(&g, i0 + 16.0, j);
                for (i, o) in o.chunks_exact_mut(2).enumerate() {
                    let mut s = [0f32; 2];
                    for b in 0..ny {
                        for a in 0..nx {
                            let t = lay(i0 + 2.0 * i as f64 + 2.0 * ((a as f64 + 0.5) / nx as f64 - 0.5), j + 2.0 * ((b as f64 + 0.5) / ny as f64 - 0.5));
                            (s[0], s[1]) = (s[0] + t[0], s[1] + t[1]);
                        }
                    }
                    let n = (nx * ny) as f32;
                    (o[0], o[1]) = ((s[0] / n + 0.5) as u8, (s[1] / n + 0.5) as u8);
                }
            }
        });
        AnhYuv { w, h: hh, y, uv }
    }
}

/// Ảnh xám 0..255 cho phần tìm lưới (camera gửi dải hẹp 16..235).
pub fn xam(a: &AnhYuv) -> Xam {
    Xam { w: a.w, h: a.h, d: a.y.par_iter().with_min_len(1 << 16).map(|y| (*y as f32 - 16.0) * (255.0 / 219.0)).collect() }
}

/// Khung cắt quanh tấm gỗ trên ảnh trọn khung: x0, y0, rộng, cao. Phía sau chừa đủ chỗ cho vật cao 13 ô đứng sát mép xa.
pub fn khung_cat(l: &Luoi, w: usize, h: usize) -> [usize; 4] {
    let mut b = [f64::MAX, f64::MAX, f64::MIN, f64::MIN];
    for x in [-2.5, l.cot as f64 + 2.5] {
        for y in [-1.5, l.hang as f64 + 1.0] {
            let (u, v) = chieu(&l.h, x, y);
            b = [b[0].min(u), b[1].min(v), b[2].max(u), b[3].max(v)];
        }
    }
    let f = |v: f64, d: f64, tran: usize| ((v + d).trunc().clamp(0.0, tran as f64) as usize) & !1;
    let (x0, y0, x1, y1) = (f(b[0], -60.0, w), f(b[1], -290.0, h), f(b[2], 60.0, w), f(b[3], 30.0, h));
    [x0, y0, x1 - x0, y1 - y0]
}

/// Mọi thứ cố định khi tấm gỗ và camera nằm yên.
pub struct Canh {
    pub luoi: Luoi,
    pub tt: TuThe,
    pub w: usize,
    pub h: usize,
    pub chuan: Chuan,
    /// Phần ảnh đưa vào mạng đo độ sâu: x0, y0, rộng, cao
    pub khung_sau: [f64; 4],
    /// Đổi toạ độ trên lưới này sang toạ độ gắn liền với tấm gỗ (theo ảnh gỗ trống)
    pub den_go: M3,
    /// Pixel nào có hình thật (nửa độ phân giải): khử méo xong thì sát mép ảnh có chỗ trống
    pub hop_le: Vec<u8>,
    /// Sát chỗ hết hình (nửa độ phân giải): thứ gì chạm vào đó thì còn phần chưa thấy
    pub bien: Vec<u8>,
    hi: M3,
}

impl Canh {
    /// luoi, k: của phần ảnh đã cắt `anh`.
    pub fn moi(luoi: Luoi, k: &M3, anh: &AnhYuv, go: &GoTrong) -> Canh {
        let (den_go, nen) = go.huong(&luoi, anh);
        Canh::tu_nen(luoi, k, den_go, nen, MatNen::GO, vec![1; anh.w / 2 * (anh.h / 2)])
    }

    /// Cảnh của camera gắn cố định nhìn tờ giấy: toạ độ đã biết sẵn nên không phải đoán mặt nền xoay hướng nào. co_hinh(u, v): pixel của ảnh này, và chỗ ứng
    /// với nó trên ảnh giấy trống (truyền vào ma trận đổi), có hình thật không.
    pub fn co_dinh(luoi: Luoi, k: &M3, (w, h): (usize, usize), go: &GoTrong, co_hinh: impl Fn(&M3, f64, f64) -> bool + Sync) -> Canh {
        let doi = nhan(&go.luoi.h, &nghich_dao(&luoi.h));
        let hw = w / 2;
        let mut hop_le = vec![0u8; hw * (h / 2)];
        hop_le.par_chunks_mut(hw).enumerate().for_each(|(j, o)| o.iter_mut().enumerate().for_each(|(i, o)| *o = co_hinh(&doi, 2.0 * i as f64 + 0.5, 2.0 * j as f64 + 0.5) as u8));
        let mot = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
        Canh::tu_nen(luoi, k, mot, go.nhin(&luoi.h, w, h), MatNen::GIAY, hop_le)
    }

    /// Như `co_dinh`, nhưng ảnh giấy trống đã được dựng sẵn cho đúng góc nhìn này.
    pub fn co_san(luoi: Luoi, k: &M3, nen: AnhYuv, co_hinh: impl Fn(f64, f64) -> bool + Sync) -> Canh {
        let hw = nen.w / 2;
        let mut hop_le = vec![0u8; hw * (nen.h / 2)];
        hop_le.par_chunks_mut(hw).enumerate().for_each(|(j, o)| o.iter_mut().enumerate().for_each(|(i, o)| *o = co_hinh(2.0 * i as f64 + 0.5, 2.0 * j as f64 + 0.5) as u8));
        Canh::tu_nen(luoi, k, [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0], nen, MatNen::GIAY, hop_le)
    }

    fn tu_nen(luoi: Luoi, k: &M3, den_go: M3, nen: AnhYuv, loai: MatNen, hop_le: Vec<u8>) -> Canh {
        let (w, h) = (nen.w, nen.h);
        let (c, r) = (luoi.cot as f64, luoi.hang as f64);
        let goc: Vec<(f64, f64)> = [(-LE, -LE), (c + LE, -LE), (c + LE, r + LE), (-LE, r + LE)].iter().map(|&(x, y)| {
            let (u, v) = chieu(&luoi.h, x, y);
            ((u - 0.5) / 2.0, (v - 0.5) / 2.0)
        }).collect();
        let (hw, hh) = (w / 2, h / 2);
        let mut vung = vec![0u8; hw * hh];
        to_da_giac(&[goc], hw, hh, 0, 0, |j, a, b| vung[j * hw + a..j * hw + b].fill(1));
        vung.iter_mut().zip(&hop_le).for_each(|(v, t)| *v &= t);
        let bien: Vec<u8> = (0..hw * hh).map(|k| (hop_le[k] == 0 || k % hw == 0 || k % hw == hw - 1 || k / hw == 0 || k / hw == hh - 1) as u8).collect();
        // mạng chạy với khung 4:3 có trọn tấm gỗ và chỗ phía sau
        let kw = (h as f64 * 4.0 / 3.0).min(w as f64);
        let giua = 0.5 * (chieu(&luoi.h, 0.0, 0.0).0 + chieu(&luoi.h, c, 0.0).0);
        Canh {
            tt: TuThe::tu_h(&luoi.h, k),
            chuan: Chuan::moi_nen(nen, vung, loai),
            khung_sau: [(giua - 0.5 * kw).clamp(0.0, w as f64 - kw), 0.0, kw, h as f64],
            hi: nghich_dao(&luoi.h),
            bien: no(&bien, hw, hh, 3, 3),
            luoi, w, h, den_go, hop_le,
        }
    }

    /// Đổi toạ độ trên lưới của cảnh cũ sang lưới của cảnh này, với cùng một chỗ trên tấm gỗ.
    pub fn tu(&self, cu: &Canh) -> M3 {
        nhan(&nghich_dao(&self.den_go), &cu.den_go)
    }

    /// Mảng này là vật, là tay (hay thứ gì thò từ ngoài vào), hay chỉ là thứ nằm lấn ở rìa như cái kẹp của tấm gỗ?
    pub fn xep(&self, m: &Manh) -> Loai {
        let (c, r) = (self.luoi.cot as f64 + LE, self.luoi.hang as f64 + LE);
        // vào sâu nhất bao nhiêu ô; những điểm chạm mép gần, trái, phải; số điểm chỉ chạm mép xa
        let (mut sau, mut gan, mut xa) = (0.0f64, vec![], 0);
        for p in &m.vien[0] {
            let (x, y) = chieu(&self.hi, p.0, p.1);
            let q = (x + LE).min(c - x).min(y + LE);
            sau = sau.max(q.min(r - y));
            if q < 0.45 {
                gan.push(*p);
            } else if r - y < 0.45 {
                xa += 1;
            }
        }
        if sau < 0.9 {
            Loai::Ria
        } else if !m.cham_mep {
            Loai::Vat
        } else if xa > gan.len() && gan.len() <= 4.max(m.vien[0].len() / 25) || chan_ben_trong(&m.vien[0], &gan) {
            // chỉ chạm mép xa, hoặc chỉ phần thân trên vắt qua mép bên: vật cao đứng gần đó. Nhưng đỏ như da thì còn phải xem lại
            if m.da > 0.4 && sau > 1.5 { Loai::Nghi } else { Loai::Vat }
        } else {
            Loai::Ngoai
        }
    }
}

/// Vật cao đứng gần mép thì trên ảnh thân nó vắt qua mép gỗ, nhưng chân ở hẳn bên trong và chỗ vắt qua nằm ngay phía trên chân.
/// Tay thò vào thì khác: chỗ chạm mép nằm lệch hẳn sang một bên so với đầu ngón.
fn chan_ben_trong(vien: &[(f64, f64)], cham: &[(f64, f64)]) -> bool {
    let (tren, duoi) = vien.iter().fold((f64::MAX, f64::MIN), |t, p| (t.0.min(p.1), t.1.max(p.1)));
    let cao = duoi - tren;
    let (a, b) = vien.iter().filter(|p| p.1 > duoi - 0.2 * cao).fold((f64::MAX, f64::MIN), |t, p| (t.0.min(p.0), t.1.max(p.0)));
    let le = 0.1 * (b - a);
    cham.iter().all(|p| p.1 < duoi - 0.4 * cao && p.0 > a - le && p.0 < b + le)
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Loai {
    Vat,
    /// Tay, hay thứ gì thò từ ngoài vào
    Ngoai,
    /// Thứ nằm lấn ở rìa
    Ria,
    /// Dáng như vật đứng gần mép nhưng màu như da: chỉ nhận là vật khi khớp hẳn một khối đơn
    Nghi,
}

/// Cạnh khối vuông dùng để xét chuyển động (pixel).
pub const O: usize = 8;
/// Cộng dồn tối đa chừng này khung.
const DON: u16 = 8;

/// Lọc nhiễu theo thời gian: chỗ nào nằm yên thì lấy trung bình vài khung gần nhất, chỗ nào đang động thì lấy khung mới nhất.
#[derive(Default)]
pub struct Loc {
    w: usize,
    h: usize,
    pub bw: usize,
    pub bh: usize,
    /// Trung bình x 64
    y: Vec<u16>,
    uv: Vec<u16>,
    /// Mức sáng đã nhớ của mỗi khối
    muc: Vec<f32>,
    truoc: Vec<f32>,
    /// Khối này đã yên bao nhiêu khung
    pub yen: Vec<u16>,
    /// Nhiễu theo thời gian của trung bình một khối (độ lệch chuẩn, nấc sáng). Phòng càng tối càng lớn
    pub nhieu: f32,
    /// Bao nhiêu khung từ lần đổi sáng gần nhất
    gop: u16,
}

/// Camera tự chỉnh sáng, hay đèn chớp, thì cả khung hình sáng tối đi cùng một kiểu dù chẳng có gì động (đo trên phim: một khung vọt lên 4% rồi về mức mới).
/// Mỗi mức sáng cũ (chia thành BAC bậc) giờ thành mức nào: số ở giữa của mọi khối thuộc bậc đó. Trả về hàm đổi mức cũ sang mức mới.
const BAC: usize = 16;
fn doi_sang(tb: &[f32], muc: &[f32]) -> impl Fn(f32) -> f32 {
    let mut d: Vec<Vec<f32>> = vec![vec![]; BAC];
    tb.iter().zip(muc).step_by(3).for_each(|(a, b)| d[(b.max(0.0) as usize / (256 / BAC)).min(BAC - 1)].push(a - b));
    let giua: Vec<Option<f32>> = d.iter_mut().map(|v| {
        let n = v.len() / 2;
        (v.len() >= 24).then(|| *v.select_nth_unstable_by(n, f32::total_cmp).1)
    }).collect();
    // bậc ít khối quá thì theo bậc gần nhất
    let lech: Vec<f32> = (0..BAC).map(|i| (0..BAC).filter_map(|j| giua[j].map(|v| (i.abs_diff(j), v))).min_by_key(|t| t.0).map_or(0.0, |t| t.1)).collect();
    move |m: f32| {
        let t = (m / (256 / BAC) as f32 - 0.5).clamp(0.0, (BAC - 1) as f32);
        let i = (t as usize).min(BAC - 2);
        m + lech[i] + (t - i as f32) * (lech[i + 1] - lech[i])
    }
}

/// Khối đổi sáng quá chừng này nấc, và quá chừng này lần nhiễu, mới có thể là chuyển động.
const DONG_IT_NHAT: f32 = 3.0;
const DONG_NHIEU: f32 = 4.5;

impl Loc {
    /// Trung bình từng khối của lớp Y.
    fn khoi(&self, a: &AnhYuv) -> Vec<f32> {
        let (w, bw) = (self.w, self.bw);
        let mut tb = vec![0f32; bw * self.bh];
        tb.par_chunks_mut(bw).enumerate().for_each(|(j, tb)| {
            let y = &a.y[j * O * w..((j + 1) * O * w).min(a.y.len())];
            let mut s = vec![0u32; bw];
            for r in y.chunks_exact(w) {
                for (s, k) in s.iter_mut().zip(r.chunks(O)) {
                    *s += k.iter().map(|v| *v as u32).sum::<u32>();
                }
            }
            for (i, (t, s)) in tb.iter_mut().zip(s).enumerate() {
                *t = s as f32 / ((y.len() / w) * (w - i * O).min(O)) as f32;
            }
        });
        tb
    }

    /// Thêm một khung. Trả về ảnh đã lọc.
    pub fn them(&mut self, a: &AnhYuv, ra: &mut AnhYuv) {
        let dau = (self.w, self.h) != (a.w, a.h);
        if dau {
            let (bw, bh) = (a.w.div_ceil(O), a.h.div_ceil(O));
            *self = Loc { w: a.w, h: a.h, bw, bh, y: vec![0; a.w * a.h], uv: vec![0; a.w * a.h / 2], muc: vec![-1e4; bw * bh], truoc: vec![], yen: vec![0; bw * bh], nhieu: 0.5, gop: 0 };
        }
        let tb = self.khoi(a);
        if !dau {
            // khác nhau giữa hai khung liền nhau: phần lớn các khối nằm yên nên số ở giữa chính là nhiễu
            let mut d: Vec<f32> = tb.iter().zip(&self.truoc).map(|(a, b)| (a - b).abs()).collect();
            let n = d.len() / 2;
            let g = *d.select_nth_unstable_by(n, f32::total_cmp).1 / 0.954;
            self.nhieu += 0.1 * (g.min(3.0) - self.nhieu);
        }
        let nguong = DONG_IT_NHAT.max(DONG_NHIEU * self.nhieu);
        // so với mức đã nhớ chứ không so khung liền trước: đổi từ từ vẫn nhận ra
        let mut lech: Vec<f32> = tb.iter().zip(&self.muc).map(|(a, b)| (a - b).abs()).collect();
        let (bw, bh) = (self.bw, self.bh);
        // quá nhiều khối cùng đổi: đổi sáng cả khung, hay camera bị lay? Bù phần đổi sáng rồi xem lại, lay camera thì bù xong các mép vẫn lệch
        let nhieu_dong = |l: &[f32]| l.iter().filter(|l| **l > nguong).count();
        let mut doi_muc = false;
        if !dau && nhieu_dong(&lech) > bw * bh / 4 {
            let f = doi_sang(&tb, &self.muc);
            let bu: Vec<f32> = self.muc.iter().map(|m| f(*m)).collect();
            let moi: Vec<f32> = tb.iter().zip(&bu).map(|(a, b)| (a - b).abs()).collect();
            if 4 * nhieu_dong(&moi) < nhieu_dong(&lech) {
                (lech, self.muc, doi_muc) = (moi, bu, true);
            }
        }
        for k in 0..bw * bh {
            // nhiễu lẻ loi một khối thì bỏ qua; vật động thì ít nhất hai khối sát nhau cùng đổi
            let dong = lech[k] > nguong && (lech[k] > 1.8 * nguong || {
                let (i, j) = (k % bw, k / bw);
                (j.saturating_sub(1)..(j + 2).min(bh)).any(|y| (i.saturating_sub(1)..(i + 2).min(bw)).any(|x| y * bw + x != k && lech[y * bw + x] > nguong))
            });
            if dong {
                (self.yen[k], self.muc[k]) = (0, tb[k]);
            } else {
                self.yen[k] = self.yen[k].saturating_add(1);
                self.muc[k] += (tb[k] - self.muc[k]) / (self.yen[k] + 1).min(16) as f32;
            }
        }
        // sáng tối đã khác thì các khung cũ không trung bình chung với khung này được nữa
        self.gop = if doi_muc { 0 } else { self.gop.saturating_add(1) };
        let gop = self.gop;
        self.truoc = tb;
        (ra.w, ra.h) = (a.w, a.h);
        ra.y.resize(a.y.len(), 0);
        ra.uv.resize(a.uv.len(), 0);
        let w = self.w;
        self.y.par_chunks_mut(w * O).zip(self.uv.par_chunks_mut(w * O / 2)).zip(ra.y.par_chunks_mut(w * O)).zip(ra.uv.par_chunks_mut(w * O / 2)).zip(self.yen.par_chunks(bw))
            .enumerate().for_each(|(j, ((((ty, tuv), ry), ruv), yen))| {
                let (sy, suv) = (&a.y[j * O * w..][..ty.len()], &a.uv[j * O * w / 2..][..tuv.len()]);
                for (t, s, r) in [(ty, sy, ry), (tuv, suv, ruv)] {
                    for ((t, s), r) in t.chunks_exact_mut(w).zip(s.chunks_exact(w)).zip(r.chunks_exact_mut(w)) {
                        for (((t, s), r), yen) in t.chunks_mut(O).zip(s.chunks(O)).zip(r.chunks_mut(O)).zip(yen) {
                            tron(t, s, r, (yen + 1).min(gop + 1).min(DON));
                        }
                    }
                }
            });
    }

    /// Mọi khối trong khung pixel này đã yên ít nhất mấy khung.
    pub fn yen_trong(&self, x0: usize, y0: usize, x1: usize, y1: usize) -> u16 {
        (y0 / O..(y1.div_ceil(O)).min(self.bh)).flat_map(|j| (x0 / O..(x1.div_ceil(O)).min(self.bw)).map(move |i| j * self.bw + i)).map(|k| self.yen[k]).min().unwrap_or(0)
    }
}

/// Trung bình trượt của n khung: t += (s - t) / n, với t là trung bình x 64.
#[inline]
fn tron(t: &mut [u16], s: &[u8], r: &mut [u8], n: u16) {
    if n <= 1 {
        for ((t, s), r) in t.iter_mut().zip(s).zip(r) {
            *t = (*s as u16) << 6;
            *r = *s;
        }
        return;
    }
    let k = 65536 / n as i32;
    for ((t, s), r) in t.iter_mut().zip(s).zip(r) {
        let v = *t as i32 + ((((*s as i32) << 6) - *t as i32) * k >> 16);
        *t = v as u16;
        *r = ((v + 32) >> 6).min(255) as u8;
    }
}

#[cfg(test)]
mod thu {
    use super::*;

    #[test]
    fn loc_nhieu_va_nhan_chuyen_dong() {
        let (w, h) = (160, 96);
        let mut n = 7u32;
        let mut ngau = || {
            n ^= n << 13;
            n ^= n >> 17;
            n ^= n << 5;
            (n % 9) as i32 - 4
        };
        let mut l = Loc::default();
        let mut ra = AnhYuv::default();
        for _ in 0..12 {
            let a = AnhYuv { w, h, y: (0..w * h).map(|_| (120 + ngau()) as u8).collect(), uv: vec![130; w * h / 2] };
            l.them(&a, &mut ra);
        }
        let s = ra.y.iter().map(|v| (*v as f64 - 120.0).powi(2)).sum::<f64>() / ra.y.len() as f64;
        assert!(s.sqrt() < 1.3, "còn nhiễu {}", s.sqrt());
        assert!(l.yen_trong(0, 0, w, h) >= 10);
        let mut a = AnhYuv { w, h, y: vec![120; w * h], uv: vec![130; w * h / 2] };
        (40..56).for_each(|j| a.y[j * w + 64..j * w + 80].fill(180));
        l.them(&a, &mut ra);
        assert_eq!((l.yen_trong(64, 40, 80, 56), ra.y[45 * w + 70]), (0, 180));
        assert!(l.yen_trong(0, 0, 60, 96) >= 11);
    }

    #[test]
    fn phong_toi_khong_tuong_nham_la_dong() {
        // nhiễu của phòng tối: cả khối cùng dao động cỡ 1 nấc, không chỉ từng pixel
        let (w, h) = (320, 240);
        let mut n = 7u64;
        let mut ngau = || {
            n = n.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (0..4).map(|i| (n >> (8 * i + 30) & 255) as f32 / 255.0 - 0.5).sum::<f32>() * 1.73
        };
        let (mut l, mut ra, mut dong) = (Loc::default(), AnhYuv::default(), 0);
        for i in 0..200 {
            let muc: Vec<f32> = (0..(w / 8) * (h / 8)).map(|_| ngau()).collect();
            let a = AnhYuv { w, h, y: (0..w * h).map(|k| (90.0 + muc[k / w / 8 * (w / 8) + k % w / 8] + 0.8 * ngau()).round() as u8).collect(), uv: vec![128; w * h / 2] };
            l.them(&a, &mut ra);
            if i > 20 {
                dong += l.yen.iter().filter(|y| **y == 0).count();
            }
        }
        assert!((0.6..1.6).contains(&l.nhieu), "{}", l.nhieu);
        assert!(dong <= 4, "{dong} khối bị tưởng nhầm là động trong 180 khung");
    }

    #[test]
    fn camera_tu_chinh_sang_khong_phai_la_dong() {
        // nền có đủ chỗ sáng tối và nhiều mép; một khung vọt sáng 4% rồi về mức mới, như phim thật
        let (w, h) = (640, 480);
        let nen = |x: usize, y: usize| 60.0 + 110.0 * (((x / 40 + y / 40) % 2) as f64) + 25.0 * ((x as f64) * 0.02).sin();
        let ve = |g: f64, dx: usize, vat: bool| AnhYuv { w, h, y: (0..w * h).map(|k| {
            let (x, y) = (k % w, k / w);
            if vat && (300..340).contains(&x) && (200..240).contains(&y) { 230 } else { (16.0 + (nen(x + dx, y) - 16.0) * g).round() as u8 }
        }).collect(), uv: vec![128; w * h / 2] };
        let (mut l, mut ra) = (Loc::default(), AnhYuv::default());
        (0..20).for_each(|_| l.them(&ve(1.0, 0, false), &mut ra));
        l.them(&ve(1.045, 0, false), &mut ra);
        assert!(l.yen_trong(0, 0, w, h) >= 20, "vọt sáng mà tưởng là động");
        // ảnh lọc theo ngay mức sáng mới, không pha với các khung cũ
        assert!(ra.y.iter().zip(&ve(1.045, 0, false).y).all(|(a, b)| a.abs_diff(*b) <= 1));
        l.them(&ve(0.99, 0, false), &mut ra);
        assert!(l.yen_trong(0, 0, w, h) >= 21);
        // vừa đổi sáng vừa có vật đặt vào: chỉ chỗ vật là động
        l.them(&ve(1.045, 0, true), &mut ra);
        assert_eq!(l.yen_trong(304, 208, 336, 232), 0);
        assert!(l.yen_trong(0, 0, 280, h) >= 22);
        // camera bị lay thì các mép lệch hết: vẫn là động
        l.them(&ve(1.045, 14, true), &mut ra);
        assert!(l.yen.iter().filter(|y| **y == 0).count() > l.yen.len() / 4);
    }

    #[test]
    fn anh_go_trong_dua_ve_goc_nhin_moi() {
        let tt = crate::khop::camera_thu();
        let h = tt.h_tai(0.0);
        let sang = |x: f64, y: f64| 120.0 + 40.0 * (x * 1.3).sin() * (y * 0.9).cos();
        let ve = |h: &M3| {
            let hi = nghich_dao(h);
            let (w, c) = (1200, 800);
            AnhYuv { w, h: c, y: (0..w * c).map(|k| { let (x, y) = chieu(&hi, (k % w) as f64, (k / w) as f64); sang(x, y).round() as u8 }).collect(), uv: vec![128; w * c / 2] }
        };
        let (s, c) = 0.1f64.sin_cos();
        let h2 = nhan(&h, &[c, -s, 0.4, s, c, -0.3, 0.0, 0.0, 1.0]);
        let luoi = |h: M3| Luoi { h, cot: 19, hang: 26 };
        let (a, b) = (GoTrong { anh: ve(&h), luoi: luoi(h) }, ve(&h2));
        let r = a.nhin(&h2, 1200, 800);
        let hi = nghich_dao(&h2);
        let (mut e, mut n) = (0.0, 0);
        for k in (0..1200 * 800).step_by(37) {
            let (x, y) = chieu(&hi, (k % 1200) as f64, (k / 1200) as f64);
            if (1.0..18.0).contains(&x) && (1.0..20.0).contains(&y) {
                e += (r.y[k] as f64 - b.y[k] as f64).abs();
                n += 1;
            }
        }
        assert!(e / (n as f64) < 0.8, "{}", e / n as f64);
        // nhận ra tấm gỗ đã bị xoay nửa vòng, hay xoay vuông góc
        assert!((a.huong(&luoi(h2), &b).0[0] - 1.0).abs() < 1e-9);
        for (n, cot, hang) in [(1, 26, 19), (2, 19, 26), (3, 26, 19)] {
            let q = xoay_vuong(n, cot as f64, hang as f64);
            // tấm gỗ xoay quanh tâm: lưới mới đặt lại trục theo hướng nhìn
            let l = Luoi { h: nhan(&h, &[1.0, 0.0, 9.5 - cot as f64 / 2.0, 0.0, 1.0, 13.0 - hang as f64 / 2.0, 0.0, 0.0, 1.0]), cot, hang };
            let nhin = ve(&nhan(&l.h, &nghich_dao(&q)));
            let (t, nen) = a.huong(&l, &nhin);
            assert!(t.iter().zip(&q).all(|(a, b)| (a - b).abs() < 1e-9), "{n}: {t:?}");
            let (u, v) = chieu(&l.h, 8.0, 9.0);
            let k = v as usize * 1200 + u as usize;
            assert!((nen.y[k] as i32 - nhin.y[k] as i32).abs() < 6);
        }
    }
}
