//! Theo dõi vật qua các khung hình.
//!
//! Dựng hình 3D từ đầu tốn vài trăm mili giây, nên chỉ làm một lần khi vật nằm yên. Sau đó dáng coi như đã biết: vật bị đẩy, xoay, nhấc lên
//! thì chỉ dò lại chỗ đứng và góc xoay sao cho bóng của nó trùng mặt nạ, mất cỡ một mili giây. Tay hay tay robot chạm vào vật thì hai mảng
//! dính làm một: phần nào có màu của vật (đã học lúc nó nằm yên) mới tính là vật, phần còn lại coi như chưa rõ.
use crate::anh::{danh_so, mo, no, to_da_giac, Vung};
use crate::hinh_hoc::{chieu, nghich_dao, nhan, nhan_v, TuThe, M3, V3};
use crate::hinh_vat::HinhVat;
use crate::khop::{nelder_mead, CaiDat, Dang, GocNhin, Khoi};
use crate::mat_na::MatNa;
use crate::nep::Nep;
use crate::tach::{AnhYuv, Manh};
use std::collections::VecDeque;
use std::f64::consts::{FRAC_PI_2, PI};
use std::sync::Arc;

/// Chỗ đứng của vật: tâm (x, y), đáy cao z so với mặt gỗ, góc xoay quanh trục đứng. Đơn vị ô và radian.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ViTri {
    pub x: f64,
    pub y: f64,
    pub z: f64,
    pub goc: f64,
}

/// Đưa góc về (-pi, pi].
pub fn gon_goc(a: f64) -> f64 {
    let b = (a + PI).rem_euclid(2.0 * PI) - PI;
    if b <= -PI { PI } else { b }
}

impl HinhVat {
    /// Xoay cũng như không: mọi khối đều tròn quanh cùng một trục.
    pub fn tron(&self) -> bool {
        self.cac.iter().all(|k| !k.co_goc() && (k.p[0] - self.cac[0].p[0]).hypot(k.p[1] - self.cac[0].p[1]) < 0.05)
    }

    /// Xoay bao nhiêu thì trông lại như cũ (radian): 0 là tròn, pi là hình chữ nhật, pi/2 là vuông, 2 pi là không đối xứng.
    pub fn doi_xung(&self) -> f64 {
        if self.tron() {
            return 0.0;
        }
        match (&self.cac[..], self.cac[0].dang) {
            ([k], Dang::Hop | Dang::BauDuc | Dang::Vom) => if (k.p[3] / k.p[4] - 1.0).abs() < 0.04 { FRAC_PI_2 } else { PI },
            ([_], Dang::Nam) => PI,
            _ => 2.0 * PI,
        }
    }

    /// Tách hình thành dáng trong hệ riêng của vật (tâm ở gốc, trục dài theo x) và chỗ đứng.
    pub fn chuan(&self) -> (HinhVat, ViTri) {
        let mut h = self.clone();
        // hộp, bầu dục, vòm: cạnh dài đứng trước
        for k in h.cac.iter_mut().filter(|k| matches!(k.dang, Dang::Hop | Dang::BauDuc | Dang::Vom) && k.p[4] > k.p[3]) {
            k.p.swap(3, 4);
            k.p[2] += FRAC_PI_2;
        }
        let tong: f64 = h.cac.iter().map(|k| k.the_tich()).sum::<f64>().max(1e-9);
        let (x, y) = h.cac.iter().fold((0.0, 0.0), |(x, y), k| {
            // tâm khối của nêm lệch về phía đầu cao
            let d = if k.dang == Dang::Nem { k.p[3] / 6.0 } else { 0.0 };
            let v = k.the_tich() / tong;
            (x + v * (k.p[0] + d * k.p[2].cos()), y + v * (k.p[1] + d * k.p[2].sin()))
        });
        let mut goc = h.cac.iter().find(|k| k.co_goc()).map_or(0.0, |k| k.p[2]);
        if h.tron() {
            goc = 0.0;
        }
        let dx = h.doi_xung();
        if dx > 0.0 && dx < 2.0 * PI {
            goc -= (goc / dx).round() * dx;
        }
        let goc = gon_goc(goc);
        let (s, c) = (-goc).sin_cos();
        for k in &mut h.cac {
            let (a, b) = (k.p[0] - x, k.p[1] - y);
            (k.p[0], k.p[1]) = (a * c - b * s, a * s + b * c);
            if k.co_goc() {
                let r = gon_goc(k.p[2] - goc);
                // khối đối xứng: xoay nửa vòng vẫn là nó, lấy góc nhỏ nhất
                k.p[2] = if k.dang == Dang::Nem { r } else { r - (r / PI).round() * PI };
            }
        }
        (h, ViTri { x, y, z: 0.0, goc })
    }

    /// Các khối khi vật (đang ở hệ riêng) đứng ở chỗ v. Chưa kể độ cao z.
    pub fn dat(&self, v: &ViTri) -> Vec<Khoi> {
        let (s, c) = v.goc.sin_cos();
        self.cac.iter().map(|k| {
            let mut q = *k;
            q.p[0] = v.x + k.p[0] * c - k.p[1] * s;
            q.p[1] = v.y + k.p[0] * s + k.p[1] * c;
            if k.co_goc() {
                q.p[2] += v.goc;
            }
            q
        }).collect()
    }
}

/// Cùng một camera, nhưng toạ độ trên gỗ đổi tên: m đổi toạ độ mới sang toạ độ cũ (xoay quanh trục đứng và dời).
fn doi_truc(tt: &TuThe, m: &M3) -> TuThe {
    let q = [m[0], m[1], 0.0, m[3], m[4], 0.0, 0.0, 0.0, 1.0];
    let d = nhan_v(&tt.r, &[m[2], m[5], 0.0]);
    TuThe { r: nhan(&tt.r, &q), t: [tt.t[0] + d[0], tt.t[1] + d[1], tt.t[2] + d[2]], ..*tt }
}

/// Camera nhìn vật đã nhấc lên z: như camera hạ xuống z.
fn ha(tt: &TuThe, z: f64) -> TuThe {
    let d = nhan_v(&tt.r, &[0.0, 0.0, z]);
    TuThe { t: [tt.t[0] + d[0], tt.t[1] + d[1], tt.t[2] + d[2]], ..*tt }
}

/// Bóng của vật trên ảnh: các đa giác lồi.
pub fn bong(h: &HinhVat, v: &ViTri, tt: &TuThe) -> Bong {
    let t = ha(tt, v.z);
    let o = t.tam();
    h.dat(v).iter().map(|k| k.bong_tt(&t, &o)).collect()
}

/// Bóng của vật lệch mặt nạ bao nhiêu (1 - IoU, chỉ tính chỗ biết rõ).
pub fn lech_bong(h: &HinhVat, v: &ViTri, tt: &TuThe, m: &MatNa) -> f64 {
    let dg = bong(h, v, tt);
    let (mut c, mut r) = if dg.len() == 1 { m.trung(&dg[0]) } else { m.trung_hop(&dg[0], &dg[1..]) };
    if let ([k], true) = (&h.dat(v)[..], h.cac[0].dang == Dang::Vong) {
        let (a, b) = m.trung(&k.bong_lo(&ha(tt, v.z)));
        c -= a;
        r -= b;
    }
    1.0 - c / (r + m.dien_tich - c).max(1e-9)
}

fn tam_mat_na(m: &MatNa) -> (f64, f64) {
    let (mut x, mut y) = (0.0, 0.0);
    for (k, _) in m.m.iter().enumerate().filter(|t| *t.1 > 0) {
        x += (k % m.w) as f64;
        y += (k / m.w) as f64;
    }
    (x / m.dien_tich.max(1.0) + m.x0 as f64, y / m.dien_tich.max(1.0) + m.y0 as f64)
}

/// Tâm và diện tích của đa giác.
fn tam_da_giac(d: &[(f64, f64)]) -> (f64, f64, f64) {
    let (mut s, mut x, mut y) = (0.0, 0.0, 0.0);
    for i in 0..d.len() {
        let (a, b) = (d[i], d[(i + 1) % d.len()]);
        let t = a.0 * b.1 - b.0 * a.1;
        s += t;
        x += (a.0 + b.0) * t;
        y += (a.1 + b.1) * t;
    }
    if s.abs() < 1e-9 { (0.0, 0.0, 0.0) } else { (x / (3.0 * s), y / (3.0 * s), 0.5 * s.abs()) }
}

/// Dò lại chỗ đứng của vật đã biết dáng cho bóng trùng mặt nạ. nhac: cho phép vật rời mặt gỗ. Trả về (chỗ mới, lệch bóng).
pub fn do_cho(h: &HinhVat, cu: &ViTri, tt: &TuThe, m: &MatNa, nhac: bool) -> (ViTri, f64) {
    let tron = h.tron();
    // dời thô theo tâm mặt nạ, trên mặt phẳng ngang qua giữa vật
    let mut dau = *cu;
    if m.ro.iter().zip(&m.m).all(|(r, m)| *r > 0 || *m > 0) {
        let q = bong(h, cu, tt).iter().map(|d| tam_da_giac(d)).fold((0.0, 0.0, 0.0), |a, b| (a.0 + b.0 * b.2, a.1 + b.1 * b.2, a.2 + b.2));
        let hi = nghich_dao(&tt.h_tai(cu.z + 0.5 * h.cao()));
        let (a, b) = (tam_mat_na(m), (q.0 / q.2.max(1e-9), q.1 / q.2.max(1e-9)));
        let (a, b) = (chieu(&hi, a.0, a.1), chieu(&hi, b.0, b.1));
        (dau.x, dau.y) = (cu.x + a.0 - b.0, cu.y + a.1 - b.1);
    }
    let r = h.cac.iter().map(|k| k.p[0].hypot(k.p[1]) + k.ban_kinh()).fold(0.3, f64::max);
    let cham = |t: &[f64]| -> f64 {
        let (goc, z) = (if tron { cu.goc } else { t[2] / r }, if nhac { t[t.len() - 1] } else { cu.z });
        lech_bong(h, &ViTri { x: t[0], y: t[1], z: z.max(0.0), goc }, tt, m) + 0.05 * (-z).max(0.0)
    };
    // góc nhân với bán kính cho cùng cỡ với độ dời
    let chay = |v: &ViTri, buoc: f64, vong: usize| -> (ViTri, f64) {
        let (mut x, mut b) = (vec![v.x, v.y], vec![buoc, buoc]);
        if !tron {
            x.push(v.goc * r);
            b.push(1.5 * buoc);
        }
        if nhac {
            x.push(v.z);
            b.push(4.0 * buoc);
        }
        let (t, e) = nelder_mead(cham, &x, &b, vong, 2e-5);
        (ViTri { x: t[0], y: t[1], z: if nhac { t[t.len() - 1].max(0.0) } else { v.z }, goc: if tron { cu.goc } else { gon_goc(t[2] / r) } }, e)
    };
    // vật có thể đứng yên thật: thử cả chỗ cũ
    let (a, b) = (cham(&diem(cu, r, tron, nhac)), cham(&diem(&dau, r, tron, nhac)));
    let mut kq = chay(if a < b { cu } else { &dau }, 0.15, 90);
    if !tron && kq.1 > 0.06 {
        // xoay nhanh giữa hai khung hình: thử vài góc khác
        let doi_xung = h.doi_xung();
        for k in [1, -1, 2, -2, 3] {
            let d = k as f64 * doi_xung.min(PI) / 6.0;
            let t = chay(&ViTri { goc: cu.goc + d, ..dau }, 0.2, 70);
            if t.1 < kq.1 {
                kq = t;
            }
        }
    }
    chay(&kq.0, -0.05, 70)
}

fn diem(v: &ViTri, r: f64, tron: bool, nhac: bool) -> Vec<f64> {
    let mut x = vec![v.x, v.y];
    if !tron {
        x.push(v.goc * r);
    }
    if nhac {
        x.push(v.z);
    }
    x
}

/// Màu của một vật: bảng đếm thô theo (Y, U, V), học lúc vật nằm yên không bị che.
#[derive(Clone, Default)]
pub struct MauVat {
    co: Vec<bool>,
    pub giua: [f32; 3],
}

#[inline]
fn o_mau(y: u8, u: u8, v: u8) -> usize {
    ((y as usize >> 4) << 10) | ((u as usize >> 3) << 5) | (v as usize >> 3)
}

impl MauVat {
    pub fn hoc(a: &AnhYuv, m: &MatNa) -> MauVat {
        // mép mặt nạ hay lẫn chút gỗ (gỗ lại gần giống màu da tay): lấy phần sâu bên trong, vật mảnh quá thì mới lấy sát mép
        let mut ds = vec![];
        for le in [6, 4, 2] {
            ds = Self::lay_mau(a, m, le);
            if ds.len() >= 300 {
                break;
            }
        }
        let mut dem = vec![[0u32; 4]; 16 * 32 * 32];
        for c in &ds {
            let o = &mut dem[o_mau(c[0], c[1], c[2])];
            o[0] += 1;
            (0..3).for_each(|i| o[i + 1] += c[i] as u32);
        }
        let mut co = vec![false; dem.len()];
        let nguong = (ds.len() as u32 / 200).max(1);
        for o in dem.iter().filter(|o| o[0] >= nguong) {
            let c = [1, 2, 3].map(|i| o[i] as f32 / o[0] as f32);
            // cùng một chỗ trên vật, lúc sáng lúc khuất bóng tay: độ sáng và độ đậm màu cùng nhân một hệ số
            for s in [1.12, 1.0, 0.88, 0.76, 0.64] {
                let c = [16.0 + (c[0] - 16.0) * s, 128.0 + (c[1] - 128.0) * s, 128.0 + (c[2] - 128.0) * s];
                for k in 0..27 {
                    let d = [k / 9 - 1, k / 3 % 3 - 1, k % 3 - 1];
                    let [y, u, v] = [(c[0], d[0], 9.0), (c[1], d[1], 4.5), (c[2], d[2], 4.5)].map(|(c, d, r)| (c + d as f32 * r).clamp(0.0, 255.0) as u8);
                    co[o_mau(y, u, v)] = true;
                }
            }
        }
        let giua = [0, 1, 2].map(|c| {
            let mut v: Vec<u8> = ds.iter().map(|t| t[c]).collect();
            if v.is_empty() {
                return 128.0;
            }
            let k = v.len() / 2;
            *v.select_nth_unstable(k).1 as f32
        });
        MauVat { co, giua }
    }

    /// Màu của các điểm nằm sâu trong mặt nạ ít nhất `le` pixel.
    fn lay_mau(a: &AnhYuv, m: &MatNa, le: usize) -> Vec<[u8; 3]> {
        let mut ds = vec![];
        for j in (le..m.h.saturating_sub(le)).step_by(2) {
            for i in (le..m.w.saturating_sub(le)).step_by(2) {
                let k = j * m.w + i;
                let (x, y) = ((m.x0 + i as i32) as usize, (m.y0 + j as i32) as usize);
                if m.m[k] == 0 || m.m[k - le] == 0 || m.m[k + le] == 0 || m.m[k - le * m.w] == 0 || m.m[k + le * m.w] == 0 || x >= a.w || y >= a.h {
                    continue;
                }
                let q = (y / 2 * (a.w / 2) + x / 2) * 2;
                ds.push([a.y[y * a.w + x], a.uv[q], a.uv[q + 1]]);
            }
        }
        ds
    }

    #[inline]
    pub fn giong(&self, y: u8, u: u8, v: u8) -> bool {
        self.co.get(o_mau(y, u, v)).copied().unwrap_or(false)
    }

    pub fn khac(&self, b: &MauVat) -> f32 {
        let (a, b) = (self.giua, b.giua);
        (0.3 * (a[0] - b[0])).hypot(a[1] - b[1]).hypot(a[2] - b[2])
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum TinhTrang {
    /// Nằm yên, đang nhìn thấy
    Yen = 0,
    /// Đang bị dời
    Dong = 1,
    /// Đã rời mặt gỗ
    Nhac = 2,
    /// Bị che nhiều, giữ số đo cuối cùng
    Che = 3,
}

/// Một góc nhìn cũ của vật (tấm gỗ nằm ở thế khác), để dựng lại hình chính xác hơn.
#[derive(Clone)]
pub struct GocCu {
    pub tt: TuThe,
    pub m: MatNa,
    pub cao: Option<Vec<f32>>,
    pub nep: Option<Arc<Nep>>,
}

/// Một vật lúc công bố ra ngoài.
#[derive(Clone)]
pub struct VatXuat {
    pub so: u32,
    /// Mỗi lần dựng ra một dáng là một số mới, không bao giờ trùng
    pub ban: u32,
    /// Dáng trong hệ riêng của vật
    pub hinh: HinhVat,
    pub vt: ViTri,
    /// Vận tốc: ô/giây theo x, y, z và radian/giây quanh trục đứng
    pub v: [f64; 4],
    pub tinh_trang: TinhTrang,
    /// Thấy lần đầu lúc nào, và lần đo gần nhất lúc nào (bị che thì đứng lại)
    pub tu: f64,
    pub do_luc: f64,
    /// Bóng lệch mặt nạ (1 - IoU)
    pub lech: f64,
    /// Màu chính: Y, U, V
    pub mau: [f32; 3],
    /// Đã nhìn từ mấy góc
    pub so_goc: usize,
}

pub struct Vat {
    pub so: u32,
    ban: u32,
    /// Dáng, trong hệ riêng của vật
    pub hinh: HinhVat,
    pub vt: ViTri,
    pub tinh_trang: TinhTrang,
    /// Vận tốc: ô/giây theo x, y, z và radian/giây quanh trục đứng
    pub v: [f64; 4],
    pub tu: f64,
    /// Lần cuối còn dấu vết (kể cả khi bị che), và lần cuối đo được chỗ đứng
    pub thay: f64,
    do_luc: f64,
    /// Lệch bóng lúc này, và lúc vừa dựng hình
    pub lech: f64,
    pub lech0: f64,
    pub mau: MauVat,
    pub goc: Vec<GocCu>,
    /// Dáng không còn khớp dù vật đã nằm yên: cần dựng lại
    pub can_dung: bool,
    /// Lúc dựng hình, mặt nạ thừa ra ngoài bóng bao nhiêu (so với diện tích bóng)
    thua: f64,
    /// Lúc nằm yên nhìn rõ, bao nhiêu phần bóng là gỗ trống (bóng không bao giờ khít hẳn)
    lo: f64,
    /// Đã xét xong từ lúc chỗ này yên trở lại: chừng nào còn yên thì khỏi xét nữa
    da_xet: bool,
    lich: VecDeque<(f64, ViTri)>,
    dung: f64,
    xau: u32,
}

/// Một mảng, hoặc phần dư của một mảng, chưa biết là vật gì.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ChuaRo {
    pub manh: u8,
    /// Khung pixel của phần chưa rõ: x0, y0, x1, y1
    pub khung: [i32; 4],
    /// Mảng này còn dính vật đã biết
    pub dinh: bool,
}

/// Những gì nhìn thấy ở một khung hình.
pub struct Khung<'a> {
    pub ds: &'a [Manh],
    /// Số của mảng tại từng pixel (0 là mặt gỗ)
    pub nhan: &'a [u8],
    pub anh: &'a AnhYuv,
    /// Vùng gỗ, nửa độ phân giải
    pub vung: &'a [u8],
    /// Mảng thứ i không phải vật nằm trên gỗ: tay, vật thò từ ngoài vào, cái kẹp ở rìa
    pub ngoai: &'a [bool],
    pub tt: &'a TuThe,
    pub luc: f64,
    /// Mọi điểm trong khung pixel này đã yên bao nhiêu khung hình
    pub yen: &'a dyn Fn([i32; 4]) -> u16,
}

impl Khung<'_> {
    #[inline]
    fn so(&self, x: i32, y: i32) -> u8 {
        if x < 0 || y < 0 || x >= self.anh.w as i32 || y >= self.anh.h as i32 { 0 } else { self.nhan[y as usize * self.anh.w + x as usize] }
    }

    #[inline]
    fn tren_go(&self, x: i32, y: i32) -> bool {
        x >= 0 && y >= 0 && x < self.anh.w as i32 && y < self.anh.h as i32 && self.vung[y as usize / 2 * (self.anh.w / 2) + x as usize / 2] > 0
    }

    #[inline]
    fn mau(&self, x: i32, y: i32) -> (u8, u8, u8) {
        let (x, y) = (x as usize, y as usize);
        let q = (y / 2 * (self.anh.w / 2) + x / 2) * 2;
        (self.anh.y[y * self.anh.w + x], self.anh.uv[q], self.anh.uv[q + 1])
    }

    /// Dưới bóng của vật có những mảng nào: phần của từng mảng (0 là gỗ trống), tính theo diện tích phần bóng nằm trên gỗ.
    fn duoi_bong(&self, dg: &[Vec<(f64, f64)>]) -> (Vec<f64>, f64) {
        let mut dem = vec![0f64; self.ds.len() + 1];
        let mut tong = 0.0;
        for d in dg {
            to_da_giac(std::slice::from_ref(d), self.anh.w, self.anh.h, 0, 0, |j, a, b| {
                for i in (a..b).step_by(2) {
                    if self.tren_go(i as i32, j as i32) {
                        dem[self.nhan[j * self.anh.w + i] as usize] += 1.0;
                        tong += 1.0;
                    }
                }
            });
        }
        dem.iter_mut().for_each(|v| *v /= f64::max(tong, 1.0));
        (dem, 2.0 * tong)
    }

    /// Mặt nạ của vật trong mảng số `so`. mau: mảng dính cả thứ khác thì chỉ lấy phần cùng màu với vật, phần còn lại coi như chưa rõ.
    /// khac: bóng của các vật khác, chỗ đó không biết thuộc về ai.
    fn mat_na(&self, so: u8, khung: [i32; 4], mau: Option<&MauVat>, khac: &[&Bong]) -> MatNa {
        let [x0, y0, x1, y1] = khung;
        let (w, h) = ((x1 - x0).max(1) as usize, (y1 - y0).max(1) as usize);
        let (mut m, mut ro) = (vec![0u8; w * h], vec![0u8; w * h]);
        for j in 0..h {
            for i in 0..w {
                let (x, y, k) = (x0 + i as i32, y0 + j as i32, j * w + i);
                let s = self.so(x, y);
                if s == so {
                    let la = mau.is_none_or(|c| {
                        let (a, b, d) = self.mau(x, y);
                        c.giong(a, b, d)
                    });
                    m[k] = la as u8;
                    ro[k] = la as u8;
                } else {
                    // ngoài tấm gỗ thì không có gì để so nên không biết; mảng khác có thể đang che
                    ro[k] = (s == 0 && self.tren_go(x, y)) as u8;
                }
            }
        }
        for d in khac.iter().flat_map(|b| b.iter()) {
            to_da_giac(std::slice::from_ref(d), w, h, x0, y0, |j, a, b| {
                m[j * w + a..j * w + b].fill(0);
                ro[j * w + a..j * w + b].fill(0);
            });
        }
        MatNa::moi(x0, y0, w, h, m, ro)
    }

    /// Phần của mảng `so` nằm ngoài khung này giống màu vật bao nhiêu. Giống nhiều tức là màu không giúp tách vật khỏi tay.
    fn giong_ngoai(&self, so: u8, khung: &[i32; 4], mau: &MauVat) -> f64 {
        let g = &self.ds[so as usize - 1].khung;
        let (mut n, mut t) = (0, 0);
        for y in (2 * g.y0 as i32..2 * g.y1 as i32).step_by(4) {
            for x in (2 * g.x0 as i32..2 * g.x1 as i32).step_by(4) {
                if self.so(x, y) == so && !(khung[0]..khung[2]).contains(&x) | !(khung[1]..khung[3]).contains(&y) {
                    let (a, b, c) = self.mau(x, y);
                    n += 1;
                    t += mau.giong(a, b, c) as i32;
                }
            }
        }
        if n < 30 { 0.0 } else { t as f64 / n as f64 }
    }

    /// Phần của mảng `so` nằm ngoài bóng của các vật đã biết: (tổng số pixel, khung của phần to nhất).
    fn phan_du(&self, so: u8, biet: &[Bong]) -> (f64, Option<[i32; 4]>) {
        let g = &self.ds[so as usize - 1].khung;
        let (w, h) = (g.x1 - g.x0, g.y1 - g.y0);
        let m: Vec<u8> = (0..w * h).map(|k| (self.nhan[2 * (g.y0 + k / w) * self.anh.w + 2 * (g.x0 + k % w)] == so) as u8).collect();
        let (n, v) = du_ngoai(m, w, h, |ve| {
            for d in biet.iter().flatten() {
                let d: Vec<(f64, f64)> = d.iter().map(|p| ((p.0 - 0.5) * 0.5, (p.1 - 0.5) * 0.5)).collect();
                to_da_giac(&[d], w, h, g.x0 as i32, g.y0 as i32, |j, a, b| ve[j * w + a..j * w + b].fill(1));
            }
        });
        let khung = v.map(|v| [v.x0 + g.x0, v.y0 + g.y0, v.x1 + g.x0, v.y1 + g.y0].map(|t| 2 * t as i32));
        (4.0 * n as f64, khung)
    }
}

/// Bóng của một vật: các đa giác lồi.
pub type Bong = Vec<Vec<(f64, f64)>>;

/// Phần của mặt nạ m nằm hẳn ngoài vùng do `ve` tô (nới 2 pixel, bỏ mảnh vụn): (số pixel, vùng to nhất).
fn du_ngoai(mut m: Vec<u8>, w: usize, h: usize, ve: impl FnOnce(&mut [u8])) -> (usize, Option<Vung>) {
    let mut b = vec![0u8; w * h];
    ve(&mut b);
    m.iter_mut().zip(no(&b, w, h, 2, 2)).for_each(|(m, b)| *m &= 1 - b);
    let (_, v) = danh_so(&mo(&m, w, h, 1), w, h, true);
    let v: Vec<Vung> = v.into_iter().filter(|v| v.n >= 40).collect();
    (v.iter().map(|v| v.n).sum(), v.into_iter().max_by_key(|v| v.n))
}

/// Mặt nạ thừa ra ngoài bóng của hình bao nhiêu, so với diện tích bóng.
fn thua(m: &MatNa, dg: &Bong) -> f64 {
    let (w, h) = (m.w.div_ceil(2), m.h.div_ceil(2));
    let nho: Vec<u8> = (0..w * h).map(|k| m.m[2 * (k / w) * m.w + 2 * (k % w)]).collect();
    let n = du_ngoai(nho, w, h, |ve| {
        for d in dg {
            let d: Vec<(f64, f64)> = d.iter().map(|p| ((p.0 - m.x0 as f64) * 0.5, (p.1 - m.y0 as f64) * 0.5)).collect();
            to_da_giac(&[d], w, h, 0, 0, |j, a, b| ve[j * w + a..j * w + b].fill(1));
        }
    }).0;
    4.0 * n as f64 / dien_tich(dg).max(1.0)
}

fn dien_tich(dg: &Bong) -> f64 {
    dg.iter().map(|d| tam_da_giac(d).2).sum()
}

/// Khung chữ nhật bao các đa giác, nới thêm `le` pixel.
fn bao(dg: &[Vec<(f64, f64)>], le: f64) -> [i32; 4] {
    let mut b = [f64::MAX, f64::MAX, f64::MIN, f64::MIN];
    for p in dg.iter().flatten() {
        b = [b[0].min(p.0), b[1].min(p.1), b[2].max(p.0), b[3].max(p.1)];
    }
    [(b[0] - le) as i32, (b[1] - le) as i32, (b[2] + le) as i32 + 1, (b[3] + le) as i32 + 1]
}

/// Không thấy vật chừng này giây thì coi như đã bị lấy đi; nhớ lại thêm chừng kia giây để trả đúng số nếu nó quay lại.
const MAT: f64 = 0.35;
const NHO: f64 = 20.0;
/// Yên chừng này khung thì bộ lọc nhiễu đã ổn định, xét một lần là đủ.
const DU_YEN: u16 = 9;
/// Xê dịch ít hơn chừng này (ô, radian) là do nhiễu.
const NHIEU: (f64, f64) = (0.035, 0.03);

#[derive(Default)]
pub struct SoVat {
    pub ds: Vec<Vat>,
    da_mat: Vec<Vat>,
    ke: u32,
    ban_ke: u32,
}

impl SoVat {
    /// Cập nhật chỗ đứng của các vật theo khung hình mới. Trả về những phần chưa biết là vật gì.
    pub fn cap_nhat(&mut self, k: &Khung) -> Vec<ChuaRo> {
        let n = k.ds.len();
        let mut dang_bong: Vec<Bong> = self.ds.iter().map(|v| bong(&v.hinh, &v.vt, k.tt)).collect();
        // vật cao đứng gần mép xa thì phần lớn bóng nằm ngoài tấm gỗ, chỗ không so được: chỉ tính phần trên gỗ
        let (phu, tren_go): (Vec<Vec<f64>>, Vec<f64>) = dang_bong.iter().map(|d| k.duoi_bong(d)).unzip();
        // mảng nào dính tới những vật nào
        let mut cua: Vec<Vec<usize>> = vec![vec![]; n + 1];
        for (i, p) in phu.iter().enumerate() {
            for s in 1..=n {
                if p[s] > 0.12 {
                    cua[s].push(i);
                }
            }
        }
        let cd = CaiDat::default();
        let mut da_nhan = vec![false; n + 1];
        // mảng nào còn dính vật chưa khớp thì chưa xét phần dư của nó
        let mut chua_yen = vec![false; n + 1];
        for i in 0..self.ds.len() {
            let (p, dg) = (&phu[i], &dang_bong[i]);
            let s = (1..=n).max_by(|&a, &b| p[a].total_cmp(&p[b])).filter(|&s| p[s] > 0.12);
            let dt = tren_go[i].max(1.0);
            // quanh vật không có gì đổi từ lần xét trước thì nó vẫn ở đó, số giữ nguyên tuyệt đối
            let yen = (k.yen)(bao(dg, 8.0));
            if yen >= DU_YEN && self.ds[i].da_xet {
                let v = &mut self.ds[i];
                (v.thay, v.do_luc) = (k.luc, k.luc);
                v.v = [0.0; 4];
                if v.tinh_trang == TinhTrang::Dong {
                    v.tinh_trang = TinhTrang::Yen;
                }
                if let Some(s) = s {
                    da_nhan[s] |= !k.ngoai[s - 1];
                    chua_yen[s] |= v.xau > 0 || v.tinh_trang != TinhTrang::Yen;
                }
                continue;
            }
            self.ds[i].da_xet = yen >= DU_YEN;
            // vật khác dính chung mảng: chỗ thuộc bóng của nó thì không tính cho vật này
            let khac: Vec<&Bong> = s.map_or(vec![], |s| cua[s].iter().filter(|&&j| j != i).map(|&j| &dang_bong[j]).collect());
            let v = &mut self.ds[i];
            let kq = match s {
                Some(s) => {
                    let g = &k.ds[s - 1].khung;
                    let to = 4.0 * g.n as f64;
                    let dinh = k.ngoai[s - 1] || cua[s].len() > 1 || to > 1.35 * dt;
                    // một mình nó: lấy trọn mảng; dính với thứ khác: chỉ lấy phần cùng màu, quanh chỗ cũ
                    let b = bao(dg, 0.35 * dien_tich(dg).sqrt() + 24.0);
                    let kh = if dinh { b } else { let g = [2 * g.x0 as i32 - 6, 2 * g.y0 as i32 - 6, 2 * g.x1 as i32 + 6, 2 * g.y1 as i32 + 6]; [g[0].min(b[0]), g[1].min(b[1]), g[2].max(b[2]), g[3].max(b[3])] };
                    // tay che lên mà cùng màu với vật: không biết đâu là vật. Vật dời chỗ thì ở chỗ cũ phải lộ gỗ ra; chưa lộ thì nó còn ở đó
                    if k.ngoai[s - 1] && p[0] < v.lo + 0.04 && k.giong_ngoai(s as u8, &bao(dg, 0.5 * dien_tich(dg).sqrt() + 10.0), &v.mau) > 0.25 {
                        v.che(k.luc);
                        continue;
                    }
                    let m = k.mat_na(s as u8, kh, dinh.then_some(&v.mau), &khac);
                    let ok = m.dien_tich > if dinh { 0.4 * dt } else { 0.3 * dt };
                    da_nhan[s] = !k.ngoai[s - 1];
                    if !ok && !dinh { None } else { Some((m, dinh, ok)) }
                }
                // cả bóng rơi vào gỗ trống: có khi nó vừa nhảy xa, tìm ở các mảng chưa ai nhận
                None => (1..=n).filter(|&t| cua[t].is_empty() && !k.ngoai[t - 1] && !da_nhan[t]).filter_map(|t| {
                    let g = &k.ds[t - 1].khung;
                    let m = k.mat_na(t as u8, [2 * g.x0 as i32 - 6, 2 * g.y0 as i32 - 6, 2 * g.x1 as i32 + 6, 2 * g.y1 as i32 + 6], None, &[]);
                    let e = v.mau.khac(&MauVat::hoc(k.anh, &m));
                    ((m.dien_tich / dien_tich(dg)).ln().abs() < 0.6 && e < 14.0).then_some((e, t, m))
                }).min_by(|a, b| a.0.total_cmp(&b.0)).map(|(_, t, m)| {
                    da_nhan[t] = true;
                    (m, false, true)
                }),
            };
            let Some((m, dinh, ok)) = kq else {
                s.inspect(|&s| chua_yen[s] = true);
                continue;
            };
            if !ok {
                // bị che gần hết: giữ nguyên chỗ
                v.che(k.luc);
                continue;
            }
            let sai = m.sai(cd.sai_mep);
            let cu = lech_bong(&v.hinh, &v.vt, k.tt, &m);
            let nguong = v.lech0 + 2.5 * sai;
            let dang_yen = v.tinh_trang == TinhTrang::Yen;
            let (mut moi, mut e) = if cu < v.lech0 + 0.7 * sai && dang_yen { (v.vt, cu) } else { do_cho(&v.hinh, &ViTri { z: 0.0, ..v.vt }, k.tt, &m, false) };
            if dang_yen && e > cu - 0.5 * sai && cu < nguong {
                // dời đi cũng không khớp hơn bao nhiêu: ảnh nhiễu làm mép xê dịch chứ vật không nhúc nhích
                (moi, e) = (v.vt, cu);
                v.lech0 += 0.1 * (cu - v.lech0);
            }
            if e > nguong && !dinh {
                // đứng trên mặt gỗ thì không khớp: có thể đã bị nhấc lên
                let t = do_cho(&v.hinh, &ViTri { z: v.vt.z.max(1.0), ..moi }, k.tt, &m, true);
                if t.1 < 0.7 * e && t.0.z > 0.3 {
                    (moi, e) = t;
                }
            }
            if dinh && e > nguong + 0.12 {
                v.che(k.luc);
                continue;
            }
            v.lech = e;
            v.xau = if e > nguong { v.xau + 1 } else { 0 };
            v.dat_cho(moi, k.luc);
            if !dinh && v.tinh_trang == TinhTrang::Yen {
                v.lo += 0.3 * (p[0] - v.lo);
            }
            if let Some(s) = s.filter(|_| v.xau > 0 || v.tinh_trang != TinhTrang::Yen) {
                chua_yen[s] = true;
            }
            dang_bong[i] = bong(&v.hinh, &v.vt, k.tt);
        }
        // mảng to hơn hẳn các vật đã biết trong đó: có vật mới đặt sát bên hoặc che lên
        let mut chua_ro = vec![];
        for s in (1..=n).filter(|&s| !k.ngoai[s - 1] && !chua_yen[s]) {
            if !da_nhan[s] {
                let g = &k.ds[s - 1].khung;
                chua_ro.push(ChuaRo { manh: s as u8, khung: [g.x0, g.y0, g.x1, g.y1].map(|t| 2 * t as i32), dinh: false });
                continue;
            }
            let phep: f64 = cua[s].iter().map(|&i| self.ds[i].thua * dien_tich(&dang_bong[i])).sum();
            if let (n, Some(khung)) = k.phan_du(s as u8, &dang_bong) {
                if n > 1.5 * phep + 200.0 {
                    chua_ro.push(ChuaRo { manh: s as u8, khung, dinh: true });
                }
            }
        }
        // vật không còn dấu vết: đợi một chút rồi mới bỏ
        let luc = k.luc;
        let (con, mat): (Vec<Vat>, Vec<Vat>) = std::mem::take(&mut self.ds).into_iter().partition(|v| luc - v.thay <= MAT);
        self.ds = con;
        self.da_mat.extend(mat);
        self.da_mat.retain(|v| luc - v.thay < NHO);
        for v in &mut self.ds {
            v.can_dung = v.xau >= 4 && luc - v.dung > 0.25 && v.tinh_trang != TinhTrang::Che;
        }
        chua_ro
    }

    /// Khung hình y như khung trước: không vật nào mất đi hay nhúc nhích.
    pub fn van_yen(&mut self, luc: f64) {
        for v in &mut self.ds {
            v.thay = luc;
            if v.tinh_trang != TinhTrang::Che {
                v.do_luc = luc;
            }
        }
    }

    /// Cả tấm gỗ đang bị dời hay bị che: giữ nguyên mọi thứ, chưa coi là mất.
    pub fn giu(&mut self, luc: f64) {
        for v in &mut self.ds {
            v.che(luc);
        }
    }

    /// Nhận một hình vừa dựng xong ở hệ trục tấm gỗ. Trùng chỗ với vật đang có thì sửa dáng của vật đó, giống vật vừa mất thì trả lại số cũ.
    pub fn nhan_hinh(&mut self, h: HinhVat, g: GocNhin, mau: MauVat, luc: f64) -> u32 {
        self.ban_ke += 1;
        let ban = self.ban_ke;
        let (hinh, vt) = h.chuan();
        let lech0 = lech_bong(&hinh, &vt, &g.tt, &g.m);
        let thua = thua(&g.m, &bong(&hinh, &vt, &g.tt));
        let gan = |v: &Vat| (v.vt.x - vt.x).hypot(v.vt.y - vt.y);
        let r = hinh.cac.iter().map(|k| k.ban_kinh()).fold(0.3, f64::max);
        let cu = GocCu { tt: g.tt, m: g.m, cao: g.cao, nep: g.nep };
        // cùng chỗ mà khác hẳn màu: vật cũ đã bị thay bằng vật khác
        if let Some(i) = self.ds.iter().position(|v| gan(v) < 0.5 * r && v.can_dung && v.mau.khac(&mau) > 25.0) {
            let v = self.ds.remove(i);
            self.da_mat.push(v);
        }
        if let Some(v) = self.ds.iter_mut().filter(|v| gan(v) < 0.9 * r + 0.3 && (v.can_dung || gan(v) < 0.5 * r)).min_by(|a, b| gan(a).total_cmp(&gan(b))) {
            v.goc.retain(|c| c.lech(&cu.tt) > 0.15);
            v.goc.insert(0, cu);
            v.goc.truncate(5);
            (v.hinh, v.vt, v.mau, v.lech0, v.lech, v.thua) = (hinh, vt, mau, lech0, lech0, thua);
            (v.can_dung, v.xau, v.v, v.tinh_trang, v.da_xet) = (false, 0, [0.0; 4], TinhTrang::Yen, false);
            v.lich.clear();
            (v.thay, v.do_luc) = (luc, luc);
            v.ban = ban;
            return v.so;
        }
        // giống một vật vừa bị lấy đi: cùng màu, thể tích xấp xỉ
        let tt = |h: &HinhVat| h.cac.iter().map(|k| k.the_tich()).sum::<f64>();
        let giong = |v: &Vat| v.mau.khac(&mau) < 9.0 && (tt(&v.hinh) / tt(&hinh)).ln().abs() < 0.7;
        let so = match (0..self.da_mat.len()).filter(|&i| giong(&self.da_mat[i])).min_by(|&a, &b| self.da_mat[a].mau.khac(&mau).total_cmp(&self.da_mat[b].mau.khac(&mau))) {
            Some(i) => self.da_mat.swap_remove(i).so,
            None => {
                self.ke += 1;
                self.ke
            }
        };
        self.ds.push(Vat { so, ban, hinh, vt, tinh_trang: TinhTrang::Yen, v: [0.0; 4], tu: luc, thay: luc, do_luc: luc, lech: lech0, lech0, mau, goc: vec![cu], can_dung: false, thua, lo: 0.02, da_xet: false, lich: VecDeque::new(), dung: luc - 1.0, xau: 0 });
        self.ds.sort_by_key(|v| v.so);
        so
    }

    /// Tấm gỗ vừa sang thế khác. Vật nằm yên trên gỗ thì vẫn ở chỗ cũ trên gỗ, nhưng hai trục luôn đặt theo hướng nhìn nên có thể đã đổi tên:
    /// `m` đổi toạ độ cũ sang toạ độ mới (xoay chẵn góc vuông và dời).
    pub fn doi_the(&mut self, m: &M3, luc: f64) {
        let goc = m[3].atan2(m[0]);
        let nguoc = nghich_dao(m);
        for v in &mut self.ds {
            v.lich.clear();
            v.v = [0.0; 4];
            v.thay = luc;
            (v.vt.x, v.vt.y) = chieu(m, v.vt.x, v.vt.y);
            v.vt.goc = gon_goc(v.vt.goc + goc);
            for g in &mut v.goc {
                g.tt = doi_truc(&g.tt, &nguoc);
            }
        }
    }
}

impl GocCu {
    pub fn goc_nhin(&self) -> GocNhin {
        GocNhin { nep: self.nep.clone(), ..GocNhin::moi(self.tt, self.m.clone(), self.cao.as_deref()) }
    }

    /// Hai góc nhìn khác nhau bao nhiêu (radian), tính theo hướng nhìn xuống tấm gỗ.
    pub fn lech(&self, t: &TuThe) -> f64 {
        let f = |t: &TuThe| -> V3 { [t.r[6], t.r[7], t.r[8]] };
        let (a, b) = (f(&self.tt), f(t));
        crate::hinh_hoc::cham(&a, &b).clamp(-1.0, 1.0).acos()
    }
}

impl Vat {
    fn che(&mut self, luc: f64) {
        self.da_xet = false;
        self.thay = luc;
        self.tinh_trang = TinhTrang::Che;
        self.v = [0.0; 4];
        self.lich.clear();
    }

    fn dat_cho(&mut self, mut moi: ViTri, luc: f64) {
        // góc: trong các góc trông giống hệt nhau, lấy góc gần góc cũ nhất cho số khỏi nhảy
        let d = self.hinh.doi_xung();
        if d > 0.0 {
            moi.goc -= ((moi.goc - self.vt.goc) / d).round() * d;
        }
        (self.thay, self.do_luc) = (luc, luc);
        let (dx, dg, dz) = ((moi.x - self.vt.x).hypot(moi.y - self.vt.y), (moi.goc - self.vt.goc).abs(), (moi.z - self.vt.z).abs());
        let nhuc_nhich = dx > NHIEU.0 || dg > NHIEU.1 || dz > 0.15;
        if nhuc_nhich {
            self.dung = luc;
            self.vt = moi;
        }
        self.lich.push_back((luc, self.vt));
        while self.lich.front().is_some_and(|t| luc - t.0 > 0.22) {
            self.lich.pop_front();
        }
        // vận tốc: đường thẳng khớp với các chỗ đứng gần đây
        let yen = luc - self.dung > 0.12;
        self.v = [0.0; 4];
        if !yen && self.lich.len() >= 3 {
            let n = self.lich.len() as f64;
            let tb = self.lich.iter().map(|t| t.0).sum::<f64>() / n;
            let s: f64 = self.lich.iter().map(|t| (t.0 - tb).powi(2)).sum();
            if s > 1e-6 {
                for (t, p) in &self.lich {
                    for (v, x) in self.v.iter_mut().zip([p.x, p.y, p.z, p.goc]) {
                        *v += (t - tb) * x / s;
                    }
                }
            }
        }
        self.tinh_trang = if self.vt.z > 0.3 { TinhTrang::Nhac } else if yen { TinhTrang::Yen } else { TinhTrang::Dong };
        self.vt.goc = gon_goc(self.vt.goc);
    }

    pub fn xuat(&self) -> VatXuat {
        VatXuat { so: self.so, ban: self.ban, hinh: self.hinh.clone(), vt: self.vt, v: self.v, tinh_trang: self.tinh_trang, tu: self.tu, do_luc: self.do_luc, lech: self.lech, mau: self.mau.giua, so_goc: self.goc.len() }
    }

    /// Các khối ở chỗ đứng hiện tại (chưa kể độ cao z của vật).
    pub fn khoi(&self) -> Vec<Khoi> {
        self.hinh.dat(&self.vt)
    }
}

#[cfg(test)]
mod thu {
    use super::*;
    use crate::khop::camera_thu;

    fn hop() -> HinhVat {
        HinhVat { cac: vec![Khoi { dang: Dang::Hop, p: [9.0, 12.0, 0.4, 2.0, 4.0, 2.5], lech: 0.0, he: 1.0, lech_bong: 0.0, lech_cao: 0.0 }], lech: 0.0, lech_bong: 0.0, he: 1.0 }
    }

    fn ve(h: &HinhVat, v: &ViTri, tt: &TuThe) -> MatNa {
        let dg = bong(h, v, tt);
        let b = bao(&dg, 8.0);
        let (w, c) = ((b[2] - b[0]) as usize, (b[3] - b[1]) as usize);
        let mut m = vec![0u8; w * c];
        for d in &dg {
            to_da_giac(std::slice::from_ref(d), w, c, b[0], b[1], |j, x, y| m[j * w + x..j * w + y].fill(1));
        }
        MatNa::moi(b[0], b[1], w, c, m, vec![1; w * c])
    }

    #[test]
    fn he_rieng_dat_lai_dung_cho() {
        let h = hop();
        let (r, v) = h.chuan();
        assert!((r.cac[0].p[3] - 4.0).abs() < 1e-9 && r.cac[0].p[0].abs() < 1e-9 && r.cac[0].p[2].abs() < 1e-9);
        assert!((v.goc - (0.4 - FRAC_PI_2)).abs() < 1e-9 || (v.goc - (0.4 + FRAC_PI_2)).abs() < 1e-9);
        for (x, y) in [(9.5, 13.0), (8.0, 11.5), (12.0, 12.0)] {
            let a = h.cac[0].cot(x, y).is_some();
            assert_eq!(a, r.dat(&v)[0].cot(x, y).is_some());
        }
    }

    #[test]
    fn bam_theo_vat_bi_day_va_nhac() {
        let tt = camera_thu();
        let (h, v) = hop().chuan();
        let moi = ViTri { x: v.x + 1.3, y: v.y - 0.8, z: 0.0, goc: v.goc + 0.35 };
        let (t, e) = do_cho(&h, &v, &tt, &ve(&h, &moi, &tt), false);
        assert!((t.x - moi.x).hypot(t.y - moi.y) < 0.03 && (t.goc - moi.goc).abs() < 0.02 && e < 0.02, "{t:?} {moi:?} {e}");
        let cao = ViTri { z: 3.0, ..moi };
        let (t, e) = do_cho(&h, &ViTri { z: 1.0, ..v }, &tt, &ve(&h, &cao, &tt), true);
        assert!((t.x - cao.x).hypot(t.y - cao.y) < 0.15 && (t.z - 3.0).abs() < 0.12 && e < 0.02, "{t:?} {cao:?} {e}");
    }

    #[test]
    fn doi_ten_truc_thi_bong_van_nam_yen() {
        let tt = camera_thu();
        let (h, v) = hop().chuan();
        let mut s = SoVat::default();
        s.nhan_hinh(HinhVat { cac: h.dat(&v), ..hop() }, GocNhin::moi(tt, ve(&h, &v, &tt), None), MauVat::default(), 0.0);
        // trục mới xoay 90 độ: x' = y, y' = 19 - x
        let m = [0.0, 1.0, 0.0, -1.0, 0.0, 19.0, 0.0, 0.0, 1.0];
        s.doi_the(&m, 1.0);
        let q = &s.ds[0];
        assert!((q.vt.x - v.y).abs() < 1e-9 && (q.vt.y - 19.0 + v.x).abs() < 1e-9);
        let (a, b) = (bong(&h, &v, &tt), bong(&q.hinh, &q.vt, &q.goc[0].tt));
        let (a, b) = (tam_da_giac(&a[0]), tam_da_giac(&b[0]));
        assert!((a.0 - b.0).abs() < 1e-6 && (a.1 - b.1).abs() < 1e-6 && (a.2 - b.2).abs() < 1e-3, "{a:?} {b:?}");
    }

    #[test]
    fn vat_moi_dat_sat_vat_cu() {
        let tt = camera_thu();
        let (h, v) = hop().chuan();
        let (w, c) = (1640usize, 1232usize);
        let mau = |k: usize| [[60u8, 100, 190], [180, 160, 90]][k];
        // hai hộp khác màu chạm nhau trên ảnh, vật 2 chưa biết
        let v2 = ViTri { x: v.x + 2.6, y: v.y - 1.0, ..v };
        let (mut anh, vung) = (AnhYuv { w, h: c, y: vec![140; w * c], uv: vec![120; w * c / 2] }, vec![1u8; w * c / 4]);
        let mut nhan = vec![0u8; w * c];
        for (i, v) in [v, v2].iter().enumerate() {
            for d in bong(&h, v, &tt) {
                to_da_giac(&[d], w, c, 0, 0, |j, a, b| {
                    nhan[j * w + a..j * w + b].fill(1);
                    for x in a..b {
                        anh.y[j * w + x] = mau(i)[0];
                        let q = (j / 2 * (w / 2) + x / 2) * 2;
                        (anh.uv[q], anh.uv[q + 1]) = (mau(i)[1], mau(i)[2]);
                    }
                });
            }
        }
        let mut s = SoVat::default();
        let m1 = MatNa::tu_nhan(&nhan, w, c, 1, 4).unwrap();
        // chỉ học màu ở phần của vật 1
        let rieng = ve(&h, &v, &tt);
        s.nhan_hinh(HinhVat { cac: h.dat(&v), ..hop() }, GocNhin::moi(tt, rieng.clone(), None), MauVat::hoc(&anh, &rieng), 0.0);
        let (x, y) = (m1.x0.max(0) as usize / 2, m1.y0.max(0) as usize / 2);
        let g = Vung { x0: x, y0: y, x1: x + m1.w / 2, y1: y + m1.h / 2, n: m1.dien_tich as usize / 4 };
        let ds = [Manh { vien: vec![], khung: g, cham_mep: false, da: 0.0 }];
        let r = s.cap_nhat(&Khung { ds: &ds, nhan: &nhan, anh: &anh, vung: &vung, ngoai: &[false], tt: &tt, luc: 0.03, yen: &|_| 0 });
        assert_eq!(r.len(), 1);
        assert!(r[0].dinh);
        assert!((s.ds[0].vt.x - v.x).hypot(s.ds[0].vt.y - v.y) < 0.05, "{:?}", s.ds[0].vt);
        let (a, b) = (bong(&h, &v2, &tt), r[0].khung);
        let t = tam_da_giac(&a[0]);
        assert!(t.0 > b[0] as f64 && t.0 < b[2] as f64 && t.1 > b[1] as f64 && t.1 < b[3] as f64, "{t:?} {b:?}");
    }

    #[test]
    fn giu_so_khi_vat_tro_lai() {
        let tt = camera_thu();
        let (h, v) = hop().chuan();
        let mat = |v: &ViTri| ve(&h, v, &tt);
        let mau = MauVat { co: vec![], giua: [100.0, 120.0, 150.0] };
        let dat = |v: &ViTri| HinhVat { cac: h.dat(v), ..hop() };
        let mut s = SoVat::default();
        let g = |v: &ViTri| GocNhin::moi(tt, mat(v), None);
        assert_eq!(s.nhan_hinh(dat(&v), g(&v), mau.clone(), 0.0), 1);
        // trống trơn một lúc thì mất
        let (anh, vung) = (AnhYuv { w: 1640, h: 1232, y: vec![90; 1640 * 1232], uv: vec![120; 1640 * 616] }, vec![1u8; 820 * 616]);
        let nhan = vec![0u8; 1640 * 1232];
        for i in 1..20 {
            s.cap_nhat(&Khung { ds: &[], nhan: &nhan, anh: &anh, vung: &vung, ngoai: &[], tt: &tt, luc: i as f64 * 0.05, yen: &|_| 0 });
        }
        assert!(s.ds.is_empty());
        let w = ViTri { x: v.x - 4.0, ..v };
        assert_eq!(s.nhan_hinh(dat(&w), g(&w), mau.clone(), 2.0), 1);
        let w = ViTri { x: v.x + 5.0, ..v };
        assert_eq!(s.nhan_hinh(dat(&w), g(&w), mau, 2.0), 2);
    }
}
