//! Theo dõi vật qua các khung hình.
//!
//! Dựng hình 3D từ đầu tốn vài trăm mili giây, nên chỉ làm một lần khi vật nằm yên. Sau đó dáng coi như đã biết: vật bị đẩy, xoay, nhấc lên
//! thì chỉ dò lại chỗ đứng và góc xoay sao cho bóng của nó trùng mặt nạ, mất cỡ một mili giây. Tay hay tay robot chạm vào vật thì hai mảng
//! dính làm một: phần nào có màu của vật (đã học lúc nó nằm yên) mới tính là vật, phần còn lại coi như chưa rõ.
use rayon::prelude::*;
use crate::anh::{danh_so, mo, no, to_da_giac, Vung};
use crate::hinh_hoc::{chieu, nghich_dao, nhan, nhan_v, TuThe, M3, V3};
use crate::hinh_vat::HinhVat;
use crate::khop::{nelder_mead, CaiDat, Dang, GocNhin, Khoi};
use crate::mat_na::MatNa;
use crate::nep::Nep;
use crate::quanh_go::{CHUA_BIET, CO_VAT, NEN};
use crate::tach::{AnhYuv, Manh};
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

impl ViTri {
    /// Đổi sang hệ trục khác của cùng tấm gỗ.
    pub fn doi(&mut self, m: &M3) {
        (self.x, self.y) = chieu(m, self.x, self.y);
        self.goc = gon_goc(self.goc + m[3].atan2(m[0]));
    }

    pub fn cach(&self, b: &ViTri) -> f64 {
        (self.x - b.x).hypot(self.y - b.y).hypot(self.z - b.z)
    }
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

/// Dời vật trên mặt phẳng ngang qua giữa nó sao cho tâm của bóng về đúng tâm mặt nạ.
fn ve_tam(h: &HinhVat, v: &ViTri, tt: &TuThe, m: &MatNa) -> ViTri {
    let q = bong(h, v, tt).iter().map(|d| tam_da_giac(d)).fold((0.0, 0.0, 0.0), |a, b| (a.0 + b.0 * b.2, a.1 + b.1 * b.2, a.2 + b.2));
    let hi = nghich_dao(&tt.h_tai(v.z + 0.5 * h.cao()));
    let (a, b) = (tam_mat_na(m), (q.0 / q.2.max(1e-9), q.1 / q.2.max(1e-9)));
    let (a, b) = (chieu(&hi, a.0, a.1), chieu(&hi, b.0, b.1));
    ViTri { x: v.x + a.0 - b.0, y: v.y + a.1 - b.1, ..*v }
}

/// Dò lại chỗ đứng của vật đã biết dáng cho bóng trùng mặt nạ. nhac: cho phép vật rời mặt gỗ. Trả về (chỗ mới, lệch bóng).
pub fn do_cho(h: &HinhVat, cu: &ViTri, tt: &TuThe, m: &MatNa, nhac: bool) -> (ViTri, f64) {
    let tron = h.tron();
    // dời thô theo tâm mặt nạ; bị che mất một phần thì tâm không còn đúng
    let dau = if m.ro.iter().zip(&m.m).all(|(r, m)| *r > 0 || *m > 0) { ve_tam(h, cu, tt, m) } else { *cu };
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
        let thu: Vec<_> = [1, -1, 2, -2, 3].par_iter().map(|k| chay(&ViTri { goc: cu.goc + *k as f64 * doi_xung.min(PI) / 6.0, ..dau }, 0.2, 70)).collect();
        kq = thu.into_iter().fold(kq, |a, b| if b.1 < a.1 { b } else { a });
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
    /// Vài trăm điểm màu lấy rải đều trên vật
    diem: Vec<[u8; 3]>,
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
        let diem = ds.iter().step_by((ds.len() / 256).max(1)).copied().collect();
        MauVat { co, diem, giua }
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

    /// Bao nhiêu phần màu của vật kia cũng có trên vật này.
    fn gom(&self, b: &MauVat) -> f32 {
        b.diem.iter().filter(|c| self.giong(c[0], c[1], c[2])).count() as f32 / b.diem.len().max(1) as f32
    }

    /// Hai vật khác màu nhau bao nhiêu: dưới 9 là như nhau. Vật nhiều màu thì màu trung vị nhảy theo mặt đang nhìn thấy, nên bảng màu trùng nhau cả hai
    /// chiều cũng tính là giống.
    pub fn khac(&self, b: &MauVat) -> f32 {
        let (p, q) = (self.giua, b.giua);
        let giua = (0.3 * (p[0] - q[0])).hypot(p[1] - q[1]).hypot(p[2] - q[2]);
        if giua < 6.0 { giua } else { giua.min(6.0 + 40.0 * (1.0 - self.gom(b).min(b.gom(self)))) }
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
    /// Mép chân thấy rõ được mấy phần (0..1): chân bị che thì khó biết vật đứng xa hay gần
    pub chan_ro: f64,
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
    /// Lần xét gần nhất còn nhìn thấy bao nhiêu phần của vật
    con: f64,
    /// Lần xét gần nhất nó nằm riêng một mảng, không dính vật hay tay nào
    rieng: bool,
    /// Mép chân thấy rõ được mấy phần, tính lúc nhìn rõ nhất ở chỗ đang đứng
    chan_ro: f64,
    /// Chỗ nằm yên gần nhất
    nam: ViTri,
    /// Đã xét xong từ lúc chỗ này yên trở lại: chừng nào còn yên thì khỏi xét nữa
    da_xet: bool,
    /// Lần đo trước (giây, chỗ đứng), và chỗ gần nhất mà nó còn nhúc nhích thật
    truoc: Option<(f64, ViTri)>,
    neo: ViTri,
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
    /// Số ô của tấm gỗ theo hai trục
    pub go: (f64, f64),
    pub ds: &'a [Manh],
    /// Số của mảng tại từng pixel (0 là mặt gỗ)
    pub nhan: &'a [u8],
    pub anh: &'a AnhYuv,
    /// Vùng gỗ, nửa độ phân giải
    pub vung: &'a [u8],
    /// Ngoài vùng gỗ thì chỗ nào là cảnh nền, chỗ nào có thứ đứng trước (xem `quanh_go`), nửa độ phân giải. Rỗng: không biết
    pub quanh: &'a [u8],
    /// Mảng thứ i không phải vật nằm trên gỗ: tay, vật thò từ ngoài vào, cái kẹp ở rìa
    pub ngoai: &'a [bool],
    pub tt: &'a TuThe,
    pub luc: f64,
    /// Mọi điểm trong khung pixel này đã yên bao nhiêu khung hình
    pub yen: &'a dyn Fn([i32; 4]) -> u16,
}

impl Khung<'_> {
    /// Vật nhấc lên thì chỉ quanh quẩn phía trên tấm gỗ. Ra xa hơn nữa là do khớp nhầm vào thứ khác.
    fn hop_ly(&self, v: &ViTri) -> bool {
        (-8.0..self.go.0 + 8.0).contains(&v.x) && (-8.0..self.go.1 + 12.0).contains(&v.y) && v.z < 25.0
    }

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

    /// Trạng thái của điểm ngoài tấm gỗ.
    #[inline]
    fn quanh(&self, x: i32, y: i32) -> u8 {
        if x < 0 || y < 0 || x >= self.anh.w as i32 || y >= self.anh.h as i32 { CHUA_BIET } else { self.quanh.get(y as usize / 2 * (self.anh.w / 2) + x as usize / 2).copied().unwrap_or(CHUA_BIET) }
    }

    /// Dưới bóng của vật có những gì, tính theo phần bóng ở chỗ nhìn được: số 0 là gỗ trống hay cảnh nền, rồi tới từng mảng trên gỗ, số cuối là thứ đứng
    /// trước cảnh nền ngoài tấm gỗ. Kèm diện tích phần nhìn được.
    fn duoi_bong(&self, dg: &[Vec<(f64, f64)>]) -> (Vec<f64>, f64) {
        let n = self.ds.len();
        let mut dem = vec![0f64; n + 2];
        let mut tong = 0.0;
        for d in dg {
            to_da_giac(std::slice::from_ref(d), self.anh.w, self.anh.h, 0, 0, |j, a, b| {
                for i in (a..b).step_by(2) {
                    let s = if self.tren_go(i as i32, j as i32) {
                        self.nhan[j * self.anh.w + i] as usize
                    } else {
                        match self.quanh(i as i32, j as i32) {
                            NEN => 0,
                            CO_VAT => n + 1,
                            _ => continue,
                        }
                    };
                    dem[s] += 1.0;
                    tong += 1.0;
                }
            });
        }
        dem.iter_mut().for_each(|v| *v /= f64::max(tong, 1.0));
        (dem, 2.0 * tong)
    }

    /// Mặt nạ của một vật trong mảng số `so`. rieng: mảng dính cả thứ khác nên chỉ lấy phần cùng màu với vật, phần còn lại coi như chưa rõ. Ngoài tấm gỗ
    /// thì lúc nào cũng xét màu. khac: bóng của các vật khác, chỗ đó không biết thuộc về ai.
    fn mat_na(&self, so: u8, khung: [i32; 4], mau: &MauVat, rieng: bool, khac: &[&Bong]) -> MatNa {
        let [x0, y0, x1, y1] = khung;
        let (w, h) = ((x1 - x0).max(1) as usize, (y1 - y0).max(1) as usize);
        let (mut m, mut ro) = (vec![0u8; w * h], vec![0u8; w * h]);
        for j in 0..h {
            for i in 0..w {
                let (x, y, k) = (x0 + i as i32, y0 + j as i32, j * w + i);
                let giong = || {
                    let (a, b, d) = self.mau(x, y);
                    mau.giong(a, b, d)
                };
                (m[k], ro[k]) = if self.tren_go(x, y) {
                    match self.so(x, y) {
                        // mảng khác có thể đang che
                        s if s == so => if !rieng || giong() { (1, 1) } else { (0, 0) },
                        s => (0, (s == 0) as u8),
                    }
                } else {
                    match self.quanh(x, y) {
                        NEN => (0, 1),
                        CO_VAT if giong() => (1, 1),
                        _ => (0, 0),
                    }
                };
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

    /// Phần của mảng `so` (hay của thứ đứng ngoài tấm gỗ, so = u8::MAX) nằm ngoài khung này giống màu vật bao nhiêu. Giống nhiều tức là màu không giúp
    /// tách vật khỏi tay.
    fn giong_ngoai(&self, so: u8, khung: &[i32; 4], mau: &MauVat) -> f64 {
        let la_go = so != u8::MAX;
        let g = if la_go {
            let g = &self.ds[so as usize - 1].khung;
            [g.x0, g.y0, g.x1, g.y1].map(|t| 2 * t as i32)
        } else {
            let (a, b) = (khung[2] - khung[0], khung[3] - khung[1]);
            [(khung[0] - a).max(0), (khung[1] - b).max(0), (khung[2] + a).min(self.anh.w as i32), (khung[3] + b).min(self.anh.h as i32)]
        };
        let (mut n, mut t) = (0, 0);
        for y in (g[1]..g[3]).step_by(4) {
            for x in (g[0]..g[2]).step_by(4) {
                let la = if la_go { self.so(x, y) == so } else { !self.tren_go(x, y) && self.quanh(x, y) == CO_VAT };
                if la && !(khung[0]..khung[2]).contains(&x) | !(khung[1]..khung[3]).contains(&y) {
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

/// Phần bóng không bị các bóng khác che (pixel).
fn ho(dg: &Bong, khac: &[&Bong]) -> f64 {
    if khac.is_empty() {
        return dien_tich(dg);
    }
    let b = bao(dg, 2.0);
    let (w, h) = ((b[2] - b[0]).max(2) as usize / 2 + 1, (b[3] - b[1]).max(2) as usize / 2 + 1);
    let mut m = vec![0u8; w * h];
    let mut to = |d: &[(f64, f64)], v: u8| {
        let d: Vec<(f64, f64)> = d.iter().map(|p| ((p.0 - b[0] as f64) * 0.5, (p.1 - b[1] as f64) * 0.5)).collect();
        to_da_giac(&[d], w, h, 0, 0, |j, x, y| m[j * w + x..j * w + y].fill(v));
    };
    dg.iter().for_each(|d| to(d, 1));
    khac.iter().flat_map(|k| k.iter()).for_each(|d| to(d, 0));
    4.0 * m.iter().map(|v| *v as f64).sum::<f64>()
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

/// Mép dưới của bóng có mấy phần nằm cạnh chỗ nhìn rõ (0..1), phần còn lại bị vật khác hay tay che.
fn chan_ro(m: &MatNa, dg: &Bong) -> f64 {
    const N: usize = 24;
    let b = bao(dg, 0.0);
    let ro = (1..N).filter(|i| {
        let x = b[0] as f64 + (b[2] - b[0]) as f64 * *i as f64 / N as f64;
        // chỗ thấp nhất của bóng trên cột pixel này
        let day = dg.iter().flat_map(|d| d.iter().zip(d.iter().cycle().skip(1))).filter(|(p, q)| (p.0 <= x) != (q.0 <= x)).map(|(p, q)| p.1 + (q.1 - p.1) * (x - p.0) / (q.0 - p.0)).fold(f64::MIN, f64::max);
        let (j, k) = (day as i32 + 3 - m.y0, x as i32 - m.x0);
        day > f64::MIN && j >= 0 && k >= 0 && (j as usize) < m.h && (k as usize) < m.w && m.ro[j as usize * m.w + k as usize] > 0
    }).count();
    ro as f64 / (N - 1) as f64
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
/// Tay vung nhanh nhất chừng này ô một giây.
const NHANH: f64 = 60.0;
/// Vận tốc bám theo hiệu hai lần đo mạnh chừng nào. Đo trên phim (so_loc.py): đường thẳng qua 0,22 giây thì trễ, lúc vật dừng còn báo lố
/// cả centimet; bám nhanh thế này đoán trước 70 ms đúng hơn gần gấp đôi.
const BAM: f64 = 0.8;
/// Vật ở trên không: xa gần chỉ suy ra được từ bóng to hay nhỏ nên rung gấp mấy lần chiều ngang. Lọc riêng chiều này: (chỗ đứng, vận tốc). Góc cũng vậy.
const BAM_XA: (f64, f64) = (0.35, 0.1);
const BAM_GOC: (f64, f64) = (0.6, 0.25);

#[derive(Default)]
pub struct SoVat {
    pub ds: Vec<Vat>,
    da_mat: Vec<Vat>,
    /// Vừa so phần nào với vật số mấy mà không khớp: khoan so lại
    da_so: Vec<([i32; 4], u32, f64)>,
    ke: u32,
    ban_ke: u32,
    /// Lần cập nhật gần nhất
    luc_xet: f64,
}

impl SoVat {
    /// Cập nhật chỗ đứng của các vật theo khung hình mới. Trả về những phần chưa biết là vật gì.
    pub fn cap_nhat(&mut self, k: &Khung) -> Vec<ChuaRo> {
        let n = k.ds.len();
        let mut dang_bong: Vec<Bong> = self.ds.iter().map(|v| bong(&v.hinh, &v.vt, k.tt)).collect();
        // vật cao đứng gần mép xa thì phần lớn bóng nằm ngoài tấm gỗ, có khi không biết ở đó là gì: chỉ tính phần nhìn được
        let (phu, thay): (Vec<Vec<f64>>, Vec<f64>) = dang_bong.iter().map(|d| k.duoi_bong(d)).unzip();
        // mảng nào dính tới những vật nào; số n + 1 là thứ đứng ngoài tấm gỗ
        let mut cua: Vec<Vec<usize>> = vec![vec![]; n + 2];
        for (i, p) in phu.iter().enumerate() {
            for s in 1..=n + 1 {
                if p[s] > 0.12 {
                    cua[s].push(i);
                }
            }
        }
        let (cd, o) = (CaiDat::default(), k.tt.tam());
        let mut da_nhan = vec![false; n + 2];
        // mảng nào còn dính vật chưa khớp thì chưa xét phần dư của nó
        let mut chua_yen = vec![false; n + 2];
        // vật khuất hẳn thì nằm phía sau, không che ai
        let khuat: Vec<bool> = self.ds.iter().map(|v| v.khuat()).collect();
        for i in 0..self.ds.len() {
            let (p, dg) = (&phu[i], &dang_bong[i]);
            // mảng trên gỗ trước, không có mới xét thứ đứng ngoài tấm gỗ
            let s = (1..=n).max_by(|&a, &b| p[a].total_cmp(&p[b])).filter(|&s| p[s] > 0.12).or((p[n + 1] > 0.12).then_some(n + 1));
            let ngoai = s.is_some_and(|s| s > n || k.ngoai[s - 1]);
            let dt = thay[i].max(1.0);
            // quanh vật không có gì đổi từ lần xét trước thì nó vẫn ở đó, số giữ nguyên tuyệt đối
            let yen = (k.yen)(bao(dg, 8.0));
            if yen >= DU_YEN && self.ds[i].da_xet {
                let v = &mut self.ds[i];
                (v.thay, v.do_luc) = (k.luc, k.luc);
                (v.v, v.truoc) = ([0.0; 4], Some((k.luc, v.vt)));
                if v.tinh_trang == TinhTrang::Dong {
                    v.tinh_trang = TinhTrang::Yen;
                }
                if let Some(s) = s {
                    da_nhan[s] |= !ngoai;
                    chua_yen[s] |= v.xau > 0 || v.tinh_trang != TinhTrang::Yen;
                }
                continue;
            }
            self.ds[i].da_xet = yen >= DU_YEN;
            // vật khác dính chung mảng: chỗ thuộc bóng của nó thì không tính cho vật này
            let khac: Vec<&Bong> = s.map_or(vec![], |s| (0..dang_bong.len()).filter(|j| *j != i && !khuat[*j] && (cua[s].contains(j) || p[n + 1] > 0.0 && cua[n + 1].contains(j))).map(|j| &dang_bong[j]).collect());
            let v = &mut self.ds[i];
            // cả bóng rơi vào chỗ trống thì nó không còn ở đó: để `nhan_lai` tìm ở các mảng chưa ai nhận
            let kq = s.and_then(|s| {
                // một mình nó: lấy trọn mảng; dính với thứ khác: chỉ lấy phần cùng màu, quanh chỗ cũ
                let mut kh = bao(dg, 0.35 * dien_tich(dg).sqrt() + 24.0);
                let dinh = ngoai || cua[s].len() > 1 || {
                    let to = 4.0 * k.ds[s - 1].khung.n as f64;
                    // chỗ nó đứng vẫn kín, không lộ gỗ ra, mà mảng lại to thêm: nó còn nguyên đó, có thứ khác vừa dính vào
                    let them = v.tinh_trang == TinhTrang::Yen && p[0] < v.lo + 0.02 && to - p[s] * dt > (0.03 + v.thua) * dien_tich(dg) + 100.0;
                    to > 1.35 * dt || them
                };
                if !dinh {
                    let g = &k.ds[s - 1].khung;
                    kh = [kh[0].min(2 * g.x0 as i32 - 6), kh[1].min(2 * g.y0 as i32 - 6), kh[2].max(2 * g.x1 as i32 + 6), kh[3].max(2 * g.y1 as i32 + 6)];
                }
                let so = if s > n { u8::MAX } else { s as u8 };
                // tay che lên mà cùng màu với vật: không biết đâu là vật. Vật dời chỗ thì ở chỗ cũ phải lộ gỗ ra; chưa lộ thì nó còn ở đó
                let mu = ngoai && k.giong_ngoai(so, &bao(dg, 0.5 * dien_tich(dg).sqrt() + 10.0), &v.mau) > 0.25;
                if mu && p[0] < v.lo + 0.04 {
                    v.con = 1.0;
                    return Some((None, true, true));
                }
                let m = k.mat_na(so, kh, &v.mau, dinh, &khac);
                v.con = m.dien_tich / dt;
                // khuất một phần sau vật đã biết thì biết trước còn thấy được bao nhiêu
                let ok = v.con > if dinh { 0.4 * (ho(dg, &khac) / dt).clamp(0.3, 1.0) } else { 0.3 };
                da_nhan[s] = !ngoai;
                // bị che gần hết: giữ nguyên chỗ
                if ok { Some((Some(m), dinh, mu)) } else { dinh.then_some((None, true, mu)) }
            });
            let Some((m, dinh, mu)) = kq else {
                s.inspect(|&s| chua_yen[s] = true);
                // chưa bỏ vội, nhưng không còn thấy thì không được báo tiếp vận tốc cũ
                (v.da_xet, v.con, v.tinh_trang) = (false, 0.0, TinhTrang::Che);
                (v.v, v.truoc) = ([0.0; 4], None);
                continue;
            };
            let Some(m) = m else {
                v.che(k.luc);
                continue;
            };
            let sai = m.sai(cd.sai_mep);
            let cu = lech_bong(&v.hinh, &v.vt, k.tt, &m);
            let nguong = v.lech0 + 2.5 * sai;
            // vừa hết bị che cũng vậy: còn khớp ở chỗ cũ thì nó chưa hề nhúc nhích
            let dang_yen = v.tinh_trang == TinhTrang::Yen || v.tinh_trang == TinhTrang::Che && v.vt.z == 0.0;
            let (mut moi, mut e) = if cu < v.lech0 + 0.7 * sai && dang_yen { (v.vt, cu) } else { do_cho(&v.hinh, &ViTri { z: 0.0, ..v.vt }, k.tt, &m, false) };
            if dang_yen && e > cu - 0.5 * sai && cu < nguong {
                // dời đi cũng không khớp hơn bao nhiêu: ảnh nhiễu làm mép xê dịch chứ vật không nhúc nhích
                (moi, e) = (v.vt, cu);
                v.lech0 += 0.1 * (cu - v.lech0);
            }
            let dang_nhac = v.vt.z > 0.0;
            if !mu && (e > nguong || dang_nhac || dinh && e > v.lech0 + 1.2 * sai) {
                // đứng trên mặt gỗ thì không khớp hẳn: có thể đã bị nhấc lên. Vật nhấc lên trông hao hao vật bị đẩy ra xa, chỉ khác là không nhỏ đi
                let (a, b) = (ViTri { z: v.vt.z.max(0.5), ..v.vt }, ViTri { z: v.vt.z.max(1.0), ..moi });
                let (a, b) = rayon::join(|| do_cho(&v.hinh, &a, k.tt, &m, true), || do_cho(&v.hinh, &b, k.tt, &m, true));
                let t = if a.1 < b.1 + 0.3 * sai { a } else { b };
                // đã rời gỗ thì cứ theo đường trên không cho tới lúc chạm gỗ: đứng trên gỗ mà lùi ra xa một chút cũng cho cái bóng gần y hệt.
                // Mới bắt đầu nhấc thì phải khớp hẳn, và không ai nhấc nhanh hơn tay vung
                let khop = if dang_nhac { t.1 < e + 0.1 * sai } else { t.1 < (0.7 * e).min(nguong + 0.08) };
                if khop && t.0.z > 0.25 && k.hop_ly(&t.0) && t.0.cach(&v.vt) < 3.0 + NHANH * (k.luc - v.do_luc) {
                    (moi, e) = t;
                }
            }
            if dinh && e > nguong + if mu { 0.0 } else { 0.12 } {
                v.che(k.luc);
                continue;
            }
            // ra khỏi vùng nhìn rõ, chỉ còn một mẩu: khớp vào đâu cũng được
            if moi != v.vt {
                let d = bong(&v.hinh, &moi, k.tt);
                if k.duoi_bong(&d).1 < 0.12 * dien_tich(&d) {
                    v.che(k.luc);
                    continue;
                }
                v.chan_ro = chan_ro(&m, &d);
            } else {
                v.chan_ro = v.chan_ro.max(chan_ro(&m, dg));
            }
            (v.lech, v.rieng) = (e, !dinh);
            v.xau = if e > nguong { v.xau + 1 } else { 0 };
            v.dat_cho(moi, k.luc, &o, (nguong / e.max(1e-6)).clamp(0.25, 1.0));
            if !ngoai && v.tinh_trang == TinhTrang::Yen {
                v.lo += 0.3 * (p[0] - v.lo);
            }
            if let Some(s) = s.filter(|_| v.xau > 0 || v.tinh_trang != TinhTrang::Yen) {
                chua_yen[s] = true;
            }
            dang_bong[i] = bong(&v.hinh, &v.vt, k.tt);
        }
        // mảng to hơn hẳn các vật đã biết trong đó: có vật mới đặt sát bên hoặc che lên
        let mut chua_ro = vec![];
        let dang_ro: Vec<Bong> = dang_bong.iter().zip(&self.ds).filter(|t| !t.1.khuat()).map(|t| t.0.clone()).collect();
        for s in (1..=n).filter(|&s| !k.ngoai[s - 1] && !chua_yen[s]) {
            if !da_nhan[s] {
                let g = &k.ds[s - 1].khung;
                chua_ro.push(ChuaRo { manh: s as u8, khung: [g.x0, g.y0, g.x1, g.y1].map(|t| 2 * t as i32), dinh: false });
                continue;
            }
            let phep: f64 = cua[s].iter().map(|&i| self.ds[i].thua * dien_tich(&dang_bong[i])).sum();
            if let (n, Some(khung)) = k.phan_du(s as u8, &dang_ro) {
                if n > 1.5 * phep + 200.0 {
                    chua_ro.push(ChuaRo { manh: s as u8, khung, dinh: true });
                }
            }
        }
        self.nhan_lai(k, &mut chua_ro);
        self.bo_mat(k.luc);
        for v in &mut self.ds {
            // dáng đã sai thì chỗ đứng đo được cứ nhảy qua lại: xem nó đứng yên chưa phải nhìn thẳng vào ảnh
            v.can_dung = v.xau >= 4 && v.tinh_trang != TinhTrang::Che && (k.luc - v.dung > 0.25 || (k.yen)(bao(&bong(&v.hinh, &v.vt, k.tt), 0.0)) >= DU_YEN);
        }
        chua_ro
    }

    /// Vật không còn dấu vết: đợi một chút rồi mới bỏ.
    fn bo_mat(&mut self, luc: f64) {
        let (con, mat): (Vec<Vat>, Vec<Vat>) = std::mem::take(&mut self.ds).into_iter().partition(|v| luc - v.thay <= MAT);
        self.ds = con;
        self.da_mat.extend(mat);
        self.da_mat.retain(|v| luc - v.thay < NHO);
        self.luc_xet = luc;
    }

    /// Phần chưa biết là gì có khi chính là vật vừa nhảy xa, vừa ló ra sau vật khác, hay vừa bị nhấc đi rồi đặt lại. Cùng màu và khít đúng dáng cũ thì
    /// nhận lại ngay, giữ nguyên số và dáng, khỏi phải chờ nằm yên để dựng hình.
    fn nhan_lai(&mut self, k: &Khung, chua_ro: &mut Vec<ChuaRo>) {
        self.da_so.retain(|t| k.luc - t.2 < 0.25);
        let sai_mep = CaiDat::default().sai_mep;
        let mut thu = 0;
        chua_ro.retain(|c| {
            let mat = |v: &Vat| v.thay < k.luc || v.khuat();
            if self.da_mat.is_empty() && !self.ds.iter().any(mat) {
                return true;
            }
            let da: Vec<Bong> = self.ds.iter().filter(|v| !mat(v)).map(|v| bong(&v.hinh, &v.vt, k.tt)).collect();
            let khac: Vec<&Bong> = da.iter().collect();
            let noi = |x: i32, y: i32| [c.khung[0] - x, c.khung[1] - y, c.khung[2] + x, c.khung[3] + y];
            let m = k.mat_na(c.manh, noi(6, 6), &MauVat::default(), false, &khac);
            if m.dien_tich < 60.0 {
                return true;
            }
            let mau = MauVat::hoc(k.anh, &m);
            // (khác màu bao nhiêu, đang ở danh sách nào, thứ mấy)
            let mut ung: Vec<(f32, bool, usize)> = self.ds.iter().enumerate().filter(|t| mat(t.1)).map(|(i, v)| (v.mau.khac(&mau), true, i))
                .chain(self.da_mat.iter().enumerate().map(|(i, v)| (v.mau.khac(&mau), false, i))).filter(|t| t.0 < 14.0).collect();
            ung.sort_by(|a, b| a.0.total_cmp(&b.0));
            for (_, con, i) in ung {
                let v = if con { &self.ds[i] } else { &self.da_mat[i] };
                if thu >= 3 || self.da_so.iter().any(|t| t.1 == v.ban && t.0.iter().zip(&c.khung).all(|(a, b)| (a - b).abs() < 6)) {
                    continue;
                }
                let dau = ve_tam(&v.hinh, &ViTri { z: 0.0, ..v.vt }, k.tt, &m);
                let dg = bong(&v.hinh, &dau, k.tt);
                if m.dien_tich > 1.7 * dien_tich(&dg) || !k.hop_ly(&dau) {
                    continue;
                }
                thu += 1;
                // xét rộng ra cả phần có thể đang khuất
                let b = bao(&dg, 6.0);
                let m = k.mat_na(c.manh, noi(b[2] - b[0], b[3] - b[1]), &v.mau, c.dinh, &khac);
                // vừa mới mất dấu thì chắc là nó đang chạy nhanh, hình còn nhoè: dễ tính hơn
                let phep = (v.lech0 + 2.5 * m.sai(sai_mep)).max(if con { 0.16 } else { 0.05 });
                let thay = |v2: &ViTri| m.dien_tich / dien_tich(&bong(&v.hinh, v2, k.tt)).max(1.0);
                // chỗ nằm cũ trước đã
                let mut kq = (v.nam, lech_bong(&v.hinh, &v.nam, k.tt, &m));
                if kq.1 > phep {
                    kq = do_cho(&v.hinh, &dau, k.tt, &m, false);
                }
                if kq.1 > phep && thay(&kq.0) > 0.6 {
                    // ở trên không thì vật nào cũng tìm được một chỗ có cái bóng hao hao: phải khớp chặt mới nhận
                    kq = do_cho(&v.hinh, &ViTri { z: 1.5, ..kq.0 }, k.tt, &m, true);
                    kq.1 += (phep - v.lech0 - 2.5 * m.sai(sai_mep)).max(0.0);
                }
                if kq.1 > phep || thay(&kq.0) < 0.15 || !k.hop_ly(&kq.0) {
                    self.da_so.push((c.khung, v.ban, k.luc));
                    continue;
                }
                let mut v = if con { self.ds.remove(i) } else { self.da_mat.swap_remove(i) };
                if v.so == 0 {
                    self.ke += 1;
                    v.so = self.ke;
                }
                v.truoc = None;
                v.v = [0.0; 4];
                v.dat_cho(kq.0, k.luc, &k.tt.tam(), 1.0);
                (v.lech, v.xau, v.con, v.da_xet) = (kq.1, 0, 1.0, false);
                self.ds.push(v);
                self.ds.sort_by_key(|v| v.so);
                return false;
            }
            true
        });
    }

    /// Khung hình y như khung trước: vật nào vừa còn thấy thì vẫn ở đó.
    pub fn van_yen(&mut self, luc: f64) {
        for v in self.ds.iter_mut().filter(|v| v.thay >= self.luc_xet) {
            v.thay = luc;
            if v.tinh_trang != TinhTrang::Che {
                v.do_luc = luc;
                v.truoc = Some((luc, v.vt));
            }
        }
        self.bo_mat(luc);
    }

    /// Mọi vật đều đang nằm yên trên mặt gỗ và nhìn thấy rõ.
    pub fn yen_ca(&self) -> bool {
        self.ds.iter().all(|v| v.tinh_trang == TinhTrang::Yen && v.thay >= self.luc_xet)
    }

    /// Cả tấm gỗ đang bị dời hay bị che: giữ nguyên mọi thứ, chưa coi là mất.
    pub fn giu(&mut self, luc: f64) {
        for v in &mut self.ds {
            v.che(luc);
        }
    }

    /// Dáng mới của vật số `so`, dựng từ lúc nó còn ở `cu` (chỗ đứng và độ lệch bóng khi ấy) mà giờ đã đi chỗ khác. Khớp hơn dáng cũ thì thay, và dời thêm
    /// quãng vật đã đi từ đó tới giờ. chay: ảnh dùng để dựng chụp lúc nó đang chạy.
    pub fn doi_dang(&mut self, so: u32, cu: &(ViTri, f64), h: HinhVat, g: GocNhin, mau: MauVat, luc: f64, chay: bool) {
        let mut moi = self.vat_moi(h, g, mau, luc);
        let Some(v) = self.ds.iter_mut().find(|v| v.so == so).filter(|_| moi.lech0 < if chay { 0.5 } else { 0.9 } * cu.1) else { return };
        let xoay = v.vt.goc - cu.0.goc;
        let ((s, c), dx, dy) = (xoay.sin_cos(), moi.vt.x - cu.0.x, moi.vt.y - cu.0.y);
        moi.vt = ViTri { x: v.vt.x + c * dx - s * dy, y: v.vt.y + s * dx + c * dy, z: v.vt.z, goc: gon_goc(moi.vt.goc + xoay) };
        (moi.neo, moi.nam, moi.dung) = (moi.vt, moi.vt, v.dung);
        (moi.so, moi.tu, moi.thay, moi.do_luc, moi.tinh_trang, moi.v) = (v.so, v.tu, v.thay, v.do_luc, v.tinh_trang, v.v);
        if chay {
            // ảnh hơi nhoè: khi nào nằm yên sẽ dựng lại cho kỹ
            moi.goc.clear();
        }
        *v = moi;
    }

    /// Nhớ dáng của một vật dựng được trong lúc nó đang chạy: giờ nó đã ở chỗ khác rồi, `nhan_lai` sẽ tự tìm.
    pub fn nho(&mut self, h: HinhVat, g: GocNhin, mau: MauVat, luc: f64) {
        self.da_mat.retain(|v| v.so > 0 || v.mau.khac(&mau) > 9.0);
        let mut v = self.vat_moi(h, g, mau, luc);
        v.goc.clear();
        self.da_mat.push(v);
    }

    fn vat_moi(&mut self, h: HinhVat, g: GocNhin, mau: MauVat, luc: f64) -> Vat {
        self.ban_ke += 1;
        let (hinh, vt) = h.chuan();
        let lech0 = lech_bong(&hinh, &vt, &g.tt, &g.m);
        let dg = bong(&hinh, &vt, &g.tt);
        let (thua, chan_ro) = (thua(&g.m, &dg), chan_ro(&g.m, &dg));
        let cu = GocCu { tt: g.tt, m: g.m, cao: g.cao, nep: g.nep };
        Vat {
            so: 0, ban: self.ban_ke, hinh, vt, nam: vt, tinh_trang: TinhTrang::Yen, v: [0.0; 4], tu: luc, thay: luc, do_luc: luc, lech: lech0, lech0, mau, goc: vec![cu],
            can_dung: false, thua, lo: 0.02, con: 1.0, rieng: false, chan_ro, da_xet: false, truoc: None, neo: vt, dung: luc - 1.0, xau: 0,
        }
    }

    /// Chỗ này đã có một vật đang khớp tốt.
    pub fn co_vat(&self, vt: &ViTri) -> bool {
        self.ds.iter().any(|v| {
            let r = v.hinh.cac.iter().map(|k| k.ban_kinh()).fold(0.3, f64::max);
            (v.vt.x - vt.x).hypot(v.vt.y - vt.y) < 0.5 * r && !v.can_dung && v.xau == 0
        })
    }

    /// Nhận một hình vừa dựng xong ở hệ trục tấm gỗ. Trùng chỗ với vật đang có thì sửa dáng của vật đó, giống vật vừa mất thì trả lại số cũ.
    pub fn nhan_hinh(&mut self, h: HinhVat, g: GocNhin, mau: MauVat, luc: f64) -> u32 {
        let mut moi = self.vat_moi(h, g, mau, luc);
        let vt = moi.vt;
        let gan = |v: &Vat| (v.vt.x - vt.x).hypot(v.vt.y - vt.y);
        let r = moi.hinh.cac.iter().map(|k| k.ban_kinh()).fold(0.3, f64::max);
        // cùng chỗ mà khác hẳn màu: vật cũ đã bị thay bằng vật khác
        if let Some(i) = self.ds.iter().position(|v| gan(v) < 0.5 * r && v.can_dung && v.mau.khac(&moi.mau) > 25.0) {
            let v = self.ds.remove(i);
            self.da_mat.push(v);
        }
        if let Some(v) = self.ds.iter_mut().filter(|v| !v.khuat() && gan(v) < 0.9 * r + 0.3 && (v.can_dung || gan(v) < 0.5 * r)).min_by(|a, b| gan(a).total_cmp(&gan(b))) {
            // vẫn là nó, chỉ có dáng là mới; giữ lại các góc nhìn cũ
            moi.goc.extend(v.goc.drain(..).filter(|c| c.lech(&moi.goc[0].tt) > 0.15).take(4).collect::<Vec<_>>());
            (moi.so, moi.tu) = (v.so, v.tu);
            *v = moi;
            return v.so;
        }
        // giống một vật vừa bị lấy đi, hay vật đang khuất: cùng màu, thể tích xấp xỉ
        let tt = |h: &HinhVat| h.cac.iter().map(|k| k.the_tich()).sum::<f64>();
        if let Some(i) = self.ds.iter().position(|v| v.khuat() && v.mau.khac(&moi.mau) < 9.0 && (tt(&v.hinh) / tt(&moi.hinh)).ln().abs() < 1.2) {
            let v = self.ds.remove(i);
            self.da_mat.push(v);
        }
        let giong = |v: &Vat| v.so > 0 && v.mau.khac(&moi.mau) < 9.0 && (tt(&v.hinh) / tt(&moi.hinh)).ln().abs() < 1.2;
        moi.so = match (0..self.da_mat.len()).filter(|&i| giong(&self.da_mat[i])).min_by(|&a, &b| self.da_mat[a].mau.khac(&moi.mau).total_cmp(&self.da_mat[b].mau.khac(&moi.mau))) {
            Some(i) => self.da_mat.swap_remove(i).so,
            None => {
                self.ke += 1;
                self.ke
            }
        };
        let so = moi.so;
        self.ds.push(moi);
        self.ds.sort_by_key(|v| v.so);
        so
    }

    /// Tấm gỗ vừa sang thế khác. Vật nằm yên trên gỗ thì vẫn ở chỗ cũ trên gỗ, nhưng hai trục luôn đặt theo hướng nhìn nên có thể đã đổi tên:
    /// `m` đổi toạ độ cũ sang toạ độ mới (xoay chẵn góc vuông và dời). nhe: gỗ không hề động, chỉ là đo lại lưới cho chuẩn hơn.
    pub fn doi_the(&mut self, m: &M3, luc: f64, nhe: bool) {
        let nguoc = nghich_dao(m);
        for v in &mut self.ds {
            if !nhe {
                (v.truoc, v.v, v.thay) = (None, [0.0; 4], luc);
            }
            for t in [&mut v.vt, &mut v.nam, &mut v.neo].into_iter().chain(v.truoc.as_mut().map(|t| &mut t.1)) {
                t.doi(m);
            }
            v.da_xet = false;
            for g in &mut v.goc {
                g.tt = doi_truc(&g.tt, &nguoc);
            }
        }
    }
}

/// Hình vừa dựng xong thì lưới được đo lại: đổi nó sang lưới mới. `m`: xem `SoVat::doi_the`.
pub fn doi_luoi(h: HinhVat, mut g: GocNhin, m: &M3) -> (HinhVat, GocNhin) {
    let (h, mut v) = h.chuan();
    v.doi(m);
    g.tt = doi_truc(&g.tt, &nghich_dao(m));
    (HinhVat { cac: h.dat(&v), ..h }, g)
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
    /// Dáng sai rành rành trong lúc vật đang chạy ngay trước mắt, và chạy đủ chậm để ảnh không nhoè. Dáng đúng thì ảnh nhoè cỡ nào cũng chưa thấy lệch quá
    /// 0.12 được năm khung liền.
    pub fn sai_dang(&self) -> bool {
        self.v[0].hypot(self.v[1]) < 5.0 && self.xau >= 5 && self.lech > 0.12 && self.rieng && self.tinh_trang == TinhTrang::Dong && self.chan_ro > 0.8 && self.con > 0.6
    }

    /// Khuất hẳn sau thứ khác, không còn thấy điểm nào có màu của nó.
    fn khuat(&self) -> bool {
        self.tinh_trang == TinhTrang::Che && self.con < 0.05
    }

    fn che(&mut self, luc: f64) {
        self.da_xet = false;
        self.thay = luc;
        self.tinh_trang = TinhTrang::Che;
        self.v = [0.0; 4];
        self.truoc = None;
    }

    /// Nhận chỗ đứng vừa đo. o: chỗ đặt camera. tin: khớp tốt thì 1, khớp kém thì nhỏ dần.
    fn dat_cho(&mut self, mut moi: ViTri, luc: f64, o: &V3, tin: f64) {
        // góc: trong các góc trông giống hệt nhau, lấy góc gần góc cũ nhất cho số khỏi nhảy
        let d = self.hinh.doi_xung();
        if d > 0.0 {
            moi.goc -= ((moi.goc - self.vt.goc) / d).round() * d;
        }
        (self.thay, self.do_luc) = (luc, luc);
        let n = &self.neo;
        if (moi.x - n.x).hypot(moi.y - n.y) > NHIEU.0 || gon_goc(moi.goc - n.goc).abs() > NHIEU.1 || (moi.z - n.z).abs() > 0.15 {
            (self.neo, self.dung) = (moi, luc);
        }
        let yen = luc - self.dung > 0.12;
        if yen {
            // nằm im thì số không được rung theo nhiễu
            self.v = [0.0; 4];
        } else {
            if let Some((t, p)) = self.truoc.filter(|t| luc > t.0 && luc - t.0 < 0.2) {
                let dt = luc - t;
                if moi.z > 0.0 {
                    moi = self.bam_tren_khong(&p, moi, dt, o, tin);
                } else {
                    let d = [moi.x - p.x, moi.y - p.y, moi.z - p.z, gon_goc(moi.goc - p.goc)];
                    self.v.iter_mut().zip(d).for_each(|(v, d)| *v += BAM * (d / dt - *v));
                }
            }
            self.vt = moi;
        }
        self.truoc = Some((luc, self.vt));
        self.tinh_trang = if self.vt.z > 0.3 { TinhTrang::Nhac } else if yen { TinhTrang::Yen } else { TinhTrang::Dong };
        self.vt.goc = gon_goc(self.vt.goc);
        if self.tinh_trang == TinhTrang::Yen {
            self.nam = self.vt;
        }
    }

    /// Lọc chỗ đứng của vật đang ở trên không: chiều ngang tia nhìn thì tin hẳn lần đo, chiều xa gần thì bám từ từ. p: chỗ đứng `dt` giây trước.
    fn bam_tren_khong(&mut self, p: &ViTri, moi: ViTri, dt: f64, o: &V3, tin: f64) -> ViTri {
        let doan = [p.x + self.v[0] * dt, p.y + self.v[1] * dt, p.z + self.v[2] * dt];
        let e = [moi.x - doan[0], moi.y - doan[1], moi.z - doan[2]];
        let d = [moi.x - o[0], moi.y - o[1], moi.z + 0.5 * self.hinh.cao() - o[2]];
        let xa = crate::hinh_hoc::cham(&e, &d) / crate::hinh_hoc::cham(&d, &d).max(1e-9);
        let mut kq = doan;
        for i in 0..3 {
            let (doc, ngang) = (xa * d[i], e[i] - xa * d[i]);
            kq[i] += tin.max(0.5) * ngang + tin * BAM_XA.0 * doc;
            self.v[i] += tin * (BAM * ngang + BAM_XA.1 * doc) / dt;
        }
        let dg = p.goc + self.v[3] * dt;
        let e = gon_goc(moi.goc - dg);
        self.v[3] += tin * BAM_GOC.1 * e / dt;
        ViTri { x: kq[0], y: kq[1], z: kq[2].max(0.0), goc: dg + tin * BAM_GOC.0 * e }
    }

    pub fn xuat(&self) -> VatXuat {
        VatXuat { so: self.so, ban: self.ban, hinh: self.hinh.clone(), vt: self.vt, v: self.v, tinh_trang: self.tinh_trang, tu: self.tu, do_luc: self.do_luc, lech: self.lech, mau: self.mau.giua, so_goc: self.goc.len(), chan_ro: self.chan_ro }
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
        s.doi_the(&m, 1.0, false);
        let q = &s.ds[0];
        assert!((q.vt.x - v.y).abs() < 1e-9 && (q.vt.y - 19.0 + v.x).abs() < 1e-9);
        let (a, b) = (bong(&h, &v, &tt), bong(&q.hinh, &q.vt, &q.goc[0].tt));
        let (a, b) = (tam_da_giac(&a[0]), tam_da_giac(&b[0]));
        assert!((a.0 - b.0).abs() < 1e-6 && (a.1 - b.1).abs() < 1e-6 && (a.2 - b.2).abs() < 1e-3, "{a:?} {b:?}");
    }

    #[test]
    fn doi_dang_cho_vat_dang_chay() {
        let tt = camera_thu();
        let (h, v) = hop().chuan();
        // dựng nhầm thành trụ nằm lúc còn đứng yên
        let nham = HinhVat { cac: vec![Khoi { dang: Dang::Nam, p: [v.x, v.y, v.goc, 4.0, 1.25, 0.0], lech: 0.0, he: 1.0, lech_bong: 0.0, lech_cao: 0.0 }], ..hop() };
        let mut s = SoVat::default();
        let m = |v: &ViTri| ve(&h, v, &tt);
        let so = s.nhan_hinh(nham, GocNhin::moi(tt, m(&v), None), MauVat::default(), 0.0);
        let cu = (s.ds[0].vt, s.ds[0].lech);
        // trong lúc dựng lại thì vật đi thêm một đoạn, xoay thêm nửa radian quanh chính nó
        let (xoay, dx, dy) = (0.5, 2.0, -1.0);
        s.ds[0].vt = ViTri { x: cu.0.x + dx, y: cu.0.y + dy, goc: cu.0.goc + xoay, ..cu.0 };
        let dung = |s: &mut SoVat, lech: f64| s.doi_dang(so, &(cu.0, lech), HinhVat { cac: h.dat(&v), ..hop() }, GocNhin::moi(tt, m(&v), None), MauVat::default(), 0.3, true);
        dung(&mut s, 0.001);
        assert_eq!(s.ds[0].hinh.cac[0].dang, Dang::Nam, "dáng cũ vẫn khớp thì không được đổi");
        dung(&mut s, 0.3);
        let q = &s.ds[0];
        assert_eq!((q.so, q.hinh.cac[0].dang), (so, Dang::Hop));
        assert!((q.vt.x - v.x - dx).hypot(q.vt.y - v.y - dy) < 0.02 && (gon_goc(2.0 * (q.vt.goc - v.goc - xoay)) / 2.0).abs() < 1e-6, "{:?} {v:?}", q.vt);
    }

    #[test]
    fn vat_nhieu_mau_nhin_mat_nao_cung_nhan_ra() {
        // ô caro hai màu, hai lần nhìn thấy hai tỉ lệ khác nhau: màu trung vị nhảy hẳn sang màu kia
        let anh = |phan: usize| AnhYuv {
            w: 64, h: 64,
            y: (0..64 * 64).map(|k| if k / 64 / 4 * 4 < phan { 90 } else { 190 }).collect(),
            uv: (0..64 * 32).map(|k| match (k / 64 * 2 / 4 * 4 < phan, k % 2) { (true, 0) => 105, (true, _) => 180, _ => 128 }).collect(),
        };
        let m = MatNa::moi(0, 0, 64, 64, vec![1; 64 * 64], vec![1; 64 * 64]);
        let (a, b, tron) = (MauVat::hoc(&anh(40), &m), MauVat::hoc(&anh(24), &m), MauVat::hoc(&anh(0), &m));
        assert!((a.giua[2] - b.giua[2]).abs() > 40.0);
        assert!(a.khac(&b) < 9.0, "{}", a.khac(&b));
        // vật chỉ có một trong hai màu thì là vật khác
        assert!(a.khac(&tron) > 20.0, "{}", a.khac(&tron));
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
        let rieng = ve(&h, &v, &tt);
        let mut mau1 = MauVat::default();
        for (i, v) in [v, v2].iter().enumerate() {
            if i == 1 {
                // màu của vật 1 đã học từ lúc chỉ có mình nó
                mau1 = MauVat::hoc(&anh, &rieng);
            }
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
        s.nhan_hinh(HinhVat { cac: h.dat(&v), ..hop() }, GocNhin::moi(tt, rieng, None), mau1, 0.0);
        let (x, y) = (m1.x0.max(0) as usize / 2, m1.y0.max(0) as usize / 2);
        let g = Vung { x0: x, y0: y, x1: x + m1.w / 2, y1: y + m1.h / 2, n: m1.dien_tich as usize / 4 };
        let ds = [Manh { vien: vec![], khung: g, cham_mep: false, da: 0.0 }];
        let r = s.cap_nhat(&Khung { go: (19.0, 26.0), ds: &ds, nhan: &nhan, anh: &anh, vung: &vung, quanh: &[], ngoai: &[false], tt: &tt, luc: 0.03, yen: &|_| 0 });
        assert_eq!(r.len(), 1, "{:?} {:?} lệch {} (lúc dựng {})", s.ds[0].tinh_trang, s.ds[0].vt, s.ds[0].lech, s.ds[0].lech0);
        assert!(r[0].dinh);
        assert!((s.ds[0].vt.x - v.x).hypot(s.ds[0].vt.y - v.y) < 0.05, "{:?}", s.ds[0].vt);
        let (a, b) = (bong(&h, &v2, &tt), r[0].khung);
        let t = tam_da_giac(&a[0]);
        assert!(t.0 > b[0] as f64 && t.0 < b[2] as f64 && t.1 > b[1] as f64 && t.1 < b[3] as f64, "{t:?} {b:?}");
    }

    /// Tô một vật màu `mau` ở chỗ v lên ảnh và lên nhãn `so`.
    fn to(anh: &mut AnhYuv, nhan: &mut [u8], h: &HinhVat, v: &ViTri, tt: &TuThe, mau: [u8; 3], so: u8) {
        let (w, c) = (anh.w, anh.h);
        for d in bong(h, v, tt) {
            to_da_giac(&[d], w, c, 0, 0, |j, a, b| {
                nhan[j * w + a..j * w + b].fill(so);
                for x in a..b {
                    anh.y[j * w + x] = mau[0];
                    let q = (j / 2 * (w / 2) + x / 2) * 2;
                    (anh.uv[q], anh.uv[q + 1]) = (mau[1], mau[2]);
                }
            });
        }
    }

    #[test]
    fn nhan_lai_vat_lo_ra_sau_vat_khac() {
        let tt = camera_thu();
        let (w, c) = (1640usize, 1232usize);
        let trong = AnhYuv { w, h: c, y: vec![140; w * c], uv: vec![120; w * c / 2] };
        let vung = vec![1u8; w * c / 4];
        let cao = HinhVat { cac: vec![Khoi { dang: Dang::Hop, p: [9.0, 8.0, 0.0, 3.0, 3.0, 6.0], lech: 0.0, he: 1.0, lech_bong: 0.0, lech_cao: 0.0 }], ..hop() };
        let ((h1, v1), (h2, v2)) = (cao.chuan(), hop().chuan());
        let (xanh, vang) = ([90u8, 100, 100], [170, 60, 150]);
        let mut s = SoVat::default();
        // hai vật đứng riêng: nhớ dáng và màu
        for (h, v, mau) in [(&h1, v1, xanh), (&h2, ViTri { x: 3.0, y: 20.0, ..v2 }, vang)] {
            let (mut a, mut n) = (trong.clone(), vec![0u8; w * c]);
            to(&mut a, &mut n, h, &v, &tt, mau, 1);
            let m = MatNa::tu_nhan(&n, w, c, 1, 4).unwrap();
            let mau = MauVat::hoc(&a, &m);
            s.nhan_hinh(HinhVat { cac: h.dat(&v), ..hop() }, GocNhin::moi(tt, m, None), mau, 0.0);
        }
        // vật 2 biến mất rồi hiện ra phía sau vật 1, chỉ thò ra một phần
        let sau = ViTri { x: 11.6, y: 13.0, z: 0.0, goc: v2.goc };
        let khung = |s: &mut SoVat, co: bool, luc: f64| {
            let (mut a, mut n) = (trong.clone(), vec![0u8; w * c]);
            if co {
                to(&mut a, &mut n, &h2, &sau, &tt, vang, 1);
            }
            to(&mut a, &mut n, &h1, &v1, &tt, xanh, 1);
            let m = MatNa::tu_nhan(&n, w, c, 1, 0).unwrap();
            let (x, y) = (m.x0 as usize / 2, m.y0 as usize / 2);
            let ds = [Manh { vien: vec![], khung: Vung { x0: x, y0: y, x1: x + m.w / 2, y1: y + m.h / 2, n: m.dien_tich as usize / 4 }, cham_mep: false, da: 0.0 }];
            s.cap_nhat(&Khung { go: (19.0, 26.0), ds: &ds, nhan: &n, anh: &a, vung: &vung, quanh: &[], ngoai: &[false], tt: &tt, luc, yen: &|_| 0 })
        };
        for i in 1..=12 {
            khung(&mut s, false, i as f64 * 0.05);
        }
        assert_eq!(s.ds.iter().map(|v| v.so).collect::<Vec<_>>(), [1]);
        let r = khung(&mut s, true, 0.65);
        assert!(r.is_empty(), "{r:?}");
        assert_eq!(s.ds.iter().map(|v| v.so).collect::<Vec<_>>(), [1, 2]);
        let (a, b) = (s.ds[0].vt, s.ds[1].vt);
        assert!((a.x - v1.x).hypot(a.y - v1.y) < 0.03, "{a:?}");
        assert!((b.x - sau.x).hypot(b.y - sau.y) < 0.4 && b.z == 0.0, "{b:?} {sau:?}");
    }

    #[test]
    fn vat_bi_lay_di_thi_bo_ca_khi_moi_thu_nam_yen() {
        let tt = camera_thu();
        let (h, v) = hop().chuan();
        let (w, c) = (1640usize, 1232usize);
        let anh = AnhYuv { w, h: c, y: vec![140; w * c], uv: vec![120; w * c / 2] };
        let (nhan, vung) = (vec![0u8; w * c], vec![1u8; w * c / 4]);
        let mut s = SoVat::default();
        s.nhan_hinh(HinhVat { cac: h.dat(&v), ..hop() }, GocNhin::moi(tt, ve(&h, &v, &tt), None), MauVat::default(), 0.0);
        // chỗ đó đã yên từ lâu, và những khung sau thì y như nhau
        s.cap_nhat(&Khung { go: (19.0, 26.0), ds: &[], nhan: &nhan, anh: &anh, vung: &vung, quanh: &[], ngoai: &[], tt: &tt, luc: 0.1, yen: &|_| 50 });
        assert!(!s.yen_ca());
        (2..=5).for_each(|i| s.van_yen(i as f64 * 0.1));
        assert!(s.ds.is_empty());
    }

    #[test]
    fn giu_so_khi_vat_tro_lai() {
        let tt = camera_thu();
        let (h, v) = hop().chuan();
        let mat = |v: &ViTri| ve(&h, v, &tt);
        let mau = MauVat { co: vec![], diem: vec![], giua: [100.0, 120.0, 150.0] };
        let dat = |v: &ViTri| HinhVat { cac: h.dat(v), ..hop() };
        let mut s = SoVat::default();
        let g = |v: &ViTri| GocNhin::moi(tt, mat(v), None);
        assert_eq!(s.nhan_hinh(dat(&v), g(&v), mau.clone(), 0.0), 1);
        // trống trơn một lúc thì mất
        let (anh, vung) = (AnhYuv { w: 1640, h: 1232, y: vec![90; 1640 * 1232], uv: vec![120; 1640 * 616] }, vec![1u8; 820 * 616]);
        let nhan = vec![0u8; 1640 * 1232];
        for i in 1..20 {
            s.cap_nhat(&Khung { go: (19.0, 26.0), ds: &[], nhan: &nhan, anh: &anh, vung: &vung, quanh: &[], ngoai: &[], tt: &tt, luc: i as f64 * 0.05, yen: &|_| 0 });
        }
        assert!(s.ds.is_empty());
        let w = ViTri { x: v.x - 4.0, ..v };
        assert_eq!(s.nhan_hinh(dat(&w), g(&w), mau.clone(), 2.0), 1);
        let w = ViTri { x: v.x + 5.0, ..v };
        assert_eq!(s.nhan_hinh(dat(&w), g(&w), mau, 2.0), 2);
    }
}
