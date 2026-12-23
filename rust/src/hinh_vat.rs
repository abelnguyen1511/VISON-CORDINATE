//! Hình 3D cuối cùng của vật: một khối cơ bản nếu khớp, không thì ghép vài khối. Một mảng mặt nạ có thể là nhiều vật che nhau: tách ra.
use crate::ghep::{cach, khop_ghep, loc};
use crate::hinh_hoc::chieu;
use crate::khop::{khop, khop_lai, Cham, la_coc, CaiDat, GocNhin, Khoi, CAC_DANG};

/// Bản đồ cột trên mặt gỗ, ô nhỏ cạnh `buoc`. Đỉnh 0 là trống.
#[derive(Clone, Debug, Default)]
pub struct BanDo {
    pub x0: f64,
    pub y0: f64,
    pub buoc: f64,
    pub nx: usize,
    pub ny: usize,
    pub dinh: Vec<f32>,
}

impl BanDo {
    pub fn tai(&self, x: f64, y: f64) -> f64 {
        let (i, j) = ((x - self.x0) / self.buoc, (y - self.y0) / self.buoc);
        if i < 0.0 || j < 0.0 || i >= self.nx as f64 || j >= self.ny as f64 {
            return 0.0;
        }
        self.dinh[j as usize * self.nx + i as usize] as f64
    }

    fn tam(&self, i: usize, j: usize) -> (f64, f64) {
        (self.x0 + (i as f64 + 0.5) * self.buoc, self.y0 + (j as f64 + 0.5) * self.buoc)
    }
}

#[derive(Clone, Debug)]
pub enum TuDo {
    LangTru(BanDo),
    TruongCao(BanDo),
}

#[derive(Clone, Debug)]
pub struct HinhVat {
    /// Các khối ghép thành vật, khối to nhất đứng đầu.
    pub cac: Vec<Khoi>,
    /// Mức không khớp của cả nhóm.
    pub lech: f64,
    /// Bóng lệch mặt nạ bao nhiêu lần sai số thường gặp: dưới 3 là khớp tốt
    pub lech_bong: f64,
    /// Độ cao mạng đo phải nhân với số này
    pub he: f64,
}

impl HinhVat {
    fn don(k: Khoi, sai: f64) -> HinhVat {
        HinhVat { cac: vec![k], lech: k.lech, lech_bong: k.lech_bong / sai, he: k.he }
    }

    pub fn cao(&self) -> f64 {
        self.cac.iter().map(|k| k.cao()).fold(0.0, f64::max)
    }

    /// Đoạn [đáy, đỉnh] của vật trên cột đứng qua (x, y), gộp các khối.
    pub fn cot(&self, x: f64, y: f64) -> Option<(f64, f64)> {
        self.cac.iter().filter_map(|k| k.cot(x, y)).reduce(|a, b| (a.0.min(b.0), a.1.max(b.1)))
    }
}

/// Khối đơn khớp tới mức này (lần sai số mép) thì khỏi thử ghép.
const CAN_GHEP: f64 = 3.0;

/// Dựng hình của một vật đã biết chắc là một vật. Góc đầu tiên là góc mới nhất.
pub fn dung_hinh(goc: &[GocNhin], cd: CaiDat) -> Option<HinhVat> {
    let ks = khop(goc, cd, &CAC_DANG);
    let mut don = *ks.first()?;
    let sai = goc[0].m.sai(cd.sai_mep);
    if don.lech_bong > CAN_GHEP * sai {
        if let Some(k) = khop_lai(&Cham::moi(goc, cd), &ks).filter(|k| k.lech < don.lech - 0.5) {
            don = la_coc(goc, &k).unwrap_or(k);
        }
    }
    if don.lech_bong > CAN_GHEP * sai {
        if let Some(g) = khop_ghep(goc, cd, &don, 3) {
            let mut cac = g.cac;
            if let Some(k) = la_coc(goc, &Khoi { he: g.he, ..cac[0] }) {
                cac[0] = k;
            }
            return Some(HinhVat { cac, lech: g.lech, lech_bong: g.lech_bong / sai, he: g.he });
        }
    }
    Some(HinhVat::don(don, sai))
}

/// Pixel không khối nào che mà cách mép khối gần nhất quá chừng này pixel thì coi là chưa rõ của ai (bóng đổ giữa hai vật chẳng hạn).
const LOANG: usize = 5;

/// Mỗi pixel của mặt nạ thuộc khối nào (số thứ tự), theo khối mà tia nhìn gặp trước. Pixel không khối nào che thì theo pixel gần nhất.
fn chia_pixel(g: &GocNhin, ks: &[Khoi]) -> Vec<u8> {
    const TRONG: u8 = 255;
    let (w, h) = (g.m.w, g.m.h);
    let mut nh = vec![TRONG; w * h];
    let mut hang: Vec<usize> = vec![];
    for k in 0..w * h {
        if g.m.m[k] == 0 {
            continue;
        }
        let d = g.tt.tia((g.m.x0 + (k % w) as i32) as f64, (g.m.y0 + (k / w) as i32) as f64);
        let gan = ks.iter().enumerate().filter_map(|(i, t)| t.gap(&g.o, &d).map(|z| (i, z))).max_by(|a, b| a.1.total_cmp(&b.1));
        if let Some((i, _)) = gan {
            nh[k] = i as u8;
            hang.push(k);
        }
    }
    // loang ra các pixel còn trống ở sát mép
    for _ in 0..LOANG {
        let mut sau = vec![];
        for &k in &hang {
            let (i, j) = (k % w, k / w);
            for (a, b) in [(i.wrapping_sub(1), j), (i + 1, j), (i, j.wrapping_sub(1)), (i, j + 1)] {
                if a < w && b < h && g.m.m[b * w + a] > 0 && nh[b * w + a] == TRONG {
                    nh[b * w + a] = nh[k];
                    sau.push(b * w + a);
                }
            }
        }
        hang = sau;
    }
    nh
}

/// Màu của từng pixel mặt nạ (Y, U, V), để biết hai khối có cùng một vật không.
pub type Mau<'a> = &'a dyn Fn(i32, i32) -> [f32; 3];

fn mau_giua(g: &GocNhin, nh: &[u8], so: u8, mau: Mau) -> [f32; 3] {
    let w = g.m.w;
    let ds: Vec<[f32; 3]> = (0..nh.len()).filter(|&k| nh[k] == so).step_by(3).map(|k| mau(g.m.x0 + (k % w) as i32, g.m.y0 + (k / w) as i32)).collect();
    if ds.is_empty() {
        return [0.0; 3];
    }
    [0, 1, 2].map(|c| {
        let mut v: Vec<f32> = ds.iter().map(|x| x[c]).collect();
        let k = v.len() / 2;
        *v.select_nth_unstable_by(k, f32::total_cmp).1
    })
}

/// Chỉ nhận khi một khối đơn khớp gần như hoàn toàn (bóng lệch dưới `hon` lần sai số mép). Dùng cho mảng có thể là bàn tay: tay không giống khối nào cả.
pub fn mot_khoi(g: GocNhin, cd: CaiDat, mau: Mau, hon: f64) -> Option<(GocNhin, HinhVat)> {
    let goc = [g.voi_mau(mau)];
    let k = *khop(&goc, cd, &CAC_DANG).first()?;
    let [g] = goc;
    let h = HinhVat::don(k, g.m.sai(cd.sai_mep));
    (h.lech_bong < hon).then_some((g, h))
}

/// Dựng hình cho một mảng mặt nạ chưa biết là một vật hay nhiều vật che nhau. Trả về từng vật kèm góc nhìn riêng của nó.
pub fn tach_dung(g: GocNhin, cd: CaiDat, mau: Mau) -> Vec<(GocNhin, HinhVat)> {
    let goc = [g.voi_mau(mau)];
    let Some(h) = dung_hinh(&goc, cd) else { return vec![] };
    let [g] = goc;
    if h.cac.len() < 2 {
        return vec![(g, h)];
    }
    let nh = chia_pixel(&g, &h.cac);
    let ms: Vec<[f32; 3]> = (0..h.cac.len()).map(|i| mau_giua(&g, &nh, i as u8, mau)).collect();
    // hai khối là một vật khi chạm nhau hoặc cùng màu: khe hở giữa hai vật che nhau thì camera không nhìn thấy được
    let chung = |i: usize, j: usize| {
        let (a, b) = (ms[i], ms[j]);
        let cung_mau = (a[1] - b[1]).hypot(a[2] - b[2]) < 9.0 && (a[0] / b[0].max(1.0)).ln().abs() < 0.45;
        cung_mau || cach(&h.cac[i], &h.cac[j]) < 0.12 && (a[1] - b[1]).hypot(a[2] - b[2]) < 18.0
    };
    let mut nhom: Vec<Vec<usize>> = vec![];
    for i in 0..h.cac.len() {
        let (dinh, mut roi): (Vec<_>, Vec<_>) = nhom.into_iter().partition(|v| v.iter().any(|&j| chung(i, j)));
        let mut m: Vec<usize> = dinh.into_iter().flatten().collect();
        m.push(i);
        roi.push(m);
        nhom = roi;
    }
    if nhom.len() < 2 {
        return vec![(g, h)];
    }
    let mut kq = vec![];
    for v in nhom {
        let Some(g2) = loc(&g, |k| v.contains(&(nh[k] as usize))) else { continue };
        let goc = [g2.voi_mau(mau)];
        if let Some(t) = dung_hinh(&goc, cd) {
            let [g2] = goc;
            kq.push((g2, t));
        }
    }
    kq
}

/// Khung làm việc trên mặt gỗ: bao mặt nạ chiếu xuống z = 0 và z = h.
fn khung(g: &GocNhin, h: f64) -> BanDo {
    let mut b = [f64::MAX, f64::MAX, f64::MIN, f64::MIN];
    let (i0, i1) = (crate::hinh_hoc::nghich_dao(&g.tt.h_tai(0.0)), crate::hinh_hoc::nghich_dao(&g.tt.h_tai(h)));
    for j in 0..g.m.h {
        let dong = &g.m.m[j * g.m.w..][..g.m.w];
        let (Some(a), Some(c)) = (dong.iter().position(|&v| v > 0), dong.iter().rposition(|&v| v > 0)) else { continue };
        for i in [a, c] {
            for t in [&i0, &i1] {
                let (x, y) = chieu(t, (g.m.x0 + i as i32) as f64, (g.m.y0 + j as i32) as f64);
                b = [b[0].min(x), b[1].min(y), b[2].max(x), b[3].max(y)];
            }
        }
    }
    let buoc = ((b[2] - b[0]).max(b[3] - b[1]) / 160.0).clamp(0.025, 0.1);
    let (x0, y0) = (b[0] - 2.0 * buoc, b[1] - 2.0 * buoc);
    let (nx, ny) = (((b[2] - x0) / buoc) as usize + 3, ((b[3] - y0) / buoc) as usize + 3);
    BanDo { x0, y0, buoc, nx, ny, dinh: vec![0.0; nx * ny] }
}

/// Đáy của lăng trụ cao h: chỗ mà cả chân (z = 0) lẫn đỉnh (z = h) đều chiếu vào trong mặt nạ.
fn day_lang_tru(g: &GocNhin, h: f64, b: &mut BanDo) -> usize {
    let (h0, h1) = (g.tt.h_tai(0.0), g.tt.h_tai(h));
    let mut n = 0;
    for j in 0..b.ny {
        for i in 0..b.nx {
            let (x, y) = b.tam(i, j);
            let (u, v) = chieu(&h0, x, y);
            let trong = g.m.co(u, v) && {
                let (u, v) = chieu(&h1, x, y);
                g.m.co(u, v)
            };
            b.dinh[j * b.nx + i] = if trong { h as f32 } else { 0.0 };
            n += trong as usize;
        }
    }
    n
}

/// Độ cao điểm đầu tiên tia gặp trên bản đồ cột, đi từ độ cao h xuống.
fn gap(b: &BanDo, g: &GocNhin, d: &[f64; 3], h: f64) -> Option<f64> {
    let n = ((h * 2.4 / b.buoc) as usize).clamp(6, 90);
    (0..=n).map(|k| h * (1.0 - k as f64 / n as f64)).find(|z| {
        let t = (z - g.o[2]) / d[2];
        b.tai(g.o[0] + t * d[0], g.o[1] + t * d[1]) >= *z - 1e-9 && b.tai(g.o[0] + t * d[0], g.o[1] + t * d[1]) > 0.0
    })
}

/// Mức không khớp của lăng trụ: phần mặt nạ không giải thích được + lệch với độ cao mạng đo (đã chỉnh hệ số chung).
fn cham_lang_tru(g: &GocNhin, b: &BanDo, h: f64, cd: &CaiDat) -> (f64, f64) {
    let n = g.tia.len();
    let z: Vec<Option<f64>> = g.tia.iter().map(|(d, _)| gap(b, g, d, h)).collect();
    let (mut a, mut c, mut truot) = (0.0, 0.0, 0);
    for (z, (_, d)) in z.iter().zip(&g.tia) {
        match z {
            Some(z) => {
                a += z;
                c += d;
            }
            None => truot += 1,
        }
    }
    let he = if c > 1e-6 { (a / c).clamp(0.4, 2.5) } else { 1.0 };
    let s = 0.06 + cd.sai_cao * h;
    let r: f64 = z.iter().zip(&g.tia).map(|(z, (_, d))| z.map_or(3.0, |z| ((z - he * d).abs() / s).min(3.0))).sum::<f64>() / n as f64;
    (cd.lech_bong(truot as f64 / n as f64, g.m.sai(cd.sai_mep)) + cd.tin_cao * r + cd.tin_he * cd.lech_he(he, h), he)
}

fn lang_tru(g: &GocNhin, cd: &CaiDat) -> Option<(BanDo, f64)> {
    let h0 = g.phan_vi(0.9)?.clamp(0.08, 0.7 * g.o[2]);
    let mut b = khung(g, 1.5 * h0);
    let mut thu = |h: f64| if day_lang_tru(g, h, &mut b) < 6 { 999.0 } else { cham_lang_tru(g, &b, h, cd).0 };
    let ds: Vec<f64> = (0..16).map(|i| h0 * (0.6 + 0.06 * i as f64)).collect();
    let e: Vec<f64> = ds.iter().map(|&h| thu(h)).collect();
    let i = (0..ds.len()).min_by(|&a, &b| e[a].total_cmp(&e[b])).unwrap();
    let (mut tot, mut h) = (e[i], ds[i]);
    for k in -4..=4 {
        let q = ds[i] + 0.012 * k as f64 * h0;
        let v = thu(q);
        if v < tot {
            (tot, h) = (v, q);
        }
    }
    if day_lang_tru(g, h, &mut b) < 6 {
        return None;
    }
    Some((b, tot))
}

/// Đưa từng điểm nhìn thấy về đúng chỗ theo độ cao mạng đo (nhân hệ số he), ghi độ cao lớn nhất mỗi cột.
fn truong_cao(g: &GocNhin, z: &[f32], he: f64) -> BanDo {
    let dinh = z.iter().zip(&g.m.m).filter(|t| *t.1 > 0).map(|t| *t.0).fold(0.0f32, f32::max) as f64 * he;
    let mut b = khung(g, dinh.clamp(0.08, 0.7 * g.o[2]));
    // lấy dày hơn pixel để không bị thủng
    let day = 3;
    for j in 0..g.m.h {
        for i in 0..g.m.w {
            let k = j * g.m.w + i;
            if g.m.m[k] == 0 {
                continue;
            }
            let zz = (z[k] as f64 * he).max(0.03);
            for s in 0..day * day {
                let (u, v) = (((s % day) as f64 + 0.5) / day as f64 - 0.5, ((s / day) as f64 + 0.5) / day as f64 - 0.5);
                let d = g.tt.tia((g.m.x0 + i as i32) as f64 + u, (g.m.y0 + j as i32) as f64 + v);
                let t = (zz - g.o[2]) / d[2];
                let (x, y) = ((g.o[0] + t * d[0] - b.x0) / b.buoc, (g.o[1] + t * d[1] - b.y0) / b.buoc);
                if x >= 0.0 && y >= 0.0 && x < b.nx as f64 && y < b.ny as f64 {
                    let o = &mut b.dinh[y as usize * b.nx + x as usize];
                    *o = o.max(zz as f32);
                }
            }
        }
    }
    let r = (0.25 / b.buoc).round() as usize;
    lap(&mut b, r);
    b
}

/// Lấp khe hẹp giữa các điểm: nở rồi co (phép đóng) theo hai chiều.
fn lap(b: &mut BanDo, r: usize) {
    let qua = |a: &[f32], nx: usize, ny: usize, lon: bool| -> Vec<f32> {
        let chon = |x: f32, y: f32| if lon { x.max(y) } else { x.min(y) };
        let mut t = vec![0f32; a.len()];
        for j in 0..ny {
            for i in 0..nx {
                let (p, q) = (i.saturating_sub(r), (i + r).min(nx - 1));
                t[j * nx + i] = a[j * nx + p..=j * nx + q].iter().copied().reduce(chon).unwrap();
            }
        }
        let mut u = vec![0f32; a.len()];
        for j in 0..ny {
            let (p, q) = (j.saturating_sub(r), (j + r).min(ny - 1));
            for i in 0..nx {
                u[j * nx + i] = (p..=q).map(|k| t[k * nx + i]).reduce(chon).unwrap();
            }
        }
        u
    };
    let no = qua(&b.dinh, b.nx, b.ny, true);
    let co = qua(&no, b.nx, b.ny, false);
    b.dinh.iter_mut().zip(co).for_each(|(a, c)| *a = a.max(c));
}

/// Độ cao sát mép vật bị mạng trộn với nền: lấy lại từ điểm bên trong gần nhất.
fn sach_mep(g: &GocNhin, z: &[f32]) -> Vec<f32> {
    let (w, h) = (g.m.w, g.m.h);
    let mut r = z.to_vec();
    let mut lop = vec![0u8; w * h]; // số lớp tính từ mép vào, tối đa 3
    for l in 1..=2u8 {
        let truoc = lop.clone();
        for j in 0..h {
            for i in 0..w {
                let k = j * w + i;
                if g.m.m[k] == 0 || truoc[k] > 0 {
                    continue;
                }
                let bien = |x: isize, y: isize| x < 0 || y < 0 || x >= w as isize || y >= h as isize || {
                    let q = y as usize * w + x as usize;
                    g.m.m[q] == 0 || truoc[q] > 0
                };
                let (x, y) = (i as isize, j as isize);
                if bien(x - 1, y) || bien(x + 1, y) || bien(x, y - 1) || bien(x, y + 1) {
                    lop[k] = l;
                }
            }
        }
    }
    let lay = |i: usize, j: usize, r: &[f32], lop: &[u8]| -> Option<f32> {
        let mut gan: Option<(usize, f32)> = None;
        for b in j.saturating_sub(4)..(j + 5).min(h) {
            for a in i.saturating_sub(4)..(i + 5).min(w) {
                let q = b * w + a;
                if g.m.m[q] > 0 && lop[q] == 0 {
                    let d = a.abs_diff(i).pow(2) + b.abs_diff(j).pow(2);
                    if gan.is_none_or(|g| d < g.0) {
                        gan = Some((d, r[q]));
                    }
                }
            }
        }
        gan.map(|g| g.1)
    };
    let goc = r.clone();
    for j in 0..h {
        for i in 0..w {
            let k = j * w + i;
            if lop[k] > 0 {
                if let Some(v) = lay(i, j, &goc, &lop) {
                    r[k] = v;
                }
            }
        }
    }
    r
}

/// Dựng riêng bằng dáng tự do, để so sánh: 1 lăng trụ đáy bất kỳ, 2 trường độ cao. Kèm mức không khớp của lăng trụ.
pub fn dung_thu(g: &GocNhin, cd: CaiDat, kieu: i32) -> Option<(TuDo, f64)> {
    let khoi = *khop(std::slice::from_ref(g), cd, &CAC_DANG).first()?;
    if kieu == 1 {
        return lang_tru(g, &cd).map(|t| (TuDo::LangTru(t.0), t.1));
    }
    let he = if khoi.lech_bong < 8.0 * g.m.sai(cd.sai_mep) { khoi.he } else { 0.9 };
    Some((TuDo::TruongCao(truong_cao(g, &sach_mep(g, g.cao.as_ref()?), he)), 0.0))
}
