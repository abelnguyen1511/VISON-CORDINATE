//! Theo dõi từng vật: đang ở tình trạng nào, đã gắp được chưa và vì sao chưa; và các cách gắp. Bản Rust của he_thong/trang_thai.py và diem_gap.py cho vật đã có vị trí 3D.
//!   moi   vừa thấy        doi   đang dời        yen   nằm yên        khuat   không nhìn ra được (tay che): giữ số cũ, không cho gắp, tay máy vẫn phải tránh
use super::toan::*;
use serde_json::{json, Value};

const YEN: f64 = 0.7; // nằm yên chừng này giây mới cho gắp
const ON: f64 = 0.3; // và số đưa ra không đổi chừng này giây
const CHO_DO: f64 = 2.0; // bút: chờ camera trên nhận ra đầu kim lâu nhất chừng này giây
const HUT: f64 = 0.25; // hụt khớp chưa tới chừng này giây thì coi như vẫn đang thấy
const MAT: f64 = 0.7; // không còn dấu vết gì quá chừng này giây: vật đã rời bàn
const DOI: f64 = 1.5; // số đổi quá chừng này mm là có đổi
const CHUA: f64 = 2.0; // ngón kẹp cách vật bên cạnh ít nhất chừng này mm, cộng thêm sai số của vật đó
const NGHIENG_MAX: f64 = 10.0; // vật nghiêng quá chừng này độ thì kẹp thẳng từ trên xuống không chắc
const SAI_MAX: f64 = 8.0; // sai ngang hơn chừng này thì không gắp (theo phần mềm tay máy)
pub const NGON: f64 = 7.0; // ngón tròn, đường kính (mm)
/// Góc đổi quá chừng này độ là có đổi; sai dọc thân bao nhiêu mm thì hai ngón vẫn còn nằm trên vật
const GOC: [f64; 3] = [2., 2., 5.];
const DOC: [f64; 3] = [5., 35., 5.];

/// Số đo của một vật ở một lượt.
#[derive(Clone)]
pub struct So {
    pub ten: usize,
    pub r: M3,
    pub t: V3,
    pub yaw: f64,
    pub nghieng: f64,
    pub cach_ban: f64,
    pub nam: bool,
    /// Sai ngang, sai dọc thân (mm)
    pub sai: f64,
    pub sai_doc: f64,
    /// Vì sao chưa tin được độ cao
    pub cho_3d: Option<String>,
}
impl So {
    /// Đã phân biệt được đầu nào là đầu kim.
    fn da_do(&self) -> bool {
        self.sai_doc <= 3.
    }
    /// Các điểm của khối đã thưa bớt (đáy ở z = 0) đang ở đâu.
    fn dat(&self, x: V3) -> V3 {
        cong(mv(&self.r, [x[0], x[1], x[2] - hs().vat[self.ten].co[2] / 2.]), self.t)
    }
}
/// b nằm lệch a bao nhiêu: ngang thân, dọc thân (mm), góc không kể đầu đuôi (độ), có ngược đầu không.
fn so_cho(a: &So, b: &So) -> (f64, f64, f64, bool) {
    let ((s, c), dx, dy) = (a.yaw.to_radians().sin_cos(), b.t[0] - a.t[0], b.t[1] - a.t[1]);
    let d = ((b.yaw - a.yaw + 180.).rem_euclid(360.) - 180.).abs();
    ((dy * c - dx * s).abs(), (dx * c + dy * s).abs(), d.min(180. - d), d > 90.)
}
/// Một cách gắp thẳng từ trên xuống. tam: giữa hai ngón, z là đầu ngón; goc: hướng hai ngón khép lại (độ); rong: bề dày chỗ kẹp; mo: mở kẹp trước khi hạ xuống.
struct Gap {
    tam: V3,
    goc: f64,
    rong: f64,
    mo: f64,
    vuong: Option<usize>,
}
fn cac_gap(p: &So) -> Vec<Gap> {
    hs().vat[p.ten].gap.iter().map(|g| {
        let a = g.goc.to_radians();
        let d = mv(&p.r, [a.cos(), a.sin(), 0.]);
        Gap { tam: p.dat(g.tam), goc: (d[1].atan2(d[0]).to_degrees() + 90.).rem_euclid(180.) - 90., rong: g.rong, mo: g.rong + 2. * p.sai + 4., vuong: None }
    }).collect()
}
/// Kẹp lúc đã mở: giữa hai ngón, tâm ngón 1, tâm ngón 2.
fn hinh_kep(tam: V3, goc: f64, mo: f64) -> [V3; 3] {
    let (s, c) = goc.to_radians().sin_cos();
    let d = (mo + NGON) / 2.;
    [tam, [tam[0] + d * c, tam[1] + d * s, tam[2]], [tam[0] - d * c, tam[1] - d * s, tam[2]]]
}
/// Bóng các mảnh của một vật trên bàn (đa giác, ngược chiều kim đồng hồ), và đỉnh cao nhất của từng mảnh.
fn bong(p: &So) -> Vec<(Vec<[f64; 2]>, f64)> {
    hs().vat[p.ten].manh.iter().map(|m| {
        let x: Vec<V3> = m.iter().map(|x| p.dat(*x)).collect();
        (bao_loi(x.iter().map(|x| [x[0], x[1]]).collect()), x.iter().map(|x| x[2]).fold(f64::MIN, f64::max))
    }).collect()
}
/// Đĩa tròn tâm c, bán kính r có chạm đa giác lồi không.
fn cham_da_giac(q: &[[f64; 2]], c: [f64; 2], r: f64) -> bool {
    let mut trong = true;
    for (i, a) in q.iter().enumerate() {
        let b = q[(i + 1) % q.len()];
        let (e, d) = ([b[0] - a[0], b[1] - a[1]], [c[0] - a[0], c[1] - a[1]]);
        let k = ((d[0] * e[0] + d[1] * e[1]) / (e[0] * e[0] + e[1] * e[1]).max(1e-12)).clamp(0., 1.);
        if (d[0] - k * e[0]).hypot(d[1] - k * e[1]) < r {
            return true;
        }
        trong &= e[0] * d[1] - e[1] * d[0] > 0.;
    }
    trong && q.len() > 2
}

struct Vat {
    ma: u32,
    /// Số đưa ra; số lúc bắt đầu đứng; số đã chắc gần nhất và lúc đó
    ra: So,
    moc: So,
    chac: Option<(So, f64)>,
    sinh: f64,
    /// Nằm yên, số đứng, thấy liền từ lúc nào; dời lần cuối lúc nào
    yen: f64,
    on: f64,
    hien: f64,
    dong: f64,
    /// Không đo được, không còn cả dấu vết từ lúc nào (None: đang thấy)
    vang: Option<f64>,
    het: Option<f64>,
    da_yen: bool,
    /// Bút: đã biết chắc đầu nào là đầu kim, và từ đó chưa dời
    chieu: bool,
}
impl Vat {
    fn moi(ma: u32, p: &So, n: f64) -> Vat {
        Vat { ma, ra: p.clone(), moc: p.clone(), chac: None, sinh: n, yen: n, on: n, hien: n, dong: n, vang: None, het: None, da_yen: false, chieu: false }
    }
    /// Hụt quá lâu: tay che, hay vật đang nằm trong tay.
    fn khuat(&self, n: f64) -> bool {
        self.vang.is_some_and(|l| n - l > HUT)
    }
    /// Vật đang được thấy ở p.
    fn nhin(&mut self, p: &So, n: f64) {
        if self.khuat(n) {
            self.hien = n;
        }
        (self.vang, self.het, self.chieu) = (None, None, p.da_do());
        let but = p.ten == BUT;
        let mut ra = p.clone();
        if let Some((c, luc)) = self.chac.as_ref().filter(|_| but && !self.chieu) {
            let (ngang, doc, goc, _) = so_cho(c, p);
            let chua_doi = self.dong < *luc;
            if ngang < 3. && goc < 4. && doc < if chua_doi { 3. + p.sai_doc } else { 12. } {
                // lượt này không rõ đầu nào là đầu kim mà bút vẫn ở chỗ cũ: chiều cũ đúng hơn, có điều đã dời thì hết chắc
                ra = So { sai_doc: tron(if chua_doi { c.sai_doc } else { p.sai_doc } + if doc > DOI { doc } else { 0. }, 1), cho_3d: p.cho_3d.clone(), ..c.clone() };
                self.chieu = chua_doi;
            } else {
                self.dong = n; // đã thấy ở chỗ khác. Có quay về chỗ cũ thì cũng phải đo lại, vì có thể đã trở đầu
            }
        }
        let (ngang, doc, goc, nguoc) = so_cho(&self.moc, &ra);
        if ngang.max(doc) > DOI || goc > GOC[p.ten] || nguoc {
            self.on = n;
            if !(but && ra.da_do() && ngang < 3. && goc < 4.) {
                // vừa nhận ra đầu kim nên số trượt dọc thân hay quay đầu thì không phải là vật dời
                (self.yen, self.dong) = (n, n);
            }
            self.moc = ra.clone();
        }
        if if but { p.da_do() } else { n - self.yen >= YEN } {
            self.chac = Some((p.clone(), n));
        }
        self.ra = ra;
    }
    /// (tình trạng, mã lý do chưa gắp được, câu giải thích).
    fn xet(&mut self, n: f64) -> (&'static str, Option<&'static str>, Option<String>) {
        let (khuat, ra, yen) = (self.khuat(n), &self.ra, n - self.yen);
        let co = |tt, ma, ly: &str| (tt, Some(ma), Some(ly.to_string()));
        if khuat {
            return if yen >= YEN { co("khuat", "khuat", "không nhìn rõ, giữ số cũ") } else { co("doi", "doi", "đang dời, chưa khớp lại được") };
        }
        let tt = if yen >= YEN { "yen" } else if self.da_yen || self.dong > self.sinh { "doi" } else { "moi" };
        self.da_yen |= tt == "yen";
        if tt != "yen" {
            return co(tt, tt, if tt == "doi" { "đang dời" } else { "vừa thấy, chờ nằm yên" });
        }
        if ra.ten == BUT && !self.chieu && yen < CHO_DO {
            return co(tt, "cho_do", "chờ camera trên đo lại");
        }
        if n - self.on < ON || n - self.hien < ON {
            return co(tt, "so_moi", "số vừa đổi, chờ đứng");
        }
        if let Some(l) = &ra.cho_3d {
            return co(tt, "cho_3d", l); // chưa đo được độ cao thì không được coi là vật nằm sát bàn
        }
        if ra.nghieng > NGHIENG_MAX {
            return co(tt, "nghieng", &format!("đang nghiêng {:.0}°, kẹp thẳng xuống không chắc", ra.nghieng));
        }
        if ra.sai > SAI_MAX || ra.sai_doc > DOC[ra.ten] {
            return co(tt, "sai_lon", &format!("sai số còn lớn (±{:.0} mm)", ra.sai.max(ra.sai_doc)));
        }
        (tt, None, None)
    }
}

/// Đưa ra ngoài: số gọn cho trang xem, số đủ cho phần mềm tay máy.
pub struct Dua {
    pub gon: Value,
    pub du: Value,
}
#[derive(Default)]
pub struct TrangThai {
    ds: [Option<Vat>; 3],
    dem: u32,
    dut: Option<f64>,
}
impl TrangThai {
    /// Lúc này camera không dùng được.
    pub fn ngung(&mut self, n: f64) {
        self.dut.get_or_insert(n);
    }
    /// Có vật nào còn chờ thêm thời gian mới đổi tình trạng không.
    pub fn dang_cho(&self, n: f64) -> bool {
        self.ds.iter().flatten().any(|v| n - v.yen < CHO_DO + 0.3 || n - v.on < ON + 0.2 || n - v.hien < ON + 0.2 || v.vang.is_some())
    }
    /// v: số đo của các vật lúc này; con: vật nào chưa đo được nhưng còn dấu vết trên hình; ve: đưa ba điểm của kẹp lên hai hình (camera trên, camera ngang).
    pub fn cap(&mut self, v: &[So], con: [bool; 3], n: f64, ve: impl Fn(V3) -> [[f64; 2]; 2]) -> Vec<Dua> {
        if let Some(d) = self.dut.take() {
            // vừa dùng lại được: đếm lại từ đầu, vì trong lúc đó vật hay camera có thể đã dời
            if n - d > 10. {
                self.ds = Default::default();
            } else if n - d > 0.3 {
                self.ds.iter_mut().flatten().for_each(|v| (v.yen, v.on, v.hien, v.dong, v.vang, v.het) = (n, n, n, n, None, None));
            }
        }
        for p in v {
            if self.ds[p.ten].is_none() {
                self.dem += 1;
            }
            self.ds[p.ten].get_or_insert_with(|| Vat::moi(self.dem, p, n)).nhin(p, n);
        }
        for (k, o) in self.ds.iter_mut().enumerate() {
            let Some(x) = o.as_mut().filter(|_| v.iter().all(|p| p.ten != k)) else { continue };
            x.vang.get_or_insert(n);
            x.het = if con[k] { None } else { x.het.or(Some(n)) };
            if x.het.is_some_and(|l| n - l > MAT) {
                *o = None;
            }
        }
        let bong: Vec<_> = self.ds.iter().map(|v| v.as_ref().map(|v| (bong(&v.ra), v.ra.sai))).collect();
        self.ds.iter_mut().flatten().map(|v| {
            let (tt, mut ma, mut ly) = v.xet(n);
            let (p, khuat) = (&v.ra, v.khuat(n));
            let mut g = cac_gap(p);
            for g in &mut g {
                // hạ hai ngón xuống rồi khép lại thì đụng vật nào. Mảnh thấp hơn đầu ngón thì ngón đi qua bên trên
                let ngon = [g.mo, g.rong].map(|r| hinh_kep(g.tam, g.goc, r));
                g.vuong = (0..3).filter(|k| *k != p.ten).find(|k| bong[*k].as_ref().is_some_and(|(b, sai)| b.iter().any(|(q, cao)| *cao > g.tam[2] && ngon.iter().any(|h| h[1..].iter().any(|c| cham_da_giac(q, [c[0], c[1]], NGON / 2. + CHUA + sai))))));
            }
            g.sort_by_key(|g| g.vuong.is_some()); // chỗ không vướng đứng trước, còn lại giữ thứ tự cũ
            if let (None, Some(w)) = (ma, g[0].vuong) {
                (ma, ly) = (Some("vuong"), Some(format!("vướng {}", NHAN[w])));
            }
            let gj: Vec<Value> = g.iter().map(|g| json!({"x": tron(g.tam[0], 1), "y": tron(g.tam[1], 1), "z": tron(g.tam[2], 1), "goc": tron(g.goc, 1), "rong": tron(g.rong, 1), "mo": tron(g.mo, 1), "vuong": g.vuong.map(|w| TEN[w])})).collect();
            let kep = hinh_kep(g[0].tam, g[0].goc, g[0].mo).map(&ve);
            let co = &hs().vat[p.ten];
            let chung = json!({"id": v.ma, "ten": TEN[p.ten], "nhan": NHAN[p.ten], "so": 900 + p.ten, "che": khuat, "trang_thai": tt, "gap_duoc": ma.is_none(), "ma": ma, "ly_do": ly, "chieu_chac": !khuat && (p.ten != BUT || v.chieu),
                "yen_giay": if tt == "yen" { tron(n - v.yen, 1) } else { 0. }, "thay_ms": v.vang.map_or(0., |l| ((n - l) * 1e3).round()), "nguon": "3D", "cach_ban": tron(p.cach_ban, 1), "nam": p.nam, "nghieng": tron(p.nghieng, 1)});
            let gop = |mut a: Value, b: &Value| { a.as_object_mut().unwrap().extend(b.as_object().unwrap().clone()); a };
            let gon = gop(gop(gj[0].clone(), &chung), &json!({"sai_ngang": p.sai, "sai_doc": p.sai_doc, "px": kep.map(|k| k[0]), "px_trai": kep.map(|k| k[1]), "khoi": []}));
            let du = gop(json!({"x": tron(p.t[0], 2), "y": tron(p.t[1], 2), "yaw": tron(p.yaw, 1), "length": co.co[0], "width": co.co[1], "height": co.co[2], "z": tron(p.t[2] - if p.ten == BUT { hs().co_but } else { co.co[2] / 2. }, 1), "z_tam": tron(p.t[2], 2),
                "R": p.r, "error_mm": p.sai, "error_doc_mm": p.sai_doc, "error_deg": co.sai_goc, "doc_tren": !khuat, "trung": if khuat { 0. } else { 1. }, "lech": 0., "camera": [0, 2], "gap": gj}), &chung);
            Dua { gon, du }
        }).collect()
    }
}

#[cfg(test)]
mod thu {
    use super::*;

    fn so(ten: usize, x: f64, y: f64) -> So {
        So { ten, r: E3, t: [x, y, hs().vat[ten].co[2] / 2.], yaw: 0., nghieng: 0., cach_ban: 0., nam: true, sai: 1., sai_doc: 1., cho_3d: None }
    }

    #[test]
    fn yen_roi_moi_cho_gap_va_vat_ben_canh_thi_vuong() {
        let ve = |_: V3| [[0.; 2]; 2];
        let mut t = TrangThai::default();
        let lay = |r: Vec<Dua>, i: usize| (r[i].gon["trang_thai"].as_str().unwrap().to_string(), r[i].gon["gap_duoc"].as_bool().unwrap(), r[i].gon["ma"].clone());
        assert_eq!(lay(t.cap(&[so(0, 0., 0.)], [false; 3], 0., ve), 0).0, "moi");
        for i in 1..10 {
            t.cap(&[so(0, 0., 0.)], [false; 3], 0.1 * i as f64, ve);
        }
        assert_eq!(lay(t.cap(&[so(0, 0., 0.)], [false; 3], 1.1, ve), 0), ("yen".into(), true, Value::Null));
        // dời 5 mm: phải chờ yên lại
        assert_eq!(lay(t.cap(&[so(0, 5., 0.)], [false; 3], 1.2, ve), 0).0, "doi");
        // không thấy nữa nhưng còn dấu vết: giữ chỗ, không cho gắp; hết dấu vết thì bỏ
        t.cap(&[], [true, false, false], 2.5, ve);
        assert_eq!(lay(t.cap(&[], [true, false, false], 2.8, ve), 0).0, "khuat");
        t.cap(&[], [false; 3], 2.9, ve);
        assert_eq!(t.cap(&[], [false; 3], 3.7, ve).len(), 0);
        // hộp đặt chồng lên đúng chỗ ngón kẹp phải hạ xuống
        let mut t = TrangThai::default();
        for i in 0..20 {
            t.cap(&[so(0, 0., 0.), so(HOP, 25., 0.)], [false; 3], 0.1 * i as f64, ve);
        }
        assert_eq!(lay(t.cap(&[so(0, 0., 0.), so(HOP, 25., 0.)], [false; 3], 2., ve), 0).2, "vuong");
    }
}
