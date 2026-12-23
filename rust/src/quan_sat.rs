//! Chuẩn hoá những gì máy thấy thành input cho AI điều khiển trong không gian 3D.
//!
//! AI nào cũng được dạy với một hệ trục, một đơn vị, một thứ tự số cố định. Hồ sơ (tệp JSON trong `ho_so/`) ghi những thứ đó, còn ở đây tính ra
//! đúng các mảng AI cần: trạng thái từng vật, vector phẳng, bản đồ độ cao, khối 3D, đám mây điểm, ảnh từ camera ảo.
use crate::be_mat::{mat_go, AnhAo, BeMat, MayAo};
use crate::hinh_hoc::{chieu, chuyen_vi, dinh_thuc, nhan, nhan_v, TuThe, M3, V3};
use crate::theo::{TinhTrang, VatXuat, ViTri};
use serde_json::{json, Value};
use std::collections::HashMap;

pub const TEN_DANG: [&str; 11] = ["hop", "tru", "cau", "bau_duc", "tru_nam", "non", "vom", "coc", "vong", "nem", "ghep"];
/// Nhiều nhất mấy khối ghép thành một vật.
pub const SO_KHOI: usize = 3;
/// Không đoán trước xa hơn chừng này (giây).
const DOAN_XA: f64 = 0.15;
/// Số ở chỗ không biết là gì (bị tay che) trong các bản đồ số.
pub const KHONG_BIET: u8 = 255;

/// Sai số đo được trên phim và hình ảo có đáp án (docs/moc-3-input-cho-ai.md), độ lệch chuẩn: ngang tia nhìn, dọc tia nhìn, chiều đứng (ô), góc (radian).
/// Một camera thì chiều xa gần luôn kém hơn chiều ngang mấy lần.
pub const SAI: [[f64; 4]; 3] = [[0.03, 0.12, 0.05, 0.005], [0.04, 0.18, 0.05, 0.045], [0.07, 0.33, 0.07, 0.03]];
/// Chân vật bị che kín thì dọc tia nhìn lệch thêm cỡ này.
const SAI_CHAN: f64 = 2.0;
/// Không nhìn thấy càng lâu càng không chắc: coi như có thể trôi chừng này ô mỗi giây, nhiều nhất là chừng kia.
const TROI: (f64, f64) = (2.0, 5.0);

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Kieu {
    U8,
    I32,
    I64,
    F32,
    F64,
}

impl Kieu {
    fn co(self) -> usize {
        match self {
            Kieu::U8 => 1,
            Kieu::I32 | Kieu::F32 => 4,
            Kieu::I64 | Kieu::F64 => 8,
        }
    }

    /// Tên kiểu theo cách viết của numpy.
    fn ten(self) -> &'static str {
        match self {
            Kieu::U8 => "|u1",
            Kieu::I32 => "<i4",
            Kieu::I64 => "<i8",
            Kieu::F32 => "<f4",
            Kieu::F64 => "<f8",
        }
    }
}

/// Một mảng có tên trong khay.
#[derive(Clone, Debug)]
pub struct Mang {
    pub ten: String,
    pub kieu: Kieu,
    pub hinh: Vec<usize>,
    /// Bắt đầu ở byte thứ mấy
    pub tu: usize,
    pub y_nghia: String,
}

impl Mang {
    pub fn so(&self) -> usize {
        self.hinh.iter().product()
    }
}

/// Nhiều mảng nằm liền nhau trong một khối nhớ, chép một lần là xong.
#[derive(Clone, Default)]
pub struct Khay {
    pub mang: Vec<Mang>,
    du: Vec<u64>,
    co: usize,
}

impl Khay {
    fn them(&mut self, ten: &str, kieu: Kieu, hinh: &[usize], y_nghia: &str) {
        let tu = self.co.next_multiple_of(16);
        let m = Mang { ten: ten.into(), kieu, hinh: hinh.into(), tu, y_nghia: y_nghia.into() };
        self.co = tu + m.so() * kieu.co();
        self.mang.push(m);
        self.du.resize(self.co.div_ceil(8), 0);
    }

    pub fn byte(&self) -> &[u8] {
        // SAFETY: số nguyên 64 bit nào cũng đọc được như 8 byte, và du dài ít nhất co byte
        unsafe { std::slice::from_raw_parts(self.du.as_ptr() as *const u8, self.co) }
    }

    pub fn tim(&self, ten: &str) -> Option<usize> {
        self.mang.iter().position(|m| m.ten == ten)
    }

    fn lay<T: Copy>(&mut self, ten: &str, kieu: Kieu) -> &mut [T] {
        let i = self.tim(ten).unwrap_or_else(|| panic!("không có mảng {ten}"));
        let (tu, n) = (self.mang[i].tu, self.mang[i].so());
        assert_eq!((self.mang[i].kieu, std::mem::size_of::<T>()), (kieu, kieu.co()));
        // SAFETY: mảng nằm gọn trong du, bắt đầu ở bội số của 16, mọi chuỗi bit đều là số hợp lệ của các kiểu này
        unsafe { std::slice::from_raw_parts_mut((self.du.as_mut_ptr() as *mut u8).add(tu) as *mut T, n) }
    }

    pub fn f32(&mut self, ten: &str) -> &mut [f32] {
        self.lay(ten, Kieu::F32)
    }

    pub fn u8(&mut self, ten: &str) -> &mut [u8] {
        self.lay(ten, Kieu::U8)
    }

    fn i32(&mut self, ten: &str) -> &mut [i32] {
        self.lay(ten, Kieu::I32)
    }

    fn i64(&mut self, ten: &str) -> &mut [i64] {
        self.lay(ten, Kieu::I64)
    }

    fn f64(&mut self, ten: &str) -> &mut [f64] {
        self.lay(ten, Kieu::F64)
    }

    /// Phần tử thứ k của mảng thứ i, đổi sang f32.
    fn doc(&self, i: usize, k: usize) -> f32 {
        let m = &self.mang[i];
        let b = &self.byte()[m.tu + k * m.kieu.co()..][..m.kieu.co()];
        match m.kieu {
            Kieu::U8 => b[0] as f32,
            Kieu::I32 => i32::from_le_bytes(b.try_into().unwrap()) as f32,
            Kieu::I64 => i64::from_le_bytes(b.try_into().unwrap()) as f32,
            Kieu::F32 => f32::from_le_bytes(b.try_into().unwrap()),
            Kieu::F64 => f64::from_le_bytes(b.try_into().unwrap()) as f32,
        }
    }

    pub fn dac_ta(&self) -> Value {
        self.mang.iter().map(|m| json!({"ten": m.ten, "kieu": m.kieu.ten(), "hinh": m.hinh, "tu": m.tu, "y_nghia": m.y_nghia})).collect()
    }

    /// Nội dung các mảng dưới dạng JSON (chỉ nên dùng cho khay nhỏ).
    pub fn json(&self) -> Value {
        fn gap(hinh: &[usize], f: &mut dyn FnMut() -> Value) -> Value {
            match hinh {
                [] => f(),
                [n, con @ ..] => (0..*n).map(|_| gap(con, f)).collect(),
            }
        }
        let mut o = serde_json::Map::new();
        for (i, m) in self.mang.iter().enumerate() {
            let mut k = 0;
            let v = gap(&m.hinh, &mut || {
                k += 1;
                let b = &self.byte()[m.tu + (k - 1) * m.kieu.co()..][..m.kieu.co()];
                match m.kieu {
                    Kieu::I64 => json!(i64::from_le_bytes(b.try_into().unwrap())),
                    Kieu::F64 => json!(f64::from_le_bytes(b.try_into().unwrap())),
                    // số ngắn nhất đọc ra đúng f32 đó, khỏi kéo theo đuôi dài của f64
                    Kieu::F32 => json!(self.doc(i, k - 1).to_string().parse::<f64>().unwrap_or(0.0)),
                    _ => json!(self.doc(i, k - 1) as i64),
                }
            });
            o.insert(m.ten.clone(), v);
        }
        Value::Object(o)
    }
}

// ---------------------------------------------------------------- hồ sơ

/// Hệ trục và đơn vị của AI, so với hệ trục tấm gỗ (gốc ở góc lưới, x sang phải, y ra xa, z lên, đơn vị ô).
#[derive(Clone, Debug)]
pub struct HeTruc {
    /// Hàng i: trục i của AI là trục nào của tấm gỗ (hoán vị, có thể đổi dấu)
    p: M3,
    /// p sau khi xoay tấm gỗ quanh trục đứng
    m: M3,
    /// Gốc: giữa tấm gỗ, hay góc lưới
    giua: bool,
    dich: V3,
    /// Một ô bằng mấy đơn vị của AI
    dv: f64,
    quat_w_dau: bool,
    pub xoay: f64,
}

impl HeTruc {
    fn goc(&self, cot: f64, hang: f64) -> V3 {
        if self.giua { [cot / 2.0, hang / 2.0, 0.0] } else { [0.0; 3] }
    }

    /// Điểm trên hệ tấm gỗ (ô) sang hệ của AI. go: (số cột, số hàng).
    pub fn diem(&self, v: &V3, go: (f64, f64)) -> V3 {
        let g = self.goc(go.0, go.1);
        let q = nhan_v(&self.m, &[0, 1, 2].map(|i| (v[i] - g[i]) * self.dv));
        [0, 1, 2].map(|i| q[i] + self.dich[i])
    }

    pub fn nguoc(&self, v: &V3, go: (f64, f64)) -> V3 {
        let g = self.goc(go.0, go.1);
        let q = nhan_v(&chuyen_vi(&self.m), &[0, 1, 2].map(|i| (v[i] - self.dich[i]) / self.dv));
        [0, 1, 2].map(|i| q[i] + g[i])
    }

    /// Hướng trên hệ tấm gỗ sang hệ của AI.
    pub fn huong(&self, v: &V3) -> V3 {
        nhan_v(&self.m, v)
    }

    /// Cùng hệ trục đó nhưng tính bằng mét.
    pub fn theo_met(&self) -> HeTruc {
        HeTruc { dich: self.dich.map(|v| v * 0.01 / self.dv), dv: 0.01, ..self.clone() }
    }

    /// Ma trận xoay của vật (hệ tấm gỗ) sang hệ của AI. Trục riêng của vật cũng đổi tên theo.
    fn xoay_m(&self, r: &M3) -> M3 {
        nhan(&nhan(&self.m, r), &chuyen_vi(&self.p))
    }

    /// Chiều của góc quay quanh trục đứng: -1 với hệ trục bàn tay trái.
    fn chieu_quay(&self) -> f64 {
        dinh_thuc(&self.p) * (self.p[2] + self.p[5] + self.p[8])
    }

    /// Trục nào của AI là trục đứng, và hai trục nằm ngang.
    fn truc_dung(&self) -> (usize, [usize; 2]) {
        let d = (0..3).find(|i| self.p[i * 3 + 2] != 0.0).unwrap_or(2);
        let n: Vec<usize> = (0..3).filter(|i| *i != d).collect();
        (d, [n[0], n[1]])
    }

    fn quat(&self, r: &M3) -> [f64; 4] {
        // công thức chọn thành phần lớn nhất để khỏi mất số
        let t = [r[0] + r[4] + r[8], r[0] - r[4] - r[8], r[4] - r[0] - r[8], r[8] - r[0] - r[4]];
        let k = (0..4).max_by(|&a, &b| t[a].total_cmp(&t[b])).unwrap();
        let s = (1.0 + t[k]).max(1e-12).sqrt() * 2.0;
        let mut q = match k {
            0 => [0.25 * s, (r[7] - r[5]) / s, (r[2] - r[6]) / s, (r[3] - r[1]) / s],
            1 => [(r[7] - r[5]) / s, 0.25 * s, (r[1] + r[3]) / s, (r[2] + r[6]) / s],
            2 => [(r[2] - r[6]) / s, (r[1] + r[3]) / s, 0.25 * s, (r[5] + r[7]) / s],
            _ => [(r[3] - r[1]) / s, (r[2] + r[6]) / s, (r[5] + r[7]) / s, 0.25 * s],
        };
        if q[0] < 0.0 {
            q = q.map(|v| -v);
        }
        if self.quat_w_dau { q } else { [q[1], q[2], q[3], q[0]] }
    }

    /// Trục đúng kiểu của bộ mô phỏng vật lý thường gặp (bàn tay phải, z lên): khi đó mới xuất được cảnh sang MuJoCo ở hệ này.
    pub fn thuong(&self) -> bool {
        self.p == [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum ThuTu {
    GiuCho,
    Gan(V3),
    To,
}

/// Một đoạn của vector phẳng.
#[derive(Clone, Debug)]
struct Muc {
    lay: String,
    tru: Vec<f32>,
    nhan: Vec<f32>,
    chan: Option<[f32; 2]>,
    chan_sau: Option<[f32; 2]>,
    trong: f32,
}

#[derive(Clone, Debug)]
struct BanDoHs {
    o: [usize; 2],
    buoc: f64,
    tam: Option<[f64; 2]>,
    khoi: usize,
}

#[derive(Clone, Copy, Debug)]
struct DiemHs {
    so: usize,
    nhin_thay: bool,
}

#[derive(Clone, Debug)]
struct MayHs {
    ten: String,
    rong: usize,
    cao: usize,
    /// None: đứng đúng chỗ camera thật
    dat: Option<(f64, V3, V3)>,
    mau: bool,
}

/// AI cần input ra sao.
#[derive(Clone, Debug)]
pub struct HoSo {
    pub ten: String,
    pub he: HeTruc,
    pub so_vat: usize,
    thu_tu: ThuTu,
    /// Số lần công bố mỗi giây (giữa hai khung hình thì đoán chỗ mới của vật đang chạy)
    pub tan_so: f64,
    pub du_doan: bool,
    them: f64,
    theo_vat: bool,
    muc: Vec<Muc>,
    ban_do: Option<BanDoHs>,
    diem: Option<DiemHs>,
    may: Vec<MayHs>,
    pub goc: Value,
}

fn so_ds(v: &Value, ten: &str) -> Result<Vec<f32>, String> {
    match v {
        Value::Null => Ok(vec![]),
        Value::Number(n) => Ok(vec![n.as_f64().unwrap_or(0.0) as f32]),
        Value::Array(a) => a.iter().map(|x| x.as_f64().map(|x| x as f32).ok_or_else(|| format!("\"{ten}\" phải là số"))).collect(),
        _ => Err(format!("\"{ten}\" phải là số hoặc dãy số")),
    }
}

fn cap(v: &Value, ten: &str) -> Result<Option<[f32; 2]>, String> {
    let d = so_ds(v, ten)?;
    match d[..] {
        [] => Ok(None),
        [a] => Ok(Some([-a.abs(), a.abs()])),
        [a, b] if a < b => Ok(Some([a, b])),
        _ => Err(format!("\"{ten}\" phải là [nhỏ, lớn]")),
    }
}

fn ba(v: &Value, ten: &str) -> Result<V3, String> {
    let d = v.as_array().filter(|a| a.len() == 3).ok_or_else(|| format!("\"{ten}\" phải có 3 số"))?;
    let mut r = [0.0; 3];
    for (r, x) in r.iter_mut().zip(d) {
        *r = x.as_f64().ok_or_else(|| format!("\"{ten}\" phải có 3 số"))?;
    }
    Ok(r)
}

/// Báo ngay nếu gõ sai tên mục, kẻo tưởng đã đặt mà máy lặng lẽ bỏ qua.
fn chi_co(v: &Value, cho: &[&str], o: &str) -> Result<(), String> {
    match v {
        Value::Null => Ok(()),
        Value::Object(m) => match m.keys().find(|k| !cho.contains(&k.as_str())) {
            Some(k) => Err(format!("{o}: không có mục \"{k}\". Dùng được: {}", cho.join(", "))),
            None => Ok(()),
        },
        _ => Err(format!("{o} phải là một nhóm {{...}}")),
    }
}

impl HoSo {
    pub fn doc(tep: &std::path::Path) -> Result<HoSo, String> {
        let d = std::fs::read(tep).map_err(|e| format!("Không đọc được hồ sơ {}: {e}", tep.display()))?;
        let v: Value = serde_json::from_slice(&d).map_err(|e| format!("Hồ sơ {} viết sai JSON: {e}", tep.display()))?;
        HoSo::tu_json(v).map_err(|e| format!("Hồ sơ {}: {e}", tep.display()))
    }

    pub fn tu_json(v: Value) -> Result<HoSo, String> {
        chi_co(&v, &["ten", "ghi_chu", "he_truc", "so_vat", "thu_tu", "moc", "tan_so", "du_doan", "du_doan_them_ms", "vec", "ban_do", "diem", "camera_ao"], "hồ sơ")?;
        let t = &v["he_truc"];
        chi_co(t, &["goc", "dich", "xoay_do", "truc", "don_vi_m", "quat"], "he_truc")?;
        let mut p = [0.0; 9];
        let truc: Vec<&str> = t["truc"].as_array().map_or(vec!["x", "y", "z"], |a| a.iter().filter_map(|x| x.as_str()).collect());
        if truc.len() != 3 {
            return Err("\"truc\" phải có 3 trục".into());
        }
        for (i, s) in truc.iter().enumerate() {
            let j = ["x", "y", "z"].iter().position(|q| *q == s.trim_start_matches('-')).ok_or("\"truc\" chỉ gồm x, y, z, -x, -y, -z")?;
            p[i * 3 + j] = if s.starts_with('-') { -1.0 } else { 1.0 };
        }
        if dinh_thuc(&p).abs() < 0.5 {
            return Err("\"truc\" phải có đủ x, y, z, mỗi trục một lần".into());
        }
        let xoay = t["xoay_do"].as_f64().unwrap_or(0.0).to_radians();
        let (s, c) = xoay.sin_cos();
        let dv_m = t["don_vi_m"].as_f64().unwrap_or(1.0);
        if !(dv_m > 0.0) {
            return Err("\"don_vi_m\" phải lớn hơn 0".into());
        }
        let he = HeTruc {
            p,
            m: nhan(&p, &[c, -s, 0.0, s, c, 0.0, 0.0, 0.0, 1.0]),
            giua: match t["goc"].as_str() {
                None | Some("giua") => true,
                Some("goc_luoi") => false,
                Some(k) => return Err(format!("\"goc\" là \"giua\" hoặc \"goc_luoi\", không phải \"{k}\"")),
            },
            dich: if t["dich"].is_null() { [0.0; 3] } else { ba(&t["dich"], "dich")? },
            dv: 0.01 / dv_m,
            quat_w_dau: match t["quat"].as_str() {
                None | Some("wxyz") => true,
                Some("xyzw") => false,
                Some(k) => return Err(format!("\"quat\" là \"wxyz\" hoặc \"xyzw\", không phải \"{k}\"")),
            },
            xoay,
        };
        let so_vat = v["so_vat"].as_u64().unwrap_or(8) as usize;
        if !(1..=64).contains(&so_vat) {
            return Err("\"so_vat\" từ 1 đến 64".into());
        }
        let thu_tu = match v["thu_tu"].as_str() {
            None | Some("giu_cho") => ThuTu::GiuCho,
            Some("gan") => ThuTu::Gan(if v["moc"].is_null() { [0.0; 3] } else { ba(&v["moc"], "moc")? }),
            Some("to") => ThuTu::To,
            Some(k) => return Err(format!("\"thu_tu\" là \"giu_cho\", \"gan\" hoặc \"to\", không phải \"{k}\"")),
        };
        let q = &v["vec"];
        chi_co(q, &["xep", "muc"], "vec")?;
        let theo_vat = match q["xep"].as_str() {
            None | Some("theo_vat") => true,
            Some("theo_muc") => false,
            Some(k) => return Err(format!("\"xep\" là \"theo_vat\" hoặc \"theo_muc\", không phải \"{k}\"")),
        };
        let mut muc = vec![];
        for m in q["muc"].as_array().into_iter().flatten() {
            chi_co(m, &["lay", "tru", "nhan", "chia", "chan", "chan_sau", "trong"], "vec.muc")?;
            let lay = m["lay"].as_str().ok_or("mỗi mục của \"vec\" phải có \"lay\"")?.to_string();
            let (mut nhan, chia) = (so_ds(&m["nhan"], "nhan")?, so_ds(&m["chia"], "chia")?);
            if !chia.is_empty() {
                if !nhan.is_empty() || chia.contains(&0.0) {
                    return Err(format!("{lay}: chỉ dùng một trong \"nhan\", \"chia\", và \"chia\" phải khác 0"));
                }
                nhan = chia.iter().map(|c| 1.0 / c).collect();
            }
            muc.push(Muc { tru: so_ds(&m["tru"], "tru")?, nhan, chan: cap(&m["chan"], "chan")?, chan_sau: cap(&m["chan_sau"], "chan_sau")?, trong: m["trong"].as_f64().unwrap_or(0.0) as f32, lay });
        }
        let b = &v["ban_do"];
        chi_co(b, &["o", "buoc_mm", "tam", "khoi_cao"], "ban_do")?;
        let ban_do = if b.is_object() {
            let o = so_ds(&b["o"], "o")?;
            let o = if o.is_empty() { [96, 96] } else if o.len() == 2 { [o[0] as usize, o[1] as usize] } else { return Err("\"o\" phải là [số cột, số hàng]".into()) };
            let khoi = b["khoi_cao"].as_u64().unwrap_or(0) as usize;
            let buoc = b["buoc_mm"].as_f64().unwrap_or(3.125) / 10.0;
            if !(1..=1024).contains(&o[0]) || !(1..=1024).contains(&o[1]) || khoi > 256 || !(buoc > 0.0) || o[0] * o[1] * khoi > 64_000_000 {
                return Err("\"ban_do\": cỡ không hợp lệ".into());
            }
            let tam = so_ds(&b["tam"], "tam")?;
            Some(BanDoHs { o, buoc, tam: (tam.len() == 2).then(|| [tam[0] as f64, tam[1] as f64]), khoi })
        } else {
            None
        };
        let d = &v["diem"];
        chi_co(d, &["so", "kieu"], "diem")?;
        let diem = if d.is_object() {
            let so = d["so"].as_u64().unwrap_or(1024) as usize;
            if !(1..=16384).contains(&so) {
                return Err("\"diem\": \"so\" từ 1 đến 16384".into());
            }
            let nhin_thay = match d["kieu"].as_str() {
                None | Some("nhin_thay") => true,
                Some("be_mat") => false,
                Some(k) => return Err(format!("\"kieu\" là \"nhin_thay\" hoặc \"be_mat\", không phải \"{k}\"")),
            };
            Some(DiemHs { so, nhin_thay })
        } else {
            None
        };
        let mut may = vec![];
        for (i, m) in v["camera_ao"].as_array().into_iter().flatten().enumerate() {
            chi_co(m, &["ten", "rong", "cao", "goc_nhin_do", "tu", "nhin", "mau"], "camera_ao")?;
            let (rong, cao) = (m["rong"].as_u64().unwrap_or(128) as usize, m["cao"].as_u64().unwrap_or(128) as usize);
            if !(8..=1024).contains(&rong) || !(8..=1024).contains(&cao) {
                return Err("\"camera_ao\": \"rong\", \"cao\" từ 8 đến 1024".into());
            }
            let dat = if m["tu"].is_null() { None } else {
                let (tu, nhin, g) = (ba(&m["tu"], "tu")?, ba(&m["nhin"], "nhin")?, m["goc_nhin_do"].as_f64().unwrap_or(45.0));
                if !(1.0..170.0).contains(&g) || tu == nhin {
                    return Err("\"camera_ao\": góc nhìn từ 1 tới 170 độ, \"tu\" khác \"nhin\"".into());
                }
                Some((g.to_radians(), tu, nhin))
            };
            may.push(MayHs { ten: m["ten"].as_str().map_or(format!("{i}"), |s| s.into()), rong, cao, dat, mau: m["mau"].as_bool().unwrap_or(false) });
        }
        Ok(HoSo {
            ten: v["ten"].as_str().unwrap_or("").into(), he, so_vat, thu_tu, theo_vat, muc, ban_do, diem, may,
            tan_so: v["tan_so"].as_f64().unwrap_or(100.0).clamp(1.0, 1000.0), du_doan: v["du_doan"].as_bool().unwrap_or(true), them: v["du_doan_them_ms"].as_f64().unwrap_or(0.0) / 1000.0,
            goc: v,
        })
    }
}

// ---------------------------------------------------------------- lập input

/// Cảnh ở một khung hình.
#[derive(Clone, Copy)]
pub struct CanhVao<'a> {
    pub khung: u64,
    /// Lúc camera chụp
    pub luc: f64,
    pub vat: &'a [VatXuat],
    /// Tay (hay thứ gì thò từ ngoài vào), đường viền trên ảnh
    pub tay: &'a [Vec<(f64, f64)>],
    /// Đang thấy lưới và tấm gỗ không bị dời
    pub hop_le: bool,
    pub tt: &'a TuThe,
    pub co_anh: (usize, usize),
    pub go: (f64, f64),
}

/// Những thứ chỉ phụ thuộc vào dáng của vật, tính một lần.
pub struct HinhTinh {
    ban: u32,
    pub mat: BeMat,
    /// Tâm hộp bao trong hệ riêng của vật, và cỡ của hộp (dài, rộng, cao)
    pub tam: V3,
    pub co: V3,
    diem: Vec<(V3, V3)>,
    dien_tich: f64,
}

impl HinhTinh {
    pub fn moi(v: &VatXuat, so_diem: usize) -> HinhTinh {
        let mat = v.hinh.be_mat(32);
        let (a, b) = mat.bao();
        let dien_tich = mat.mat.iter().map(|m| {
            let [a, b, c] = m.map(|i| mat.dinh[i as usize]);
            0.5 * crate::hinh_hoc::dai(&crate::hinh_hoc::tich_co_huong(&[0, 1, 2].map(|i| b[i] - a[i]), &[0, 1, 2].map(|i| c[i] - a[i])))
        }).sum();
        HinhTinh { ban: v.ban, tam: [0, 1, 2].map(|i| 0.5 * (a[i] + b[i])), co: [0, 1, 2].map(|i| b[i] - a[i]), diem: v.hinh.rai_diem(so_diem), dien_tich, mat }
    }
}

/// Chỗ đứng của vật ở lúc `luc_tri`, đoán theo vận tốc.
fn doan(v: &VatXuat, dt: f64) -> ViTri {
    if !matches!(v.tinh_trang, TinhTrang::Dong | TinhTrang::Nhac) {
        return v.vt;
    }
    ViTri { x: v.vt.x + v.v[0] * dt, y: v.vt.y + v.v[1] * dt, z: (v.vt.z + v.v[2] * dt).max(0.0), goc: v.vt.goc + v.v[3] * dt }
}

/// Sai số lúc này của một vật (ngang, dọc, đứng, góc), và hướng dọc tia nhìn. nhin: từ camera tới vật; tuoi: lần đo gần nhất cách đây mấy giây.
pub fn sai_so(v: &VatXuat, nhin: &V3, tuoi: f64) -> ([f64; 4], V3) {
    let tren_khong = v.vt.z > 0.3;
    let mut s = SAI[if tren_khong { 2 } else { (v.tinh_trang == TinhTrang::Dong) as usize }];
    // bóng lệch hẳn khỏi vật: dáng 3D đang sai, vị trí cũng sai theo
    s[1] = s[1].hypot(SAI_CHAN * (1.0 - v.chan_ro / 0.3).max(0.0)).hypot(((v.lech - 0.08) / 0.08).clamp(0.0, 1.0));
    if v.tinh_trang == TinhTrang::Che {
        let troi = (TROI.0 * tuoi).min(TROI.1);
        s = [s[0].hypot(troi), s[1].hypot(troi), if tren_khong { s[2].hypot(troi) } else { s[2] }, s[3].hypot(0.3 * troi)];
    }
    // vật nằm trên gỗ thì chỉ lệch dọc theo mặt gỗ
    let d = [nhin[0], nhin[1], if tren_khong { nhin[2] } else { 0.0 }];
    let dai = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt().max(1e-9);
    (s, d.map(|t| t / dai))
}

/// Màu Y, U, V dải hẹp (BT.601) -> R, G, B trong 0..1.
pub fn rgb(m: [f32; 3]) -> [f32; 3] {
    let (y, u, v) = ((m[0] - 16.0) * 1.164, m[1] - 128.0, m[2] - 128.0);
    [y + 1.596 * v, y - 0.391 * u - 0.813 * v, y + 2.018 * u].map(|c| (c / 255.0).clamp(0.0, 1.0))
}

pub struct BoQuanSat {
    pub hs: HoSo,
    /// Vật số mấy đang ngồi ở mỗi chỗ
    pub cho: Vec<Option<u32>>,
    hinh: HashMap<u32, HinhTinh>,
    /// Các mảng nhỏ, tính lại mỗi lần công bố
    pub nhanh: Khay,
    /// Các mảng lớn, chỉ tính lại khi có gì đổi
    pub day: Khay,
    khoa: Vec<i64>,
    /// (mảng nào, mỗi vật mấy số; 0 là số chung của cả cảnh)
    noi: Vec<(usize, usize)>,
}

impl BoQuanSat {
    pub fn moi(hs: HoSo) -> Result<BoQuanSat, String> {
        let k = hs.so_vat;
        let mut n = Khay::default();
        let f = Kieu::F32;
        n.them("khung", Kieu::I64, &[1], "số thứ tự khung hình");
        n.them("luc", Kieu::F64, &[1], "lúc camera chụp, giây, đồng hồ CLOCK_MONOTONIC (time.monotonic() của Python)");
        n.them("luc_tri", Kieu::F64, &[1], "các số về vật đúng ở lúc này: đã đoán trước theo vận tốc để bù độ trễ");
        n.them("hop_le", f, &[1], "1: thấy lưới, tấm gỗ đứng yên, số đo dùng được");
        n.them("co_tay", f, &[1], "1: có tay hay vật gì thò từ ngoài vào");
        n.them("so_vat", f, &[1], "số vật đang thấy (có thể nhiều hơn số chỗ)");
        n.them("go_co", f, &[2], "cỡ tấm gỗ theo x và y của nó");
        n.them("go_tu_the", f, &[4, 4], "đổi toạ độ trên tấm gỗ (gốc ở góc lưới, x phải, y xa, z lên, đơn vị của AI) sang hệ của AI");
        n.them("camera_tu_the", f, &[4, 4], "đổi toạ độ camera (x phải, y xuống, z tới trước) sang hệ của AI");
        n.them("camera_k", f, &[3, 3], "ma trận camera của ảnh đã khử méo và cắt");
        n.them("camera_anh", Kieu::I32, &[2], "cỡ ảnh đó: rộng, cao");
        n.them("mat_na", f, &[k], "1: chỗ này có vật");
        n.them("so", Kieu::I32, &[k], "số của vật, giữ nguyên suốt đời vật (0: trống)");
        n.them("dang", Kieu::I32, &[k], "dáng: 0 hộp, 1 trụ, 2 cầu, 3 bầu dục, 4 trụ nằm, 5 nón cụt, 6 vòm, 7 cốc, 8 vòng, 9 nêm, 10 ghép nhiều khối, -1 trống");
        n.them("dang_1hot", f, &[k, TEN_DANG.len()], "dáng, dạng một trong mười một");
        n.them("vi_tri", f, &[k, 3], "tâm hộp bao của vật");
        n.them("quat", f, &[k, 4], if hs.he.quat_w_dau { "hướng của vật, w x y z" } else { "hướng của vật, x y z w" });
        n.them("goc", f, &[k], "góc quay quanh trục đứng, radian");
        n.them("goc_sc", f, &[k, 2], "sin và cos của góc quay nhân với bậc đối xứng: hai thế trông giống nhau thì cho cùng số. Vật tròn: 0, 1");
        n.them("xoay6", f, &[k, 6], "hai cột đầu của ma trận xoay, hết cột này tới cột kia");
        n.them("kich_thuoc", f, &[k, 3], "cỡ hộp bao theo ba trục riêng của vật (trọn cạnh, không phải nửa cạnh)");
        n.them("hop8", f, &[k, 8, 3], "8 góc của hộp bao: x đổi nhanh nhất, rồi y, rồi z");
        n.them("van_toc", f, &[k, 3], "vận tốc của tâm, mỗi giây");
        n.them("van_toc_goc", f, &[k, 3], "vận tốc quay, radian mỗi giây");
        n.them("tinh_trang", Kieu::I32, &[k], "0 nằm yên, 1 đang bị dời, 2 đã nhấc khỏi mặt gỗ, 3 đang bị che, -1 trống");
        n.them("tinh_trang_1hot", f, &[k, 4], "tình trạng, dạng một trong bốn");
        n.them("tuoi", f, &[k], "lần đo gần nhất cách lúc này mấy giây");
        n.them("khop", f, &[k], "bóng của hình 3D trùng với vật trên ảnh bao nhiêu, 0 tới 1");
        n.them("sai_so", f, &[k, 4], "độ lệch chuẩn ước lượng: ba trục của vi_tri, rồi góc quay (radian)");
        n.them("doi_xung", Kieu::I32, &[k], "bậc đối xứng khi xoay quanh trục đứng: 0 tròn, 1 không đối xứng, 2 nửa vòng, 4 một phần tư vòng");
        n.them("mau", f, &[k, 3], "màu chính R, G, B, 0 tới 1");
        n.them("the_tich", f, &[k], "thể tích");
        n.them("khoi", f, &[k, SO_KHOI, 8], "các khối ghép thành vật: dáng (-1 trống), tâm đáy (3 số, tính từ tâm hộp bao, theo trục riêng của vật), góc quay, ba cỡ của khối (xem tài liệu)");
        // vector phẳng
        let mut noi = vec![];
        let mut dai = 0;
        for m in &hs.muc {
            let i = n.tim(&m.lay).ok_or_else(|| format!("vec: không có \"{}\". Dùng được: {}", m.lay, n.mang.iter().map(|m| m.ten.as_str()).collect::<Vec<_>>().join(", ")))?;
            let a = &n.mang[i];
            let rieng = i >= n.tim("mat_na").unwrap();
            let co = if rieng { a.so() / k } else { a.so() };
            for (t, v) in [("tru", &m.tru), ("nhan/chia", &m.nhan)] {
                if v.len() > 1 && v.len() != co {
                    return Err(format!("vec: \"{}\" có {co} số, còn \"{t}\" có {}", m.lay, v.len()));
                }
            }
            noi.push((i, if rieng { co } else { 0 }));
            dai += a.so();
        }
        n.them("vec", f, &[dai], "vector phẳng xếp theo hồ sơ, đã trừ, nhân, chặn");
        let mut d = Khay::default();
        if let Some(b) = &hs.ban_do {
            let h = [b.o[1], b.o[0]];
            d.them("ban_do_cao", f, &h, "độ cao của mặt trên cùng tại từng ô nhỏ. Hàng là trục ngang thứ hai của AI, cột là trục ngang thứ nhất, đều tăng dần");
            d.them("ban_do_so", Kieu::U8, &h, "ô nhỏ đó thuộc vật nào: 0 mặt gỗ, i + 1 là vật ở chỗ i, 255 bị tay che nên không biết");
            d.them("ban_do_goc", Kieu::F64, &[3], "toạ độ của tâm ô [0, 0] theo hai trục ngang, và cạnh ô nhỏ");
            if b.khoi > 0 {
                d.them("khoi_3d", Kieu::U8, &[b.khoi, h[0], h[1]], "mặt nạ 3D: ô nhỏ [tầng, hàng, cột] thuộc vật nào (0 trống, i + 1 là vật ở chỗ i). Tầng 0 nằm sát mặt gỗ");
            }
        }
        if let Some(q) = &hs.diem {
            d.them("diem", f, &[q.so, 3], if q.nhin_thay { "điểm trên phần mặt vật mà camera nhìn thấy" } else { "điểm trên toàn bộ mặt vật" });
            d.them("diem_phap", f, &[q.so, 3], "hướng của mặt tại điểm đó");
            d.them("diem_so", Kieu::I32, &[q.so], "điểm thuộc vật ở chỗ i thì là i + 1. Toàn 0 khi không có vật nào");
        }
        for m in &hs.may {
            d.them(&format!("sau_{}", m.ten), f, &[m.cao, m.rong], "độ sâu dọc trục nhìn của camera ảo (0: không có gì)");
            d.them(&format!("so_{}", m.ten), Kieu::U8, &[m.cao, m.rong], "điểm ảnh đó thuộc vật nào: 0 mặt gỗ và nền, i + 1 là vật ở chỗ i");
            if m.mau {
                d.them(&format!("mau_{}", m.ten), Kieu::U8, &[m.cao, m.rong, 3], "ảnh màu kiểu mô phỏng: mỗi vật một màu, có sáng tối");
            }
        }
        Ok(BoQuanSat { cho: vec![None; k], hinh: HashMap::new(), nhanh: n, day: d, khoa: vec![], noi, hs })
    }

    /// Bảng giải thích: mảng nào ở đâu, vector phẳng gồm những gì.
    pub fn dac_ta(&self) -> Value {
        let mut vec = vec![];
        let mut tu = 0;
        self.moi_so(|m, i, co, vat| {
            if i == 0 {
                vec.push(json!({"tu": tu, "den": tu + co, "lay": self.hs.muc[m].lay, "vat": vat}));
            }
            tu += 1;
        });
        json!({
            "ho_so": self.hs.goc, "vec": vec, "dang": TEN_DANG,
            "sai_so_do_duoc": {"don_vi": "ô (1 cm) và radian: ngang tia nhìn, dọc tia nhìn, chiều đứng, góc", "yen": SAI[0], "doi": SAI[1], "nhac": SAI[2]},
        })
    }

    /// Đi qua từng số của vector phẳng: f(mục thứ mấy, số thứ mấy của mục, mục có mấy số, vật ở chỗ nào).
    fn moi_so(&self, mut f: impl FnMut(usize, usize, usize, Option<usize>)) {
        let k = self.hs.so_vat;
        let mut a = 0;
        while a < self.noi.len() {
            let co = self.noi[a].1;
            if co == 0 {
                let n = self.nhanh.mang[self.noi[a].0].so();
                (0..n).for_each(|i| f(a, i, n, None));
                a += 1;
                continue;
            }
            // các mục liền nhau nói về vật: xếp theo từng vật hay theo từng mục
            let b = if self.hs.theo_vat { (a..self.noi.len()).find(|&i| self.noi[i].1 == 0).unwrap_or(self.noi.len()) } else { a + 1 };
            for v in 0..k {
                for m in a..b {
                    let co = self.noi[m].1;
                    (0..co).for_each(|i| f(m, i, co, Some(v)));
                }
            }
            a = b;
        }
    }

    pub fn hinh(&mut self, v: &VatXuat) -> &HinhTinh {
        let n = self.hs.diem.map_or(0, |d| d.so);
        let h = self.hinh.entry(v.so).or_insert_with(|| HinhTinh::moi(v, n));
        if h.ban != v.ban {
            *h = HinhTinh::moi(v, n);
        }
        h
    }

    /// Chia chỗ cho các vật: trả về vật thứ mấy trong danh sách ngồi ở mỗi chỗ.
    fn xep_cho(&mut self, c: &CanhVao) -> Vec<Option<usize>> {
        let k = self.hs.so_vat;
        let co = |so: u32| c.vat.iter().position(|v| v.so == so);
        match self.hs.thu_tu {
            ThuTu::GiuCho => {
                self.cho.iter_mut().for_each(|s| *s = s.filter(|&s| co(s).is_some()));
                for v in c.vat {
                    if !self.cho.contains(&Some(v.so)) {
                        if let Some(t) = self.cho.iter_mut().find(|s| s.is_none()) {
                            *t = Some(v.so);
                        }
                    }
                }
            }
            t => {
                let mut ds: Vec<(f64, u32)> = c.vat.iter().map(|v| {
                    let e = match t {
                        ThuTu::Gan(m) => {
                            let p = self.hs.he.diem(&[v.vt.x, v.vt.y, v.vt.z], c.go);
                            (0..3).map(|i| (p[i] - m[i]).powi(2)).sum()
                        }
                        _ => -v.hinh.cac.iter().map(|k| k.the_tich()).sum::<f64>(),
                    };
                    (e, v.so)
                }).collect();
                ds.sort_by(|a, b| a.0.total_cmp(&b.0));
                self.cho = (0..k).map(|i| ds.get(i).map(|d| d.1)).collect();
            }
        }
        self.cho.iter().map(|s| s.and_then(co)).collect()
    }

    /// Tính mọi mảng nhỏ cho lúc `bay_gio`. Trả về vật nào ngồi chỗ nào, kèm chỗ đứng đã đoán.
    pub fn lap(&mut self, c: &CanhVao, bay_gio: f64) -> Vec<Option<(usize, ViTri)>> {
        let cho = self.xep_cho(c);
        self.hinh.retain(|so, _| c.vat.iter().any(|v| v.so == *so));
        let dt = if self.hs.du_doan { (bay_gio + self.hs.them - c.luc).clamp(0.0, DOAN_XA) } else { 0.0 };
        let luc_tri = c.luc + dt;
        let ngoi: Vec<Option<(usize, ViTri)>> = cho.iter().map(|s| s.map(|i| (i, doan(&c.vat[i], dt)))).collect();
        for (_, m) in ngoi.iter().flatten().map(|(i, v)| (v, &c.vat[*i])) {
            self.hinh(m);
        }
        let he = self.hs.he.clone();
        let n = &mut self.nhanh;
        let tu = n.mang[n.tim("mat_na").unwrap()].tu / 8;
        n.du[tu..].fill(0);
        n.i64("khung")[0] = c.khung as i64;
        n.f64("luc")[0] = c.luc;
        n.f64("luc_tri")[0] = luc_tri;
        n.f32("hop_le")[0] = c.hop_le as u8 as f32;
        n.f32("co_tay")[0] = !c.tay.is_empty() as u8 as f32;
        n.f32("so_vat")[0] = c.vat.len() as f32;
        n.f32("go_co").copy_from_slice(&[c.go.0 * he.dv, c.go.1 * he.dv].map(|v| v as f32));
        // tấm gỗ và camera
        let bon = |m: &M3, t: &V3| -> [f32; 16] {
            std::array::from_fn(|k| match (k / 4, k % 4) {
                (3, j) => (j == 3) as u8 as f32,
                (i, 3) => t[i] as f32,
                (i, j) => m[i * 3 + j] as f32,
            })
        };
        n.f32("go_tu_the").copy_from_slice(&bon(&he.m, &he.diem(&[0.0; 3], c.go)));
        n.f32("camera_tu_the").copy_from_slice(&bon(&nhan(&he.m, &chuyen_vi(&c.tt.r)), &he.diem(&c.tt.tam(), c.go)));
        n.f32("camera_k").iter_mut().zip(c.tt.k).for_each(|(a, b)| *a = b as f32);
        n.i32("camera_anh").copy_from_slice(&[c.co_anh.0 as i32, c.co_anh.1 as i32]);
        n.i32("dang").fill(-1);
        n.i32("tinh_trang").fill(-1);
        n.f32("khoi").iter_mut().step_by(8).for_each(|v| *v = -1.0);
        let (quay, o) = (he.chieu_quay(), c.tt.tam());
        for (s, x) in ngoi.iter().enumerate() {
            let Some((i, vt)) = x else { continue };
            let (v, h) = (&c.vat[*i], &self.hinh[&c.vat[*i].so]);
            let (sn, cs) = vt.goc.sin_cos();
            let r = [cs, -sn, 0.0, sn, cs, 0.0, 0.0, 0.0, 1.0];
            let lech = nhan_v(&r, &h.tam);
            let tam = [vt.x + lech[0], vt.y + lech[1], vt.z + lech[2]];
            let ra = he.xoay_m(&r);
            let dat = |a: &mut [f32], co: usize, v: &[f64]| a[s * co..][..co].iter_mut().zip(v).for_each(|(a, b)| *a = *b as f32);
            // cỡ và vị trí tính theo trục riêng đã đổi tên
            let doi = |v: &V3| nhan_v(&he.p, v).map(|t| t * he.dv);
            let co = doi(&h.co).map(f64::abs);
            let p = he.diem(&tam, c.go);
            n.f32("mat_na")[s] = 1.0;
            n.i32("so")[s] = v.so as i32;
            let dang = if v.hinh.cac.len() > 1 { 10 } else { v.hinh.cac[0].dang as usize };
            n.i32("dang")[s] = dang as i32;
            n.f32("dang_1hot")[s * TEN_DANG.len() + dang] = 1.0;
            dat(n.f32("vi_tri"), 3, &p);
            dat(n.f32("quat"), 4, &he.quat(&ra));
            let goc = crate::theo::gon_goc(quay * (vt.goc + he.xoay));
            n.f32("goc")[s] = goc as f32;
            let dx = v.hinh.doi_xung();
            let bac = if dx == 0.0 { 0.0 } else { (std::f64::consts::TAU / dx).round() };
            dat(n.f32("goc_sc"), 2, &[(bac * goc).sin(), (bac * goc).cos()]);
            n.i32("doi_xung")[s] = bac as i32;
            dat(n.f32("xoay6"), 6, &[ra[0], ra[3], ra[6], ra[1], ra[4], ra[7]]);
            dat(n.f32("kich_thuoc"), 3, &co);
            let mut g = [0.0; 24];
            for (t, g) in g.chunks_mut(3).enumerate() {
                let q = nhan_v(&ra, &[0, 1, 2].map(|j| if t >> j & 1 > 0 { 0.5 * co[j] } else { -0.5 * co[j] }));
                (0..3).for_each(|j| g[j] = p[j] + q[j]);
            }
            dat(n.f32("hop8"), 24, &g);
            // tâm hộp bao lệch khỏi trục quay thì khi quay nó cũng dời
            let vt3 = nhan_v(&he.m, &[v.v[0] - v.v[3] * lech[1], v.v[1] + v.v[3] * lech[0], v.v[2]]).map(|t| t * he.dv);
            dat(n.f32("van_toc"), 3, &vt3);
            let up = nhan_v(&he.p, &[0.0, 0.0, 1.0]).map(|t| t * dinh_thuc(&he.p) * v.v[3]);
            dat(n.f32("van_toc_goc"), 3, &up);
            n.i32("tinh_trang")[s] = v.tinh_trang as i32;
            n.f32("tinh_trang_1hot")[s * 4 + v.tinh_trang as usize] = 1.0;
            let tuoi = (luc_tri - v.do_luc).max(0.0);
            n.f32("tuoi")[s] = tuoi as f32;
            n.f32("khop")[s] = (1.0 - v.lech).clamp(0.0, 1.0) as f32;
            let sai = sai_so(v, &[0, 1, 2].map(|i| tam[i] - o[i]), tuoi);
            let (d, z) = (he.huong(&sai.1), he.huong(&[0.0, 0.0, 1.0]));
            let truc = [0, 1, 2].map(|i| (sai.0[0].powi(2) * (1.0 - z[i] * z[i]) + (sai.0[1].powi(2) - sai.0[0].powi(2)) * d[i] * d[i] + (sai.0[2] * z[i]).powi(2)).sqrt() * he.dv);
            dat(n.f32("sai_so"), 4, &[truc[0], truc[1], truc[2], sai.0[3]]);
            let m = rgb(v.mau);
            dat(n.f32("mau"), 3, &m.map(|v| v as f64));
            n.f32("the_tich")[s] = (v.hinh.cac.iter().map(|k| k.the_tich()).sum::<f64>() * he.dv.powi(3)) as f32;
            for (j, k) in v.hinh.cac.iter().take(SO_KHOI).enumerate() {
                let q = doi(&[k.p[0] - h.tam[0], k.p[1] - h.tam[1], -h.tam[2]]);
                let (g, c) = if k.co_goc() { (k.p[2], [k.p[3], k.p[4], k.p[5]]) } else { (0.0, [k.p[2], k.p[3], k.p[4]]) };
                let c: Vec<f64> = c.iter().enumerate().map(|(t, v)| if t < k.dang.so_ts() - 2 - k.co_goc() as usize { v * he.dv } else { 0.0 }).collect();
                let a = [k.dang as i32 as f64, q[0], q[1], q[2], quay * g, c[0], c[1], c[2]];
                n.f32("khoi")[(s * SO_KHOI + j) * 8..][..8].iter_mut().zip(a).for_each(|(a, b)| *a = b as f32);
            }
        }
        // vector phẳng
        let mut ra = Vec::with_capacity(n.mang[n.mang.len() - 1].so());
        let (t, co_vat) = (&self.nhanh, |s: usize| ngoi[s].is_some());
        self.moi_so(|m, i, co, vat| {
            let q = &self.hs.muc[m];
            if vat.is_some_and(|s| !co_vat(s)) {
                ra.push(q.trong);
                return;
            }
            let mut x = t.doc(self.noi[m].0, vat.unwrap_or(0) * co + i);
            if let Some([a, b]) = q.chan {
                x = x.clamp(a, b);
            }
            x = (x - lay1(&q.tru, i, 0.0)) * lay1(&q.nhan, i, 1.0);
            if let Some([a, b]) = q.chan_sau {
                x = x.clamp(a, b);
            }
            ra.push(x);
        });
        self.nhanh.f32("vec").copy_from_slice(&ra);
        ngoi
    }

    /// Tính lại các mảng lớn nếu có gì đổi. Trả về true nếu vừa tính lại.
    pub fn lap_day(&mut self, c: &CanhVao, ngoi: &[Option<(usize, ViTri)>]) -> bool {
        if self.day.mang.is_empty() {
            return false;
        }
        // tính tròn tới 0,1 mm và 0,1 độ: nhích ít hơn thế thì bản đồ cũng y như cũ
        let mut khoa = vec![c.hop_le as i64];
        for x in ngoi {
            match x {
                Some((i, v)) => khoa.extend([c.vat[*i].so as i64, c.vat[*i].ban as i64, (v.x * 100.0).round() as i64, (v.y * 100.0).round() as i64, (v.z * 100.0).round() as i64, (v.goc * 573.0).round() as i64]),
                None => khoa.push(-1),
            }
        }
        khoa.extend(c.tay.iter().flatten().map(|p| (p.0 as i64) << 32 | p.1 as i64));
        khoa.extend(c.tt.t.iter().chain(&c.tt.r).map(|v| (v * 1e4) as i64));
        if khoa == self.khoa {
            return false;
        }
        self.khoa = khoa;
        let he = self.hs.he.clone();
        if let Some(b) = self.hs.ban_do.clone() {
            self.ban_do(c, ngoi, &he, &b);
        }
        let ds: Vec<(u8, &BeMat, ViTri)> = ngoi.iter().enumerate().filter_map(|(s, x)| x.map(|(i, v)| (s as u8 + 1, &self.hinh[&c.vat[i].so].mat, v))).collect();
        if let Some(d) = self.hs.diem {
            let ra = self.dam_may(c, ngoi, &d, &ds);
            let huong = |v: &V3| nhan_v(&he.m, v);
            let day = &mut self.day;
            for (i, (p, n, s)) in ra.iter().enumerate() {
                day.f32("diem")[3 * i..][..3].iter_mut().zip(he.diem(p, c.go)).for_each(|(a, b)| *a = b as f32);
                day.f32("diem_phap")[3 * i..][..3].iter_mut().zip(huong(n)).for_each(|(a, b)| *a = b as f32);
                day.i32("diem_so")[i] = *s;
            }
        }
        if !self.hs.may.is_empty() {
            let go = mat_go(c.go.0, c.go.1, 0.7);
            let mut ds = ds;
            ds.push((0, &go, ViTri::default()));
            let mau: Vec<[f32; 3]> = ngoi.iter().map(|x| x.map_or([0.0; 3], |(i, _)| rgb(c.vat[i].mau))).collect();
            let anh: Vec<AnhAo> = self.hs.may.iter().map(|m| {
                let cam = match &m.dat {
                    Some((g, tu, nhin)) => MayAo::nhin(m.rong, m.cao, *g, he.nguoc(tu, c.go), he.nguoc(nhin, c.go)),
                    None => MayAo::thu_nho(c.tt, c.co_anh, m.rong, m.cao),
                };
                cam.ve(&ds, [-0.3, -0.5, 1.0])
            }).collect();
            for (m, a) in self.hs.may.iter().zip(anh) {
                self.day.f32(&format!("sau_{}", m.ten)).iter_mut().zip(&a.sau).for_each(|(o, v)| *o = v * he.dv as f32);
                self.day.u8(&format!("so_{}", m.ten)).iter_mut().zip(&a.so).for_each(|(o, v)| *o = if *v == 255 { 0 } else { *v });
                if m.mau {
                    for ((o, s), l) in self.day.u8(&format!("mau_{}", m.ten)).chunks_exact_mut(3).zip(&a.so).zip(&a.sang) {
                        let c = match s {
                            255 => [0.12; 3],
                            0 => [0.62, 0.50, 0.36],
                            s => mau[*s as usize - 1],
                        };
                        o.iter_mut().zip(c).for_each(|(o, c)| *o = (255.0 * c * (0.45 + 0.55 * l)).min(255.0) as u8);
                    }
                }
            }
        }
        true
    }

    fn ban_do(&mut self, c: &CanhVao, ngoi: &[Option<(usize, ViTri)>], he: &HeTruc, b: &BanDoHs) {
        let ([nx, ny], nz) = (b.o, b.khoi);
        let (_, ngang) = he.truc_dung();
        let buoc = b.buoc * he.dv;
        let giua = he.diem(&[c.go.0 / 2.0, c.go.1 / 2.0, 0.0], c.go);
        let tam = b.tam.unwrap_or([giua[ngang[0]], giua[ngang[1]]]);
        let goc = [tam[0] - 0.5 * (nx as f64 - 1.0) * buoc, tam[1] - 0.5 * (ny as f64 - 1.0) * buoc];
        // ô nhỏ (i, j) -> chỗ trên tấm gỗ: phép dời và xoay, tính từ ba điểm
        let q = |i: f64, j: f64| {
            let mut p = giua;
            (p[ngang[0]], p[ngang[1]]) = (goc[0] + i * buoc, goc[1] + j * buoc);
            he.nguoc(&p, c.go)
        };
        let (o, a, d) = (q(0.0, 0.0), q(1.0, 0.0), q(0.0, 1.0));
        let (a, d) = ([a[0] - o[0], a[1] - o[1]], [d[0] - o[0], d[1] - o[1]]);
        let k = 1.0 / (a[0] * d[1] - a[1] * d[0]);
        self.day.f64("ban_do_goc").copy_from_slice(&[goc[0], goc[1], buoc]);
        let (mut cao, mut so, mut khoi) = (vec![0f32; nx * ny], vec![0u8; nx * ny], vec![0u8; nx * ny * nz]);
        for (s, x) in ngoi.iter().enumerate() {
            let Some((i, v)) = x else { continue };
            for t in c.vat[*i].hinh.dat(v) {
                let (dx, dy, r) = (t.p[0] - o[0], t.p[1] - o[1], t.ban_kinh() / b.buoc + 1.0);
                let (ci, cj) = ((dx * d[1] - dy * d[0]) * k, (a[0] * dy - a[1] * dx) * k);
                let f = |v: f64, n: usize| v.clamp(0.0, n as f64) as usize;
                for j in f(cj - r, ny)..f(cj + r + 1.0, ny) {
                    for i in f(ci - r, nx)..f(ci + r + 1.0, nx) {
                        let (x, y) = (o[0] + i as f64 * a[0] + j as f64 * d[0], o[1] + i as f64 * a[1] + j as f64 * d[1]);
                        let Some((z0, z1)) = t.cot(x, y) else { continue };
                        let (z0, z1, q) = (z0 + v.z, z1 + v.z, j * nx + i);
                        if z1 as f32 > cao[q] {
                            (cao[q], so[q]) = (z1 as f32, s as u8 + 1);
                        }
                        // tầng nào có tâm nằm trong vật; mỏng hơn một tầng thì vẫn giữ một tầng
                        let l0 = (z0 / b.buoc + 0.5) as usize;
                        let l1 = ((z1 / b.buoc + 0.5) as usize).max(l0 + 1).min(nz);
                        for l in l0..l1 {
                            khoi[l * nx * ny + q] = s as u8 + 1;
                        }
                    }
                }
            }
        }
        if !c.tay.is_empty() {
            // chỗ nào trên mặt gỗ bị tay che thì không biết có gì
            const NHO: usize = 4;
            let (w, h) = (c.co_anh.0 / NHO, c.co_anh.1 / NHO);
            let mut che = vec![0u8; w * h];
            for t in c.tay {
                let t: Vec<(f64, f64)> = t.iter().map(|p| (p.0 / NHO as f64, p.1 / NHO as f64)).collect();
                crate::anh::to_da_giac(&[t], w, h, 0, 0, |j, a, b| che[j * w + a..j * w + b].fill(1));
            }
            let hg = c.tt.h_tai(0.0);
            for j in 0..ny {
                for i in 0..nx {
                    let (u, v) = chieu(&hg, o[0] + i as f64 * a[0] + j as f64 * d[0], o[1] + i as f64 * a[1] + j as f64 * d[1]);
                    let (u, v) = (u / NHO as f64, v / NHO as f64);
                    if so[j * nx + i] == 0 && u >= 0.0 && v >= 0.0 && u < w as f64 && v < h as f64 && che[v as usize * w + u as usize] > 0 {
                        so[j * nx + i] = KHONG_BIET;
                    }
                }
            }
        }
        self.day.f32("ban_do_cao").iter_mut().zip(&cao).for_each(|(o, v)| *o = v * he.dv as f32);
        self.day.u8("ban_do_so").copy_from_slice(&so);
        if nz > 0 {
            self.day.u8("khoi_3d").copy_from_slice(&khoi);
        }
    }

    /// Đám mây điểm: chia số điểm cho các vật theo diện tích mặt (phần nhìn thấy), lấy những điểm rải đều nhất. Thiếu thì lặp lại cho đủ.
    fn dam_may(&self, c: &CanhVao, ngoi: &[Option<(usize, ViTri)>], d: &DiemHs, ds: &[(u8, &BeMat, ViTri)]) -> Vec<(V3, V3, i32)> {
        let (o, cam) = (c.tt.tam(), MayAo::thu_nho(c.tt, c.co_anh, c.co_anh.0 / 4, c.co_anh.1 / 4));
        let anh = if d.nhin_thay { cam.ve(ds, [0.0, 0.0, 1.0]) } else { AnhAo::default() };
        let thay = |p: &V3, n: &V3| {
            let v = [0, 1, 2].map(|i| o[i] - p[i]);
            let l = crate::hinh_hoc::dai(&v);
            if crate::hinh_hoc::cham(&v, n) < 0.03 * l {
                return false;
            }
            let q = nhan_v(&cam.r, p);
            let q = [q[0] + cam.t[0], q[1] + cam.t[1], q[2] + cam.t[2]];
            let (u, w) = ((cam.k[0] * q[0] / q[2] + cam.k[2]).round(), (cam.k[1] * q[1] / q[2] + cam.k[3]).round());
            if u < 0.0 || w < 0.0 || u >= cam.rong as f64 || w >= cam.cao as f64 {
                return false;
            }
            let s = anh.sau[w as usize * cam.rong + u as usize];
            s == 0.0 || q[2] < s as f64 + 0.25
        };
        let mut moi: Vec<(f64, Vec<(V3, V3, i32)>)> = vec![];
        for (s, x) in ngoi.iter().enumerate() {
            let Some((i, v)) = x else { continue };
            let h = &self.hinh[&c.vat[*i].so];
            let (sn, cs) = v.goc.sin_cos();
            let ds: Vec<(V3, V3, i32)> = h.diem.iter().map(|(p, n)| {
                ([v.x + p[0] * cs - p[1] * sn, v.y + p[0] * sn + p[1] * cs, v.z + p[2]], [n[0] * cs - n[1] * sn, n[0] * sn + n[1] * cs, n[2]], s as i32 + 1)
            }).filter(|(p, n, _)| !d.nhin_thay || thay(p, n)).collect();
            if !ds.is_empty() {
                moi.push((h.dien_tich * ds.len() as f64 / h.diem.len() as f64, ds));
            }
        }
        if moi.is_empty() {
            return vec![([0.0; 3], [0.0; 3], 0); d.so];
        }
        let tong: f64 = moi.iter().map(|m| m.0).sum();
        let mut lay: Vec<usize> = moi.iter().map(|m| ((d.so as f64 * m.0 / tong) as usize).min(m.1.len())).collect();
        // còn thiếu: cho thêm vật nào còn điểm
        while lay.iter().sum::<usize>() < d.so {
            match (0..moi.len()).filter(|&i| lay[i] < moi[i].1.len()).min_by(|&a, &b| (lay[a] as f64 / moi[a].0).total_cmp(&(lay[b] as f64 / moi[b].0))) {
                Some(i) => lay[i] += 1,
                None => break,
            }
        }
        let mut ra: Vec<(V3, V3, i32)> = moi.iter().zip(&lay).flat_map(|(m, &n)| m.1[..n].iter().copied()).collect();
        let n = ra.len();
        ra.extend((n..d.so).map(|i| ra[i % n]).collect::<Vec<_>>());
        ra
    }
}

fn lay1(v: &[f32], i: usize, mac_dinh: f32) -> f32 {
    match v {
        [] => mac_dinh,
        [a] => *a,
        _ => v[i],
    }
}

impl MayAo {
    /// Đứng đúng chỗ camera thật, ảnh thu về cỡ rong x cao (cắt cho vừa tỉ lệ, giữ giữa ảnh theo chiều ngang và mép dưới).
    pub fn thu_nho(tt: &TuThe, anh: (usize, usize), rong: usize, cao: usize) -> MayAo {
        let (w, h) = (anh.0 as f64, anh.1 as f64);
        let s = (rong as f64 / w).max(cao as f64 / h);
        let (x0, y0) = (0.5 * (w - rong as f64 / s), h - cao as f64 / s);
        let f = |c: f64, o: f64| (c + 0.5 - o) * s - 0.5;
        MayAo { rong, cao, k: [tt.k[0] * s, tt.k[4] * s, f(tt.k[2], x0), f(tt.k[5], y0)], r: tt.r, t: tt.t }
    }
}

#[cfg(test)]
mod thu {
    use super::*;
    use crate::hinh_vat::HinhVat;
    use crate::khop::{camera_thu, Dang, Khoi};

    fn vat(so: u32, dang: Dang, p: [f64; 6]) -> VatXuat {
        let h = HinhVat { cac: vec![Khoi { dang, p, lech: 0.0, he: 1.0, lech_bong: 0.0, lech_cao: 0.0 }], lech: 0.0, lech_bong: 0.0, he: 1.0 };
        let (hinh, vt) = h.chuan();
        VatXuat { so, ban: 1, hinh, vt, v: [0.0; 4], tinh_trang: TinhTrang::Yen, tu: 0.0, do_luc: 1.0, lech: 0.02, mau: [120.0, 128.0, 128.0], so_goc: 1, chan_ro: 1.0 }
    }

    fn canh<'a>(vat: &'a [VatXuat], tt: &'a TuThe) -> CanhVao<'a> {
        CanhVao { khung: 7, luc: 1.0, vat, tay: &[], hop_le: true, tt, co_anh: (1162, 700), go: (19.0, 26.0) }
    }

    fn bo(j: Value) -> BoQuanSat {
        BoQuanSat::moi(HoSo::tu_json(j).unwrap()).unwrap()
    }

    #[test]
    fn mac_dinh_la_met_goc_giua_tam_go() {
        let tt = camera_thu();
        let ds = [vat(3, Dang::Hop, [9.5 + 2.0, 13.0 - 4.0, 0.3, 4.0, 2.0, 3.0])];
        let mut b = bo(json!({"so_vat": 2, "vec": {"muc": [{"lay": "mat_na"}, {"lay": "vi_tri", "tru": [0, 0, 0.015], "nhan": 10}, {"lay": "co_tay"}, {"lay": "goc"}]}}));
        b.lap(&canh(&ds, &tt), 1.0);
        let n = &mut b.nhanh;
        let gan = |a: &[f32], b: &[f32]| assert!(a.iter().zip(b).all(|(a, b)| (a - b).abs() < 1e-5), "{a:?} khác {b:?}");
        gan(&n.f32("vi_tri")[..3], &[0.02, -0.04, 0.015]);
        gan(&n.f32("kich_thuoc")[..3], &[0.04, 0.02, 0.03]);
        gan(&n.f32("quat")[..4], &[(0.15f32).cos(), 0.0, 0.0, (0.15f32).sin()]);
        gan(&n.f32("goc")[..1], &[0.3]);
        assert_eq!((n.i32("so")[0], n.i32("so")[1], n.i32("dang")[1], n.i32("doi_xung")[0]), (3, 0, -1, 2));
        // theo vật: mat_na, vi_tri của vật 0, rồi vật 1 (trống), rồi co_tay, rồi goc của hai vật
        gan(n.f32("vec"), &[1.0, 0.2, -0.4, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.3, 0.0]);
        // góc hộp đầu tiên là góc (-, -, -)
        let g = [0.02 - 0.02 * 0.3f32.cos() + 0.01 * 0.3f32.sin(), -0.04 - 0.02 * 0.3f32.sin() - 0.01 * 0.3f32.cos(), 0.0];
        gan(&n.f32("hop8")[..3], &g);
        assert_eq!(b.dac_ta()["vec"][3]["lay"], "vi_tri");
    }

    /// Mọi hồ sơ mẫu đi kèm đều phải nạp được và ra số hữu hạn.
    #[test]
    fn ho_so_mau_deu_chay() {
        let tt = camera_thu();
        let ds = [vat(1, Dang::Hop, [11.5, 9.0, 0.3, 4.0, 2.0, 3.0]), vat(2, Dang::Tru, [5.0, 17.0, 1.5, 6.0, 0.0, 0.0])];
        let mut n = 0;
        for e in std::fs::read_dir(concat!(env!("CARGO_MANIFEST_DIR"), "/../ho_so")).unwrap().flatten().filter(|e| e.path().extension().is_some_and(|x| x == "json")) {
            let mut b = BoQuanSat::moi(HoSo::doc(&e.path()).unwrap()).unwrap();
            let c = canh(&ds, &tt);
            let ngoi = b.lap(&c, 1.0);
            b.lap_day(&c, &ngoi);
            assert_eq!(b.nhanh.f32("so_vat")[0], 2.0);
            for t in ["vec", "vi_tri", "quat", "sai_so"] {
                assert!(b.nhanh.f32(t).iter().all(|v| v.is_finite()), "{t} {:?}", e.path());
            }
            n += 1;
        }
        assert!(n >= 6);
    }

    #[test]
    fn sai_so_theo_huong_nhin() {
        // camera thử nhìn dọc trục y: xa gần (y) phải kém chắc hơn trái phải (x), xoay trục AI đi 90 độ thì hai số đổi chỗ
        let tt = camera_thu();
        let o = tt.tam();
        let mut ds = [vat(1, Dang::Hop, [o[0], 13.0, 0.0, 4.0, 2.0, 3.0])];
        let doc = |ds: &[VatXuat], j: Value| {
            let mut b = bo(j);
            b.lap(&canh(ds, &tt), 1.0);
            b.nhanh.f32("sai_so")[..4].to_vec()
        };
        let a = doc(&ds, json!({}));
        assert!(a[1] > 3.0 * a[0] && (a[1] - 1.2e-3).abs() < 1e-5, "{a:?}");
        let b = doc(&ds, json!({"he_truc": {"xoay_do": 90}}));
        assert!((b[0] - a[1]).abs() < 1e-6 && (b[1] - a[0]).abs() < 1e-6, "{b:?}");
        // chân bị che kín thì báo sai cỡ 2 cm, vẫn dọc tia nhìn
        ds[0].chan_ro = 0.0;
        let c = doc(&ds, json!({}));
        assert!((c[1] - 0.02).abs() < 1e-4 && c[0] == a[0], "{c:?}");
        // không nhìn thấy đã nửa giây: không chắc theo mọi hướng
        (ds[0].chan_ro, ds[0].tinh_trang, ds[0].do_luc) = (1.0, TinhTrang::Che, 0.5);
        let d = doc(&ds, json!({}));
        assert!((d[0] - 0.01).abs() < 1e-4, "{d:?}");
    }

    #[test]
    fn he_truc_unity_va_robot_xoay() {
        let tt = camera_thu();
        let ds = [vat(1, Dang::Hop, [9.5 + 2.0, 13.0 + 4.0, 0.3, 4.0, 2.0, 3.0])];
        // Unity: x phải, y lên, z tới trước, bàn tay trái
        let mut b = bo(json!({"he_truc": {"truc": ["x", "z", "y"], "quat": "xyzw"}}));
        b.lap(&canh(&ds, &tt), 1.0);
        let p: Vec<f32> = b.nhanh.f32("vi_tri")[..3].to_vec();
        assert!((p[0] - 0.02).abs() < 1e-6 && (p[1] - 0.015).abs() < 1e-6 && (p[2] - 0.04).abs() < 1e-6, "{p:?}");
        let k: Vec<f32> = b.nhanh.f32("kich_thuoc")[..3].to_vec();
        assert!((k[0] - 0.04).abs() < 1e-6 && (k[1] - 0.03).abs() < 1e-6 && (k[2] - 0.02).abs() < 1e-6);
        // xoay 0,3 ngược chiều kim đồng hồ nhìn từ trên xuống là -0,3 quanh trục y của Unity
        let q: Vec<f32> = b.nhanh.f32("quat")[..4].to_vec();
        assert!((q[1] + 0.15f32.sin()).abs() < 1e-6 && (q[3] - 0.15f32.cos()).abs() < 1e-6, "{q:?}");
        // robot đứng ở (0,5; 0) nhìn tấm gỗ xoay 90 độ
        let mut b = bo(json!({"he_truc": {"dich": [0.5, 0, 0.1], "xoay_do": 90, "don_vi_m": 0.01}}));
        b.lap(&canh(&ds, &tt), 1.0);
        let p: Vec<f32> = b.nhanh.f32("vi_tri")[..3].to_vec();
        assert!((p[0] - (0.5 - 4.0)).abs() < 1e-5 && (p[1] - 2.0).abs() < 1e-5 && (p[2] - 1.6).abs() < 1e-5, "{p:?}");
        let he = HoSo::tu_json(json!({"he_truc": {"dich": [0.5, 0.2, 0.1], "xoay_do": 37, "truc": ["-y", "z", "x"]}})).unwrap().he;
        let v = [3.0, 4.0, 5.0];
        let r = he.nguoc(&he.diem(&v, (19.0, 26.0)), (19.0, 26.0));
        assert!((0..3).all(|i| (r[i] - v[i]).abs() < 1e-9));
    }

    #[test]
    fn van_toc_va_doan_truoc() {
        let tt = camera_thu();
        let mut v = vat(1, Dang::Nem, [9.5, 13.0, 0.4, 4.0, 3.0, 2.0]);
        (v.v, v.tinh_trang) = ([10.0, 0.0, 0.0, 1.5], TinhTrang::Dong);
        let ds = [v];
        let mut b = bo(json!({}));
        b.lap(&canh(&ds, &tt), 1.0);
        let (p0, v0): (Vec<f32>, Vec<f32>) = (b.nhanh.f32("vi_tri")[..3].to_vec(), b.nhanh.f32("van_toc")[..3].to_vec());
        b.lap(&canh(&ds, &tt), 1.01);
        let p1: Vec<f32> = b.nhanh.f32("vi_tri")[..3].to_vec();
        for i in 0..3 {
            assert!(((p1[i] - p0[i]) / 0.01 - v0[i]).abs() < 2e-3, "{i}: {p0:?} {p1:?} {v0:?}");
        }
        assert!((b.nhanh.f64("luc_tri")[0] - 1.01).abs() < 1e-12);
        // không đoán quá xa khi camera đứng hình
        b.lap(&canh(&ds, &tt), 5.0);
        assert!((b.nhanh.f64("luc_tri")[0] - 1.15).abs() < 1e-12);
    }

    #[test]
    fn vat_giu_nguyen_cho_ngoi() {
        let tt = camera_thu();
        let ds: Vec<VatXuat> = (1..=3).map(|i| vat(i, Dang::Tru, [4.0 * i as f64, 10.0, i as f64 * 0.5, 2.0, 0.0, 0.0])).collect();
        let mut b = bo(json!({"so_vat": 3}));
        b.lap(&canh(&ds, &tt), 1.0);
        b.lap(&canh(&ds[1..], &tt), 1.0);
        assert_eq!(b.cho, [None, Some(2), Some(3)]);
        b.lap(&canh(&[ds[1].clone(), ds[2].clone(), vat(9, Dang::Cau, [5.0, 5.0, 1.0, 0.0, 0.0, 0.0])], &tt), 1.0);
        assert_eq!(b.cho, [Some(9), Some(2), Some(3)]);
        let mut b = bo(json!({"so_vat": 2, "thu_tu": "to"}));
        b.lap(&canh(&ds, &tt), 1.0);
        assert_eq!(b.cho, [Some(3), Some(2)]);
    }

    #[test]
    fn ban_do_khoi_va_dam_may_khop_voi_vat() {
        let tt = camera_thu();
        let ds = [vat(1, Dang::Hop, [6.0, 8.0, 0.0, 4.0, 2.0, 3.0]), vat(2, Dang::Cau, [14.0, 18.0, 1.5, 0.0, 0.0, 0.0])];
        let mut b = bo(json!({"ban_do": {"o": [96, 96], "buoc_mm": 3.125, "khoi_cao": 40}, "diem": {"so": 512}, "camera_ao": [{"ten": "tren", "rong": 64, "cao": 64, "tu": [0, 0, 0.8], "nhin": [0, 0, 0], "mau": true}, {"ten": "that", "rong": 80, "cao": 60}]}));
        let c = canh(&ds, &tt);
        let ngoi = b.lap(&c, 1.0);
        assert!(b.lap_day(&c, &ngoi) && !b.lap_day(&c, &ngoi));
        let d = &mut b.day;
        // thể tích trên lưới ô nhỏ
        let o = 0.3125f64.powi(3);
        let dem = |k: &[u8], s: u8| k.iter().filter(|v| **v == s).count() as f64 * o;
        let k = d.u8("khoi_3d").to_vec();
        assert!((dem(&k, 1) / 24.0 - 1.0).abs() < 0.12 && (dem(&k, 2) / 14.137 - 1.0).abs() < 0.05, "{} {}", dem(&k, 1), dem(&k, 2));
        let goc = d.f64("ban_do_goc").to_vec();
        let (i, j) = ((((6.0 - 9.5) * 0.01 - goc[0]) / goc[2]).round() as usize, (((8.0 - 13.0) * 0.01 - goc[1]) / goc[2]).round() as usize);
        assert!((d.f32("ban_do_cao")[j * 96 + i] - 0.03).abs() < 1e-6 && d.u8("ban_do_so")[j * 96 + i] == 1);
        // mọi điểm nằm trên mặt vật
        for (p, s) in d.f32("diem").to_vec().chunks(3).zip(d.i32("diem_so").to_vec()) {
            let (x, y, z) = (p[0] as f64 * 100.0 + 9.5, p[1] as f64 * 100.0 + 13.0, p[2] as f64 * 100.0);
            let e = if s == 1 {
                let q = [(x - 6.0f64).abs() - 2.0, (y - 8.0f64).abs() - 1.0, (z - 1.5f64).abs() - 1.5];
                q[0].max(q[1]).max(q[2])
            } else {
                ((x - 14.0).powi(2) + (y - 18.0).powi(2) + (z - 1.5).powi(2)).sqrt() - 1.5
            };
            assert!(s > 0 && e.abs() < 0.03, "{s} {x} {y} {z} {e}");
            // camera ở phía y nhỏ: không thể thấy mặt sau của hộp
            assert!(s != 1 || y < 8.9999, "{y}");
        }
        // camera ảo nhìn từ trên xuống: giữa ảnh là mặt gỗ, cách 0,8 m
        assert!((d.f32("sau_tren")[32 * 64 + 32] - 0.8).abs() < 1e-3 && d.u8("so_that").contains(&1) && d.u8("so_that").contains(&2));
    }

    #[test]
    fn ho_so_sai_thi_noi_ro() {
        let e = HoSo::tu_json(json!({"he_truc": {"trucc": 1}})).unwrap_err();
        assert!(e.contains("trucc") && e.contains("don_vi_m"), "{e}");
        let e = BoQuanSat::moi(HoSo::tu_json(json!({"vec": {"muc": [{"lay": "vi_trii"}]}})).unwrap()).err().unwrap();
        assert!(e.contains("vi_trii") && e.contains("vi_tri,"), "{e}");
    }
}
