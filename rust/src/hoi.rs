//! Hỏi mạng khoanh vật (xem `khoanh.rs` của chương trình chính): khoanh những chỗ nào, hỏi bằng hộp và điểm nào, chọn câu trả lời nào, rồi gộp với điểm so giấy.
//!
//! So với giấy trống thì biết chắc chỗ nào khác giấy, mép lại sắc, nhưng vật trong suốt chỉ hiện ra vài mảnh. Mạng thì khoanh trọn vật nhưng không biết đâu là vật mới,
//! có khi khoanh thiếu hay thừa cả mảng. Ghép lại: chỗ khác giấy dùng để đặt câu hỏi và để chấm câu trả lời, câu trả lời được chọn thì bù cho chỗ giấy hiện qua vật.
//!
//! Vài vật che nhau hay sát nhau thì chỗ khác giấy dính thành một mảng. Khi đó rải điểm khắp mảng rồi hỏi "điểm này thuộc vật nào": mỗi vật được nhiều điểm cùng khoanh ra
//! như nhau, còn khoanh nhầm hai vật làm một thì ít điểm đồng ý.
use crate::anh::{danh_so, mo, no, Vung};
use crate::bang_chung::CON_NGO;
use crate::mat_na::{bao_loi, dien_tich};
use crate::tach::{AnhYuv, Chuan};

/// Ô ảnh vuông đưa cho mạng xem: góc trên trái (tính từ mép pixel) và cạnh, theo pixel của ảnh đủ nét.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct OCat {
    pub x0: f64,
    pub y0: f64,
    pub canh: f64,
}

/// Một câu hỏi: các điểm (x, y, loại). Loại 1: điểm này thuộc vật; 0: không thuộc vật; 2 và 3: góc trên trái và dưới phải của hộp bao vật.
pub type CauHoi = Vec<(f64, f64, i32)>;

/// Một câu trả lời của mạng: mặt nạ canh x canh trải khắp ô ảnh, dương là vật (log của tỉ số hai xác suất), và mạng tự tin tới đâu (0..1).
#[derive(Clone, Default)]
pub struct TraLoi {
    pub o: OCat,
    pub canh: usize,
    pub m: Vec<f32>,
    pub tin: f32,
}

/// Mỗi lượt hỏi chừng này câu. Đo trên 105 ảnh ảo: hỏi tám câu cũng không khoanh đúng hơn.
pub const SO_CAU: usize = 4;
/// Tin lời mạng tới đâu khi cộng vào điểm so giấy.
const NANG: f32 = 0.8;
/// Viền chạy dọc mép giấy quá chừng này phần thì coi là khoanh cụt.
const CUT: f32 = 0.12;
/// Đáp án phải gom được ít nhất chừng này phần chỗ khác giấy thì mới dùng.
const DU: f32 = 0.5;
/// Bóng của khối đơn nào cũng lồi. Mảng lõm hơn chừng này (diện tích chia cho diện tích bao lồi) thì có thể là nhiều vật dính nhau.
const LOI: f64 = 0.94;
/// Mảng nhỏ hơn chừng này điểm (nửa độ phân giải) thì khỏi hỏi: mép so với giấy đã đủ sắc, mà mỗi mảng tốn gần một phần mười giây.
const DOM: usize = 60;
/// Lúc chia mảng thì làm trên lưới chừng này ô mỗi chiều.
const LUOI: usize = 128;

/// Một ảnh đã so với giấy trống, để hỏi mạng về các vật trong đó.
pub struct Nhin<'a> {
    pub c: &'a Chuan,
    /// Ảnh đang xem (`c` thì giữ ảnh giấy trống)
    pub anh: &'a AnhYuv,
    /// Điểm so giấy trong khung `c.khung` (`bang_chung::gop`)
    pub diem: &'a [f32],
    /// Pixel có hình thật (nửa độ phân giải, cả ảnh)
    pub hop_le: &'a [u8],
    /// Bóng của các vật đã biết, không hỏi lại (nửa độ phân giải, cả ảnh; rỗng nếu không có)
    pub biet: &'a [u8],
    /// Chỉ hỏi về những mảng có dính vào vùng này: mỗi câu hỏi tốn cỡ 40 mili giây GPU (nửa độ phân giải, cả ảnh; rỗng thì hỏi hết)
    pub can: &'a [u8],
}

/// Một vật mạng đã khoanh.
pub struct Vat {
    pub t: TraLoi,
    /// Gom được bao nhiêu phần chỗ khác giấy (1 là trọn)
    pub gom: f32,
    /// Bao nhiêu phần đường viền chạy dọc theo mép tờ giấy: nhiều thì là khoanh cụt, phần thò ra ngoài giấy coi như chưa rõ
    pub cut: f32,
    /// Khác 0: đây là một trong nhiều vật dính thành một mảng, các khoanh cùng số là cùng một vật
    pub vat: u32,
}

impl TraLoi {
    /// Mạng hay khoanh mấy vật nằm rời nhau làm một: chỉ giữ những mảnh có dính vào mảng đang hỏi.
    fn bo_vat_khac(mut self, mang: &[bool]) -> TraLoi {
        let (nh, vg) = danh_so(&self.m.iter().map(|v| (*v > 0.0) as u8).collect::<Vec<_>>(), self.canh, self.canh, true);
        let mut dinh = vec![false; vg.len() + 1];
        nh.iter().zip(mang).filter(|t| *t.1).for_each(|(s, _)| dinh[*s as usize] = true);
        if vg.len() > 1 {
            self.m.iter_mut().zip(&nh).filter(|t| *t.1 > 0 && !dinh[*t.1 as usize]).for_each(|(v, _)| *v = -*v);
        }
        self
    }

    /// Log tỉ số tại pixel (x, y) của ảnh đủ nét. Ngoài ô ảnh: không phải vật.
    #[inline]
    pub fn tai(&self, x: f64, y: f64) -> f32 {
        let n = self.canh as f64;
        let (u, v) = ((x + 0.5 - self.o.x0) / self.o.canh * n - 0.5, (y + 0.5 - self.o.y0) / self.o.canh * n - 0.5);
        if u < -0.5 || v < -0.5 || u > n - 0.5 || v > n - 0.5 {
            return -20.0;
        }
        let (u, v) = (u.clamp(0.0, n - 1.001), v.clamp(0.0, n - 1.001));
        let (i, j) = (u as usize, v as usize);
        let (p, q, k) = ((u - i as f64) as f32, (v - j as f64) as f32, j * self.canh + i);
        let (a, b) = (&self.m[k..k + 2], &self.m[k + self.canh..k + self.canh + 2]);
        (1.0 - q) * (a[0] * (1.0 - p) + a[1] * p) + q * (b[0] * (1.0 - p) + b[1] * p)
    }

    fn trong_o(&self, x: f64, y: f64) -> bool {
        let o = &self.o;
        (0.0..o.canh).contains(&(x + 0.5 - o.x0)) && (0.0..o.canh).contains(&(y + 0.5 - o.y0))
    }
}

/// Một mảng còn ngờ là vật: mọi chỗ chưa chắc là giấy, nối liền với chỗ đã chắc là vật. Toạ độ nửa độ phân giải.
struct Mang {
    v: Vung,
    /// Mặt nạ trong khung v
    m: Vec<u8>,
}

/// Bằng chứng ở từng ô của một lưới n x n trải trên ô ảnh.
struct BangChung {
    /// Điểm so giấy, 0 là suýt soát; ngoài giấy cũng là 0
    e: Vec<f32>,
    /// 1: trên giấy, 2: ngoài giấy, 0: không có hình
    cho: Vec<u8>,
    /// Thuộc mảng đang hỏi
    mang: Vec<bool>,
}

/// Một khoanh mà một điểm đề nghị lúc chia mảng, trên lưới `LUOI`.
struct De {
    bit: Vec<u64>,
    n: u32,
    diem: usize,
    t: TraLoi,
}

impl De {
    fn co(&self, k: usize) -> bool {
        self.bit[k / 64] >> (k % 64) & 1 > 0
    }

    fn chung(&self, b: &De) -> u32 {
        self.bit.iter().zip(&b.bit).map(|(a, b)| (a & b).count_ones()).sum()
    }

    /// Hai khoanh gần như một.
    fn nhu(&self, b: &De) -> bool {
        let c = self.chung(b);
        5 * c > 4 * (self.n + b.n - c)
    }
}

/// Khoảng cách tới mép của từng điểm trong mặt nạ, đi xuôi rồi ngược (bước ngang 3, bước chéo 4). Kết quả có thêm một viền 0 bao quanh.
fn sau_mep(w: usize, h: usize, m: impl Fn(usize) -> bool) -> Vec<i32> {
    let sw = w + 2;
    let mut t = vec![0i32; sw * (h + 2)];
    (0..w * h).filter(|k| m(*k)).for_each(|k| t[(k / w + 1) * sw + k % w + 1] = 1 << 20);
    for k in sw + 1..sw * (h + 1) - 1 {
        if t[k] > 0 {
            t[k] = t[k].min(t[k - 1] + 3).min(t[k - sw] + 3).min(t[k - sw - 1] + 4).min(t[k - sw + 1] + 4);
        }
    }
    for k in (sw + 1..sw * (h + 1) - 1).rev() {
        if t[k] > 0 {
            t[k] = t[k].min(t[k + 1] + 3).min(t[k + sw] + 3).min(t[k + sw + 1] + 4).min(t[k + sw - 1] + 4);
        }
    }
    t
}

/// Mặt nạ rộng w lồi tới đâu: số điểm chia cho số điểm trong bao lồi.
fn do_loi(w: usize, m: &[bool]) -> f64 {
    let (mut p, mut n) = (vec![], 0);
    for (j, d) in m.chunks(w).enumerate() {
        if let Some(a) = d.iter().position(|v| *v) {
            p.extend([a, d.iter().rposition(|v| *v).unwrap()].map(|i| (i as f64, j as f64)));
            n += d.iter().filter(|v| **v).count();
        }
    }
    let b = bao_loi(&mut p);
    let vien: f64 = (0..b.len()).map(|i| (b[i], b[(i + 1) % b.len()])).map(|(a, b)| (a.0 - b.0).hypot(a.1 - b.1)).sum();
    n as f64 / (dien_tich(&b) + 0.5 * vien + 1.0)
}

impl BangChung {
    fn n(&self) -> usize {
        self.e.len().isqrt()
    }

    /// Khoanh này gom được bao nhiêu chỗ khác giấy, trừ đi chỗ giấy trống bị phủ lên.
    fn gom(&self, t: &TraLoi) -> f32 {
        let n = self.n();
        (1..n - 1).flat_map(|j| j * n + 1..(j + 1) * n - 1).filter(|&k| t.m[k] > 0.0).map(|k| self.e[k]).sum()
    }

    /// Bao nhiêu phần viền của khoanh chạy ngay cạnh mép giấy mà bên kia mép vẫn có hình.
    fn cut(&self, t: &TraLoi) -> f32 {
        let n = self.n();
        let (mut vien, mut cut) = (0usize, 0usize);
        for k in (1..n - 1).flat_map(|j| j * n + 1..(j + 1) * n - 1).filter(|&k| t.m[k] > 0.0) {
            if [k - 1, k + 1, k - n, k + n].iter().any(|&q| t.m[q] <= 0.0) {
                vien += 1;
                cut += (self.cho[k] == 1 && [k - 2.min(k), (k + 2).min(n * n - 1), k.saturating_sub(2 * n), (k + 2 * n).min(n * n - 1)].iter().any(|q| self.cho[*q] == 2)) as usize;
            }
        }
        cut as f32 / vien.max(1) as f32
    }

    /// Khoanh này đáng đem ra bàn không: mạng tự tin, mép rõ, không phủ lên giấy trống, và nằm trong mảng đang hỏi là chính.
    fn de_nghi(&self, t: TraLoi, diem: usize) -> Option<De> {
        let n = self.n();
        let tai = |k: usize| t.m[(2 * (k / n) + 1) * t.canh / (2 * n) * t.canh + (2 * (k % n) + 1) * t.canh / (2 * n)];
        let (mut chac, mut rong, mut trong, mut sach, mut ngoai) = (0, 0, 0, 0, 0);
        for k in 0..n * n {
            let v = tai(k);
            chac += (v > 1.0) as usize;
            rong += (v > -1.0) as usize;
            if v > 0.0 {
                trong += self.mang[k] as usize;
                sach += (self.cho[k] == 1 && !self.mang[k]) as usize;
                ngoai += (self.cho[k] == 2) as usize;
            }
        }
        if t.tin < 0.68 || 5 * chac < 4 * rong || trong < 6 || trong < 3 * sach || ngoai > 3 * trong {
            return None;
        }
        let d = De::moi(|k| tai(k) > 0.0, diem, TraLoi::default());
        Some(De { t, ..d })
    }
}

impl De {
    fn moi(co: impl Fn(usize) -> bool, diem: usize, t: TraLoi) -> De {
        let mut bit = vec![0u64; LUOI * LUOI / 64];
        (0..LUOI * LUOI).filter(|k| co(*k)).for_each(|k| bit[k / 64] |= 1 << (k % 64));
        De { n: bit.iter().map(|b| b.count_ones()).sum(), bit, diem, t }
    }
}

/// Ô thứ k của lưới có dính vào mặt nạ m không (kể cả bốn ô kề bên).
fn no_mot(m: &[u8], k: usize) -> bool {
    let (i, j) = (k % LUOI, k / LUOI);
    m[k] > 0 || i > 0 && m[k - 1] > 0 || i + 1 < LUOI && m[k + 1] > 0 || j > 0 && m[k - LUOI] > 0 || j + 1 < LUOI && m[k + LUOI] > 0
}

/// Chừng n điểm trong mặt nạ m (cạnh c), không sát mép, càng xa nhau càng tốt.
fn rai_diem(m: &[u8], c: usize, n: usize) -> Vec<usize> {
    let t = sau_mep(c, c, |k| m[k] > 0);
    let sau = |k: usize| t[(k / c + 1) * (c + 2) + k % c + 1] as f64 / 3.0;
    let nhat = (0..c * c).map(sau).fold(0.0, f64::max);
    let cho: Vec<(usize, f64)> = (0..c * c).filter(|k| m[*k] > 0).map(|k| (k, sau(k))).filter(|p| p.1 >= 2f64.min(0.7 * nhat)).collect();
    let mut xa = vec![f64::MAX; cho.len()];
    let mut ds: Vec<usize> = vec![];
    while ds.len() < n {
        let diem = |i: usize| if ds.is_empty() { cho[i].1 } else { xa[i] * (cho[i].1 / 8.0).min(1.0).sqrt() };
        let Some(i) = (0..cho.len()).max_by(|&a, &b| diem(a).total_cmp(&diem(b))) else { break };
        if !ds.is_empty() && xa[i] < 5.0 {
            break;
        }
        let k = cho[i].0;
        ds.push(k);
        cho.iter().zip(&mut xa).for_each(|(p, x)| *x = x.min(((p.0 % c) as f64 - (k % c) as f64).hypot((p.0 / c) as f64 - (k / c) as f64)));
    }
    ds
}

impl Nhin<'_> {
    fn w(&self) -> usize {
        self.c.anh.w / 2
    }

    /// Điểm so giấy tại điểm nửa độ phân giải. None: ngoài tờ giấy.
    #[inline]
    fn diem(&self, x: i32, y: i32) -> Option<f32> {
        let k = &self.c.khung;
        let (i, j) = (x - k.x0 as i32, y - k.y0 as i32);
        let w = (k.x1 - k.x0) as i32;
        if i < 0 || j < 0 || i >= w || j >= (k.y1 - k.y0) as i32 || self.c.vung[y as usize * self.w() + x as usize] == 0 {
            return None;
        }
        Some(self.diem[(j * w + i) as usize])
    }

    fn mang(&self) -> Vec<Mang> {
        let (k, fw) = (&self.c.khung, self.w());
        let (w, h) = (k.x1 - k.x0, k.y1 - k.y0);
        let m: Vec<u8> = (0..w * h).map(|i| {
            let q = (k.y0 + i / w) * fw + k.x0 + i % w;
            (self.diem[i] > CON_NGO && self.c.vung[q] > 0 && self.biet.get(q).is_none_or(|b| *b == 0)) as u8
        }).collect();
        let (nh, vg) = danh_so(&mo(&m, w, h, 1), w, h, true);
        let mut ds: Vec<Mang> = vg.iter().zip(1u32..).filter_map(|(v, s)| {
            let bw = v.x1 - v.x0;
            let m: Vec<u8> = (0..bw * (v.y1 - v.y0)).map(|i| (nh[(v.y0 + i / bw) * w + v.x0 + i % bw] == s) as u8).collect();
            let chac = m.iter().enumerate().filter(|(i, m)| **m > 0 && self.diem[(v.y0 + i / bw) * w + v.x0 + i % bw] > 0.0).count();
            let v = Vung { x0: v.x0 + k.x0, x1: v.x1 + k.x0, y0: v.y0 + k.y0, y1: v.y1 + k.y0, n: v.n };
            let can = || self.can.is_empty() || m.iter().enumerate().any(|(i, m)| *m > 0 && self.can[(v.y0 + i / bw) * fw + v.x0 + i % bw] > 0);
            (chac >= 12 && v.n >= DOM && can()).then(|| Mang { v, m })
        }).collect();
        ds.sort_by_key(|m| std::cmp::Reverse(m.v.n));
        ds
    }

    /// Ba điểm nằm sâu trong phần chắc chắn là vật, rải xa nhau (pixel đủ nét).
    fn diem_hoi(&self, g: &Mang) -> Vec<(f64, f64)> {
        let (w, h) = (g.v.x1 - g.v.x0, g.v.y1 - g.v.y0);
        let (sw, sh) = (w + 2, h + 2);
        let t = sau_mep(w, h, |k| g.m[k] > 0 && self.diem((g.v.x0 + k % w) as i32, (g.v.y0 + k / w) as i32).is_some_and(|d| d > 0.0));
        let to = (t.iter().copied().max().unwrap_or(0) as f64).max(1.0);
        let r0 = w.max(h) as f64;
        let mut ds: Vec<(f64, f64)> = vec![];
        for _ in 0..3 {
            let tot = (0..sw * sh).filter(|&k| t[k] > 0).map(|k| {
                let (x, y) = ((k % sw) as f64 - 1.0, (k / sw) as f64 - 1.0);
                let xa = ds.iter().map(|p| (p.0 - x).hypot(p.1 - y)).fold(f64::MAX, f64::min);
                ((t[k] as f64).min(0.8 * to) / to + if ds.is_empty() { 0.0 } else { 1.5 * (xa / r0).min(1.0) }, x, y)
            }).max_by(|a, b| a.0.total_cmp(&b.0));
            match tot {
                Some((_, x, y)) => ds.push((x, y)),
                None => break,
            }
        }
        ds.into_iter().map(|(x, y)| (2.0 * (x + g.v.x0 as f64) + 0.5, 2.0 * (y + g.v.y0 as f64) + 0.5)).collect()
    }

    /// Bốn câu hỏi về vật nằm trong hộp b (x0, y0, x1, y1).
    fn cau_hoi(&self, b: &[f64; 4], p: &[(f64, f64)], o: &OCat) -> Vec<CauHoi> {
        let hop = |le: f64| vec![(b[0] - le, b[1] - le, 2), (b[2] + le, b[3] + le, 3)];
        let p: CauHoi = p.iter().map(|q| (q.0, q.1, 1)).collect();
        let (cx, cy, d) = (0.5 * (b[0] + b[2]), 0.5 * (b[1] + b[3]), 0.12 * o.canh);
        // chỗ chắc chắn là giấy trống quanh vật
        let ngoai = [(b[0] - d, cy), (b[2] + d, cy), (cx, b[1] - d), (cx, b[3] + d)];
        let ngoai: CauHoi = ngoai.into_iter().filter(|q| self.diem((q.0 / 2.0) as i32, (q.1 / 2.0) as i32).is_some_and(|d| d < -3.0)).map(|q| (q.0, q.1, 0)).collect();
        vec![hop(1.0), [hop(0.06 * (b[2] - b[0]).max(b[3] - b[1])), p.clone()].concat(), p.clone(), [p, ngoai].concat()]
    }

    fn bang_chung(&self, g: &Mang, o: &OCat, n: usize) -> BangChung {
        let b = o.canh / n as f64;
        let mut r = BangChung { e: vec![0.0; n * n], cho: vec![0; n * n], mang: vec![false; n * n] };
        for k in 0..n * n {
            let (x, y) = (((o.x0 + (k % n) as f64 * b + 0.5 * b) / 2.0).floor() as i32, ((o.y0 + (k / n) as f64 * b + 0.5 * b) / 2.0).floor() as i32);
            if x < 0 || y < 0 || x as usize >= self.w() || y as usize >= self.c.anh.h / 2 || self.hop_le[y as usize * self.w() + x as usize] == 0 {
                continue;
            }
            let Some(d) = self.diem(x, y) else {
                r.cho[k] = 2;
                continue;
            };
            (r.e[k], r.cho[k]) = ((d - CON_NGO).clamp(-2.0, 2.0), 1);
            let (i, j) = (x - g.v.x0 as i32, y - g.v.y0 as i32);
            let w = (g.v.x1 - g.v.x0) as i32;
            r.mang[k] = i >= 0 && j >= 0 && i < w && y < g.v.y1 as i32 && g.m[(j * w + i) as usize] > 0;
        }
        r
    }

    /// Chọn câu trả lời gom được nhiều chỗ khác giấy nhất mà không phủ lên giấy trống. Viền chạy dọc theo mép tờ giấy là dấu hiệu khoanh cụt: vật thật có ngừng đúng ở đó đâu.
    fn chon(&self, b: &BangChung, ds: Vec<TraLoi>) -> Option<Vat> {
        let can = b.e.iter().zip(&b.mang).filter(|t| *t.1).map(|t| t.0).sum::<f32>().max(1.0);
        ds.into_iter().map(|t| {
            let t = t.bo_vat_khac(&b.mang);
            let (gom, cut) = (b.gom(&t) / can, b.cut(&t));
            (gom + 0.2 * t.tin - 0.6 * cut, Vat { t, gom, cut, vat: 0 })
        }).max_by(|a, b| a.0.total_cmp(&b.0)).map(|t| t.1).filter(|v| v.gom > DU && v.t.tin > 0.6)
    }

    /// Chia một mảng dính nhiều vật. Rải điểm khắp mảng, mỗi điểm hỏi một câu; giữ những khoanh to nhất mà quá nửa số điểm nằm trong nó cũng khoanh y như vậy, rồi rải thêm điểm
    /// vào chỗ chưa vật nào nhận. Trả về các khoanh kèm số của vật, trống nếu cả mảng là một vật.
    fn chia(&self, g: &Mang, o: &OCat, hoi: &mut impl FnMut(&OCat, &[CauHoi]) -> Option<Vec<TraLoi>>) -> Vec<(TraLoi, u32)> {
        const N: usize = LUOI;
        let bc = self.bang_chung(g, o, N);
        let buoc = o.canh / N as f64;
        let tong = bc.mang.iter().filter(|v| **v).count();
        let mut con: Vec<u8> = bc.mang.iter().map(|v| *v as u8).collect();
        let (mut diem, mut de, mut chon): (Vec<usize>, Vec<De>, Vec<usize>) = (vec![], vec![], vec![]);
        let mut nhan = 0;
        for vong in 0..4 {
            let p = rai_diem(&con, N, if vong == 0 { 2 * SO_CAU } else { SO_CAU });
            if p.is_empty() {
                break;
            }
            let cau: Vec<CauHoi> = p.iter().map(|k| vec![(o.x0 + ((k % N) as f64 + 0.5) * buoc - 0.5, o.y0 + ((k / N) as f64 + 0.5) * buoc - 0.5, 1)]).collect();
            let Some(ds) = hoi(o, &cau) else { break };
            let moi = ds.len() / cau.len().max(1);
            for (i, t) in ds.into_iter().enumerate() {
                de.extend(bc.de_nghi(t, diem.len() + i / moi.max(1)).filter(|d| d.co(p[i / moi.max(1)])));
            }
            diem.extend(p);
            // trong số các điểm nằm trong khoanh này, bao nhiêu điểm cũng khoanh y như vậy
            let ung: Vec<f32> = de.iter().map(|d| {
                let trong = diem.iter().enumerate().filter(|t| d.co(*t.1)).map(|t| t.0);
                let (n, c) = trong.fold((0, 0), |a, k| (a.0 + 1, a.1 + de.iter().any(|b| b.diem == k && b.nhu(d)) as usize));
                c as f32 / n.max(1) as f32
            }).collect();
            let mut thu: Vec<usize> = (0..de.len()).filter(|&i| ung[i] >= 0.5).collect();
            thu.sort_by_key(|&i| std::cmp::Reverse(de[i].n));
            chon.clear();
            for i in thu {
                match chon.iter().position(|&j| 2 * de[i].chung(&de[j]) > de[i].n) {
                    None => chon.push(i),
                    // cũng là khoanh đó: lấy câu mạng tự tin nhất
                    Some(k) if de[i].nhu(&de[chon[k]]) && de[i].t.tin > de[chon[k]].t.tin && ung[i] >= ung[chon[k]] => chon[k] = i,
                    _ => {}
                }
            }
            // đủ nhiều điểm rải khắp mảng cùng khoanh trọn cả mảng: đó là một vật có nhiều phần khác màu
            let trong = |d: &De| (0..N * N).filter(|k| bc.mang[*k] && d.co(*k)).count();
            let mut ca: Vec<usize> = de.iter().filter(|d| d.t.tin > 0.75 && 20 * trong(d) > 17 * tong).map(|d| d.diem).collect();
            ca.dedup();
            if 3 * ca.len() >= diem.len() {
                return vec![];
            }
            let phu: Vec<u8> = (0..N * N).map(|k| chon.iter().any(|&i| de[i].co(k)) as u8).collect();
            nhan = (0..N * N).filter(|k| bc.mang[*k] && phu[*k] > 0).count();
            let phu = no(&phu, N, N, 1, 1);
            let sot: Vec<u8> = bc.mang.iter().zip(phu).map(|(m, p)| (*m && p == 0) as u8).collect();
            con = mo(&sot, N, N, 1);
            if con.iter().filter(|v| **v > 0).count() < 25.max(tong / 50) {
                break;
            }
        }
        // các mảnh chạm nhau mà cùng màu là một vật: quai cốc với thân cốc
        let mau: Vec<[f32; 3]> = chon.iter().map(|&i| self.mau_giua(&de[i], o)).collect();
        let rong: Vec<De> = chon.iter().map(|&i| {
            let m: Vec<u8> = (0..N * N).map(|k| de[i].co(k) as u8).collect();
            De::moi(|k| no_mot(&m, k), 0, TraLoi::default())
        }).collect();
        let mut so: Vec<u32> = (1..=chon.len() as u32).collect();
        for a in 0..chon.len() {
            for b in 0..a {
                let (p, q) = (mau[a], mau[b]);
                if so[a] != so[b] && rong[a].chung(&rong[b]) >= 6 && (p[1] - q[1]).hypot(p[2] - q[2]) < 9.0 && (p[0].max(1.0) / q[0].max(1.0)).ln().abs() < 0.45 {
                    let (x, y) = (so[a], so[b]);
                    so.iter_mut().filter(|s| **s == x).for_each(|s| *s = y);
                }
            }
        }
        // chỉ tin khi mạng nhận ra từ hai vật trở lên và chúng chiếm gần hết mảng. Chỗ không vật nào nhận thường là bóng đổ, hay phần khác màu của chính vật đó
        if so.iter().all(|s| *s == so[0]) || 10 * nhan < 7 * tong {
            return vec![];
        }
        let mut lay: Vec<Option<De>> = de.into_iter().map(Some).collect();
        chon.iter().zip(so).map(|(&i, s)| (lay[i].take().unwrap().t, s)).collect()
    }

    /// Màu giữa (Y, U, V) của phần ảnh nằm trong một khoanh.
    fn mau_giua(&self, d: &De, o: &OCat) -> [f32; 3] {
        let (a, b) = (self.anh, o.canh / LUOI as f64);
        let ds: Vec<[u8; 3]> = (0..LUOI * LUOI).filter(|k| d.co(*k)).step_by(1 + d.n as usize / 400).filter_map(|k| {
            let (x, y) = (o.x0 + ((k % LUOI) as f64 + 0.5) * b, o.y0 + ((k / LUOI) as f64 + 0.5) * b);
            (x >= 0.0 && y >= 0.0 && x < a.w as f64 && y < a.h as f64).then(|| {
                let (x, y) = (x as usize, y as usize);
                let q = (y / 2 * (a.w / 2) + x / 2) * 2;
                [a.y[y * a.w + x], a.uv[q], a.uv[q + 1]]
            })
        }).collect();
        [0, 1, 2].map(|c| {
            let mut v: Vec<u8> = ds.iter().map(|x| x[c]).collect();
            v.sort_unstable();
            v.get(v.len() / 2).copied().unwrap_or(0) as f32
        })
    }

    /// Hỏi mạng về từng mảng còn ngờ. hoi: đưa ô ảnh và các câu hỏi cho mạng; lỗi thì dừng, dùng những gì đã có.
    pub fn khoanh(&self, mut hoi: impl FnMut(&OCat, &[CauHoi]) -> Option<Vec<TraLoi>>) -> Vec<Vat> {
        let (w, h) = (self.c.anh.w as f64, self.c.anh.h as f64);
        let mut ds: Vec<Vat> = vec![];
        let mut so = 0;
        for g in self.mang() {
            let p = self.diem_hoi(&g);
            // mảnh của vật vừa khoanh xong
            if p.iter().all(|p| ds.iter().any(|v| v.t.tai(p.0, p.1) > 0.0)) {
                continue;
            }
            let mut b = [2.0 * g.v.x0 as f64, 2.0 * g.v.y0 as f64, 2.0 * g.v.x1 as f64, 2.0 * g.v.y1 as f64];
            let mut tot = None;
            let mut o = OCat::default();
            let mut loi = do_loi(g.v.x1 - g.v.x0, &g.m.iter().map(|v| *v > 0).collect::<Vec<_>>());
            for lan in 0..2 {
                let canh = (1.5 * (b[2] - b[0]).max(b[3] - b[1])).max(160.0);
                o = OCat { x0: 0.5 * (b[0] + b[2] - canh), y0: 0.5 * (b[1] + b[3] - canh), canh };
                let Some(t) = hoi(&o, &self.cau_hoi(&b, &p, &o)) else { return ds };
                let Some(n) = t.first().map(|t| t.canh) else { break };
                let bc = self.bang_chung(&g, &o, n);
                let Some(v) = self.chon(&bc, t) else { break };
                // vật thò ra khỏi ô ảnh, hay to hơn hẳn mảng ban đầu: xem lại trong ô rộng hơn
                let q = hop_bao(&v.t);
                let le = 0.012 * canh;
                let tran = q[0] < o.x0 + le && o.x0 > 0.0 || q[1] < o.y0 + le && o.y0 > 0.0 || q[2] > o.x0 + canh - le && o.x0 + canh < w || q[3] > o.y0 + canh - le && o.y0 + canh < h;
                let rong = (q[2] - q[0]).max(q[3] - q[1]) > 1.25 * (b[2] - b[0]).max(b[3] - b[1]);
                // mạng khoanh lan ra cả chỗ hết hình: chỉ xét độ lồi của phần có hình
                loi = do_loi(n, &v.t.m.iter().zip(&bc.cho).map(|(v, c)| *v > 0.0 && *c > 0).collect::<Vec<_>>());
                tot = Some(v);
                if lan > 0 || !tran && !rong {
                    break;
                }
                b = [b[0].min(q[0]), b[1].min(q[1]), b[2].max(q[2]), b[3].max(q[3])];
            }
            if loi < LOI {
                let cac = self.chia(&g, &o, &mut hoi);
                let nhieu = cac.iter().map(|t| t.1).max().unwrap_or(0);
                if let Some(n) = cac.first().map(|t| t.0.canh) {
                    let bc = self.bang_chung(&g, &o, n);
                    ds.extend(cac.into_iter().map(|(t, s)| Vat { gom: 0.0, cut: bc.cut(&t), t, vat: so + s }));
                }
                so += nhieu;
            }
            ds.extend(tot);
        }
        ds
    }

    /// Gộp lời mạng vào điểm so giấy. Trả về điểm mới (cùng khung với `diem`), và lời mạng về từng pixel (nửa độ phân giải, cả ảnh: 1 là vật, -1 là không phải vật,
    /// 0 là chưa hỏi hay chưa rõ); ngoài tờ giấy không có gì để so nên chỉ biết qua lời này.
    pub fn gop(&self, ds: &[Vat]) -> (Vec<f32>, Vec<f32>) {
        use rayon::prelude::*;
        let (k, fw, fh) = (&self.c.khung, self.w(), self.c.anh.h / 2);
        let w = k.x1 - k.x0;
        // sát mép giấy và ngoài giấy: vật bị khoanh cụt thì không tin lời mạng ở đó
        let mep = if ds.iter().any(|v| v.cut > CUT) { no(&self.c.vung.iter().map(|v| (*v == 0) as u8).collect::<Vec<_>>(), fw, fh, 3, 3) } else { vec![] };
        // vật nào cũng xem ở mọi chỗ trong ô ảnh của nó
        let mut loi = vec![f32::NAN; fw * fh];
        loi.par_chunks_mut(fw).with_min_len(16).enumerate().for_each(|(j, o)| {
            let y = 2.0 * j as f64 + 0.5;
            for v in ds {
                let c = &v.t.o;
                if !(c.y0..c.y0 + c.canh).contains(&y) {
                    continue;
                }
                let (a, b) = ((c.x0 / 2.0).max(0.0) as usize, (((c.x0 + c.canh) / 2.0).max(0.0) as usize).min(fw));
                for (i, o) in o.iter_mut().enumerate().take(b).skip(a) {
                    let x = 2.0 * i as f64 + 0.5;
                    if v.t.trong_o(x, y) && (v.cut <= CUT || mep[j * fw + i] == 0) {
                        *o = o.max(v.t.tai(x, y));
                    }
                }
            }
        });
        let mut d = self.diem.to_vec();
        d.par_chunks_mut(w).with_min_len(16).enumerate().for_each(|(j, d)| {
            d.iter_mut().zip(&loi[(k.y0 + j) * fw + k.x0..]).filter(|t| !t.1.is_nan()).for_each(|(d, a)| *d = d.clamp(-4.0, 4.0) + NANG * a.clamp(-4.0, 4.0));
        });
        let loi = (0..fw * fh).map(|q| if self.hop_le[q] == 0 || loi[q].is_nan() { 0.0 } else if loi[q] > 0.0 { 1.0 } else { -1.0 }).collect();
        (d, loi)
    }
}

/// Khung bao phần dương của mặt nạ, pixel đủ nét.
pub fn hop_bao(t: &TraLoi) -> [f64; 4] {
    let (n, b) = (t.canh, t.o.canh / t.canh as f64);
    let mut r = [n, n, 0, 0];
    for k in (0..n * n).filter(|&k| t.m[k] > 0.0) {
        let (i, j) = (k % n, k / n);
        r = [r[0].min(i), r[1].min(j), r[2].max(i + 1), r[3].max(j + 1)];
    }
    if r[2] == 0 {
        return [t.o.x0, t.o.y0, t.o.x0, t.o.y0];
    }
    [t.o.x0 + r[0] as f64 * b, t.o.y0 + r[1] as f64 * b, t.o.x0 + r[2] as f64 * b, t.o.y0 + r[3] as f64 * b]
}

#[cfg(test)]
mod thu {
    use super::*;
    use crate::tach::{AnhYuv, MatNen};

    const W: usize = 400;
    const H: usize = 300;

    /// Khung chữ nhật x0, y0, x1, y1 theo pixel đủ nét.
    type Khung = [usize; 4];

    /// Tờ giấy trống nằm trong khung `giay`, trên đó đặt các mảng (khung, điểm so giấy).
    struct Canh {
        c: Chuan,
        anh: AnhYuv,
        diem: Vec<f32>,
        hop_le: Vec<u8>,
    }

    fn mat(k: &Khung) -> Vec<u8> {
        (0..W * H / 4).map(|i| { let (x, y) = (2 * (i % (W / 2)), 2 * (i / (W / 2))); (x >= k[0] && x < k[2] && y >= k[1] && y < k[3]) as u8 }).collect()
    }

    fn de(giay: Khung, mang: &[(Khung, f32)]) -> Canh {
        let c = Chuan::moi_nen(AnhYuv { w: W, h: H, y: vec![200; W * H], uv: vec![128; W * H / 2] }, mat(&giay), MatNen::GIAY);
        let k = c.khung;
        let w = k.x1 - k.x0;
        let mut diem = vec![-3.6; w * (k.y1 - k.y0)];
        for (m, d) in mang {
            mat(m).iter().enumerate().filter(|t| *t.1 > 0 && c.vung[t.0] > 0).for_each(|(i, _)| diem[(i / (W / 2) - k.y0) * w + i % (W / 2) - k.x0] = *d);
        }
        Canh { anh: c.anh.clone(), c, diem, hop_le: vec![1; W * H / 4] }
    }

    impl Canh {
        fn nhin<'a>(&'a self, biet: &'a [u8], can: &'a [u8]) -> Nhin<'a> {
            Nhin { c: &self.c, anh: &self.anh, diem: &self.diem, hop_le: &self.hop_le, biet, can }
        }

        fn diem_tai(&self, d: &[f32], x: usize, y: usize) -> f32 {
            let k = &self.c.khung;
            d[(y / 2 - k.y0) * (k.x1 - k.x0) + x / 2 - k.x0]
        }
    }

    /// Câu trả lời khoanh đúng khung k, nhìn trong ô o. Mặt nạ mịn như của mạng thật.
    fn khoanh(o: &OCat, k: Khung, tin: f32) -> TraLoi {
        let n = 128;
        let b = o.canh / n as f64;
        let m = (0..n * n).map(|i| {
            let (x, y) = (o.x0 + ((i % n) as f64 + 0.5) * b, o.y0 + ((i / n) as f64 + 0.5) * b);
            if x >= k[0] as f64 && x < k[2] as f64 && y >= k[1] as f64 && y < k[3] as f64 { 6.0 } else { -6.0 }
        }).collect();
        TraLoi { o: *o, canh: n, m, tin }
    }

    const GIAY: Khung = [20, 20, 380, 280];
    const CA_TO: Khung = [0, 0, W, H];

    #[test]
    fn vat_trong_suot_lo_hai_dau_thi_khoanh_tron() {
        let d = de(GIAY, &[([80, 120, 240, 150], -1.2), ([80, 120, 100, 150], 3.0), ([220, 120, 240, 150], 3.0)]);
        let n = d.nhin(&[], &[]);
        let ds = n.khoanh(|o, cau| {
            assert_eq!(cau.len(), SO_CAU);
            // chỉ một đầu, trọn vật, cả tờ giấy (mạng lại tự tin nhất)
            Some(vec![khoanh(o, [80, 120, 100, 150], 0.95), khoanh(o, [79, 119, 241, 151], 0.85), khoanh(o, CA_TO, 0.99)])
        });
        assert_eq!(ds.len(), 1);
        assert!(ds[0].gom > 0.7 && ds[0].cut < 0.01, "gom {} cụt {}", ds[0].gom, ds[0].cut);
        let (m, loi) = n.gop(&ds);
        assert!(d.diem_tai(&d.diem, 160, 135) < 0.0 && d.diem_tai(&m, 160, 135) > 1.0, "giữa thân vật phải thành vật");
        assert!(d.diem_tai(&m, 160, 170) < -4.0, "giấy trống ngay bên cạnh vẫn là giấy");
        assert_eq!([(160, 135), (160, 170), (30, 30)].map(|(x, y): (usize, usize)| loi[y / 2 * (W / 2) + x / 2]), [1.0, -1.0, 0.0]);
    }

    #[test]
    fn khoanh_lan_ra_giay_trong_hay_mang_loi_thi_bo() {
        let d = de(GIAY, &[([80, 120, 140, 150], 3.0)]);
        let n = d.nhin(&[], &[]);
        assert!(n.khoanh(|o, _| Some(vec![khoanh(o, CA_TO, 0.99), khoanh(o, [10, 10, 12, 12], 0.9)])).is_empty());
        // khoanh đúng mà mạng không tự tin
        assert!(n.khoanh(|o, _| Some(vec![khoanh(o, [80, 120, 140, 150], 0.3)])).is_empty());
        let ds = n.khoanh(|_, _| None);
        let (m, loi) = n.gop(&ds);
        assert!(ds.is_empty() && m == d.diem && loi.iter().all(|v| *v == 0.0), "không có lời mạng thì điểm giữ nguyên");
    }

    #[test]
    fn vat_tran_khoi_o_anh_thi_xem_lai_o_rong_hon() {
        // chỉ lộ một khúc ngắn của vật dài 300 pixel, phần còn lại suýt soát mức đáng ngờ
        let d = de(GIAY, &[([40, 140, 340, 160], CON_NGO - 0.03), ([180, 140, 204, 160], 3.0)]);
        let n = d.nhin(&[], &[]);
        let mut o_da_xem = vec![];
        let ds = n.khoanh(|o, _| {
            o_da_xem.push(*o);
            Some(vec![khoanh(o, [40, 140, 340, 160], 0.9)])
        });
        assert_eq!(o_da_xem.len(), 2);
        assert!(o_da_xem[1].canh > 1.2 * o_da_xem[0].canh, "{o_da_xem:?}");
        assert_eq!((ds.len(), ds[0].t.o.canh), (1, o_da_xem[1].canh));
    }

    #[test]
    fn mang_khoanh_gop_hai_vat_roi_nhau_thi_moi_vat_giu_phan_cua_no() {
        let (a, b): (Khung, Khung) = ([60, 100, 120, 160], [150, 100, 190, 160]);
        let d = de(GIAY, &[(a, 3.0), (b, 3.0)]);
        let ds = d.nhin(&[], &[]).khoanh(|o, cau| {
            let (x, y) = (khoanh(o, a, 0.9), khoanh(o, b, 0.9));
            Some(vec![TraLoi { m: x.m.iter().zip(&y.m).map(|(p, q)| p.max(*q)).collect(), ..x }; cau.len()])
        });
        assert_eq!(ds.len(), 2);
        for (v, (co, khong)) in ds.iter().zip([((90.0, 130.0), (170.0, 130.0)), ((170.0, 130.0), (90.0, 130.0))]) {
            assert!(v.t.tai(co.0, co.1) > 0.0 && v.t.tai(khong.0, khong.1) < 0.0, "{:?}", hop_bao(&v.t));
        }
    }

    /// Hai mảnh a, b sát nhau thành hình chữ L, a sẫm màu hơn. Mỗi điểm nằm trong a hay b thì mạng khoanh những gì, mỗi thứ một câu trả lời. Trả về số vật chia ra được.
    fn chia_chu_l(trong_a: [usize; 2], trong_b: [usize; 2]) -> usize {
        let (a, b): (Khung, Khung) = ([60, 60, 180, 110], [60, 110, 110, 230]);
        let mut d = de(GIAY, &[(a, 3.0), (b, 3.0)]);
        (a[1]..a[3]).for_each(|y| d.anh.y[y * W + a[0]..y * W + a[2]].fill(60));
        let ds = d.nhin(&[], &[]).khoanh(|o, cau| {
            let (x, y) = (khoanh(o, a, 0.9), khoanh(o, b, 0.9));
            let ca = TraLoi { m: x.m.iter().zip(&y.m).map(|(p, q)| p.max(*q)).collect(), ..x.clone() };
            let ds = [x, y, ca];
            Some(cau.iter().flat_map(|c| if c.len() > 1 { [2, 2] } else if c[0].1 < a[3] as f64 { trong_a } else { trong_b }).map(|i| ds[i].clone()).collect())
        });
        ds.iter().map(|v| v.vat as usize).max().unwrap()
    }

    #[test]
    fn hai_vat_dinh_nhau_thi_chia_con_mot_vat_hai_mau_thi_khong() {
        assert_eq!(chia_chu_l([0, 0], [1, 1]), 2, "mỗi điểm chỉ khoanh vật của nó: hai vật");
        assert_eq!(chia_chu_l([0, 2], [1, 2]), 0, "điểm nào cũng khoanh được trọn mảng: một vật có hai phần khác màu");
        assert_eq!(chia_chu_l([0, 0], [0, 0]), 0, "nửa kia mạng không nhận ra là gì: chưa đủ cớ để chia");
    }

    #[test]
    fn chi_hoi_ve_cho_can_dung() {
        let (a, b): (Khung, Khung) = ([60, 60, 100, 100], [240, 180, 300, 220]);
        let d = de(GIAY, &[(a, 3.0), (b, 3.0)]);
        let hoi = |biet: &[u8], can: &[u8]| {
            let mut o_da_xem = vec![];
            d.nhin(biet, can).khoanh(|o, _| {
                o_da_xem.push((o.x0 + o.canh / 2.0) as usize);
                Some([a, b].map(|k| khoanh(o, k, 0.9)).to_vec())
            });
            o_da_xem
        };
        // vật to hơn hỏi trước
        assert_eq!(hoi(&[], &[]), [270, 80]);
        assert_eq!(hoi(&mat(&[230, 170, 310, 230]), &[]), [80], "vật đã biết thì thôi");
        assert_eq!(hoi(&[], &mat(&[96, 96, 120, 120])), [80], "chỉ cần dính một góc vào vùng cần");
        assert_eq!(hoi(&[], &mat(&[120, 120, 200, 160])), [0usize; 0]);
    }

    #[test]
    fn vat_vat_qua_mep_giay() {
        // giấy hết ở x = 300, vật từ 240 tới 340
        let d = de([20, 20, 300, 280], &[([240, 100, 300, 160], 3.0)]);
        let n = d.nhin(&[], &[]);
        let (cut, tron): (Khung, Khung) = ([240, 100, 300, 160], [240, 100, 340, 160]);
        let ds = n.khoanh(|o, _| Some(vec![khoanh(o, cut, 0.95), khoanh(o, tron, 0.9)]));
        assert!(ds[0].t.tai(320.0, 130.0) > 0.0 && ds[0].cut < CUT, "phải chọn câu khoanh trọn vật, không cụt ở mép giấy");
        let tai = |loi: &[f32], x: usize| loi[130 / 2 * (W / 2) + x / 2];
        let (_, loi) = n.gop(&ds);
        assert_eq!([260, 320, 350].map(|x| tai(&loi, x)), [1.0, 1.0, -1.0]);
        // mạng chỉ khoanh được phần trên giấy: ngoài mép giấy coi như chưa rõ, chứ không phải là hết vật
        let ds = n.khoanh(|o, _| Some(vec![khoanh(o, cut, 0.95)]));
        assert!(ds[0].cut > CUT, "{}", ds[0].cut);
        let (_, loi) = n.gop(&ds);
        assert_eq!([260, 320, 350].map(|x| tai(&loi, x)), [1.0, 0.0, 0.0]);
    }
}
