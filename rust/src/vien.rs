//! Bản chỉ có viền: AI khoanh vật trên hai camera, không dựng khối 3D. Cảnh đứng yên thì khoanh cả tờ giấy một lần rồi giữ nguyên, có gì đổi mới khoanh lại.
#![allow(dead_code)]
mod cam;
mod khoanh;
mod mang;
mod nen;

use cam::Nguon;
use rayon::prelude::*;
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::io::{BufRead, BufReader, Write};
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tam_go::bam::{thu_nho, Bam};
use tam_go::anh::{danh_so, dao, no, to_da_giac, vien};
use tam_go::bang_chung::{gop, SoGiay, CON_NGO};
use tam_go::canh::Canh;
use tam_go::giay::{CamGiay, HaiCam, KetBam, LopSang, CAO, RONG};
use tam_go::hinh_hoc::{chieu, nghich_dao, TuThe, M3};
use tam_go::hoi::{hop_bao, CauHoi, OCat, TraLoi};
use tam_go::luoi::Luoi;
use tam_go::nhan_lai::{lech_mau, Dang, So, Thay};
use tam_go::mat_na::{bao_loi, dien_tich, giao_loi};
use tam_go::meo::{KhuMeo, Lop};
use tam_go::tach::AnhYuv;

static DUNG: AtomicBool = AtomicBool::new(false);
extern "C" fn bao_dung(_: i32) {
    DUNG.store(true, Ordering::SeqCst);
}

/// Cạnh ô dùng để xem cảnh có động không
const O: usize = 16;
/// Độ sáng của ô đổi khác chung quanh quá chừng này phần là có đổi
const DOI: f32 = 0.09;
/// Vết trên giấy nhỏ hơn chừng này (ô vuông) thì bỏ: mẩu vụn ở mép vật
const VUN: f64 = 0.4;
/// Đứng yên chừng này giây thì khoanh kỹ lại cho viền sắc
const YEN: f64 = 0.2;
/// Lúc có vật đang động thì mỗi lần chỉ hỏi chừng này lượt
const LUOT_NHANH: usize = 2;
/// Đang động mà viền mới nhỏ hơn viền cũ chừng này thì là tay đang che bớt vật: giữ hình cũ
const CHE: f64 = 0.85;
/// AI không thấy vật đã biết chừng này lần liền thì coi như nó đi rồi
const HUT: u32 = 4;
/// Hai lần tìm vật mới cách nhau ít nhất chừng này giây khi còn có thứ đang động
const NHIP_TIM: f64 = 0.3;

type Da = Vec<(f64, f64)>;

#[derive(Clone)]
struct Vat {
    /// Để nhận ra nó giữa hai luồng
    ma: u64,
    so: u32,
    /// Viền trên ảnh lúc này (đã dời theo bộ bám), và viền lúc AI khoanh
    v: Da,
    goc: Da,
    bam: Bam,
    tin: f32,
    /// Bao lồi của viền chiếu xuống mặt giấy, theo ô
    giay: Da,
    hut: u32,
    /// Thấy lần đầu lúc nào
    sinh: f64,
    /// Lúc khoanh chỉ khác giấy mờ mờ
    mo: bool,
    /// Màu trung bình trong lòng vật: Y, U, V
    mau: [f32; 3],
}

#[derive(Default)]
struct Mat {
    /// Không tìm ra tờ giấy lúc mở máy; khác `loi` là lỗi của camera, khung hình sau xoá đi
    loi_giay: Option<String>,
    /// Những chỗ đã đổi mà chưa tìm vật mới ở đó: chỗ nào yên thì tìm chỗ đó
    cho: Vec<bool>,
    /// Từng ô 16 pixel đổi lần cuối lúc nào
    dong_o: Vec<f64>,
    /// Ảnh nhỏ của khung mới nhất, cho bộ bám
    q: Arc<Vec<u8>>,
    /// Từ ảnh xuống mặt giấy
    hi: Option<M3>,
    /// Từ lúc chụp tới lúc viền đã dời theo khung đó (ms)
    tre_bam: f64,
    anh: Option<Arc<AnhYuv>>,
    stt: u64,
    fps: f64,
    loi: Option<String>,
    /// Đứng yên từ lúc nào; đang có gì khác với lần khoanh trước
    yen_tu: f64,
    khac: bool,
    o: Vec<f32>,
    /// Các ô lúc khoanh lần trước
    moc: Option<Vec<f32>>,
    vat: Vec<Vat>,
    ms: f64,
    lan: u32,
    /// Lúc chụp khung mới nhất
    luc: f64,
    /// Từ lúc chụp tới lúc có viền của khung đó (ms)
    tre: f64,
    /// Những ô đã đổi kể từ lần khoanh kỹ gần nhất
    ban: Vec<bool>,
}

/// Màu khác nhau quá chừng này thì không phải cùng một vật (tay người cách các vật khoảng 30, hai camera nhìn cùng vật lệch dưới 10)
const KHAC_MAU: f32 = 16.0;
/// V trên chừng này là màu da: lúc còn động thì chưa nhận là vật mới, đợi yên hẳn rồi xét
const MAU_DA: f32 = 142.0;

fn mau(a: &AnhYuv, v: &Da) -> [f32; 3] {
    let (mut t, mut n) = ([0f32; 3], 0.0);
    let (w, h) = (a.w / 4, a.h / 4);
    to_da_giac(&[v.iter().map(|p| (p.0 / 4.0, p.1 / 4.0)).collect()], w, h, 0, 0, |j, x0, x1| for x in x0..x1 {
        let k = 2 * j * (a.w / 2) + 2 * x;
        t[0] += a.y[4 * j * a.w + 4 * x] as f32;
        t[1] += a.uv[2 * k] as f32;
        t[2] += a.uv[2 * k + 1] as f32;
        n += 1.0;
    });
    t.map(|t| t / f32::max(n, 1.0))
}

impl Mat {
    /// Dời viền của các vật theo khung hình mới.
    fn bam_theo(&mut self, q: &[u8]) -> bool {
        let Some(hi) = self.hi else { return false };
        let mut doi = false;
        for v in &mut self.vat {
            if v.bam.theo(q) {
                v.dat(&hi);
                doi = true;
            }
        }
        doi
    }
}

impl Vat {
    fn moi(goc: Da, tin: f32, q: &[u8], a: &AnhYuv) -> Vat {
        static MA: AtomicU64 = AtomicU64::new(1);
        Vat { ma: MA.fetch_add(1, Ordering::Relaxed), so: 0, v: goc.clone(), bam: Bam::moi(&goc, q), mau: mau(a, &goc), goc, tin, giay: vec![], hut: 0, sinh: cam::bay_gio(), mo: false }
    }

    fn dat(&mut self, hi: &M3) {
        self.v = self.goc.iter().map(|p| self.bam.dat(*p)).collect();
        self.giay = bao_loi(&mut self.v.iter().map(|p| chieu(hi, p.0, p.1)).collect());
    }
}

struct Cam {
    g: CamGiay,
    m: Mutex<Mat>,
}

struct Chung {
    /// Nơi ghi vị trí tờ giấy tìm được gần nhất, để lần mở sau tìm từ đó
    ghi: PathBuf,
    cam: Vec<Cam>,
    ds: Mutex<Vec<Value>>,
    nho: Mutex<So>,
}

fn cac_o(a: &AnhYuv) -> Vec<f32> {
    let (bw, bh) = (a.w / O, a.h / O);
    (0..bw * bh).map(|k| {
        let (x, y) = (k % bw * O, k / bw * O);
        (0..O).step_by(2).flat_map(|j| (0..O).step_by(2).map(move |i| (i, j))).map(|(i, j)| a.y[(y + j) * a.w + x + i] as f32).sum::<f32>() / 64.0
    }).collect()
}

/// Những ô trên giấy đã đổi. So với chung quanh: bóng người lướt qua hay đèn đổi thì sáng tối đi đều cả vùng, vật mới đặt vào thì đổi gấp ở mép.
fn o_doi(a: &[f32], b: &[f32], trong: &[bool]) -> Vec<usize> {
    let (bw, bh) = (RONG / O, CAO / O);
    let t: Vec<f32> = a.iter().zip(b).map(|(a, b)| a / b.max(1.0)).collect();
    (0..bw * bh).filter(|&k| trong[k]).filter(|&k| {
        let (x, y) = (k % bw, k / bw);
        let mut q: Vec<f32> = (y.saturating_sub(3)..(y + 4).min(bh)).flat_map(|j| (x.saturating_sub(3)..(x + 4).min(bw)).map(move |i| j * bw + i)).filter(|&k| trong[k]).map(|k| t[k]).collect();
        let g = q.len() / 2;
        (t[k] - *q.select_nth_unstable_by(g, f32::total_cmp).1).abs() > DOI
    }).collect()
}

/// Những ô mà quanh nó đã yên đủ lâu.
fn yen_o(dong: &[f64], luc: f64) -> Vec<bool> {
    let (bw, bh) = (RONG / O, CAO / O);
    let mut r = vec![true; bw * bh];
    for q in (0..dong.len()).filter(|q| luc - dong[*q] < YEN) {
        let (x, y) = (q % bw, q / bw);
        (y.saturating_sub(2)..(y + 3).min(bh)).for_each(|j| r[j * bw + x.saturating_sub(2)..j * bw + (x + 3).min(bw)].fill(false));
    }
    r
}

fn so_o(a: &[f32], b: &[f32], trong: &[bool]) -> usize {
    o_doi(a, b, trong).len()
}

/// Những ô 16 pixel nằm trên lưới. hi: từ ảnh xuống mặt giấy.
fn tren_giay(hi: &M3, l: &Luoi) -> Vec<bool> {
    let (bw, bh) = (RONG / O, CAO / O);
    (0..bw * bh).map(|k| {
        let (x, y) = chieu(hi, (k % bw * O + O / 2) as f64, (k / bw * O + O / 2) as f64);
        (0.0..=l.cot as f64).contains(&x) && (0.0..=l.hang as f64).contains(&y)
    }).collect()
}

fn tep_vi_tri(c: &Chung, so: impl std::fmt::Display) -> PathBuf {
    c.ghi.join(format!("vien_giay_cam{so}.json"))
}

/// Tờ giấy đang ở đâu: tìm từ vị trí gần nhất trước, rồi mới từ lúc đo camera. Vật lớn che quá nửa giấy vẫn nhận, miễn là các mảng còn thấy khớp đúng chỗ.
fn tim_giay(c: &Chung, g: &CamGiay, a: &AnhYuv) -> KetBam {
    let l = LopSang::cua(a, 0, 0);
    let cu = std::fs::read_to_string(tep_vi_tri(c, &g.so)).ok().and_then(|t| serde_json::from_str::<Vec<f64>>(&t).ok()).filter(|v| v.len() == 12);
    let cu = cu.map(|v| TuThe { k: g.tt.k, r: std::array::from_fn(|i| v[i]), t: std::array::from_fn(|i| v[9 + i]) });
    let mut kq = KetBam::Truot;
    for t in cu.iter().chain([&g.tt]) {
        for lan in 0..2 {
            kq = if lan == 0 { g.bam(&l, t, |_, _| true) } else { g.tim(&l, t, |_, _| true) };
            if matches!(kq, KetBam::Duoc(b) if b.sai < 0.6 && b.khop >= 30) {
                return kq;
            }
        }
    }
    kq
}

fn nho_giay(c: &Chung, g: &CamGiay, t: &TuThe) {
    let v: Vec<f64> = t.r.iter().chain(&t.t).copied().collect();
    if let Err(e) = std::fs::write(tep_vi_tri(c, &g.so), json!(v).to_string()) {
        eprintln!("Không ghi được vị trí giấy: {e}");
    }
}

fn luong_cam(ch: &Chung, c: &Cam) {
    let mut n = cam::CamCsi::moi(c.g.so, 30);
    let khu = KhuMeo::moi(&c.g.k, &c.g.d, 0, 0, RONG, CAO).lap_mep();
    let (bw, bh) = (RONG / O, CAO / O);
    let mut hi = nghich_dao(&c.g.tt.h_tai(0.0));
    let mut trong = tren_giay(&hi, &c.g.go.luoi);
    while !DUNG.load(Ordering::Relaxed) {
        let r = (|| -> Result<(), String> {
            n.mo()?;
            let (mut ke, mut truoc, mut cu, mut bo) = (0.0, 0.0, Vec::<f32>::new(), 20);
            while !DUNG.load(Ordering::Relaxed) {
                let (mut a, mut luc) = (None, 0.0);
                n.lay(&mut |y: Lop, uv: Lop, l| {
                    luc = l;
                    if l >= ke {
                        let mut r = AnhYuv::default();
                        khu.ca(y, uv, &mut r);
                        a = Some(r);
                    }
                })?;
                let Some(a) = a else { continue };
                ke = luc + 1.0 / 30.0 - 0.01;
                if bo > 0 {
                    bo -= 1;
                    continue;
                }
                let o = cac_o(&a);
                let q = Arc::new(thu_nho(&a.y, a.w));
                let mut m = c.m.lock().unwrap();
                if let Some(h) = m.hi.filter(|h| *h != hi) {
                    hi = h;
                    trong = tren_giay(&hi, &c.g.go.luoi);
                }
                let doi = m.bam_theo(&q);
                let d = if cu.is_empty() { vec![] } else { o_doi(&o, &cu, &trong) };
                if cu.is_empty() || d.len() > 1 {
                    m.yen_tu = luc;
                    m.dong_o.resize(bw * bh, 0.0);
                    d.iter().for_each(|q| m.dong_o[*q] = luc);
                    cu = o.clone();
                }
                m.khac = m.moc.as_ref().map_or(true, |g| so_o(&o, g, &trong) > 1);
                if truoc > 0.0 {
                    m.fps += 0.1 * (1.0 / f64::max(luc - truoc, 1e-3) - m.fps);
                }
                truoc = luc;
                m.luc = luc;
                (m.anh, m.o, m.loi) = (Some(Arc::new(a)), o, None);
                m.stt += 1;
                m.q = q;
                if doi {
                    m.tre_bam = (cam::bay_gio() - luc) * 1000.0;
                    drop(m);
                    tinh_ds(ch);
                }
            }
            Ok(())
        })();
        n.dong();
        if let Err(e) = r {
            eprintln!("Cam {}: {e}", c.g.so);
            c.m.lock().unwrap().loi = Some(e);
            std::thread::sleep(Duration::from_secs(2));
        }
    }
}

/// Lưới chung của cả khung hình để so các khoanh với nhau: mỗi điểm chừng này pixel
const BUOC: usize = 4;

/// Một khoanh trên lưới chung, chỉ gồm mảnh liền có điểm đã hỏi.
struct Khoanh1 {
    /// Chỉ khác giấy mờ mờ: vật trong suốt, hoặc chỉ là bóng
    mo: bool,
    b: Vec<bool>,
    n: usize,
    t: TraLoi,
}

fn trung(a: &[bool], b: &[bool]) -> usize {
    a.iter().zip(b).filter(|t| *t.0 && *t.1).count()
}

/// Chỉ giữ mảnh liền có chứa điểm đã hỏi.
fn manh(t: &TraLoi, (x, y): (f64, f64)) -> Option<(Vec<bool>, usize)> {
    let n = t.canh;
    let (i, j) = (((x - t.o.x0) / t.o.canh * n as f64) as usize, ((y - t.o.y0) / t.o.canh * n as f64) as usize);
    let (nh, vg) = danh_so(&t.m.iter().map(|v| (*v > 0.0) as u8).collect::<Vec<_>>(), n, n, false);
    let s = *nh.get(j * n + i)?;
    (s > 0).then(|| (nh.iter().map(|v| *v == s).collect(), vg[s as usize - 1].n))
}

/// giu: viền của những vật không đổi, khỏi hỏi. xet: chỗ này của ảnh có cần xem lại không.
/// nhanh: vật đang động, chỉ hỏi vài lượt và không nhìn gần lại.
fn khoanh_het(k: &Mutex<khoanh::Khoanh>, a: &AnhYuv, c: &Canh, san: &[Da], can: &[bool], nhanh: bool, thoi: impl Fn() -> bool) -> Result<Option<(Vec<(Da, f32, bool)>, Vec<(f64, f64)>)>, String> {
    let bw = RONG / O;
    let xet = |x: f64, y: f64| can[(y as usize / O).min(CAO / O - 1) * bw + (x as usize / O).min(bw - 1)];
    let t_dau = cam::bay_gio();
    let (w, h) = (a.w as f64, a.h as f64);
    // chỉ nhìn quanh chỗ vừa đổi cho rõ và khỏi hỏi thừa; vật còn bị cắt thì nới ô ra. Phải xem gần hết ảnh thì chia hai ô trái, phải
    let v = can.iter().enumerate().filter(|t| *t.1).fold([f64::MAX, f64::MAX, 0.0, 0.0], |m: [f64; 4], (q, _)| {
        let (x, y) = ((q % bw * O) as f64, (q / bw * O) as f64);
        [m[0].min(x), m[1].min(y), m[2].max(x + O as f64), m[3].max(y + O as f64)]
    });
    let canh = (1.25 * (v[2] - v[0]).max(v[3] - v[1])).max(448.0);
    let o_vuong = |canh: f64| {
        let dat = |a: f64, b: f64, dai: f64| if canh >= dai { (dai - canh) / 2.0 } else { ((a + b - canh) / 2.0).clamp(0.0, dai - canh) };
        OCat { x0: dat(v[0], v[2], w), y0: dat(v[1], v[3], h), canh }
    };
    let ca = OCat { x0: 0.0, y0: (h - w) / 2.0, canh: w };
    let o_nhin = if canh < 1000.0 { vec![o_vuong(canh), o_vuong((1.7 * canh).min(w)), ca] } else if nhanh { vec![ca] } else { vec![OCat { x0: 0.0, y0: 0.0, canh: h }, OCat { x0: w - h, y0: 0.0, canh: h }, ca] };
    let kh = &c.chuan.khung;
    // lúc vội thì chỉ xét kỹ quanh chỗ cần tìm, còn lại coi như giấy trống
    let them: Vec<f32> = if nhanh {
        let bh = CAO / O;
        let mut g = vec![-8f32; bw * bh];
        for q in (0..bw * bh).filter(|q| can[*q]) {
            let (x, y) = (q % bw, q / bw);
            (y.saturating_sub(4)..(y + 5).min(bh)).for_each(|j| g[j * bw + x.saturating_sub(4)..j * bw + (x + 5).min(bw)].fill(0.0));
        }
        (kh.y0..kh.y1).flat_map(|y| (kh.x0..kh.x1).map(move |x| (x, y))).map(|(x, y)| g[(2 * y / O).min(bh - 1) * bw + (2 * x / O).min(bw - 1)]).collect()
    } else {
        vec![]
    };
    let mut giu_may = k.lock().unwrap();
    let may: &mut khoanh::Khoanh = &mut giu_may;
    let (nhin, diem) = rayon::join(|| may.hoi(a, &o_nhin[0], &[]), || gop(&SoGiay::moi(a, &c.chuan), &them));
    nhin?;
    let mut giu_may = Some(giu_may);
    let (kw, kh_) = (kh.x1 - kh.x0, kh.y1 - kh.y0);
    let tai = |x: f64, y: f64| -> Option<f32> {
        let (i, j) = ((x / 2.0) as isize - kh.x0 as isize, (y / 2.0) as isize - kh.y0 as isize);
        (i >= 0 && j >= 0 && (i as usize) < kw && (j as usize) < kh_).then(|| (j as usize * kw + i as usize, ((y / 2.0) as usize * (a.w / 2) + (x / 2.0) as usize))).filter(|t| c.chuan.vung[t.1] > 0).map(|t| diem[t.0])
    };
    // chỗ khác giấy nhất hỏi trước, rồi rải thưa khắp lưới cho khỏi sót
    let mut hoi: Vec<(f32, f64, f64)> = vec![];
    for y in 0..c.luoi.hang {
        for x in 0..c.luoi.cot {
            let mut tot: Option<(f32, f64, f64)> = None;
            for (p, q) in [(0.25, 0.25), (0.75, 0.25), (0.5, 0.5), (0.25, 0.75), (0.75, 0.75)] {
                let (u, v) = chieu(&c.luoi.h, x as f64 + p, y as f64 + q);
                if let Some(d) = tai(u, v).filter(|_| xet(u, v)).filter(|d| *d > CON_NGO && tot.map_or(true, |t| *d > t.0)) {
                    tot = Some((d, u, v));
                }
            }
            // khác giấy rõ thì hỏi so le từng ô, khác mờ mờ (bóng đổ, vật trong suốt) thì hỏi thưa hơn
            hoi.extend(tot.filter(|t| if t.0 > 0.5 { (x + y) % 2 == 0 } else { x % 2 == 0 && y % 2 == 0 }));
        }
    }
    hoi.sort_by(|a, b| b.0.total_cmp(&a.0));
    hoi.extend((0..c.luoi.hang).flat_map(|y| (0..c.luoi.cot).map(move |x| (x, y))).filter(|t| t.0 % 3 == 1 && t.1 % 3 == 1).map(|(x, y)| chieu(&c.luoi.h, x as f64 + 0.5, y as f64 + 0.5)).filter(|p| tai(p.0, p.1).is_some() && xet(p.0, p.1)).map(|(u, v)| (-9.0, u, v)));
    let (lw, lh) = (a.w / BUOC, a.h / BUOC);
    let hi = nghich_dao(&c.luoi.h);
    let luoi = (c.luoi.cot as f64, c.luoi.hang as f64);
    let mut ds: Vec<Khoanh1> = vec![];
    let mut nen: Vec<Khoanh1> = vec![];
    let mut co_san = vec![false; lw * lh];
    for v in san {
        let v: Da = v.iter().map(|p| (p.0 / BUOC as f64, p.1 / BUOC as f64)).collect();
        to_da_giac(&[v], lw, lh, 0, 0, |j, a, b| co_san[j * lw + a..j * lw + b].fill(true));
    }
    hoi.retain(|p| !co_san[(p.2 as usize / BUOC).min(lh - 1) * lw + (p.1 as usize / BUOC).min(lw - 1)]);
    let (mut t_hoi, mut so_luot) = (0.0, 0usize);
    let t_so = cam::bay_gio();
    for (io, o) in o_nhin.iter().enumerate() {
        let trong_o = |p: &(f32, f64, f64)| p.1 >= o.x0 && p.1 < o.x0 + o.canh && p.2 >= o.y0 && p.2 < o.y0 + o.canh;
        let mut con: Vec<_> = hoi.iter().copied().filter(trong_o).collect();
        // chỗ đã nằm trong một khoanh chắc chắn thì khỏi hỏi nữa
        let bo = |con: &mut Vec<(f32, f64, f64)>, ds: &[Khoanh1]| con.retain(|p| !ds.iter().any(|d| d.t.tin > 0.9 && d.b[(p.2 as usize / BUOC).min(lh - 1) * lw + (p.1 as usize / BUOC).min(lw - 1)]));
        bo(&mut con, &ds);
        con.retain(|p| p.0 > -5.0 || !nen.iter().any(|d| d.b[(p.2 as usize / BUOC).min(lh - 1) * lw + (p.1 as usize / BUOC).min(lw - 1)]));
        let mut dau = io > 0;
        // giữ GPU trọn một ô nhìn: camera kia mà chen vào thì phải nhìn lại từ đầu
        if con.is_empty() || nhanh && so_luot >= LUOT_NHANH {
            giu_may = None;
            continue;
        }
        let mut k = giu_may.take().unwrap_or_else(|| k.lock().unwrap());
        while !con.is_empty() && !(nhanh && so_luot >= LUOT_NHANH) {
            if !nhanh && thoi() {
                return Ok(None);
            }
            // lúc vội thì lấy bốn điểm rải xa nhau cho trúng nhiều vật
            let so_cau = con.len().min(k.cau);
            let lay: Vec<_> = if nhanh {
                let mut l = vec![con.remove(0)];
                while l.len() < so_cau {
                    let xa = |p: &(f32, f64, f64)| l.iter().map(|q| (p.1 - q.1).hypot(p.2 - q.2)).fold(f64::MAX, f64::min) * if p.0 > 0.0 { 2.0 } else { 1.0 };
                    let i = (0..con.len()).max_by(|&i, &j| xa(&con[i]).total_cmp(&xa(&con[j]))).unwrap();
                    l.push(con.remove(i));
                }
                l
            } else {
                con.drain(..so_cau).collect()
            };
            let cau: Vec<CauHoi> = lay.iter().map(|p| vec![(p.1, p.2, 1)]).collect();
            let t0 = cam::bay_gio();
            let r = if dau { k.hoi(a, o, &cau)? } else { k.hoi_them(o, &cau)? };
            dau = false;
            t_hoi += cam::bay_gio() - t0;
            so_luot += 1;
            let cut: Vec<AtomicBool> = lay.iter().map(|_| AtomicBool::new(false)).collect();
            let moi: Vec<(bool, Khoanh1)> = r.into_par_iter().enumerate().filter(|t| t.1.tin > 0.7).filter_map(|(i, t)| {
                let p = lay[i / 4];
                let (m, _) = manh(&t, (p.1, p.2))?;
                // khoanh chắc thì nới hay siết ngưỡng cũng ra gần như vậy
                let (chat, long) = t.m.iter().zip(&m).fold((0, 0), |s, (v, b)| (s.0 + (*b && *v > 1.0) as usize, s.1 + (*b || *v > -1.0 && *v <= 0.0) as usize));
                let n = t.canh;
                // bị cắt ngang ở mép ô mà khung hình thì còn: để ô khác thấy trọn vật lo
                let cot = |x: usize| (0..n).filter(|j| m[j * n + x]).count();
                let hang = |y: usize| (0..n).filter(|i| m[y * n + i]).count();
                if o.x0 > 1.0 && cot(0) > 1 || o.x0 + o.canh < w - 1.0 && cot(n - 1) > 1 || o.y0 > 1.0 && hang(0) > 1 || o.y0 + o.canh < h - 1.0 && hang(n - 1) > 1 {
                    cut[i / 4].store(true, Ordering::Relaxed);
                    return None;
                }
                let b: Vec<bool> = (0..lw * lh).map(|q| {
                    let (x, y) = (((q % lw) as f64 + 0.5) * BUOC as f64, ((q / lw) as f64 + 0.5) * BUOC as f64);
                    let (i, j) = ((x - o.x0) / o.canh * n as f64, (y - o.y0) / o.canh * n as f64);
                    i >= 0.0 && j >= 0.0 && (i as usize) < n && (j as usize) < n && m[j as usize * n + i as usize]
                }).collect();
                let (mut to, mut tren, mut khac, mut dam) = (0usize, 0usize, 0usize, 0usize);
                for q in (0..lw * lh).filter(|q| b[*q]) {
                    to += 1;
                    if let Some(d) = tai(((q % lw) as f64 + 0.5) * BUOC as f64, ((q / lw) as f64 + 0.5) * BUOC as f64) {
                        tren += 1;
                        khac += (d > CON_NGO) as usize;
                        dam += (d > 0.5) as usize;
                    }
                }
                // mẩu nhỏ mà chỉ khác giấy mờ mờ: ô lưới nằm trong bóng đổ
                if to < 600 && dam * 10 < tren * 3 {
                    return None;
                }
                // vật đứng trên lưới khi phần thấp nhất của nó trên ảnh (chân vật) nằm trên lưới. Thân vật cao có ló ra ngoài giấy thì vẫn giữ
                let day: Vec<usize> = (0..lw * lh).rev().filter(|q| b[*q]).take((to / 8).max(6)).collect();
                let chan = day.iter().filter(|q| {
                    let (x, y) = chieu(&hi, ((*q % lw) as f64 + 0.5) * BUOC as f64, ((*q / lw) as f64 + 0.5) * BUOC as f64);
                    (0.0..=luoi.0).contains(&x) && (0.0..=luoi.1).contains(&y)
                }).count() * 2 > day.len();
                // phần nằm trên giấy phải khác giấy trống, không thì đó là tờ giấy hay ô lưới
                let la_nen = tren * 10 > to && (khac as f64) < 0.7 * tren as f64 || to * 5 > lw * lh;
                // tay thò vào từ ngoài: chạm mép ảnh mà phần lớn nằm ngoài giấy
                let mep = (0..lw * lh).any(|q| b[q] && (q % lw < 2 || q % lw + 2 >= lw || q / lw < 2 || q / lw + 2 >= lh));
                if (mep || nhanh) && !la_nen && tren * 10 < to * 7 {
                    return None;
                }
                if to < 20 || la_nen && (t.tin < 0.85 || to * 50 < lw * lh) || !la_nen && (!chan || (chat as f64) < 0.4 * long as f64) {
                    return None;
                }
                Some((la_nen, Khoanh1 { mo: dam * 10 < tren * 3, b, n: to, t: TraLoi { m: t.m.iter().zip(&m).map(|(v, b)| if *b { *v } else { -v.abs().max(0.1) }).collect(), ..t } }))
            }).collect();
            // hỏi rồi thì ô nhìn sau khỏi hỏi lại, trừ khi vật bị cắt ở mép ô này
            hoi.retain(|p| !lay.iter().zip(&cut).any(|(l, c)| l == p && !c.load(Ordering::Relaxed)));
            for (la_nen, k) in moi {
                if la_nen { nen.push(k) } else { ds.push(k) }
            }
            bo(&mut con, &ds);
            // chỗ đã biết là giấy trống hay mặt bàn thì khỏi hỏi lại
            con.retain(|p| p.0 > -5.0 || !nen.iter().any(|d| d.b[(p.2 as usize / BUOC).min(lh - 1) * lw + (p.1 as usize / BUOC).min(lw - 1)]));
        }
    }
    // chỗ rõ là có vật mà chưa kịp hỏi tới: để lượt sau
    let sot: Vec<(f64, f64)> = hoi.iter().filter(|p| p.0 > 0.5 && !ds.iter().any(|d| d.b[(p.2 as usize / BUOC).min(lh - 1) * lw + (p.1 as usize / BUOC).min(lw - 1)])).map(|p| (p.1, p.2)).collect();
    // khoanh trọn vật được ưu tiên hơn khoanh một phần; trùng nhau thì giữ một
    ds.sort_by(|a, b| (b.n as f32 * b.t.tin.powi(4)).total_cmp(&(a.n as f32 * a.t.tin.powi(4))));
    let mut giu: Vec<Khoanh1> = vec![];
    for d in ds {
        if (trung(&co_san, &d.b) as f64) < 0.3 * d.n as f64 && giu.iter().all(|g| (trung(&g.b, &d.b) as f64) < 0.3 * d.n.min(g.n) as f64) {
            giu.push(d);
        }
    }
    let mut ra = vec![];
    for g in giu {
        if !nhanh && thoi() {
            return Ok(None);
        }
        // nhìn gần lại từng vật cho viền sắc
        let (sach, mo) = (g.t, g.mo);
        let h = hop_bao(&sach);
        let cg = (1.5 * (h[2] - h[0]).max(h[3] - h[1])).max(192.0);
        let og = OCat { x0: (h[0] + h[2] - cg) / 2.0, y0: (h[1] + h[3] - cg) / 2.0, canh: cg };
        let hop: CauHoi = vec![(h[0], h[1], 2), (h[2], h[3], 3)];
        let cu = |t: &TraLoi| {
            let n = 96;
            let (mut c, mut hop) = (0, 0);
            for q in 0..n * n {
                let (x, y) = (og.x0 + ((q % n) as f64 + 0.5) * cg / n as f64, og.y0 + ((q / n) as f64 + 0.5) * cg / n as f64);
                let (p, q) = (t.tai(x, y) > 0.0, sach.tai(x, y) > 0.0);
                c += (p && q) as usize;
                hop += (p || q) as usize;
            }
            c as f64 / hop.max(1) as f64
        };
        // ô nhìn vừa rồi đã đủ gần, hay đang vội, thì khỏi nhìn lại
        let gan = if nhanh || cg > 0.55 * sach.o.canh { vec![] } else { k.lock().unwrap().hoi(a, &og, &[hop])? }.into_iter().map(|t| (cu(&t), t)).max_by(|a, b| (a.0 + 0.2 * a.1.tin as f64).total_cmp(&(b.0 + 0.2 * b.1.tin as f64)));
        let (t, tin) = match gan {
            Some((c, t)) if c > 0.7 => { let s = t.tin; (t, s) }
            _ => { let s = sach.tin; (sach, s) }
        };
        ra.extend(lay_vien(&t, &og, a.w, a.h).map(|v| (v, tin, mo)));
    }
    println!("  {}: so giấy {:.0} ms, {so_luot} lượt hỏi {:.0} ms, tất cả {:.0} ms", if nhanh { "nhanh" } else { "kỹ" }, (t_so - t_dau) * 1e3, t_hoi * 1e3, (cam::bay_gio() - t_dau) * 1e3);
    Ok(Some((ra, sot)))
}

/// Đường viền của mảnh lớn nhất trong mặt nạ, xét trong ô `og` của ảnh w x h.
fn lay_vien(t: &TraLoi, og: &OCat, w: usize, h: usize) -> Option<Da> {
    let (x0, y0) = (og.x0.max(0.0) as usize / 2 * 2, og.y0.max(0.0) as usize / 2 * 2);
    let (bw, bh) = (((og.x0 + og.canh).min(w as f64) as usize).saturating_sub(x0) / 2, ((og.y0 + og.canh).min(h as f64) as usize).saturating_sub(y0) / 2);
    let m: Vec<u8> = (0..bw * bh).map(|q| (t.tai((x0 + 2 * (q % bw)) as f64, (y0 + 2 * (q / bw)) as f64) > 0.0) as u8).collect();
    vien_lon(&m, bw, bh, x0, y0)
}

/// Đường viền của mảnh lớn nhất trong mặt nạ m (mỗi điểm 2 pixel), góc trên trái ở (x0, y0) của ảnh.
fn vien_lon(m: &[u8], bw: usize, bh: usize, x0: usize, y0: usize) -> Option<Da> {
    let (nh, vg) = danh_so(m, bw, bh, true);
    let s = vg.iter().enumerate().max_by_key(|v| v.1.n)?.0 as u32 + 1;
    let d = nh.iter().position(|v| *v == s)?;
    let v = vien(|x, y| x >= 0 && y >= 0 && (x as usize) < bw && (y as usize) < bh && nh[y as usize * bw + x as usize] == s, (d % bw) as i32, (d / bw) as i32);
    let p: Da = v.iter().map(|p| ((x0 as i32 + 2 * p.0) as f64, (y0 as i32 + 2 * p.1) as f64)).collect();
    // làm mượt răng cưa
    let n = p.len();
    (n >= 12).then(|| (0..n).step_by(2).map(|i| (0..5).fold((0.0, 0.0), |s, j| (s.0 + p[(i + j + n - 2) % n].0 / 5.0, s.1 + p[(i + j + n - 2) % n].1 / 5.0))).collect())
}

/// Phần thấp nhất của vật trên ảnh (chân vật) có nằm trên lưới không.
fn dung_tren_luoi(v: &Da, hi: &M3, luoi: (f64, f64)) -> bool {
    let mut h: Vec<(usize, usize, usize)> = vec![];
    to_da_giac(&[v.iter().map(|p| (p.0 / 4.0, p.1 / 4.0)).collect()], RONG / 4, CAO / 4, 0, 0, |j, a, b| h.push((j, a, b)));
    h.sort_by(|a, b| b.0.cmp(&a.0));
    let can = (h.iter().map(|t| t.2 - t.1).sum::<usize>() / 8).max(6);
    let (mut n, mut tren) = (0, 0);
    for (x, j) in h.iter().flat_map(|t| (t.1..t.2).map(|x| (x, t.0))).take(can) {
        let (x, y) = chieu(hi, x as f64 * 4.0 + 2.0, j as f64 * 4.0 + 2.0);
        n += 1;
        tren += ((0.0..=luoi.0).contains(&x) && (0.0..=luoi.1).contains(&y)) as usize;
    }
    tren * 2 > n
}

/// Diện tích chung, diện tích a, diện tích b (đếm theo ô 4 pixel).
fn chong(a: &Da, b: &Da) -> (f64, f64, f64) {
    let (w, h) = (RONG / 4, CAO / 4);
    let mut m = vec![0u8; w * h];
    for (v, bit) in [(a, 1u8), (b, 2)] {
        to_da_giac(&[v.iter().map(|p| (p.0 / 4.0, p.1 / 4.0)).collect()], w, h, 0, 0, |j, x, y| m[j * w + x..j * w + y].iter_mut().for_each(|m| *m |= bit));
    }
    let dem = |f: fn(u8) -> bool| m.iter().filter(|m| f(**m)).count() as f64;
    (dem(|m| m == 3), dem(|m| m & 1 > 0), dem(|m| m & 2 > 0))
}

/// Gộp hai viền nằm sát nhau thành một, lấp khe hẹp ở giữa.
fn gop_vien(a: &Da, b: &Da) -> Option<Da> {
    let (w, h) = (RONG / 2, CAO / 2);
    let mut m = vec![0u8; w * h];
    for v in [a, b] {
        to_da_giac(&[v.iter().map(|p| (p.0 / 2.0, p.1 / 2.0)).collect()], w, h, 0, 0, |j, x, y| m[j * w + x..j * w + y].fill(1));
    }
    let kin = dao(&no(&dao(&no(&m, w, h, 6, 6)), w, h, 6, 6));
    m.iter_mut().zip(&kin).for_each(|(m, k)| *m |= k);
    vien_lon(&m, w, h, 0, 0)
}

/// Camera này tách một vật làm hai, camera kia thấy liền một khối: nhập mẩu vào vật. Trả về mã của những mẩu đã nhập.
/// co: viền nào có viền tương ứng ở camera kia. Mẩu trông giống một vật đã biết thì để yên: đó là vật nhỏ đứng sát vật lớn mà camera kia bị che.
/// Chỗ camera kia không nhìn tới (khuat) thì không có gì đối chiếu: chỉ nhập khi dính nhau hơn một phần ba đường viền.
fn nhap_mau(v: &mut [Vat], co: &[bool], quen: impl Fn(Dang) -> bool, khuat: impl Fn(&Vat) -> bool, a: &AnhYuv, q: &[u8], hi: &M3) -> Vec<u64> {
    let mut xong = vec![];
    for i in (0..v.len()).filter(|i| !co[*i]) {
        if dang(&v[i]).is_some_and(&quen) {
            continue;
        }
        let to = |v: &Vat| dien_tich(&v.v).abs();
        let Some(k) = (0..v.len()).filter(|k| *k != i && (co[*k] || khuat(&v[*k])) && !xong.contains(&v[*k].ma) && to(&v[i]) < 0.5 * to(&v[*k])).max_by_key(|k| ke_nhau(&v[i].v, &v[*k].v)) else { continue };
        if ke_nhau(&v[i].v, &v[k].v) * if co[k] { 8 } else { 6 } < v[i].v.len() {
            continue;
        }
        // mẩu mờ: dải giấy trống hay bóng đổ sát vật, bỏ chứ không nhập
        if v[i].mo {
            xong.push(v[i].ma);
            continue;
        }
        let Some(g) = gop_vien(&v[i].v, &v[k].v) else { continue };
        let cu = &v[k];
        let mut n = Vat::moi(g, cu.tin, q, a);
        (n.so, n.ma, n.sinh) = (cu.so, cu.ma, cu.sinh);
        n.dat(hi);
        xong.push(v[i].ma);
        v[k] = n;
    }
    xong
}

/// Bao nhiêu điểm của viền a (đếm cách một điểm) cách viền b không quá 12 pixel.
fn ke_nhau(a: &Da, b: &Da) -> usize {
    a.iter().step_by(2).filter(|p| b.iter().any(|q| (p.0 - q.0).powi(2) + (p.1 - q.1).powi(2) < 144.0)).count()
}

/// Mẩu a nằm sát cạnh vật b: ít nhất một phần mười hai đường viền của a cách b không quá 12 pixel.
fn dinh_lien(a: &Da, b: &Da) -> bool {
    let (ka, kb) = (khung(a), khung(b));
    if ka[0] > kb[2] + 12.0 || kb[0] > ka[2] + 12.0 || ka[1] > kb[3] + 12.0 || kb[1] > ka[3] + 12.0 {
        return false;
    }
    ke_nhau(a, b) * 24 > a.len()
}

fn khung(v: &Da) -> [f64; 4] {
    v.iter().fold([f64::MAX, f64::MAX, f64::MIN, f64::MIN], |m, p| [m[0].min(p.0), m[1].min(p.1), m[2].max(p.0), m[3].max(p.1)])
}

/// Hỏi AI về những vật đã biết: mỗi vật một câu, gồm hộp bao và một điểm trong lòng nó. Không thấy thì None.
fn hoi_biet(k: &Mutex<khoanh::Khoanh>, a: &AnhYuv, ds: &[&Vat]) -> Result<Vec<Option<(Da, f32)>>, String> {
    let (t0, w, h) = (cam::bay_gio(), a.w as f64, a.h as f64);
    let hop: Vec<[f64; 4]> = ds.iter().map(|v| khung(&v.v)).collect();
    let b = hop.iter().fold([f64::MAX, f64::MAX, f64::MIN, f64::MIN], |m, b| [m[0].min(b[0]), m[1].min(b[1]), m[2].max(b[2]), m[3].max(b[3])]);
    let canh = (1.3 * (b[2] - b[0]).max(b[3] - b[1])).clamp(448.0, w);
    let dat = |a: f64, b: f64, dai: f64| if canh >= dai { (dai - canh) / 2.0 } else { ((a + b - canh) / 2.0).clamp(0.0, dai - canh) };
    let o = OCat { x0: dat(b[0], b[2], w), y0: dat(b[1], b[3], h), canh };
    let cau: Vec<CauHoi> = ds.iter().zip(&hop).map(|(v, b)| {
        // điểm nằm sâu nhất trong lòng vật
        let mut tot = (0.0, 0.0, 0.0);
        to_da_giac(&[v.v.iter().map(|p| (p.0 / 8.0, p.1 / 8.0)).collect()], a.w / 8, a.h / 8, 0, 0, |j, x0, x1| for i in x0..x1 {
            let (x, y) = (i as f64 * 8.0 + 4.0, j as f64 * 8.0 + 4.0);
            let r = v.v.iter().step_by(3).map(|p| (p.0 - x).powi(2) + (p.1 - y).powi(2)).fold(f64::MAX, f64::min);
            if r > tot.0 {
                tot = (r, x, y);
            }
        });
        let le = 4.0 + 0.03 * (b[2] - b[0]).max(b[3] - b[1]);
        vec![(tot.1, tot.2, 1), (b[0] - le, b[1] - le, 2), (b[2] + le, b[3] + le, 3)]
    }).collect();
    let r = k.lock().unwrap().hoi(a, &o, &cau)?;
    let t1 = cam::bay_gio();
    let ra: Vec<_> = ds.par_iter().zip(&hop).enumerate().map(|(i, (v, b))| {
        // chọn câu trả lời giống hình vật lúc trước nhất
        let (cw, ch) = (((b[2] - b[0]) / 40.0).max(1.0), ((b[3] - b[1]) / 40.0).max(1.0));
        let (nx, ny) = (56usize, 56usize);
        let mut cu = vec![false; nx * ny];
        to_da_giac(&[v.v.iter().map(|p| ((p.0 - b[0]) / cw + 8.0, (p.1 - b[1]) / ch + 8.0)).collect()], nx, ny, 0, 0, |j, x, y| cu[j * nx + x..j * nx + y].fill(true));
        let (g, t) = r[4 * i..4 * i + 4].iter().map(|t| {
            let (mut c, mut hop) = (0, 0);
            for (q, cu) in cu.iter().enumerate() {
                let m = t.tai(b[0] + ((q % nx) as f64 - 7.5) * cw, b[1] + ((q / nx) as f64 - 7.5) * ch) > 0.0;
                c += (m && *cu) as usize;
                hop += (m || *cu) as usize;
            }
            (c as f32 / hop.max(1) as f32, t)
        }).max_by(|a, b| (a.0 + 0.3 * a.1.tin).total_cmp(&(b.0 + 0.3 * b.1.tin)))?;
        if g < 0.6 || t.tin < 0.6 {
            return None;
        }
        let le = 0.15 * (b[2] - b[0]).max(b[3] - b[1]) + 16.0;
        let og = OCat { x0: (b[0] + b[2]) / 2.0 - (b[2] - b[0]).max(b[3] - b[1]) / 2.0 - le, y0: (b[1] + b[3]) / 2.0 - (b[2] - b[0]).max(b[3] - b[1]) / 2.0 - le, canh: (b[2] - b[0]).max(b[3] - b[1]) + 2.0 * le };
        // màu khác hẳn: đó là ngón tay đang che
        lay_vien(t, &og, a.w, a.h).filter(|n| lech_mau(&mau(a, n), &v.mau) < KHAC_MAU).map(|v| (v, t.tin))
    }).collect();
    println!("  biết: {} vật, AI cả chờ {:.0} ms, viền {:.0} ms", ds.len(), (t1 - t0) * 1e3, (cam::bay_gio() - t1) * 1e3);
    Ok(ra)
}

/// Hình chữ nhật nhỏ nhất bao một đa giác lồi: tâm, dài, rộng, góc (độ).
fn hop_nho(p: &Da) -> Option<[f64; 5]> {
    (0..p.len()).filter_map(|i| {
        let (a, b) = (p[i], p[(i + 1) % p.len()]);
        let l = (b.0 - a.0).hypot(b.1 - a.1);
        if l < 1e-6 {
            return None;
        }
        let (c, s) = ((b.0 - a.0) / l, (b.1 - a.1) / l);
        let m = p.iter().fold([f64::MAX, f64::MIN, f64::MAX, f64::MIN], |m, q| {
            let (u, v) = (q.0 * c + q.1 * s, q.1 * c - q.0 * s);
            [m[0].min(u), m[1].max(u), m[2].min(v), m[3].max(v)]
        });
        let (u, v, d, r) = ((m[0] + m[1]) / 2.0, (m[2] + m[3]) / 2.0, m[1] - m[0], m[3] - m[2]);
        let g = s.atan2(c).to_degrees() + if d < r { 90.0 } else { 0.0 };
        Some([u * c - v * s, u * s + v * c, d.max(r), d.min(r), (g + 360.0) % 180.0])
    }).min_by(|a, b| (a[2] * a[3]).total_cmp(&(b[2] * b[3])))
}

/// Ghép viền của hai camera: cùng một vật thì vết chiếu xuống giấy phải chồng lên nhau ở chỗ nó đứng.
/// Dáng của vật nhìn từ camera này.
fn dang(v: &Vat) -> Option<Dang> {
    hop_nho(&v.giay).map(|h| Dang { dai: h[2], rong: h[3], mau: v.mau })
}

fn ghep(c: &Chung) {
    let mut nho = c.nho.lock().unwrap();
    let gio = cam::bay_gio();
    let mut m: Vec<_> = c.cam.iter().map(|c| c.m.lock().unwrap()).collect();
    let hs: Vec<M3> = m.iter().zip(&c.cam).map(|(m, c)| m.hi.map_or(c.g.tt.h_tai(0.0), |h| nghich_dao(&h))).collect();
    // hai camera đều yên và đã khoanh kỹ xong
    let yen = m.iter().all(|m| m.moc.is_some() && !m.khac && gio - m.yen_tu > YEN && !m.ban.iter().chain(&m.cho).any(|b| *b));
    let nen: Vec<_> = m.iter().map(|m| (m.anh.clone(), m.q.clone(), m.hi)).collect();
    let (a, b) = m.split_at_mut(1);
    let (a, mut b) = (&mut a[0].vat, b.first_mut());
    let mut cap = vec![];
    if let Some(b) = &b {
        for (i, p) in a.iter().enumerate() {
            for (j, q) in b.vat.iter().enumerate() {
                let g = giao_loi(&p.giay, &q.giay);
                let s = if g.len() > 2 { dien_tich(&g).abs() } else { 0.0 };
                let t = s / (dien_tich(&p.giay) * dien_tich(&q.giay)).abs().sqrt().max(1e-6);
                if t > 0.2 {
                    cap.push((t, i, j, g));
                }
            }
        }
    }
    cap.sort_by(|a, b| b.0.total_cmp(&a.0));
    let (mut da, mut db) = (vec![false; a.len()], vec![false; b.as_ref().map_or(0, |b| b.vat.len())]);
    let mut nhom: Vec<(Option<usize>, Option<usize>, Da)> = vec![];
    for (_, i, j, g) in cap {
        if !da[i] && !db[j] {
            (da[i], db[j]) = (true, true);
            nhom.push((Some(i), Some(j), g));
        }
    }
    // cả chỗ vật đứng nằm gọn trong ảnh của camera kia
    let thay = |v: &Vat, kia: &M3| v.giay.iter().all(|p| {
        let (x, y) = chieu(kia, p.0, p.1);
        x > 10.0 && y > 10.0 && x < RONG as f64 - 10.0 && y < CAO as f64 - 10.0
    });
    let mut nhap: Vec<u64> = vec![];
    if let Some(b) = b.as_mut().filter(|_| yen) {
        for (thu, v, co) in [(0, &mut *a, &mut da), (1, &mut b.vat, &mut db)] {
            if let (Some(anh), q, Some(hi)) = &nen[thu] {
                let x = nhap_mau(v, co, |d| nho.quen(thu, d), |v| !thay(v, &hs[1 - thu]), anh, q, hi);
                (0..v.len()).filter(|i| x.contains(&v[*i].ma)).for_each(|i| co[i] = true);
                nhap.extend(x);
            }
        }
        if !nhap.is_empty() {
            println!("  nhập hay bỏ {} mẩu sát vật khác", nhap.len());
            for (i, j, g) in &mut nhom {
                if let (Some(i), Some(j)) = (*i, *j) {
                    *g = giao_loi(&a[i].giay, &b.vat[j].giay);
                }
            }
        }
    }
    // chỉ một camera thấy, mà chỗ đó camera kia nhìn rõ: mẩu nhỏ thì là bóng đổ hay ô lưới khoanh nhầm
    let that = |v: &Vat, kia: &M3| {
        v.so > 0 || !thay(v, kia) || dien_tich(&v.giay).abs() > 5.0 && v.tin > 0.8
    };
    if let Some(b) = b.as_mut() {
        (0..a.len()).filter(|i| !da[*i] && that(&a[*i], &hs[1])).for_each(|i| nhom.push((Some(i), None, a[i].giay.clone())));
        (0..b.vat.len()).filter(|j| !db[*j] && that(&b.vat[*j], &hs[0])).for_each(|j| nhom.push((None, Some(j), b.vat[j].giay.clone())));
    }
    // nhóm nào không dựng nổi hình chữ nhật (mảnh vụn) thì bỏ
    let (mut ung, mut ds_thay) = (vec![], vec![]);
    for (i, j, g) in nhom {
        let Some(h) = hop_nho(&bao_loi(&mut g.clone())) else { continue };
        let v = [i.map(|i| &a[i]), j.zip(b.as_ref()).map(|(j, b)| &b.vat[j])];
        ds_thay.push(Thay {
            x: h[0],
            y: h[1],
            dang: v.map(|v| v.and_then(dang)),
            truoc: v.map(|v| v.map_or(0, |v| v.so)),
            tuoi: v.iter().flatten().map(|v| gio - v.sinh).fold(0.0, f64::max),
        });
        ung.push((i, j));
    }
    let so = nho.gan(&ds_thay, yen, gio);
    a.iter_mut().for_each(|v| v.so = 0);
    if let Some(b) = b.as_mut() {
        b.vat.iter_mut().for_each(|v| v.so = 0);
    }
    for ((i, j), so) in ung.into_iter().zip(so) {
        if let Some(i) = i {
            a[i].so = so;
        }
        if let (Some(j), Some(b)) = (j, b.as_mut()) {
            b.vat[j].so = so;
        }
    }
    a.retain(|v| !nhap.contains(&v.ma));
    if let Some(b) = b.as_mut() {
        b.vat.retain(|v| !nhap.contains(&v.ma));
    }
    drop(m);
    tinh_ds(c);
}

/// Tính lại vị trí, cỡ, góc của từng vật từ viền lúc này của hai camera.
fn tinh_ds(c: &Chung) {
    let co = (c.cam[0].g.go.luoi.cot as f64, c.cam[0].g.go.luoi.hang as f64);
    let mut vet: BTreeMap<u32, Vec<Da>> = BTreeMap::new();
    for cam in &c.cam {
        cam.m.lock().unwrap().vat.iter().filter(|v| v.so > 0).for_each(|v| vet.entry(v.so).or_default().push(v.giay.clone()));
    }
    let r = |v: f64| (v * 100.0).round() / 100.0;
    let ra = vet.into_iter().filter_map(|(so, v)| {
        let mut g = if v.len() > 1 { giao_loi(&v[0], &v[1]) } else { v[0].clone() };
        if g.len() < 3 {
            g = v[0].clone();
        }
        let h = hop_nho(&bao_loi(&mut g))?;
        Some(json!({"so": so, "x": r(h[0]), "y": r(h[1]), "dai": r(h[2]), "rong": r(h[3]), "goc": h[4].round(), "tren_giay": (-0.5..=co.0 + 0.5).contains(&h[0]) && (-0.5..=co.1 + 0.5).contains(&h[1]), "cam": v.len()}))
    }).collect();
    *c.ds.lock().unwrap() = ra;
}

/// Mỗi camera một luồng, dùng chung GPU: lúc camera này so giấy hay lọc kết quả thì camera kia hỏi AI.
fn luong_ai(c: &Chung, cam: &Cam, k: &Mutex<khoanh::Khoanh>) -> Result<(), String> {
    let (bw, bh) = (RONG / O, CAO / O);
    let mut trong = vec![];
    let mut tt = cam.g.tt;
    let mut canh: Option<Canh> = None;
    let mut lan_tim = 0.0;
    while !DUNG.load(Ordering::Relaxed) {
        let dang_dong = |m: &Mat| m.khac && m.moc.is_some() && cam::bay_gio() - m.yen_tu < YEN;
        let kia_dong = c.cam.iter().any(|c| !std::ptr::eq(c, cam) && dang_dong(&c.m.lock().unwrap()));
        let viec = {
            let mut m = cam.m.lock().unwrap();
            let yen = !(kia_dong && m.moc.is_some()) && cam::bay_gio() - m.yen_tu > YEN;
            let co_cho = m.cho.iter().any(|b| *b);
            let yen_o = if co_cho { yen_o(&m.dong_o, m.luc) } else { vec![] };
            // chỗ nào vừa yên thì tìm nhanh vật ở đó ngay, dù chỗ khác còn động. Yên hết rồi mới khoanh kỹ
            let tim = m.moc.is_some() && (cam::bay_gio() - m.yen_tu > YEN || m.luc - lan_tim > NHIP_TIM) && m.cho.iter().zip(&yen_o).any(|(a, b)| *a && *b);
            let ky = yen && !co_cho && (m.khac || m.ban.iter().any(|b| *b));
            // lần đầu thì chờ cảnh yên để tìm tờ giấy
            m.anh.clone().filter(|_| ky || tim || m.khac && m.moc.is_some()).map(|a| (tim, a, m.o.clone(), m.luc, ky, m.vat.clone(), m.moc.clone(), std::mem::take(&mut m.ban), m.q.clone(), m.cho.clone(), yen_o))
        };
        let Some((tim, a, o, luc, ky, cu_vat, moc, mut ban, q, mut cho, yen_o)) = viec else {
            std::thread::sleep(Duration::from_millis(3));
            continue;
        };
        let t = cam::bay_gio();
        if canh.is_none() {
            match tim_giay(c, &cam.g, &a) {
                KetBam::Duoc(b) if b.sai < 0.6 && b.khop >= 30 => {
                    println!("Cam {}: thấy giấy, khớp {}/{} mảng, sai {:.2} pixel, dời {:.1} pixel so với lúc đo", cam.g.so, b.khop, b.xet, b.sai, b.doi);
                    cam.m.lock().unwrap().loi_giay = None;
                    tt = b.tt;
                    nho_giay(c, &cam.g, &tt);
                    canh = Some(cam.g.canh(&tt));
                    trong = tren_giay(&nghich_dao(&canh.as_ref().unwrap().luoi.h), &cam.g.go.luoi);
                }
                kq => {
                    let vi = match kq {
                        KetBam::Duoc(b) => format!("khớp {}/{} mảng, sai {:.2} pixel", b.khop, b.xet, b.sai),
                        KetBam::Thieu => "bị che gần hết".into(),
                        KetBam::Truot => "giấy hay camera đã dời".into(),
                    };
                    let mut m = cam.m.lock().unwrap();
                    if m.loi_giay.is_none() {
                        println!("Cam {}: không thấy tờ giấy đúng chỗ đã đo ({vi})", cam.g.so);
                    }
                    m.loi_giay = Some(format!("Không thấy tờ giấy đúng chỗ đã đo ({vi})"));
                    drop(m);
                    std::thread::sleep(Duration::from_millis(300));
                    continue;
                }
            }
        }
        if ky && moc.is_some() {
            // yên rồi: kéo đồ có làm xô tờ giấy hay camera không
            if let KetBam::Duoc(b) = cam.g.bam(&LopSang::cua(&a, 0, 0), &tt, |_, _| true) {
                if b.sai < 0.6 && b.khop >= 40 && b.doi > 1.0 {
                    println!("Cam {}: giấy xê dịch {:.1} pixel, chỉnh lại", cam.g.so, b.doi);
                    tt = b.tt;
                    nho_giay(c, &cam.g, &tt);
                    canh = Some(cam.g.canh(&tt));
                    trong = tren_giay(&nghich_dao(&canh.as_ref().unwrap().luoi.h), &cam.g.go.luoi);
                }
            }
        }
        let cc = canh.as_ref().unwrap();
        ban.resize(bw * bh, false);
        cho.resize(bw * bh, false);
        // chỗ đổi so với lần xem trước
        let mut doi = vec![false; bw * bh];
        match &moc {
            None => ban.clone_from(&trong),
            Some(g) => {
                for q in o_doi(&o, g, &trong) {
                    let (x, y) = (q % bw, q / bw);
                    (y.saturating_sub(1)..(y + 2).min(bh)).for_each(|j| doi[j * bw + x.saturating_sub(1)..j * bw + (x + 2).min(bw)].fill(true));
                }
            }
        }
        for q in (0..bw * bh).filter(|q| doi[*q]) {
            (ban[q], cho[q]) = (true, true);
        }
        let vung: Vec<bool> = cho.iter().enumerate().map(|(q, c)| *c && yen_o.get(q) == Some(&true)).collect();
        let hoi_lai = if ky { &ban } else { &doi };
        // vật bị đụng tới thì xem lại trọn chỗ của nó, vật khác thì giữ nguyên
        let (mut can, mut san, mut dung) = (ban.clone(), vec![], vec![]);
        for v in &cu_vat {
            if !v.v.iter().any(|p| hoi_lai[(p.1 as usize / O).min(bh - 1) * bw + (p.0 as usize / O).min(bw - 1)]) {
                san.push(v);
                continue;
            }
            dung.push(v);
            let b = khung(&v.v).map(|t| t.max(0.0) as usize / O);
            (b[1]..=b[3].min(bh - 1)).for_each(|j| can[j * bw + b[0].min(bw - 1)..=j * bw + b[2].min(bw - 1)].fill(true));
        }
        let co_hoi = tim || ky || !dung.is_empty();
        let hi = nghich_dao(&cc.luoi.h);
        let mut biet = vec![];
        let tim_moi = ky || tim;
        // vật cũ nằm ngay chỗ vừa yên thì khoanh lại từ đầu luôn, để mẩu thiếu mẩu thừa nhập lại thành một
        let xem_lai: Vec<&Vat> = if tim {
            lan_tim = luc;
            cu_vat.iter().filter(|v| {
                let o: Vec<usize> = v.v.iter().map(|p| (p.1.max(0.0) as usize / O).min(bh - 1) * bw + (p.0.max(0.0) as usize / O).min(bw - 1)).collect();
                o.iter().any(|q| vung[*q]) && o.iter().filter(|q| yen_o[**q]).count() * 10 > o.len() * 9
            }).collect()
        } else {
            vec![]
        };
        if !ky {
            for l in dung.chunks(4) {
                biet.extend(hoi_biet(k, &a, l)?);
            }
        }
        let (moi, sot) = if tim_moi {
            if !ky {
                can.clone_from(&vung);
                for v in &xem_lai {
                    let b = khung(&v.v).map(|t| t.max(0.0) as usize / O);
                    (b[1].min(bh - 1)..=b[3].min(bh - 1)).for_each(|j| can[j * bw + b[0].min(bw - 1)..=j * bw + b[2].min(bw - 1)].fill(true));
                }
            }
            let vs: Vec<Da> = cu_vat.iter().filter(|v| if ky { san.iter().any(|s| s.ma == v.ma) } else { !xem_lai.iter().any(|x| x.ma == v.ma) }).map(|v| v.v.clone()).collect();
            // có gì động lại, ở camera nào cũng vậy, thì bỏ dở việc khoanh kỹ mà theo ngay
            let thoi = || c.cam.iter().any(|c| c.m.try_lock().is_ok_and(|m| dang_dong(&m)));
            match khoanh_het(k, &a, cc, &vs, &can, !ky, thoi)? {
                Some(r) => r,
                None => {
                    cam.m.lock().unwrap().ban = ban;
                    continue;
                }
            }
        } else {
            (vec![], vec![])
        };
        {
            let thu = c.cam.iter().position(|x| std::ptr::eq(x, cam)).unwrap_or(0);
            // mảng lớn mà mờ: vật trong suốt đã biết thì nhận, không thì có thể chỉ là bóng tay trên giấy
            let moi: Vec<(Vat, bool)> = moi.into_iter().map(|(v, tin, mo)| {
                let mut v = Vat::moi(v, tin, &q, &a);
                v.dat(&hi);
                v.mo = mo;
                let la = mo && dien_tich(&v.giay).abs() > 20.0 && !dang(&v).is_some_and(|d| c.nho.lock().unwrap().quen(thu, d));
                (v, la)
            }).collect();
            let biet: Vec<Option<Vat>> = biet.into_iter().map(|b| b.map(|(v, tin)| Vat::moi(v, tin, &q, &a))).collect();
            let mut m = cam.m.lock().unwrap();
            m.hi = Some(hi);
            let gio = m.q.clone();
            let mut ra = vec![];
            for mut v in std::mem::take(&mut m.vat) {
                let Some(i) = dung.iter().position(|d| d.ma == v.ma) else {
                    ra.push(v);
                    continue;
                };
                match biet.get(i).cloned().flatten() {
                    // trong lúc AI khoanh thì vật đã đi tiếp: dời viền mới tới chỗ bộ bám đang thấy
                    // tay che bớt thì viền mới bị khuyết: giữ hình cũ, bộ bám lo chỗ của nó
                    Some(n) if !ky && !tim && dien_tich(&n.goc).abs() < CHE * dien_tich(&v.goc).abs() => {
                        v.hut = 0;
                        ra.push(v);
                    }
                    Some(mut n) => {
                        n.bam.duoi_kip(&dung[i].bam, &v.bam);
                        (n.so, n.ma, n.sinh, n.mo) = (v.so, v.ma, v.sinh, v.mo);
                        n.bam.theo(&gio);
                        n.dat(&hi);
                        ra.push(n);
                    }
                    None if !ky => {
                        // chỗ đó giờ mang màu khác hẳn: tay đang che, viền này không còn đúng
                        v.hut += if lech_mau(&mau(&a, &dung[i].v), &v.mau) > KHAC_MAU { 2 } else { 1 };
                        if v.hut < HUT {
                            ra.push(v);
                        }
                    }
                    None => {}
                }
            }
            for (mut n, la) in moi {
                if !ky {
                    // mẩu dính liền một vật đã biết thì là đầu bút, đầu ống tiêm
                    if la || n.mau[2] > MAU_DA || cu_vat.iter().any(|v| !xem_lai.iter().any(|x| x.ma == v.ma) && dinh_lien(&n.goc, &v.v)) {
                        continue;
                    }
                }
                let mut dinh: Vec<(f64, &Vat)> = vec![];
                let mut to = 0.0;
                for x in &xem_lai {
                    let (g, a, b) = chong(&n.v, &x.v);
                    to = a;
                    if g > 0.5 * a.min(b) {
                        dinh.push((b, x));
                    }
                }
                if let Some((b, x)) = dinh.iter().max_by(|a, b| a.0.total_cmp(&b.0)) {
                    // chỉ là một mẩu của vật đã có
                    if to < 0.7 * b && ra.iter().any(|v| v.ma == x.ma) {
                        continue;
                    }
                    (n.so, n.ma, n.sinh) = (x.so, x.ma, x.sinh);
                    ra.retain(|v| !dinh.iter().any(|d| d.1.ma == v.ma));
                }
                n.bam.theo(&gio);
                n.dat(&hi);
                if dien_tich(&n.giay).abs() > VUN {
                    ra.push(n);
                }
            }
            // tay thả ra ngoài hay mẩu tay còn sót: không đứng trên lưới thì bỏ
            let luoi = (cc.luoi.cot as f64, cc.luoi.hang as f64);
            ra.retain(|v| dung_tren_luoi(&v.v, &hi, luoi));
            m.vat = ra;
            m.cho = if ky { vec![] } else { cho.iter().zip(&vung).map(|(c, v)| *c && !(tim && *v)).collect() };
            // còn tay động thì chỗ sót để lượt sau; yên cả rồi thì lượt khoanh kỹ lo
            if tim && cam::bay_gio() - m.yen_tu < YEN {
                sot.iter().for_each(|p| m.cho[(p.1 as usize / O).min(bh - 1) * bw + (p.0 as usize / O).min(bw - 1)] = true);
            }
            m.khac = false;
            m.moc = Some(o);
            m.ban = if ky { vec![] } else { ban };
            if !co_hoi {
                continue;
            }
            m.ms = (cam::bay_gio() - t) * 1000.0;
            m.tre = (cam::bay_gio() - luc) * 1000.0;
            m.lan += 1;
            println!("Cam {}: {} viền, trễ {:.0} ms", cam.g.so, m.vat.len(), m.tre);
        }
        ghep(c);
    }
    Ok(())
}

fn trang_thai(c: &Chung) -> Value {
    let gio = cam::bay_gio();
    let cam: Vec<Value> = c.cam.iter().map(|c| {
        let m = c.m.lock().unwrap();
        json!({"so": c.g.so, "fps": m.fps.round(), "loi": m.loi.as_ref().or(m.loi_giay.as_ref()), "ms": m.ms.round(), "tre": m.tre.round(), "bam": m.tre_bam.round(), "lan": m.lan, "dong": gio - m.yen_tu < YEN, "khac": m.khac,
            "hi": m.hi.map(|h| h.to_vec()), "vat": m.vat.iter().filter(|v| v.so > 0).map(|v| json!({"so": v.so, "tin": v.tin, "v": v.v.iter().map(|p| [p.0.round(), p.1.round()]).collect::<Vec<_>>()})).collect::<Vec<_>>()})
    }).collect();
    json!({"cam": cam, "vat": *c.ds.lock().unwrap()})
}

fn khach(c: &Chung, mut s: TcpStream) -> std::io::Result<()> {
    s.set_nodelay(true)?;
    s.set_read_timeout(Some(Duration::from_secs(10)))?;
    s.set_write_timeout(Some(Duration::from_secs(10)))?;
    let mut r = BufReader::new(s.try_clone()?);
    let mut dau = String::new();
    r.read_line(&mut dau)?;
    let mut d = String::new();
    while r.read_line(&mut d)? > 2 {
        d.clear();
    }
    let duong = dau.split(' ').nth(1).unwrap_or("/").split('?').next().unwrap_or("/").to_string();
    let mut tra = |ma: &str, kieu: &str, t: &[u8]| {
        s.write_all(format!("HTTP/1.1 {ma}\r\nContent-Type: {kieu}\r\nContent-Length: {}\r\nCache-Control: no-store\r\nConnection: close\r\n\r\n", t.len()).as_bytes()).and_then(|_| s.write_all(t))
    };
    match duong.as_str() {
        "/" => tra("200 OK", "text/html; charset=utf-8", include_bytes!("../web/vien.html")),
        "/vien.json" => tra("200 OK", "application/json", trang_thai(c).to_string().as_bytes()),
        "/luong0" | "/luong1" | "/anh0.jpg" | "/anh1.jpg" => {
            let i = duong.contains('1') as usize;
            let Some(cam) = c.cam.get(i) else { return tra("404 Not Found", "text/plain", b"") };
            let mut n = nen::BoNen::moi(80);
            if duong.ends_with("jpg") {
                let (a, v) = {
                    let m = cam.m.lock().unwrap();
                    (m.anh.clone(), m.vat.iter().filter(|v| v.so > 0).map(|v| json!({"so": v.so, "tin": v.tin, "v": v.v.iter().map(|p| [p.0.round(), p.1.round()]).collect::<Vec<_>>()})).collect::<Vec<_>>())
                };
                return match a {
                    // viền của đúng khung hình này, để xem nó có dính vào vật không
                    Some(a) => tra("200 OK", &format!("image/jpeg\r\nX-Vien: {}", json!(v)), &n.jpeg(&a)),
                    None => tra("503 Service Unavailable", "text/plain", b""),
                };
            }
            s.write_all(b"HTTP/1.1 200 OK\r\nContent-Type: multipart/x-mixed-replace; boundary=khung\r\nCache-Control: no-store\r\n\r\n--khung\r\n")?;
            let mut cu = 0;
            while !DUNG.load(Ordering::Relaxed) {
                let (stt, a) = {
                    let m = cam.m.lock().unwrap();
                    (m.stt, m.anh.clone())
                };
                if let Some(a) = a.filter(|_| stt != cu) {
                    cu = stt;
                    let j = n.jpeg(&a);
                    s.write_all(format!("Content-Type: image/jpeg\r\nContent-Length: {}\r\n\r\n", j.len()).as_bytes())?;
                    s.write_all(&j)?;
                    s.write_all(b"\r\n--khung\r\n")?;
                }
                std::thread::sleep(Duration::from_millis(15));
            }
            Ok(())
        }
        _ => tra("404 Not Found", "text/plain", b""),
    }
}

fn main() {
    let r = (|| -> Result<(), String> {
        let goc: PathBuf = [std::env::current_dir().ok(), std::env::current_exe().ok()].iter().flatten().flat_map(|p| p.ancestors()).find(|p| p.join("du_lieu/hai_cam.json").exists()).ok_or("Chạy trong thư mục toa_do_tam_go")?.into();
        let h = HaiCam::doc(&goc.join("du_lieu"))?;
        let c = Arc::new(Chung { ghi: goc.join("du_lieu/rieng"), cam: h.cam.into_iter().map(|g| Cam { g, m: Mutex::default() }).collect(), ds: Mutex::default(), nho: Mutex::default() });
        unsafe {
            for s in [libc::SIGINT, libc::SIGTERM] {
                libc::signal(s, bao_dung as extern "C" fn(i32) as libc::sighandler_t);
            }
        }
        let l = TcpListener::bind(("0.0.0.0", 8093)).map_err(|e| format!("Không mở được cổng 8093: {e}"))?;
        println!("Xem ở cổng 8093");
        let w = c.clone();
        std::thread::spawn(move || l.incoming().flatten().for_each(|s| {
            let w = w.clone();
            std::thread::spawn(move || khach(&w, s));
        }));
        std::thread::scope(|s| {
            for i in 0..c.cam.len() {
                let c = &c;
                s.spawn(move || luong_cam(c, &c.cam[i]));
            }
            let k = match khoanh::Khoanh::mo(&goc.join("du_lieu/mang")) {
                Ok(k) => Mutex::new(k),
                Err(e) => {
                    DUNG.store(true, Ordering::SeqCst);
                    return Err(e);
                }
            };
            let k = &k;
            std::thread::scope(|s| {
                let l: Vec<_> = c.cam.iter().map(|m| { let c = &c; s.spawn(move || { let r = luong_ai(c, m, k); DUNG.store(true, Ordering::SeqCst); r }) }).collect();
                l.into_iter().map(|l| l.join().unwrap_or(Err("luồng AI hỏng".into()))).collect::<Result<Vec<_>, _>>().map(|_| ())
            })
        })
    })();
    if let Err(e) = r {
        eprintln!("{e}");
        std::process::exit(1);
    }
}
