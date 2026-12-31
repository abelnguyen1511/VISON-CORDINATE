//! Bản chỉ có viền: AI khoanh vật trên hai camera, không dựng khối 3D. Cảnh đứng yên thì khoanh cả tờ giấy một lần rồi giữ nguyên, có gì đổi mới khoanh lại.
#![allow(dead_code)]
mod cam;
mod khoanh;
mod mang;
mod nan;
mod nen;
mod edgetam;
mod yolo;

use cam::Nguon;
use rayon::prelude::*;
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::io::{BufRead, BufReader, Write};
use std::net::{TcpListener, TcpStream};
use std::os::fd::AsRawFd;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;
use tam_go::bam::{Bam, Nho, The};
use tam_go::anh::{danh_so, dao, no, to_da_giac, vien};
use tam_go::bang_chung::{gop, la_giay, SoGiay, CON_NGO};
use tam_go::canh::Canh;
use tam_go::giay::{hop_le, BoMau, CamGiay, HaiCam, KetBam, LopSang, CAO, RONG};
use tam_go::hinh_hoc::{chieu, chuyen_vi, nghich_dao, nhan, nhan_v, TuThe, M3};
use tam_go::hoi::{hop_bao, CauHoi, OCat, TraLoi};
use tam_go::nhan_lai::{lech_mau, Dang, So, Thay};
use tam_go::mat_na::{bao_loi, dien_tich, giao_loi};
use tam_go::meo::{KhuMeo, Lop};
use tam_go::soi_luoi::{con_vach, SoiLuoi};
use tam_go::tach::AnhYuv;

static DUNG: AtomicBool = AtomicBool::new(false);
extern "C" fn bao_dung(_: i32) {
    DUNG.store(true, Ordering::SeqCst);
}

/// Nắn ảnh trên GPU hay CPU. Lúc đang chạy, `kill -USR1` thì đổi qua lại để so hai cách trên cùng một cảnh. Mở với TAM_GO_NAN=cpu thì bắt đầu bằng CPU.
static NAN_GPU: AtomicBool = AtomicBool::new(true);
/// Con AI khoanh vật: YOLO, mạng mini của mình (mở với TAM_GO_KHOANH=mini), hay SAM như trước (TAM_GO_KHOANH=sam). Chỉ nạp con đang dùng.
enum May {
    Sam(Mutex<khoanh::Khoanh>),
    Yolo(Mutex<yolo::Yolo>),
}

/// Có dùng EdgeTAM không. Tắt thì viền chỉ dời theo bộ bám, vật nằm yên lại mới được khoanh lại (tay máy chỉ gắp vật nằm yên). Đổi lúc đang chạy: kill -USR2.
/// Mở với TAM_GO_TAM=0 thì không nạp nó luôn, đỡ bộ nhớ.
static TAM: AtomicBool = AtomicBool::new(true);

extern "C" fn doi_tam(_: i32) {
    TAM.fetch_xor(true, Ordering::Relaxed);
}

extern "C" fn doi_nan(_: i32) {
    NAN_GPU.fetch_xor(true, Ordering::SeqCst);
}

/// Đếm khung từ lúc mở máy, để biết hình có giật không.
#[derive(Default)]
struct Nhip {
    /// Khoảng cách tới khung trước, theo số nhịp của camera (1 là không bỏ khung nào; ô cuối: từ 5 nhịp)
    cach: [u64; 5],
    /// Từ lúc chụp tới lúc xử lý xong khung, mỗi ô 5 ms (ô cuối: từ 45 ms)
    tre: [u64; 10],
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
/// Chỗ AI thấy vật lòi ra ngoài viền cũ dưới chừng này phần thì vật vẫn nằm đó (có khi bị che bớt): giữ viền cũ
const LOI_RA: f64 = 0.1;
/// Chỉ còn hở dưới chừng này phần của vật thì chưa đủ để biết nó đi đâu: coi như đang khuất
const MAU_HO: f64 = 0.12;
/// Trong viền còn thấy quá chừng này phần vạch kẻ thì đó là tờ giấy (đo trên ảnh thật: giấy 0,78, các vật dưới 0,15). Phải có đủ đoạn kẻ mới xét
const CON_VACH: f64 = 0.35;
const DU_VACH: usize = 12;
/// Quanh một chỗ chừng này ô mà vạch kẻ còn thấy gần đủ thì chỗ đó là giấy trống
const QUANH_VACH: f64 = 1.6;
/// Khoanh có quá chừng này phần là ô giấy còn thấy rõ vạch kẻ thì AI đã gộp giấy vào vật: cắt phần giấy đi
const XEN_GIAY: f64 = 0.08;
/// Hai lần tìm vật mới cách nhau ít nhất chừng này giây khi còn có thứ đang động
const NHIP_TIM: f64 = 0.6;
/// YOLO nhìn một lần chỉ vài chục ms nên tìm được dày hơn
const NHIP_TIM_YOLO: f64 = 0.2;
/// Vật rời chỗ mà chưa thấy lại thì còn nhớ nó chừng này giây, để lúc hiện ra thì nhận đúng số
const NHO_VANG: f64 = 30.0;
/// Giấy trên ảnh dời chỗ đã đo quá chừng này pixel thì mẫu và ảnh giấy trống hôm đó không còn đúng: dựng lại cho chỗ mới
const XA: f64 = 25.0;
/// Cứ chừng này giây lại soát tờ giấy một lần: lúc cảnh yên, và lúc đang có gì động
const NHIP_SOAT: (f64, f64) = (1.0, 0.25);
/// Máy xem còn chừng này byte chưa nhận thì khoan gửi khung mới: gửi thêm chỉ làm hình trễ dần
const DON_TOI_DA: i32 = 90_000;
/// Còn thấy hơn chừng này phần vạch kẻ nằm đúng chỗ thì tờ giấy chưa đi đâu, chỉ là tối quá hay bị che nên không so được
const CON_CHO: f64 = 0.45;
/// Tìm giấy hỏng mấy lần liền thì đợi từng này giây rồi mới tìm lại: tìm một lần chiếm cả máy hơn một giây. Cảnh có gì đổi thì tìm sớm hơn
const CHO_TIM: [f64; 7] = [0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 15.0];
/// Mất giấy thì mỗi lần dò chỉ may ra mới trúng (nhiễu của từng khung), nên còn mới mất thì đợi ngắn thôi. Hỏng quá nhiều lần rồi mới giãn thêm
const MAT_LAU: usize = 100;
/// Hỏng từng này lần liền thì từ đó chỉ tìm bằng nhóm luồng ít ưu tiên
const TIM_NHE: usize = 3;
/// Vật dời chưa tới chừng này (pixel, radian) kể từ lần AI xác nhận, mà còn thấy hơn chừng này phần số mép: nó vẫn nằm yên, khỏi hỏi AI
const NAM_YEN: (f64, f64, f32) = (1.0, 0.01, 0.9);
const CON_CHO_TAY: f64 = 0.25;
/// Hai camera gắn chung một giá: chỗ đứng suy từ camera kia lệch chỗ tự tìm được không quá chừng này ô
const LECH_CAM: f64 = 0.6;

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
    /// AI nhớ gì về nó, để tìm lại khi có gì động. Vừa khoanh lại từ đầu thì phải ghi nhớ lại, theo đúng khung hình đã khoanh (can_nho)
    nho: Option<Arc<edgetam::TriNho>>,
    can_nho: Option<Arc<AnhYuv>>,
    /// Rời chỗ cũ từ lúc nào mà chưa thấy lại
    vang: Option<f64>,
    /// Lần gần nhất AI thấy rõ thì bộ bám đang ở đâu: lỡ bám nhầm lúc vật bị che thì quay về đây
    neo: The,
    /// Đã được khoanh riêng lúc cả bàn đứng yên: chắc chắn là một vật, không phải một mẩu của vật khác
    chac: bool,
    /// Thấy lần đầu lúc nào
    sinh: f64,
    /// Lúc khoanh chỉ khác giấy mờ mờ
    mo: bool,
    /// Màu trung bình trong lòng vật: Y, U, V
    mau: [f32; 3],
    /// Tên, khi con AI khoanh biết tên
    ten: Option<&'static str>,
}

#[derive(Default)]
struct Mat {
    /// Chưa thấy hay đã mất dấu tờ giấy; khác `loi` là lỗi của camera, khung hình sau xoá đi
    loi_giay: Option<String>,
    /// Camera đang đứng đâu so với tờ giấy, theo lần soát gần nhất
    tt: Option<TuThe>,
    /// Camera kia vừa thấy tờ giấy đổi chỗ: phải soát lại đã, dù ở đây chưa thấy gì đổi
    nghi: bool,
    /// Những chỗ đã đổi mà chưa tìm vật mới ở đó: chỗ nào yên thì tìm chỗ đó
    cho: Vec<bool>,
    /// Từng ô 16 pixel đổi lần cuối lúc nào
    dong_o: Vec<f64>,
    /// Những ô có tay hay kẹp đang thò vào, kể cả vật nó đang chạm
    tay: Vec<bool>,
    /// Ảnh nhỏ của khung mới nhất, cho bộ bám
    q: Arc<Nho>,
    /// Từ ảnh xuống mặt giấy
    hi: Option<M3>,
    /// Từ lúc chụp tới lúc viền đã dời theo khung đó (ms)
    tre_bam: f64,
    /// Nhịp khung hình: [lúc cảnh yên, lúc có gì động]
    nhip: [Nhip; 2],
    /// Khung mới nhất nắn trên GPU
    nan_gpu: bool,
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
    /// Vật đã rời chỗ mà chưa thấy lại: không hiện, nhưng AI vẫn tìm
    vang: Vec<Vat>,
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
    /// Đang biết chắc tờ giấy nằm đâu, nên toạ độ từ camera này dùng được.
    fn tin(&self) -> bool {
        self.loi_giay.is_none() && !self.nghi && self.tt.is_some()
    }

    /// Dời viền của các vật theo khung hình mới.
    fn bam_theo(&mut self, q: &Nho) -> bool {
        let Some(hi) = self.hi else { return false };
        self.vat.par_iter_mut().map(|v| {
            let doi = v.bam.theo(q);
            if doi {
                v.dat(&hi);
            }
            doi
        }).reduce(|| false, |a, b| a | b)
    }
}

impl Vat {
    fn moi(goc: Da, tin: f32, q: &Nho, a: &Arc<AnhYuv>, hi: &M3) -> Vat {
        static MA: AtomicU64 = AtomicU64::new(1);
        Vat { ma: MA.fetch_add(1, Ordering::Relaxed), so: 0, v: goc.clone(), bam: Bam::moi(&goc, q, hi), mau: mau(a, &goc), goc, tin, giay: vec![], nho: None, can_nho: Some(a.clone()), vang: None, neo: The::default(), chac: false, sinh: cam::bay_gio(), mo: false, ten: None }
    }

    /// Vẫn nằm đúng chỗ AI thấy rõ nó lần gần nhất, và bộ bám còn thấy gần đủ mép.
    fn nam_yen(&self, q: &Nho) -> bool {
        let (a, b) = (&self.bam.the, &self.neo);
        (a.x - b.x).hypot(a.y - b.y) < NAM_YEN.0 && (a.g - b.g).abs() < NAM_YEN.1 && self.bam.con_thay(q) > NAM_YEN.2
    }

    fn dat(&mut self, hi: &M3) {
        self.v = self.goc.iter().map(|p| self.bam.dat(*p)).collect();
        self.giay = bao_loi(&mut self.v.iter().map(|p| chieu(hi, p.0, p.1)).collect());
    }
}

struct Cam {
    /// Không chạy camera này (TAM_GO_TAT)
    tat: bool,
    g: CamGiay,
    m: Mutex<Mat>,
    /// Khung đã nén gần nhất cho trang web, mọi người xem dùng chung
    nen: Mutex<(u64, Arc<Vec<u8>>, nen::BoNen)>,
    /// Cũng vậy, cho ai lấy từng ảnh đủ cỡ. Giữ sẵn bộ nén: dựng một bộ mới tốn hơn nén một ảnh nhiều lần
    nen_to: Mutex<(u64, Arc<Vec<u8>>, nen::BoNen)>,
    /// Các ảnh gần đây: ảnh nào không ai còn giữ thì khung sau ghi đè lên, khỏi xin bộ nhớ mới
    kho: Mutex<Vec<Arc<AnhYuv>>>,
    /// Khung vừa rồi bộ bám có cần hướng của các mép không
    can_huong: AtomicBool,
    /// Số khung camera đã đưa tới, và trong số đã nhận thì mấy khung tới sớm hơn nhịp quá 5 ms
    toi: AtomicU64,
    toi_som: AtomicU64,
    /// Mấy khung đã bỏ qua vì hình vẫn y nguyên (`Lang`)
    bo_qua: AtomicU64,
    /// Lúc khung gần nhất tới, và tới lúc nào thì không được bỏ khung (đang có người lấy từng ảnh). Giây, viết bằng bit của f64
    toi_luc: AtomicU64,
    thuc: AtomicU64,
}

struct Chung {
    /// Nơi ghi vị trí tờ giấy tìm được gần nhất, để lần mở sau tìm từ đó
    ghi: PathBuf,
    cam: Vec<Cam>,
    ds: Mutex<Vec<Value>>,
    nho: Mutex<So>,
    /// Chỗ đứng của từng camera, lần gần nhất mà cả hai cùng thấy rõ tờ giấy
    cap: Mutex<Option<Vec<TuThe>>>,
    /// Tìm giấy trên cả khung hình mất một hai giây: làm ở mấy luồng riêng để hình khỏi khựng
    tho: rayon::ThreadPool,
    /// Luồng riêng cho hình từ camera, được ưu tiên hơn AI: AI bận tới đâu thì hình vẫn đều
    hinh: rayon::ThreadPool,
    /// Đã có gì mới mấy lần (khung vừa bám xong, viền vừa đổi). Ai chờ thì ngủ ở đây, không phải cứ vài mili giây lại dậy xem
    moi: (Mutex<u64>, Condvar),
}

impl Chung {
    fn bao_moi(&self) {
        *self.moi.0.lock().unwrap() += 1;
        self.moi.1.notify_all();
    }

    /// Ngủ tới khi có gì mới hơn lần thứ `da`, lâu nhất chừng này giây. Trả về đã mới tới lần mấy.
    fn cho_moi(&self, da: u64, giay: f64) -> u64 {
        *self.moi.1.wait_timeout_while(self.moi.0.lock().unwrap(), Duration::from_secs_f64(giay), |n| *n == da).unwrap().0
    }
}

/// Luồng này nhường CPU cho các luồng khác.
fn nhuong(bac: i32) {
    // SAFETY: chỉ hạ mức ưu tiên của chính luồng đang gọi
    unsafe {
        libc::setpriority(libc::PRIO_PROCESS, 0, bac);
    }
}

/// Tổng 8 điểm ở cột chẵn của mỗi ô, cộng dồn vào t. h: một hàng của lớp sáng.
#[cfg(target_arch = "aarch64")]
#[inline]
fn cong_chan(h: &[u8], t: &mut [u16]) {
    use std::arch::aarch64::*;
    for (h, t) in h.chunks_exact(O).zip(t) {
        // SAFETY: h có đúng 16 byte
        *t += unsafe { vaddvq_u16(vandq_u16(vreinterpretq_u16_u8(vld1q_u8(h.as_ptr())), vdupq_n_u16(255))) };
    }
}
#[cfg(not(target_arch = "aarch64"))]
fn cong_chan(h: &[u8], t: &mut [u16]) {
    h.chunks_exact(O).zip(t).for_each(|(h, t)| *t += h.iter().step_by(2).map(|v| *v as u16).sum::<u16>());
}

/// Độ sáng trung bình của từng ô, lấy một phần tư số điểm.
fn cac_o(a: &AnhYuv) -> Vec<f32> {
    let (bw, bh) = (a.w / O, a.h / O);
    let mut ra = Vec::with_capacity(bw * bh);
    let mut t = vec![0u16; bw];
    for y in 0..bh {
        t.fill(0);
        (0..O).step_by(2).for_each(|j| cong_chan(&a.y[(y * O + j) * a.w..][..bw * O], &mut t));
        ra.extend(t.iter().map(|t| *t as f32 / 64.0));
    }
    ra
}

/// Những ô trên giấy đã đổi. So với chung quanh: bóng người lướt qua hay đèn đổi thì sáng tối đi đều cả vùng, vật mới đặt vào thì đổi gấp ở mép.
fn o_doi(a: &[f32], b: &[f32], trong: &[bool]) -> Vec<usize> {
    let (bw, bh) = (RONG / O, CAO / O);
    let t: Vec<f32> = a.iter().zip(b).map(|(a, b)| a / b.max(1.0)).collect();
    // trung vị quanh một ô nằm giữa số nhỏ nhất và lớn nhất ở đó: ô nào không lệch hẳn cả hai số ấy thì khỏi tính trung vị
    #[inline(always)]
    fn cuc(t: &[f32], trong: &[bool], (bw, bh): (usize, usize), ngoai: f32, f: impl Fn(f32, f32) -> f32) -> Vec<f32> {
        // mỗi hàng thêm ba ô `ngoai` ở hai đầu, rồi gộp bảy bản lệch nhau một ô
        let (mut le, mut ngang, mut ra) = (vec![ngoai; bw + 6], vec![ngoai; bw * bh], vec![ngoai; bw * bh]);
        for y in 0..bh {
            le[3..3 + bw].iter_mut().zip(&t[y * bw..]).zip(&trong[y * bw..]).for_each(|((o, t), c)| *o = if *c { *t } else { ngoai });
            let o = &mut ngang[y * bw..][..bw];
            (0..7).for_each(|d| o.iter_mut().zip(&le[d..]).for_each(|(o, v)| *o = f(*o, *v)));
        }
        for y in 0..bh {
            let o = &mut ra[y * bw..][..bw];
            (y.saturating_sub(3)..(y + 4).min(bh)).for_each(|j| o.iter_mut().zip(&ngang[j * bw..]).for_each(|(o, v)| *o = f(*o, *v)));
        }
        ra
    }
    let (nho, lon) = (cuc(&t, trong, (bw, bh), f32::MAX, |a, b| if b < a { b } else { a }), cuc(&t, trong, (bw, bh), f32::MIN, |a, b| if b > a { b } else { a }));
    (0..bw * bh).filter(|&k| trong[k] && (t[k] - nho[k] > DOI || lon[k] - t[k] > DOI)).filter(|&k| {
        let (x, y) = (k % bw, k / bw);
        let (mut q, mut n, mut hon, mut kem) = ([0f32; 49], 0, 0, 0);
        for j in y.saturating_sub(3)..(y + 4).min(bh) {
            for i in j * bw + x.saturating_sub(3)..j * bw + (x + 4).min(bw) {
                if trong[i] {
                    q[n] = t[i];
                    n += 1;
                    hon += (t[i] - t[k] > DOI) as usize;
                    kem += (t[k] - t[i] > DOI) as usize;
                }
            }
        }
        // lệch hẳn khỏi trung vị thì ít nhất nửa số ô chung quanh phải lệch hẳn về cùng một phía: đếm là biết, khỏi xếp thứ tự
        let g = n / 2;
        (hon >= n - g || kem > g) && (t[k] - *q[..n].select_nth_unstable_by(g, f32::total_cmp).1).abs() > DOI
    }).collect()
}

/// Cảnh lúc không có gì thò vào, theo từng ô (Y, U, V). Tay hay kẹp là thứ khác cảnh đó và nối liền từ ngoài tờ giấy vào trong.
#[derive(Default)]
struct Nen {
    nen: Vec<[f32; 3]>,
    /// Giá trị và lúc đổi gần nhất
    cu: Vec<([f32; 3], f64)>,
    /// `trong` của lần trước, và vùng đó nới ra năm ô: chỉ đổi khi tờ giấy dời chỗ
    ria: (Vec<bool>, Vec<u8>),
}

impl Nen {
    /// Những ô có tay đang thò vào. o: độ sáng từng ô.
    fn xem(&mut self, a: &AnhYuv, o: &[f32], trong: &[bool], luc: f64) -> Vec<bool> {
        let (bw, bh) = (RONG / O, CAO / O);
        let mut x: Vec<[f32; 3]> = Vec::with_capacity(bw * bh);
        let mut t = vec![[0u16; 2]; bw];
        for y in 0..bh {
            t.fill([0; 2]);
            for v in (0..O / 2).step_by(2) {
                for (t, k) in t.iter_mut().zip(a.uv[(y * O / 2 + v) * a.w..].chunks_exact(O)) {
                    t[0] += k[0] as u16 + k[4] as u16 + k[8] as u16 + k[12] as u16;
                    t[1] += k[1] as u16 + k[5] as u16 + k[9] as u16 + k[13] as u16;
                }
            }
            let n = (O * O / 16) as f32;
            x.extend(t.iter().zip(&o[y * bw..]).map(|(t, o)| [*o, t[0] as f32 / n, t[1] as f32 / n]));
        }
        if self.nen.is_empty() {
            self.nen = x.clone();
            self.cu = x.iter().map(|v| (*v, luc)).collect();
        }
        // camera tự chỉnh sáng khi tay thò vào: quy về cùng độ sáng
        let mut g: Vec<f32> = x.iter().zip(&self.nen).step_by(5).map(|(a, b)| a[0] / b[0].max(1.0)).collect();
        let k = g.len() / 2;
        let g = g.select_nth_unstable_by(k, f32::total_cmp).1.max(0.05);
        x.iter_mut().for_each(|v| v[0] /= g);
        let khac: Vec<u8> = (0..bw * bh).map(|q| {
            let (v, c, n) = (x[q], &mut self.cu[q], &mut self.nen[q]);
            let mau = |a: &[f32; 3]| (v[1] - a[1]).abs().max((v[2] - a[2]).abs());
            if (v[0] - c.0[0]).abs() > 3.0 || mau(&c.0) > 2.5 {
                *c = (v, luc);
            }
            // nền thì đứng yên tuyệt đối, tay người luôn nhúc nhích. Trên giấy, sáng lên là giấy hiện ra lại: nhận ngay
            if luc - c.1 > if !trong[q] { 1.0 } else if v[0] > n[0] { 0.15 } else { 20.0 } {
                *n = v;
            }
            let d = (v[0] - n[0]).abs();
            (if trong[q] { v[0] < 0.78 * n[0] } else { d > 5.0 && d > 0.09 * n[0] || mau(n) > 6.0 }) as u8
        }).collect();
        let (nh, vung) = danh_so(&no(&khac, bw, bh, 3, 3), bw, bh, true);
        if self.ria.0 != trong {
            self.ria = (trong.to_vec(), no(&trong.iter().map(|t| *t as u8).collect::<Vec<_>>(), bw, bh, 5, 5));
        }
        let ria = &self.ria.1;
        let mut dem = vec![(0, 0); vung.len() + 1];
        for q in (0..bw * bh).filter(|q| khac[*q] > 0) {
            let d = &mut dem[nh[q] as usize];
            d.0 += (ria[q] == 0) as usize;
            d.1 += trong[q] as usize;
        }
        nh.iter().map(|k| *k > 0 && dem[*k as usize].0 >= 6 && dem[*k as usize].1 > 0).collect()
    }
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

/// Những ô 16 pixel nằm trên lưới và có hình thật. hi: từ ảnh xuống mặt giấy.
/// Sát mép ảnh có những ô phần lớn là pixel ngoài cùng lặp lại (`lap_mep`): nhiễu của một pixel nhân lên cả ô, trông như lúc nào cũng có gì đang động.
fn tren_giay(hi: &M3, g: &CamGiay) -> Vec<bool> {
    let ((bw, bh), l) = ((RONG / O, CAO / O), &g.go.luoi);
    (0..bw * bh).map(|k| {
        let (x, y) = chieu(hi, (k % bw * O + O / 2) as f64, (k / bw * O + O / 2) as f64);
        let that = |i: usize, j: usize| hop_le(&g.k, &g.d, (k % bw * O + i) as f64, (k / bw * O + j) as f64, 0.0);
        (0.0..=l.cot as f64).contains(&x) && (0.0..=l.hang as f64).contains(&y) && that(0, 0) && that(O - 1, 0) && that(0, O - 1) && that(O - 1, O - 1)
    }).collect()
}

fn tep_vi_tri(c: &Chung, so: impl std::fmt::Display) -> PathBuf {
    c.ghi.join(format!("vien_giay_cam{so}.json"))
}

/// Tờ giấy đang nằm một chỗ, và những thứ tính sẵn cho chỗ đó.
struct Giay {
    tt: TuThe,
    /// Từ ảnh xuống mặt giấy
    hi: M3,
    soi: SoiLuoi,
    trong: Vec<bool>,
    /// Mẫu để bám và chỗ đứng lúc cắt mẫu. None: vẫn gần chỗ đã đo, dùng mẫu gốc
    mau: Option<(BoMau, TuThe)>,
    /// Mẫu mới chỉ có ở những chỗ đang thấy lúc tìm ra giấy: lúc rảnh thì thêm cho đủ
    thieu: bool,
    /// Ảnh giấy trống cho chỗ này, chỉ dựng khi sắp khoanh
    canh: Option<(Canh, TuThe)>,
}

impl Giay {
    fn moi(g: &CamGiay, tt: TuThe, mau: Option<BoMau>) -> Giay {
        let mut t = Giay { tt, hi: g.tt.k, soi: g.soi_luoi(&tt), trong: vec![], thieu: mau.is_some(), mau: mau.map(|m| (m, tt)), canh: None };
        t.dat(g, tt);
        t
    }

    /// Giấy đang nằm ở `tt`.
    fn dat(&mut self, g: &CamGiay, tt: TuThe) {
        self.tt = tt;
        self.hi = nghich_dao(&g.luoi(&tt, 0, 0).h);
        self.soi = g.soi_luoi(&tt);
        self.trong = tren_giay(&self.hi, g);
        // nhìn từ chỗ khác hẳn thì mẫu cũ không còn giống: cắt lại
        if g.doi(&self.mau.as_ref().map_or(g.tt, |m| m.1), &tt) > XA {
            (self.mau, self.thieu) = (Some((g.mau_tu(&tt), tt)), false);
        }
    }

    /// Thêm mẫu ở những chỗ lúc tìm ra giấy còn bị vật che.
    fn them_mau(&mut self, g: &CamGiay) {
        if let Some((m, t)) = self.mau.as_mut().filter(|_| self.thieu) {
            m.them(g.mau_tu(t));
        }
        self.thieu = false;
    }

    fn mau<'a>(&'a self, g: &'a CamGiay) -> &'a BoMau {
        self.mau.as_ref().map_or(&g.mau, |m| &m.0)
    }

    /// Ảnh giấy trống phải đúng với chỗ này. a: khung hình đang thấy tờ giấy ở đó.
    fn dung_canh(&mut self, g: &CamGiay, a: &AnhYuv) {
        if self.canh.as_ref().is_some_and(|c| g.doi(&c.1, &self.tt) < 1.0) {
            return;
        }
        // thấy quá ít giấy để biết ánh sáng thì đành dùng nguyên ảnh chụp hôm hiệu chuẩn
        self.canh = Some((g.canh_moi(&self.tt, &self.soi, a).unwrap_or_else(|| g.canh(&self.tt)), self.tt));
    }

    /// Bao nhiêu phần vạch kẻ còn thấy đúng chỗ, không kể chỗ các vật đã biết đang nằm và chỗ có tay (từng ô).
    fn con_cho(&self, a: &AnhYuv, vat: &[Vat], tay: &[bool]) -> f64 {
        let (bw, bh) = (RONG / O, CAO / O);
        let mut che = tay.to_vec();
        che.resize(bw * bh, false);
        for v in vat {
            to_da_giac(&[v.v.iter().map(|p| (p.0 / O as f64, p.1 / O as f64)).collect()], bw, bh, 0, 0, |j, x0, x1| che[j * bw + x0..j * bw + x1].fill(true));
        }
        let (con, doan) = con_vach(&self.soi.soi(a), |x, y| !che[(y as usize / O).min(bh - 1) * bw + (x as usize / O).min(bw - 1)]);
        // tay che gần hết thì chẳng biết được gì: coi như giấy chưa đi đâu
        if doan < DU_VACH { 1.0 } else { con }
    }
}

/// Kết quả soát tờ giấy.
enum Soat {
    /// Vẫn ở đó (có xê dịch chút ít thì đã chỉnh)
    Yen,
    /// Vạch kẻ còn đúng chỗ nhưng không so được mảng nào (tối, hay mẫu không còn giống), nên chỉ biết là nó chưa đi đâu
    Giu,
    /// Vừa tìm ra ở chỗ khác: phải khoanh lại từ đầu
    Moi,
    /// Cảnh còn động nên chưa kết luận
    Doi,
    Mat,
}

/// Camera thứ `thu` phải đang đứng đâu, suy từ camera kia: theo lần gần nhất cả hai cùng thấy giấy, rồi theo hôm hiệu chuẩn.
fn doan_tu_kia(c: &Chung, thu: usize) -> Vec<TuThe> {
    let Some(kia) = (0..c.cam.len()).find(|i| *i != thu) else { return vec![] };
    let t = {
        let m = c.cam[kia].m.lock().unwrap();
        m.tt.filter(|_| m.loi_giay.is_none())
    };
    let Some(t) = t else { return vec![] };
    let cap = c.cap.lock().unwrap().clone();
    cap.into_iter().chain([c.cam.iter().map(|c| c.g.tt).collect()]).map(|p| {
        // từ camera kia sang camera này
        let r = nhan(&p[thu].r, &chuyen_vi(&p[kia].r));
        let d = nhan_v(&r, &std::array::from_fn(|i| t.t[i] - p[kia].t[i]));
        TuThe { k: p[thu].k, r: nhan(&r, &t.r), t: std::array::from_fn(|i| d[i] + p[thu].t[i]) }
    }).collect()
}

/// Tờ giấy còn ở chỗ cũ không? Không thì tìm lại: quanh chỗ cũ, chỗ đã đo, chỗ camera kia chỉ, rồi cả khung hình. yen: cảnh đang yên.
/// khoan: vừa tìm kỹ mà không được, nên vạch kẻ còn đúng chỗ thì khỏi tìm nữa.
fn soat_giay(c: &Chung, thu: usize, giay: &mut Option<Giay>, a: &AnhYuv, yen: bool, khoan: bool) -> Soat {
    let cam = &c.cam[thu];
    let g = &cam.g;
    let l = LopSang::cua(a, 0, 0);
    let ro = |_: f64, _: f64| true;
    let duoc = |k: KetBam| match k {
        KetBam::Duoc(b) if b.sai < 0.6 && b.khop >= 30 => Some(b),
        _ => None,
    };
    if let Some(t) = giay.as_mut() {
        if t.mau(g).con_dung(&l, &t.tt) {
            thay_giay(c, thu, t, false);
            return Soat::Yen;
        }
        if let Some(b) = duoc(t.mau(g).bam(&l, &t.tt, ro)) {
            if b.doi > 1.0 {
                t.dat(g, b.tt);
                nho_giay(c, g, &b.tt);
            }
            thay_giay(c, thu, t, false);
            return Soat::Yen;
        }
    }
    let (vat, tay) = {
        let m = cam.m.lock().unwrap();
        (m.vat.clone(), m.tay.clone())
    };
    let con = giay.as_ref().map_or(0.0, |t| t.con_cho(a, &vat, &tay));
    // bóng tay làm mờ thêm nhiều vạch quanh đó
    let can = if tay.iter().any(|t| *t) { CON_CHO_TAY } else { CON_CHO };
    if let Some(t) = giay.as_ref() {
        if con >= can && (!yen || can < CON_CHO) {
            return Soat::Doi;
        }
        if con >= can && khoan {
            thay_giay(c, thu, t, false);
            return Soat::Giu;
        }
        // vạch kẻ không còn đúng chỗ thì toạ độ cũ hết tin được: báo ngay, tìm sau
        let mut m = cam.m.lock().unwrap();
        if con < can && m.loi_giay.is_none() {
            println!("Cam {}: tờ giấy không còn ở chỗ cũ (còn thấy {:.0}% vạch kẻ đúng chỗ), tìm lại", g.so, con * 100.0);
            m.loi_giay = Some("Tờ giấy vừa dời chỗ, đang tìm lại".into());
            drop(m);
            tinh_ds(c);
        }
    }
    let t0 = cam::bay_gio();
    let chuan = tam_go::giay::luoi_chuan();
    let gan = |t: &TuThe, mau: &BoMau| duoc(mau.bam(&l, t, ro)).or_else(|| if chuan { None } else { duoc(mau.tim(&l, t, ro)) });
    let cu = match giay.as_ref() {
        Some(t) => gan(&t.tt, t.mau(g)),
        None => doc_giay(c, g).and_then(|t| gan(&t, &g.mau_tu(&t))),
    };
    let thay = cu.or_else(|| gan(&g.tt, &g.mau)).or_else(|| doan_tu_kia(c, thu).iter().find_map(|t| gan(t, &g.mau_tu(t))));
    let moi = match thay {
        Some(b) => Some((b.tt, None, format!("khớp {}/{} mảng, sai {:.2} pixel", b.khop, b.xet, b.sai))),
        None if chuan => None,
        None => {
            let ban = giay.as_ref().map_or(g.tt, |t| t.tt);
            c.tho.install(|| g.tim_xa(a, &ban)).map(|r| (r.bam.tt, Some(r.mau), format!("dò cả khung hình, {} giao điểm, sai {:.2} pixel", r.diem, r.bam.sai)))
        }
    };
    if let Some((tt, mau, vi)) = moi {
        let t = Giay::moi(g, tt, mau);
        println!("Cam {}: thấy giấy ({vi}), dời {:.0} pixel so với lúc đo, tìm mất {:.0} ms", g.so, g.doi(&g.tt, &tt), (cam::bay_gio() - t0) * 1e3);
        nho_giay(c, g, &tt);
        thay_giay(c, thu, &t, true);
        *giay = Some(t);
        return Soat::Moi;
    }
    if con >= can {
        if let Some(t) = giay.as_ref() {
            println!("Cam {}: không so được mảng nào nhưng vạch kẻ còn đúng chỗ ({:.0}%), giữ nguyên", g.so, con * 100.0);
            thay_giay(c, thu, t, false);
            return Soat::Giu;
        }
    }
    let mut m = cam.m.lock().unwrap();
    if m.loi_giay.is_none() {
        println!("Cam {}: chưa thấy tờ giấy", g.so);
    }
    m.loi_giay = Some(if giay.is_none() { "Chưa thấy tờ giấy, đang tìm" } else { "Mất dấu tờ giấy, đang tìm lại" }.into());
    (m.moc, m.tt, m.cho, m.ban) = (None, None, vec![], vec![]);
    m.vat.clear();
    m.vang.clear();
    drop(m);
    tinh_ds(c);
    Soat::Mat
}

/// Ghi nhận tờ giấy đang ở đâu so với camera `thu`. moi: vừa tìm ra ở chỗ khác.
fn thay_giay(c: &Chung, thu: usize, t: &Giay, moi: bool) {
    {
        let mut m = c.cam[thu].m.lock().unwrap();
        (m.tt, m.loi_giay, m.nghi) = (Some(t.tt), None, false);
        if m.hi != Some(t.hi) {
            m.hi = Some(t.hi);
            m.vat.iter_mut().for_each(|v| v.dat(&t.hi));
        }
        if moi {
            // cả tờ giấy phải khoanh lại
            (m.moc, m.cho, m.ban) = (None, vec![], vec![]);
        }
    }
    let Some(kia) = (0..c.cam.len()).find(|i| *i != thu) else { return };
    // hai camera gắn chung một giá, nên hai chỗ đứng phải ăn khớp nhau. Không thì camera kia đang nhớ chỗ cũ của tờ giấy
    let khop = doan_tu_kia(c, thu).iter().any(|d| {
        let (a, b) = (d.tam(), t.tt.tam());
        (0..3).map(|i| (a[i] - b[i]).powi(2)).sum::<f64>().sqrt() < LECH_CAM
    });
    let mut m = c.cam[kia].m.lock().unwrap();
    match m.tt.filter(|_| m.loi_giay.is_none()) {
        Some(k) if khop || !moi && !m.nghi => {
            let mut p = vec![t.tt; c.cam.len()];
            p[kia] = k;
            drop(m);
            *c.cap.lock().unwrap() = Some(p);
        }
        Some(_) => m.nghi = true,
        None => {}
    }
}

/// Chỗ của tờ giấy ghi lại từ lần chạy trước.
fn doc_giay(c: &Chung, g: &CamGiay) -> Option<TuThe> {
    let v: Vec<f64> = serde_json::from_str(&std::fs::read_to_string(tep_vi_tri(c, g.so)).ok()?).ok()?;
    (v.len() == 12).then(|| TuThe { k: g.tt.k, r: std::array::from_fn(|i| v[i]), t: std::array::from_fn(|i| v[9 + i]) })
}

/// Ghi ở luồng riêng: ổ đĩa có lúc đứng cả nửa phút, không để việc tìm giấy phải chờ.
fn nho_giay(c: &Chung, g: &CamGiay, t: &TuThe) {
    let v: Vec<f64> = t.r.iter().chain(&t.t).copied().collect();
    let tep = tep_vi_tri(c, g.so);
    std::thread::spawn(move || if let Err(e) = std::fs::write(tep, json!(v).to_string()) {
        eprintln!("Không ghi được vị trí giấy: {e}");
    });
}

/// Phòng tối thì mỗi khung nhiễu rất nặng: gộp các khung liền nhau cho sạch. Đủ sáng thì để nguyên hình.
#[derive(Default)]
struct Loc {
    /// Lớp sáng của khung trước, cứ 97 điểm lấy một, để đo nhiễu lúc đủ sáng
    truoc: Vec<u8>,
    /// Lúc tối: các khung đã gộp. Trống: đang đủ sáng
    y: Vec<f32>,
    uv: Vec<f32>,
    /// Mỗi ô 16 pixel đã gộp mấy khung
    n: Vec<f32>,
    nhieu: f32,
}

impl Loc {
    const NHIEU: f32 = 8.0;
    const DAI: f32 = 20.0;
    /// Trung bình cả ô đổi quá chừng này là có thứ gì động thật (nhiễu của ô: 99% dưới 12)
    const DONG: f32 = 18.0;

    fn loc(&mut self, a: &mut AnhYuv) {
        use rayon::prelude::*;
        let (w, bw, bh) = (a.w, a.w / O, a.h / O);
        if self.truoc.len() != a.y.len().div_ceil(97) {
            self.truoc = a.y.iter().step_by(97).copied().collect();
            return;
        }
        let (mut t, mut m) = (0f32, 0f32);
        for (v, truoc) in a.y.iter().step_by(97).zip(&mut self.truoc).enumerate().map(|(k, (v, c))| (v, (self.y.get(k * 97).copied().unwrap_or(*c as f32), c))) {
            t += (*v as f32 - truoc.0).abs();
            m += 1.0;
            *truoc.1 = *v;
        }
        self.nhieu += 0.1 * (t / m - self.nhieu);
        let toi = self.nhieu > Self::NHIEU;
        if !toi {
            // đủ sáng thì để nguyên hình
            self.y.clear();
            return;
        }
        if self.y.is_empty() {
            self.y = a.y.iter().map(|v| *v as f32).collect();
            self.uv = a.uv.iter().map(|v| *v as f32).collect();
            self.n = vec![1.0; bw * bh];
        }
        let moi = cac_o(a);
        let cu: Vec<f32> = (0..bw * bh).into_par_iter().map(|k| {
            let (x, y) = (k % bw * O, k / bw * O);
            (0..O).step_by(2).map(|j| (0..O).step_by(2).map(|i| self.y[(y + j) * w + x + i]).sum::<f32>()).sum::<f32>() / 64.0
        }).collect();
        let e: Vec<f32> = moi.iter().zip(&cu).map(|(a, b)| a - b).collect();
        // nhiễu thì mỗi ô một kiểu, vật động thì cả đám ô cùng đổi
        let dong: Vec<bool> = (0..bw * bh).map(|k| {
            let (x, y) = (k % bw, k / bw);
            let (mut t, mut n) = (0f32, 0f32);
            for j in y.saturating_sub(1)..(y + 2).min(bh) {
                for i in x.saturating_sub(1)..(x + 2).min(bw) {
                    t += e[j * bw + i];
                    n += 1.0;
                }
            }
            (t / n).abs() > 0.6 * Self::DONG || e[k].abs() > 2.0 * Self::DONG
        }).collect();
        for k in 0..bw * bh {
            let (x, y) = (k % bw, k / bw);
            let d = (y.saturating_sub(1)..(y + 2).min(bh)).any(|j| dong[j * bw + x.saturating_sub(1)..j * bw + (x + 2).min(bw)].iter().any(|v| *v));
            self.n[k] = if d || !toi { 1.0 } else { (self.n[k] + 1.0).min(Self::DAI) };
        }
        let n = &self.n;
        let gop = |t: &mut [f32], a: &mut [u8], cao: usize| t.par_chunks_mut(w).zip(a.par_chunks_mut(w)).enumerate().for_each(|(j, (t, a))| {
            let h = &n[(j / cao).min(bh - 1) * bw..][..bw];
            for (b, (t, a)) in t.chunks_mut(O).zip(a.chunks_mut(O)).enumerate() {
                let f = 1.0 / h[b.min(bw - 1)];
                for (t, a) in t.iter_mut().zip(a) {
                    *t += f * (*a as f32 - *t);
                    *a = (*t + 0.5) as u8;
                }
            }
        });
        gop(&mut self.y, &mut a.y, O);
        gop(&mut self.uv, &mut a.uv, O / 2);
    }
}

/// Cảnh lặng: các khung liền nhau chỉ khác nhiễu thì khỏi nắn, khỏi bám, làm thưa ra. Xem trên hình thô, trung bình từng ô 16 x 16, so với khung làm gần nhất.
/// Mép một vật tối trên giấy trắng nhích nửa pixel là ô ở đó đổi chừng 5 mức, còn nhiễu của cả ô (64 điểm) thường dưới 1 mức.
#[derive(Default)]
struct Lang {
    o: Vec<f32>,
    dong: f64,
    lam: f64,
}

impl Lang {
    /// Yên chừng này giây rồi mới bắt đầu bỏ khung; từ đó cứ chừng này giây vẫn làm một khung: lưới còn được soát, nền còn được học
    const YEN: f64 = 1.0;
    const NHIP: f64 = 0.24;
    const DOI: f32 = 2.5;

    /// Khung này bỏ qua được không.
    fn bo_qua(&mut self, y: &Lop, luc: f64) -> bool {
        let (bw, bh) = (y.w / O, y.h / O);
        let mut o = Vec::with_capacity(bw * bh);
        let mut t = vec![0u16; bw];
        for j in 0..bh {
            t.fill(0);
            (0..O).step_by(2).for_each(|i| cong_chan(&y.d[(j * O + i) * y.buoc..][..bw * O], &mut t));
            o.extend(t.iter().map(|t| *t as f32 / 64.0));
        }
        let mut khac = self.o.len() != o.len();
        if !khac {
            // đèn hay camera làm cả hình sáng lên tối đi đều thì không tính; hình càng nhiễu thì ngưỡng càng cao
            let n = o.len() as f32;
            let tb = o.iter().zip(&self.o).map(|(a, b)| a - b).sum::<f32>() / n;
            let le = o.iter().zip(&self.o).map(|(a, b)| (a - b - tb).abs()).sum::<f32>() / n;
            let nguong = Self::DOI.max(8.0 * le);
            khac = tb.abs() > 4.0 * Self::DOI || o.iter().zip(&self.o).any(|(a, b)| (a - b - tb).abs() > nguong);
        }
        if khac {
            self.dong = luc;
        }
        if luc - self.dong > Self::YEN && luc - self.lam < Self::NHIP && luc >= self.lam {
            return true;
        }
        (self.o, self.lam) = (o, luc);
        false
    }
}

/// Một khung đã nắn thẳng và chuẩn bị xong, chờ bám viền.
struct KhungMoi {
    a: AnhYuv,
    o: Vec<f32>,
    q: Arc<Nho>,
    luc: f64,
    gpu: bool,
    /// Khung đầu tiên từ lúc camera mở (hay mở lại): không so với khung trước được
    dau: bool,
    /// Camera đưa khung này tới cách khung ngay trước nó mấy giây, kể cả khung trước đã bỏ qua
    cach: f64,
}

/// Phần hình có thật trong khung 1640x1232 (x, y, rộng, cao). TAM_GO_TRON=1: trọn góc nhìn của camera, 30 hình/giây, dùng khi camera nhìn ngang sát mặt bàn.
fn vung_hinh() -> [usize; 4] {
    if yolo::tron() { [0, 0, RONG, CAO] } else { cam::NHANH }
}

/// Luồng thứ nhất của mỗi camera: nhận hình, nắn thẳng, lọc nhiễu, thu nhỏ. Xong khung nào thì đợi `luong_bam` rảnh mà trao tận tay, rồi làm khung kế trong lúc bên kia bám viền.
fn luong_cam(c: &Cam, ra: std::sync::mpsc::SyncSender<KhungMoi>) {
    let vung = vung_hinh();
    // TAM_GO_NGUON_<số camera>: lấy hình ở đâu, mặc định là chính camera CSI số đó. Mọi việc sau dòng này giống hệt nhau cho mọi nguồn
    let ta = std::env::var(format!("TAM_GO_NGUON_{}", c.g.so)).unwrap_or_default();
    let mut nv = match cam::NguonVien::moi(&ta, c.g.so, yolo::tron()) {
        Ok(n) => n,
        Err(e) => {
            eprintln!("Cam {}: {e}", c.g.so);
            c.m.lock().unwrap().loi = Some(e);
            return;
        }
    };
    let khu = KhuMeo::moi(&c.g.k, &c.g.d, 0, 0, RONG, CAO).cat(vung);
    let mut gpu = nan::NanGpu::moi(&c.g.k, &c.g.d, vung);
    let mut tren_gpu = false;
    let mut loc = Loc::default();
    // TAM_GO_LANG=0: khung nào cũng làm, dù hình không đổi
    let co_lang = !std::env::var("TAM_GO_LANG").is_ok_and(|v| v == "0");
    while !DUNG.load(Ordering::Relaxed) {
        let mut lang = Lang::default();
        let r = (|| -> Result<(), String> {
            nv.nguon().mo()?;
            let (mut truoc, mut bo, mut dau) = (0.0, 20, true);
            while !DUNG.load(Ordering::Relaxed) {
                let (mut a, mut luc) = (None, 0.0);
                nv.nguon().lay(&mut |y: Lop, uv: Lop, l| {
                    luc = l;
                    if co_lang && bo == 0 && !dau && l > f64::from_bits(c.thuc.load(Ordering::Relaxed)) && lang.bo_qua(&y, l) {
                        return;
                    }
                    // ảnh nào không ai còn giữ thì dùng lại, khỏi xin bộ nhớ cho từng khung
                    let mut kho = c.kho.lock().unwrap();
                    let mut r = kho.iter().position(|a| Arc::strong_count(a) == 1).and_then(|i| Arc::try_unwrap(kho.swap_remove(i)).ok()).unwrap_or_default();
                    drop(kho);
                    tren_gpu = NAN_GPU.load(Ordering::Relaxed) && gpu.as_mut().is_some_and(|g| g.ca(y, uv, &mut r));
                    if !tren_gpu {
                        if NAN_GPU.load(Ordering::Relaxed) && gpu.take().is_some() {
                            eprintln!("Cam {}: nắn ảnh trên GPU hỏng, từ đây dùng CPU", c.g.so);
                        }
                        khu.ca(y, uv, &mut r);
                    }
                    a = Some(r);
                })?;
                // giờ của khung là lúc hình tới máy nên xê dịch vài mili giây: khung tới sớm vẫn là khung mới, không được bỏ, chỉ đếm để theo dõi
                c.toi_som.fetch_add((luc < truoc + 1.0 / 60.0 - 0.005) as u64, Ordering::Relaxed);
                c.toi.store(nv.toi(), Ordering::Relaxed);
                c.toi_luc.store(luc.to_bits(), Ordering::Relaxed);
                let cach = if truoc > 0.0 { luc - truoc } else { 0.0 };
                truoc = luc;
                let Some(mut a) = a else {
                    c.bo_qua.fetch_add(1, Ordering::Relaxed);
                    continue;
                };
                loc.loc(&mut a);
                if bo > 0 {
                    bo -= 1;
                    continue;
                }
                let (o, q) = (cac_o(&a), Arc::new(Nho::moi(&a)));
                // khung vừa rồi bộ bám có cần hướng của các mép thì khung này chắc cũng cần
                if c.can_huong.load(Ordering::Relaxed) {
                    q.san();
                }
                if ra.send(KhungMoi { a, o, q, luc, gpu: tren_gpu, dau, cach }).is_err() {
                    return Ok(());
                }
                dau = false;
            }
            Ok(())
        })();
        nv.nguon().dong();
        if let Err(e) = r {
            eprintln!("Cam {}: {e}", c.g.so);
            c.m.lock().unwrap().loi = Some(e);
            std::thread::sleep(Duration::from_secs(2));
        }
    }
}

/// Luồng thứ hai của mỗi camera: xem chỗ nào đổi, có tay thò vào không, và dời viền của các vật theo khung mới.
fn luong_bam(ch: &Chung, c: &Cam, vao: std::sync::mpsc::Receiver<KhungMoi>) {
    let mut nen = Nen::default();
    let (bw, bh) = (RONG / O, CAO / O);
    let mut hi = nghich_dao(&c.g.tt.h_tai(0.0));
    let mut trong = tren_giay(&hi, &c.g);
    let (mut truoc, mut cu) = (0.0, Vec::<f32>::new());
    // luồng kia thôi thì kênh đóng, vòng này tự hết
    while let Ok(KhungMoi { a, o, q, luc, gpu, dau, cach }) = vao.recv() {
        if dau {
            truoc = 0.0;
            cu.clear();
        }
        let mut m = c.m.lock().unwrap();
        if let Some(h) = m.hi.filter(|h| *h != hi) {
            hi = h;
            trong = tren_giay(&hi, &c.g);
        }
        m.tay = nen.xem(&a, &o, &trong, luc);
        let doi = m.bam_theo(&q);
        c.can_huong.store(q.da_can(), Ordering::Relaxed);
        let d = if cu.is_empty() { vec![] } else { o_doi(&o, &cu, &trong) };
        if cu.is_empty() || d.len() > 1 {
            m.yen_tu = luc;
            m.dong_o.resize(bw * bh, 0.0);
            d.iter().for_each(|q| m.dong_o[*q] = luc);
            cu = o.clone();
        }
        m.khac = m.moc.as_ref().map_or(true, |g| so_o(&o, g, &trong) > 1);
        if truoc > 0.0 && cach > 0.0 {
            m.fps += 0.1 * (1.0 / cach.max(1e-3) - m.fps);
        }
        let dong = (luc - m.yen_tu < 1.0) as usize;
        if truoc > 0.0 {
            m.nhip[dong].cach[((cach * 60.0).round() as usize).clamp(1, 5) - 1] += 1;
        }
        m.nan_gpu = gpu;
        truoc = luc;
        m.luc = luc;
        let a = Arc::new(a);
        {
            let mut kho = c.kho.lock().unwrap();
            if kho.len() < 8 {
                kho.push(a.clone());
            }
        }
        (m.anh, m.o, m.loi) = (Some(a), o, None);
        m.stt += 1;
        m.q = q;
        m.nhip[dong].tre[(((cam::bay_gio() - luc) * 200.0).max(0.0) as usize).min(9)] += 1;
        if doi {
            m.tre_bam = (cam::bay_gio() - luc) * 1000.0;
            drop(m);
            tinh_ds(ch);
        } else {
            drop(m);
        }
        ch.bao_moi();
    }
}

/// Lưới chung của cả khung hình để so các khoanh với nhau: mỗi điểm chừng này pixel
const BUOC: usize = 4;

/// Một khoanh trên lưới chung, chỉ gồm mảnh liền có điểm đã hỏi.
struct Khoanh1 {
    /// Chỉ khác giấy mờ mờ: vật trong suốt, hoặc chỉ là bóng
    mo: bool,
    /// Vừa bị cắt bớt phần giấy: có khoanh khác gọn hơn thì lấy khoanh kia
    xen: bool,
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

/// Một lượt YOLO: cả bàn một lần, chỉ lấy vật có dính vào chỗ cần xem và chưa có trong `san`.
fn khoanh_yolo(k: &Mutex<yolo::Yolo>, a: &AnhYuv, san: &[Da], can: &[bool]) -> Result<Vec<(Da, f32, bool, Option<&'static str>)>, String> {
    let t0 = cam::bay_gio();
    let thay = k.lock().unwrap().nhin(a)?;
    let t1 = cam::bay_gio();
    let bw = RONG / O;
    let ra: Vec<_> = thay.iter().filter_map(|v| {
        let (x0, y0) = (v.hop[0] as usize / 2 * 2, v.hop[1] as usize / 2 * 2);
        let (w, h) = ((v.hop[2] as usize + 1).saturating_sub(x0) / 2, (v.hop[3] as usize + 1).saturating_sub(y0) / 2);
        let m: Vec<u8> = (0..w * h).map(|q| (v.t.tai((x0 + 2 * (q % w)) as f64, (y0 + 2 * (q / w)) as f64) > 0.0) as u8).collect();
        let d = vien_lon(&m, w, h, x0, y0)?;
        let dinh = d.iter().any(|p| can[(p.1.max(0.0) as usize / O).min(CAO / O - 1) * bw + (p.0.max(0.0) as usize / O).min(bw - 1)]);
        let co = san.iter().any(|s| { let (g, a, b) = chong(&d, s); g > 0.5 * (a + b - g) });
        (dinh && !co && dien_tich(&d).abs() > 150.0).then_some((d, v.tin, false, Some(v.ten)))
    }).collect();
    println!("  mạng: thấy {}, lấy {}, nhìn {:.0} ms, tất cả {:.0} ms", thay.len(), ra.len(), (t1 - t0) * 1e3, (cam::bay_gio() - t0) * 1e3);
    Ok(ra)
}

/// giu: viền của những vật không đổi, khỏi hỏi. xet: chỗ này của ảnh có cần xem lại không.
/// nhanh: vật đang động, chỉ hỏi vài lượt và không nhìn gần lại.
fn khoanh_het(k: &Mutex<khoanh::Khoanh>, a: &AnhYuv, c: &Canh, luoi_giay: &SoiLuoi, san: &[Da], can: &[bool], nhanh: bool, thoi: impl Fn() -> bool) -> Result<Option<(Vec<(Da, f32, bool)>, Vec<(f64, f64)>)>, String> {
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
    let vach = luoi_giay.soi(a);
    let (nhin, diem) = rayon::join(|| may.hoi(a, &o_nhin[0], &[]), || gop(&SoGiay::theo(a, &c.chuan, &luoi_giay.cho_giay(&vach)), &them));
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
    // chỗ chỉ hỏi cho khỏi sót, hay chỉ khác giấy mờ mờ, mà vạch kẻ quanh nó còn thấy gần đủ thì là giấy trống hay bóng đổ: khỏi hỏi
    let vach_o: Vec<((f64, f64), bool)> = vach.iter().map(|v| (chieu(&hi, v.0, v.1), v.2)).collect();
    // ô nào của tờ giấy còn thấy gần đủ vạch kẻ ở trong và sát quanh nó
    let (cot_g, hang_g) = (c.luoi.cot as usize, c.luoi.hang as usize);
    let o_giay: Vec<bool> = (0..cot_g * hang_g).map(|q| {
        let g = ((q % cot_g) as f64 + 0.5, (q / cot_g) as f64 + 0.5);
        let (thay, tong) = vach_o.iter().filter(|v| (v.0 .0 - g.0).hypot(v.0 .1 - g.1) < 1.2).fold((0, 0), |s, v| (s.0 + v.1 as usize, s.1 + 1));
        tong >= 4 && thay * 10 >= tong * 8
    }).collect();
    let cho_giay = |x: f64, y: f64| {
        let g = chieu(&hi, x, y);
        g.0 >= 0.0 && g.1 >= 0.0 && (g.0 as usize) < cot_g && (g.1 as usize) < hang_g && o_giay[g.1 as usize * cot_g + g.0 as usize] && tai(x, y).is_some_and(|d| d <= 0.5)
    };
    let truoc = hoi.len();
    hoi.retain(|p| p.0 > 0.5 || {
        let g = chieu(&hi, p.1, p.2);
        let (thay, tong) = vach_o.iter().filter(|v| (v.0 .0 - g.0).hypot(v.0 .1 - g.1) < QUANH_VACH).fold((0, 0), |s, v| (s.0 + v.1 as usize, s.1 + 1));
        tong < DU_VACH || thay * 10 < tong * 9
    });
    let bot = truoc - hoi.len();
    let mut ds: Vec<Khoanh1> = vec![];
    let mut nen: Vec<Khoanh1> = vec![];
    let mut co_san = vec![false; lw * lh];
    for v in san {
        let v: Da = v.iter().map(|p| (p.0 / BUOC as f64, p.1 / BUOC as f64)).collect();
        to_da_giac(&[v], lw, lh, 0, 0, |j, a, b| co_san[j * lw + a..j * lw + b].fill(true));
    }
    hoi.retain(|p| !co_san[(p.2 as usize / BUOC).min(lh - 1) * lw + (p.1 as usize / BUOC).min(lw - 1)]);
    let (mut t_hoi, mut t_xet, mut t_gan, mut so_luot, mut so_xen) = (0.0, 0.0, 0.0, 0usize, 0usize);
    let t_so = cam::bay_gio();
    for (io, o) in o_nhin.iter().enumerate() {
        let trong_o = |p: &(f32, f64, f64)| p.1 >= o.x0 && p.1 < o.x0 + o.canh && p.2 >= o.y0 && p.2 < o.y0 + o.canh;
        let mut con: Vec<_> = hoi.iter().copied().filter(trong_o).collect();
        // chỗ đã nằm trong một khoanh chắc chắn thì khỏi hỏi nữa
        let bo = |con: &mut Vec<(f32, f64, f64)>, ds: &[Khoanh1]| con.retain(|p| !ds.iter().any(|d| d.t.tin > 0.9 && !d.xen && d.b[(p.2 as usize / BUOC).min(lh - 1) * lw + (p.1 as usize / BUOC).min(lw - 1)]));
        bo(&mut con, &ds);
        con.retain(|p| p.0 > -5.0 || !nen.iter().any(|d| d.b[(p.2 as usize / BUOC).min(lh - 1) * lw + (p.1 as usize / BUOC).min(lw - 1)]));
        let mut dau = io > 0;
        // cột, hàng nào của lưới chung rơi vào cột, hàng nào của mặt nạ ở ô nhìn này
        let ung = |dai: usize, dau: f64, n: usize| -> Vec<(usize, usize)> {
            (0..dai).map(|x| (x, ((x as f64 + 0.5) * BUOC as f64 - dau) / o.canh * n as f64)).filter(|t| t.1 >= 0.0 && (t.1 as usize) < n).map(|t| (t.0, t.1 as usize)).collect()
        };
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
            let canh_mat = r.first().map_or(0, |t| t.canh);
            let (cot_o, hang_o) = (ung(lw, o.x0, canh_mat), ung(lh, o.y0, canh_mat));
            let mut cut = vec![false; lay.len()];
            let t1 = cam::bay_gio();
            // làm ngay trên luồng này: chia ra thì phải chờ nhóm luồng chung đang bận bám 60 hình/giây, có lúc hơn 100 ms
            let moi: Vec<(bool, Khoanh1)> = r.into_iter().enumerate().filter(|t| t.1.tin > 0.7).filter_map(|(i, t)| {
                let p = lay[i / 4];
                let mut t = t;
                let (mut m, _) = manh(&t, (p.1, p.2))?;
                // khoanh chắc thì nới hay siết ngưỡng cũng ra gần như vậy
                let (chat, long) = t.m.iter().zip(&m).fold((0, 0), |s, (v, b)| (s.0 + (*b && *v > 1.0) as usize, s.1 + (*b || *v > -1.0 && *v <= 0.0) as usize));
                let n = t.canh;
                // bị cắt ngang ở mép ô mà khung hình thì còn: để ô khác thấy trọn vật lo
                let cot = |x: usize| (0..n).filter(|j| m[j * n + x]).count();
                let hang = |y: usize| (0..n).filter(|i| m[y * n + i]).count();
                if o.x0 > 1.0 && cot(0) > 1 || o.x0 + o.canh < w - 1.0 && cot(n - 1) > 1 || o.y0 > 1.0 && hang(0) > 1 || o.y0 + o.canh < h - 1.0 && hang(n - 1) > 1 {
                    cut[i / 4] = true;
                    return None;
                }
                // các điểm của lưới chung nằm trong khoanh, từ trên xuống, trái sang phải
                let cac_diem = |m: &[bool]| -> Vec<usize> {
                    hang_o.iter().flat_map(|(y, j)| {
                        let d = &m[j * n..][..n];
                        cot_o.iter().filter(|c| d[c.1]).map(move |c| y * lw + c.0)
                    }).collect()
                };
                let mut trong = cac_diem(&m);
                let giay = trong.iter().filter(|q| cho_giay(((*q % lw) as f64 + 0.5) * BUOC as f64, ((*q / lw) as f64 + 0.5) * BUOC as f64)).count();
                let xen = giay >= 20 && giay as f64 > XEN_GIAY * trong.len() as f64;
                if xen && (giay as f64) < 0.8 * trong.len() as f64 {
                    let buoc = o.canh / n as f64;
                    for q in (0..n * n).filter(|q| m[*q]) {
                        if cho_giay(o.x0 + ((q % n) as f64 + 0.5) * buoc, o.y0 + ((q / n) as f64 + 0.5) * buoc) {
                            t.m[q] = -t.m[q].max(0.1);
                        }
                    }
                    m = manh(&t, (p.1, p.2))?.0;
                    trong = cac_diem(&m);
                }
                let mut b = vec![false; lw * lh];
                trong.iter().for_each(|q| b[*q] = true);
                let to = trong.len();
                let (mut tren, mut khac, mut dam) = (0usize, 0usize, 0usize);
                for q in &trong {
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
                let day = &trong[to - (to / 8).max(6).min(to)..];
                let chan = day.iter().filter(|q| {
                    let (x, y) = chieu(&hi, ((*q % lw) as f64 + 0.5) * BUOC as f64, ((*q / lw) as f64 + 0.5) * BUOC as f64);
                    (0.0..=luoi.0).contains(&x) && (0.0..=luoi.1).contains(&y)
                }).count() * 2 > day.len();
                // phần nằm trên giấy phải khác giấy trống, không thì đó là tờ giấy hay ô lưới
                // ảnh giấy trống có khi không còn đúng (đèn khác, camera dời), nhưng vạch kẻ còn thấy đúng chỗ thì chắc chắn là giấy
                let (con, doan) = con_vach(&vach, |x, y| b[(y as usize / BUOC).min(lh - 1) * lw + (x as usize / BUOC).min(lw - 1)]);
                let la_giay = doan >= DU_VACH && con > CON_VACH;
                let la_nen = la_giay || tren * 10 > to && (khac as f64) < 0.7 * tren as f64 || to * 5 > lw * lh;
                // tay thò vào từ ngoài: chạm mép ảnh mà phần lớn nằm ngoài giấy
                let mep = trong.iter().any(|q| q % lw < 2 || q % lw + 2 >= lw || q / lw < 2 || q / lw + 2 >= lh);
                if (mep || nhanh) && !la_nen && tren * 10 < to * 7 {
                    return None;
                }
                if to < 20 || la_nen && (t.tin < 0.85 || to * 50 < lw * lh) || !la_nen && (!chan || (chat as f64) < 0.4 * long as f64) {
                    return None;
                }
                Some((la_nen, Khoanh1 { mo: dam * 10 < tren * 3, xen, b, n: to, t: TraLoi { m: t.m.iter().zip(&m).map(|(v, b)| if *b { *v } else { -v.abs().max(0.1) }).collect(), ..t } }))
            }).collect();
            t_xet += cam::bay_gio() - t1;
            // hỏi rồi thì ô nhìn sau khỏi hỏi lại, trừ khi vật bị cắt ở mép ô này
            hoi.retain(|p| !lay.iter().zip(&cut).any(|(l, c)| l == p && !*c));
            for (la_nen, k) in moi {
                so_xen += (!la_nen && k.xen) as usize;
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
    ds.sort_by(|a, b| a.xen.cmp(&b.xen).then((b.n as f32 * b.t.tin.powi(4)).total_cmp(&(a.n as f32 * a.t.tin.powi(4)))));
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
        let xem_gan = !nhanh && cg <= 0.55 * sach.o.canh;
        let cho = |q: usize| (og.x0 + ((q % 96) as f64 + 0.5) * cg / 96.0, og.y0 + ((q / 96) as f64 + 0.5) * cg / 96.0);
        let truoc: Vec<bool> = if xem_gan { (0..96 * 96).map(cho).map(|(x, y)| sach.tai(x, y) > 0.0).collect() } else { vec![] };
        let cu = |t: &TraLoi| {
            let (mut c, mut hop) = (0, 0);
            for (q, s) in truoc.iter().enumerate() {
                let (x, y) = cho(q);
                let (p, q) = (t.tai(x, y) > 0.0, *s);
                c += (p && q) as usize;
                hop += (p || q) as usize;
            }
            c as f64 / hop.max(1) as f64
        };
        // ô nhìn vừa rồi đã đủ gần, hay đang vội, thì khỏi nhìn lại
        let t0 = cam::bay_gio();
        let gan = if xem_gan { k.lock().unwrap().hoi(a, &og, &[hop])? } else { vec![] };
        t_gan += cam::bay_gio() - t0;
        let gan = gan.into_iter().map(|t| (cu(&t), t)).max_by(|a, b| (a.0 + 0.2 * a.1.tin as f64).total_cmp(&(b.0 + 0.2 * b.1.tin as f64)));
        let (t, tin) = match gan {
            Some((c, t)) if c > 0.7 => { let s = t.tin; (t, s) }
            _ => { let s = sach.tin; (sach, s) }
        };
        ra.extend(lay_vien(&t, &og, a.w, a.h).map(|v| (v, tin, mo)));
    }
    println!("  {}: so giấy {:.0} ms, {so_luot} lượt hỏi {:.0} ms, tất cả {:.0} ms, xét {:.0} ms, nhìn gần {:.0} ms, bớt {bot} chỗ, cắt giấy {so_xen}", if nhanh { "nhanh" } else { "kỹ" }, (t_so - t_dau) * 1e3, t_hoi * 1e3, (cam::bay_gio() - t_dau) * 1e3, t_xet * 1e3, t_gan * 1e3);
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

/// Mảng lớn nhất của viền cũ mà không viền mới nào phủ tới, bỏ dải hẹp sát mép. None: chẳng thừa bao nhiêu.
fn phan_thua(cu: &Da, moi: &[Da]) -> Option<Da> {
    let (w, h) = (RONG / 2, CAO / 2);
    let to = |ds: &[&Da]| {
        let mut m = vec![0u8; w * h];
        for v in ds {
            to_da_giac(&[v.iter().map(|p| (p.0 / 2.0, p.1 / 2.0)).collect()], w, h, 0, 0, |j, x, y| m[j * w + x..j * w + y].fill(1));
        }
        m
    };
    let (mut m, phu) = (to(&[cu]), no(&to(&moi.iter().collect::<Vec<_>>()), w, h, 4, 4));
    m.iter_mut().zip(&phu).filter(|(_, p)| **p > 0).for_each(|(m, _)| *m = 0);
    let m = dao(&no(&dao(&m), w, h, 3, 3));
    vien_lon(&m, w, h, 0, 0).filter(|t| dien_tich(t).abs() > 0.1 * dien_tich(cu).abs())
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
fn nhap_mau(v: &mut [Vat], co: &[bool], quen: impl Fn(Dang) -> bool, khuat: impl Fn(&Vat) -> bool, a: &Arc<AnhYuv>, q: &Nho, hi: &M3) -> Vec<u64> {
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
        let mut n = Vat::moi(g, cu.tin, q, a, hi);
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

/// Hai viền trông như cùng một vật dù nằm khác chỗ: màu gần như nhau, chiếm chừng ấy chỗ trên giấy. Trả về độ lệch màu.
fn cung_dang(n: &Vat, x: &Vat) -> Option<f32> {
    let (a, b, l) = (dang(n)?, dang(x)?, lech_mau(&n.mau, &x.mau));
    let gan = |p: f64, q: f64| (0.6..1.7).contains(&(p / q.max(0.1)));
    (l < KHAC_MAU && gan(a.dai, b.dai) && gan(a.dai * a.rong, b.dai * b.rong)).then_some(l)
}

/// Hai viền chồng lên nhau quá nhiều thì chỉ là một vật: bỏ cái mới hơn, hay bỏ mẩu nằm gọn trong vật kia. Vật đã được khoanh riêng lúc yên thì không coi là mẩu.
fn bo_trung(ds: &mut Vec<Vat>) {
    let mut i = 0;
    while i < ds.len() {
        let trung = (0..ds.len()).filter(|j| *j != i).any(|j| {
            let (n, x) = (&ds[i], &ds[j]);
            if n.bam.che || x.bam.che {
                return false;
            }
            let (g, a, b) = chong(&n.v, &x.v);
            if g > 0.5 * (a + b - g) { (n.chac, -n.sinh) < (x.chac, -x.sinh) || (n.chac, n.sinh) == (x.chac, x.sinh) && n.ma > x.ma } else { !n.chac && a < b && g > 0.6 * a }
        });
        if trung {
            ds.remove(i);
        } else {
            i += 1;
        }
    }
}

/// Viền mới n có phải chính là vật x không: trùng nhau quá nửa, hoặc cỡ và màu gần như nhau. g, a, b: phần chung, diện tích của n, của x.
fn giong(n: &Vat, x: &Vat, g: f64, a: f64, b: f64) -> bool {
    g > 0.5 * (a + b - g) || (0.6..1.7).contains(&(a / b.max(1.0))) && lech_mau(&n.mau, &x.mau) < KHAC_MAU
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

/// AI thấy vật đã biết ra sao ở khung hình vừa xem.
#[derive(Clone, Copy, PartialEq)]
enum Lai {
    /// Chưa hỏi, hay bộ bám còn thấy rõ hơn AI
    Thoi,
    /// Bị che khuất, hay đã bị lấy đi
    Khuat,
    /// Vẫn nằm trong viền cũ
    Cu,
    /// Sang chỗ khác, hay đổi dáng: đã có viền mới
    Moi,
}

/// AI tìm lại những vật đang nhớ ở khung hình a, rồi sửa viền của chúng trong `v` cho đúng với khung đó. hoi: vật nào cần tìm.
fn tim_lai(t: Option<&edgetam::EdgeTam>, a: &Arc<AnhYuv>, q: &Nho, hi: &M3, v: &mut [Vat], hoi: &[bool]) -> Result<Vec<Lai>, String> {
    let mut can: Vec<(&mut Vat, usize)> = v.iter_mut().zip(hoi).enumerate().filter(|(_, (v, h))| **h && v.nho.is_some()).map(|(i, (v, _))| (v, i)).collect();
    let mut ra = vec![Lai::Thoi; hoi.len()];
    let Some(t) = t.filter(|_| !can.is_empty()) else { return Ok(ra) };
    let edgetam::Luot { thay: r, ms } = t.tim(a, &can.iter().filter_map(|v| v.0.nho.as_deref()).collect::<Vec<_>>())?;
    let t1 = cam::bay_gio();
    let l: Vec<(usize, Lai)> = can.par_iter_mut().zip(&r).map(|((v, i), r)| (*i, doi_chieu(v, r, a, q, hi))).collect();
    println!("  tìm lại {} vật: ảnh {:.0} ms, chờ {:.0} ms, AI {:.0} ms, viền {:.0} ms{}", r.len(), ms[0], ms[1], ms[2], (cam::bay_gio() - t1) * 1e3, l.iter().zip(&r).map(|((_, l), r)| format!(" | {:.1} {}", r.co, match l { Lai::Thoi => "bám", Lai::Khuat => "khuất", Lai::Cu => "chỗ cũ", Lai::Moi => "chỗ mới" })).collect::<String>());
    l.into_iter().for_each(|(i, l)| ra[i] = l);
    Ok(ra)
}

/// So chỗ AI thấy vật với viền đang có, sửa viền nếu vật đã đi.
fn doi_chieu(v: &mut Vat, r: &edgetam::Thay, a: &Arc<AnhYuv>, q: &Nho, hi: &M3) -> Lai {
    let dem = |m: &[u8]| m.iter().filter(|m| **m > 0).count();
    let thay = if r.co > 0.0 { r.mat_na() } else { None };
    let Some(((x0, y0), bw, bh, m)) = thay.filter(|t| 4.0 * dem(&t.3) as f64 > MAU_HO * dien_tich(&v.v).abs()) else {
        // bộ bám còn thấy gần đủ mép của nó thì nghe bộ bám
        if v.vang.is_none() && !v.bam.che && v.bam.con_thay(q) > 0.6 {
            return Lai::Thoi;
        }
        (v.bam.the, v.bam.che) = (v.neo, true);
        return Lai::Khuat;
    };
    if let Some(n) = v.nho.as_mut().filter(|_| r.tin > 0.5) {
        Arc::make_mut(n).them(r);
    }
    let (w, h) = (a.w / 4, a.h / 4);
    let (mut cu, mut moi) = (vec![0u8; w * h], vec![0u8; w * h]);
    to_da_giac(&[v.v.iter().map(|p| (p.0 / 4.0, p.1 / 4.0)).collect()], w, h, 0, 0, |j, x, y| cu[j * w + x..j * w + y].fill(1));
    for (j, i) in (0..bh / 2).flat_map(|j| (0..bw / 2).map(move |i| (j, i))) {
        moi[(y0 / 4 + j) * w + x0 / 4 + i] = m[2 * j * bw + 2 * i];
    }
    let cu = no(&cu, w, h, 3, 3);
    let loi = moi.iter().zip(&cu).filter(|(m, c)| **m > 0 && **c == 0).count() as f64;
    if v.vang.is_none() && loi < LOI_RA * dem(&moi) as f64 {
        v.neo = v.bam.the;
        return Lai::Cu;
    }
    let Some(d) = vien_lien(&m, bw, bh, x0, y0, v, hi) else { return Lai::Thoi };
    let mut n = Vat::moi(d, r.tin, q, a, hi);
    (n.ma, n.so, n.sinh, n.mo, n.mau, n.nho, n.can_nho, n.chac) = (v.ma, v.so, v.sinh, v.mo, v.mau, v.nho.take(), v.can_nho.take(), v.chac);
    *v = n;
    Lai::Moi
}

/// Viền của vật từ mặt nạ. Tay cầm ngang làm nó đứt thành mấy khúc thì nối lại bằng bao lồi, nếu dáng cũ của nó vốn lồi.
fn vien_lien(m: &[u8], bw: usize, bh: usize, x0: usize, y0: usize, cu: &Vat, hi: &M3) -> Option<Da> {
    let loi = dien_tich(&cu.goc).abs() > 0.8 * dien_tich(&bao_loi(&mut cu.goc.clone())).abs();
    let (nh, vung) = danh_so(m, bw, bh, true);
    let dai = hop_nho(&cu.giay).map_or(0.0, |h| h[2]);
    let mut thu: Vec<usize> = (0..vung.len()).collect();
    thu.sort_by_key(|k| std::cmp::Reverse(vung[*k].n));
    let mut b: Da = vec![];
    let mut noi = 0;
    for k in thu.iter().filter(|_| loi) {
        let la = |v: &u32| *v == *k as u32 + 1;
        let mut p = b.clone();
        p.extend(nh.chunks_exact(bw).enumerate().filter_map(|(j, r)| Some((j, r.iter().position(la)?, r.iter().rposition(la)?))).flat_map(|(j, a, b)| [a, b].map(|i| ((x0 + 2 * i) as f64, (y0 + 2 * j) as f64))));
        let g = bao_loi(&mut p);
        // vật không thể dài hơn chính nó: mảnh ở xa là nhận nhầm
        if b.is_empty() || hop_nho(&g.iter().map(|p| chieu(hi, p.0, p.1)).collect()).is_some_and(|h| h[2] < 1.2 * dai) {
            b = g;
            noi += 1;
        }
    }
    if noi < 2 {
        return vien_lon(m, bw, bh, x0, y0);
    }
    // các điểm cách nhau chừng 4 pixel như mọi viền khác
    let mut ra = vec![];
    for i in 0..b.len() {
        let (p, q) = (b[i], b[(i + 1) % b.len()]);
        let n = ((q.0 - p.0).hypot(q.1 - p.1) / 4.0).ceil().max(1.0);
        ra.extend((0..n as usize).map(|k| (p.0 + (q.0 - p.0) * k as f64 / n, p.1 + (q.1 - p.1) * k as f64 / n)));
    }
    (ra.len() >= 6).then_some(ra)
}

/// Ghi nhớ những vật vừa được khoanh từ đầu, để lúc có gì động thì AI tìm lại được.
fn ghi_nho(cam: &Cam, t: Option<&edgetam::EdgeTam>) -> Result<(), String> {
    let Some(t) = t else {
        let m = &mut *cam.m.lock().unwrap();
        m.vat.iter_mut().chain(&mut m.vang).for_each(|v| v.can_nho = None);
        return Ok(());
    };
    loop {
        // mỗi lượt lo những vật khoanh trên cùng một khung hình
        let (a, ds) = {
            let m = cam.m.lock().unwrap();
            let Some(a) = m.vat.iter().chain(&m.vang).find_map(|v| v.can_nho.clone()) else { return Ok(()) };
            let ds: Vec<(u64, Da)> = m.vat.iter().chain(&m.vang).filter(|v| v.can_nho.as_ref().is_some_and(|b| Arc::ptr_eq(&a, b))).map(|v| (v.ma, v.goc.clone())).collect();
            (a, ds)
        };
        let r = t.ghi_nho(&a, &ds.iter().map(|d| &d.1[..]).collect::<Vec<_>>())?;
        let mut m = cam.m.lock().unwrap();
        let m = &mut *m;
        for ((ma, _), n) in ds.into_iter().zip(r) {
            if let Some(v) = m.vat.iter_mut().chain(&mut m.vang).find(|v| v.ma == ma && v.can_nho.as_ref().is_some_and(|b| Arc::ptr_eq(&a, b))) {
                (v.nho, v.can_nho) = (Some(Arc::new(n)), None);
            }
        }
    }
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
    // camera nào chưa biết chắc tờ giấy ở đâu thì đứng ngoài
    let tin: Vec<bool> = m.iter().map(|m| m.tin()).collect();
    let mut hs: Vec<Option<M3>> = m.iter().map(|m| m.hi.filter(|_| m.tin()).map(|h| nghich_dao(&h))).collect();
    hs.resize(2, None);
    // hai camera đều yên và đã khoanh kỹ xong
    let yen = m.iter().zip(&c.cam).filter(|(_, c)| !c.tat).all(|(m, _)| m.moc.is_some() && !m.khac && gio - m.yen_tu > YEN && !m.ban.iter().chain(&m.cho).any(|b| *b));
    let nen: Vec<_> = m.iter().map(|m| (m.anh.clone(), m.q.clone(), m.hi)).collect();
    let (a, b) = m.split_at_mut(1);
    // chỉ có một camera thì coi như camera kia đang có mà không thấy gì, để mọi việc phía sau đi cùng một đường
    let mut khong = Mat::default();
    let (a, mut b) = (&mut a[0].vat, Some(match b.first_mut() { Some(m) => &mut **m, None => &mut khong }));
    let mut cap = vec![];
    if let Some(b) = b.as_ref().filter(|_| tin.iter().all(|t| *t)) {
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
    // lúc động thì camera này thấy trước camera kia một chút, hai vết chưa kịp chồng lên nhau: hai vật đang mang cùng một số thì vẫn là một cặp. Yên rồi mới xét lại
    if let Some(b) = b.as_ref().filter(|_| !yen) {
        for (i, p) in a.iter().enumerate().filter(|p| p.1.so > 0) {
            if let Some(j) = b.vat.iter().position(|q| q.so == p.so) {
                let g = if p.bam.che { b.vat[j].giay.clone() } else { p.giay.clone() };
                cap.push((9.0, i, j, g));
            }
        }
    }
    cap.sort_by(|a, b| b.0.total_cmp(&a.0));
    let (mut da, mut db) = (vec![!tin[0]; a.len()], vec![!tin[tin.len() - 1]; b.as_ref().map_or(0, |b| b.vat.len())]);
    let mut nhom: Vec<(Option<usize>, Option<usize>, Da)> = vec![];
    for (_, i, j, g) in cap {
        if !da[i] && !db[j] {
            (da[i], db[j]) = (true, true);
            nhom.push((Some(i), Some(j), g));
        }
    }
    // cả chỗ vật đứng nằm gọn trong ảnh của camera kia
    let thay = |v: &Vat, kia: &Option<M3>| kia.is_some_and(|kia| v.giay.iter().all(|p| {
        let (x, y) = chieu(&kia, p.0, p.1);
        x > 10.0 && y > 10.0 && x < RONG as f64 - 10.0 && y < CAO as f64 - 10.0
    }));
    let mut nhap: Vec<u64> = vec![];
    if let Some(b) = b.as_mut().filter(|_| yen) {
        for (thu, v, co) in [(0, &mut *a, &mut da), (1, &mut b.vat, &mut db)] {
            if let Some((Some(anh), q, Some(hi))) = nen.get(thu) {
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
    let that = |v: &Vat, kia: &Option<M3>, ben_kia: &[Vat]| {
        v.so > 0 || !thay(v, kia) || dien_tich(&v.giay).abs() > 5.0 && v.tin > 0.8 || ben_kia.iter().any(|k| {
            // bên kia khoanh dính nó vào một vật khác
            let g = giao_loi(&v.giay, &k.giay);
            g.len() > 2 && dien_tich(&g).abs() > 0.3 * dien_tich(&v.giay).abs()
        })
    };
    if let Some(b) = b.as_mut() {
        (0..a.len()).filter(|i| !da[*i] && that(&a[*i], &hs[1], &b.vat)).for_each(|i| nhom.push((Some(i), None, a[i].giay.clone())));
        (0..b.vat.len()).filter(|j| !db[*j] && that(&b.vat[*j], &hs[0], a)).for_each(|j| nhom.push((None, Some(j), b.vat[j].giay.clone())));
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
    let mut vet: BTreeMap<u32, Vec<(bool, Da)>> = BTreeMap::new();
    for cam in &c.cam {
        let m = cam.m.lock().unwrap();
        m.vat.iter().filter(|v| v.so > 0 && m.tin()).for_each(|v| vet.entry(v.so).or_default().push((v.bam.che, v.giay.clone())));
    }
    let r = |v: f64| (v * 100.0).round() / 100.0;
    let ra = vet.into_iter().filter_map(|(so, mut v)| {
        // camera nào đang bị che thì nghe camera kia
        if v.iter().any(|v| !v.0) {
            v.retain(|v| !v.0);
        }
        let v: Vec<Da> = v.into_iter().map(|v| v.1).collect();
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
fn luong_ai(c: &Chung, cam: &Cam, k: &May, t_ai: Option<&edgetam::EdgeTam>) -> Result<(), String> {
    let co_tam = t_ai;
    let (bw, bh) = (RONG / O, CAO / O);
    let thu = c.cam.iter().position(|x| std::ptr::eq(x, cam)).unwrap_or(0);
    let mut giay: Option<Giay> = None;
    let mut lan_tim = 0.0;
    // tìm giấy hỏng mấy lần liền thì giãn ra, kẻo chiếm máy suốt lúc tờ giấy bị cất đi
    let (mut hong, mut cho_toi, mut lan_soat) = (0usize, 0.0, 0.0);
    // hình lúc tìm hỏng lần gần nhất, và lúc nào thì xem nó đã đổi chưa. Chỉ xem phần camera có đưa hình, trừ mép
    let (mut o_hong, mut xem_toi) = (Vec::<f32>::new(), 0.0);
    // mấy lần liền phải giữ nguyên chỗ cũ vì không so được mảng nào, và tới lúc nào mới tìm kỹ lại
    let (mut giu, mut giu_toi) = (0usize, 0.0);
    let co_hinh: Vec<bool> = (0..bw * bh).map(|q| {
        let ([x0, y0, w, h], x, y) = (cam::NHANH, q % bw * O, q / bw * O);
        x >= x0 + 2 * O && y >= y0 + 2 * O && x + 3 * O <= x0 + w && y + 3 * O <= y0 + h
    }).collect();
    nhuong(5);
    while !DUNG.load(Ordering::Relaxed) {
        let t_ai = co_tam.filter(|_| TAM.load(Ordering::Relaxed));
        let dang_dong = |m: &Mat| m.khac && m.moc.is_some() && cam::bay_gio() - m.yen_tu < YEN;
        let da = *c.moi.0.lock().unwrap();
        let kia_dong = c.cam.iter().any(|c| !std::ptr::eq(c, cam) && dang_dong(&c.m.lock().unwrap()));
        let viec = {
            let mut m = cam.m.lock().unwrap();
            let ca_yen = cam::bay_gio() - m.yen_tu > YEN;
            let yen = !(kia_dong && m.moc.is_some()) && ca_yen;
            let co_cho = m.cho.iter().any(|b| *b);
            let yen_o = if co_cho { yen_o(&m.dong_o, m.luc) } else { vec![] };
            // chỗ nào vừa yên thì tìm nhanh vật ở đó ngay, dù chỗ khác còn động. Yên hết rồi mới khoanh kỹ
            let tim = m.moc.is_some() && (cam::bay_gio() - m.yen_tu > YEN || m.luc - lan_tim > if matches!(k, May::Yolo(_)) { NHIP_TIM_YOLO } else { NHIP_TIM }) && m.cho.iter().zip(&yen_o).zip(&m.tay).any(|((a, b), t)| *a && *b && !*t);
            // chỗ có tay thì để đó, tay rút ra mới khoanh
            let ho = |v: &[bool]| v.iter().zip(&m.tay).any(|(b, t)| *b && !*t);
            let ky = yen && !ho(&m.cho) && (m.khac || ho(&m.ban));
            // tờ giấy mất dấu thì tìm ngay, không đợi yên. Còn không thì lâu lâu soát lại: giấy nhích vài pixel không đủ để thấy có gì đổi
            let gio = cam::bay_gio();
            let mat = m.loi_giay.is_some() || giay.is_none();
            let soat = mat || m.nghi && ca_yen || gio - lan_soat > if ca_yen { NHIP_SOAT.0 } else { NHIP_SOAT.1 };
            let theo = m.khac && m.moc.is_some();
            let duoc_tim = !mat || gio > cho_toi || gio > xem_toi && {
                xem_toi = gio + CHO_TIM[0];
                so_o(&m.o, &o_hong, &co_hinh) > 3
            };
            m.anh.clone().filter(|_| duoc_tim && (ky || tim || soat || theo)).map(|a| (ca_yen, soat, theo, tim, a, m.o.clone(), m.luc, ky, [&m.vat[..], &m.vang[..]].concat(), m.moc.clone(), std::mem::take(&mut m.ban), m.q.clone(), m.cho.clone(), yen_o, m.tay.clone()))
        };
        let Some((ca_yen, soat, theo, tim, a, o, luc, ky, cu_vat, moc, mut ban, q, mut cho, yen_o, tay)) = viec else {
            ghi_nho(cam, t_ai)?;
            // có khung mới thì dậy. Vừa yên thì phải khoanh kỹ đúng lúc; các việc hẹn giờ khác thì xem lại mỗi 50 ms
            let con = YEN - (cam::bay_gio() - cam.m.lock().unwrap().yen_tu);
            c.cho_moi(da, if con > 0.0 { con.clamp(0.003, 0.05) } else { 0.05 });
            continue;
        };
        let t = cam::bay_gio();
        if ky || tim || soat {
            // toạ độ chỉ đúng khi biết chắc tờ giấy đang ở đâu: soát trước đã
            let truoc = cam.m.lock().unwrap().tin();
            let khoan = cam::bay_gio() < giu_toi;
            let mut soat = || soat_giay(c, thu, &mut giay, &a, ca_yen, khoan);
            let r = if hong.max(giu) < TIM_NHE { soat() } else { c.tho.install(soat) };
            lan_soat = cam::bay_gio();
            match r {
                Soat::Giu if khoan => {}
                Soat::Giu => {
                    giu_toi = lan_soat + CHO_TIM[(giu + 2).min(CHO_TIM.len() - 1)];
                    giu += 1;
                }
                Soat::Doi => {}
                _ => (giu, giu_toi) = (0, 0.0),
            }
            match r {
                Soat::Yen | Soat::Giu => {
                    (hong, cho_toi) = (0, 0.0);
                    // nãy giờ camera này đứng ngoài, giờ chắc chỗ tờ giấy rồi thì ghép các vật với camera kia.
                    // Vật lúc vừa khoanh thì chưa đủ lâu để cấp số; cảnh đứng yên thì không còn dịp nào khác, nên xét lại ở đây
                    let cho_so = cam.m.lock().unwrap().vat.iter().any(|v| v.so == 0 && cam::bay_gio() - v.sinh > 0.7);
                    if !truoc || cho_so {
                        ghep(c);
                    }
                }
                Soat::Moi => {
                    (hong, cho_toi) = (0, 0.0);
                    continue;
                }
                Soat::Doi => {
                    cam.m.lock().unwrap().ban = ban;
                    std::thread::sleep(Duration::from_millis(30));
                    continue;
                }
                Soat::Mat => {
                    cho_toi = lan_soat + CHO_TIM[hong.min(if hong < MAT_LAU { 1 } else { 4 })];
                    hong += 1;
                    (o_hong, xem_toi) = (o, lan_soat + CHO_TIM[0]);
                    continue;
                }
            }
            if !(ky || tim || theo) {
                cam.m.lock().unwrap().ban = ban;
                if let Some(t) = giay.as_mut().filter(|t| t.thieu && ca_yen) {
                    t.them_mau(&cam.g);
                }
                continue;
            }
        }
        let Some(gi) = giay.as_mut() else { continue };
        gi.dung_canh(&cam.g, &a);
        let gi = &*gi;
        let (cc, luoi_giay, trong) = (&gi.canh.as_ref().unwrap().0, &gi.soi, &gi.trong);
        ban.resize(bw * bh, false);
        cho.resize(bw * bh, false);
        // chỗ đổi so với lần xem trước
        let mut doi = vec![false; bw * bh];
        match &moc {
            None => ban.clone_from(trong),
            Some(g) => {
                for q in o_doi(&o, g, trong) {
                    let (x, y) = (q % bw, q / bw);
                    (y.saturating_sub(1)..(y + 2).min(bh)).for_each(|j| doi[j * bw + x.saturating_sub(1)..j * bw + (x + 2).min(bw)].fill(true));
                }
            }
        }
        for q in (0..bw * bh).filter(|q| doi[*q]) {
            (ban[q], cho[q]) = (true, true);
        }
        let vung: Vec<bool> = cho.iter().enumerate().map(|(q, c)| *c && yen_o.get(q) == Some(&true) && !tay[q]).collect();
        let hoi_lai = if ky { &ban } else { &doi };
        let o_cua = |v: &Vat| v.v.iter().map(|p| (p.1.max(0.0) as usize / O).min(bh - 1) * bw + (p.0.max(0.0) as usize / O).min(bw - 1)).collect::<Vec<_>>();
        // vật bị đụng tới thì AI tìm lại nó. Vật đang khuất thì lúc nào cũng tìm: có khi nó đã được mang sang chỗ khác
        // Có đổi ở sát bên mà bản thân vật còn thấy gần đủ mép, đúng chỗ AI đã xác nhận, thì khỏi hỏi: câu trả lời chỉ là "chỗ cũ"
        let hoi: Vec<bool> = cu_vat.iter().map(|v| v.vang.is_some() || v.bam.che || o_cua(v).iter().any(|q| hoi_lai[*q]) && !v.nam_yen(&q)).collect();
        let hi = gi.hi;
        // mọi vật ở đúng khung hình này, theo AI
        let mut nay = cu_vat.clone();
        let lai = tim_lai(t_ai, &a, &q, &hi, &mut nay, &hoi)?;
        nay.iter_mut().zip(&lai).filter(|(_, l)| **l != Lai::Thoi).for_each(|(v, _)| v.dat(&hi));
        // vật không còn ở chỗ cũ: chỗ đó giờ nhìn thấy rõ là giấy trống
        let het: Vec<bool> = (0..nay.len()).map(|i| nay[i].vang.is_none() && (lai[i] == Lai::Khuat || lai[i] == Lai::Thoi && nay[i].bam.che) && la_giay(&a, &cc.chuan, &nay[i].v) == Some(true)).collect();
        let mat = |i: usize| lai[i] == Lai::Khuat || het[i] || nay[i].vang.is_some() && lai[i] == Lai::Thoi;
        // bước một: đưa ngay chỗ mới của các vật đã biết lên màn hình, rồi mới đi tìm vật mới
        let luoi = (cc.luoi.cot as f64, cc.luoi.hang as f64);
        let co_theo = het.iter().any(|h| *h) || lai.iter().any(|l| *l != Lai::Thoi);
        {
            let mut m = cam.m.lock().unwrap();
            m.hi = Some(hi);
            let gio = m.q.clone();
            let (mut ra, mut vang): (Vec<Vat>, Vec<Vat>) = (vec![], vec![]);
            let (cu, xa) = (std::mem::take(&mut m.vat), std::mem::take(&mut m.vang));
            for mut v in cu.into_iter().chain(xa) {
                // vật vừa được nhập thêm mẩu trong lúc AI chạy: để nguyên
                let cung = |c: &Vat| c.ma == v.ma && c.can_nho.as_ref().map(Arc::as_ptr) == v.can_nho.as_ref().map(Arc::as_ptr);
                let Some(i) = cu_vat.iter().position(cung) else {
                    if v.vang.is_some() { vang.push(v) } else { ra.push(v) }
                    continue;
                };
                match lai[i] {
                    // trong lúc AI chạy thì vật đã đi tiếp: dời viền mới tới chỗ bộ bám đang thấy
                    Lai::Moi => {
                        let mut n = nay[i].clone();
                        n.so = v.so;
                        if v.vang.is_none() {
                            n.bam.duoi_kip(&cu_vat[i].bam, &v.bam);
                        }
                        n.bam.theo_xa(&gio);
                        n.dat(&hi);
                        ra.push(n);
                    }
                    _ if v.vang.is_some() => {
                        if v.vang.is_some_and(|t| luc - t < NHO_VANG) {
                            vang.push(v);
                        }
                    }
                    _ if het[i] => {
                        (v.vang, v.nho) = (Some(luc), nay[i].nho.clone());
                        vang.push(v);
                    }
                    Lai::Thoi => ra.push(v),
                    Lai::Khuat | Lai::Cu => {
                        if lai[i] == Lai::Khuat {
                            v.bam = nay[i].bam.clone();
                            v.dat(&hi);
                        }
                        (v.nho, v.neo) = (nay[i].nho.clone(), nay[i].neo);
                        ra.push(v);
                    }
                }
            }
            bo_trung(&mut ra);
            // được cầm ra khỏi lưới: thôi hiện, nhưng còn nhớ để lúc nó về thì nhận lại
            for mut v in std::mem::take(&mut ra) {
                if dung_tren_luoi(&v.v, &hi, luoi) {
                    ra.push(v);
                } else if v.nho.is_some() {
                    v.vang = Some(luc);
                    vang.push(v);
                }
            }
            (m.vat, m.vang) = (ra, vang);
            (m.cho, m.ban, m.moc, m.khac) = (cho.clone(), ban.clone(), Some(o), false);
            if co_theo {
                m.ms = (cam::bay_gio() - t) * 1000.0;
                m.tre = (cam::bay_gio() - luc) * 1000.0;
                m.lan += 1;
                println!("Cam {}: {} viền, {} vật vắng, trễ {:.0} ms", cam.g.so, m.vat.len(), m.vang.len(), m.tre);
            }
        }
        c.bao_moi();
        if co_theo {
            ghep(c);
        }
        if !(ky || tim) {
            continue;
        }
        // bước hai: khoanh từ đầu những chỗ vừa đổi mà nay đã yên. Chỗ của từng vật đã yên chưa?
        let yen_cho: Vec<bool> = nay.iter().map(|v| { let o = o_cua(v); !o.iter().any(|q| tay[*q]) && (ky || o.iter().filter(|q| yen_o[**q]).count() * 10 > o.len() * 9) }).collect();
        // vật cũ nằm ngay chỗ đó cũng khoanh lại cho viền sắc
        let chon: Vec<bool> = if ky { ban.iter().zip(&tay).map(|(b, t)| *b && !*t).collect() } else { vung.clone() };
        let xem_lai: Vec<bool> = (0..nay.len()).map(|i| yen_cho[i] && !mat(i) && o_cua(&nay[i]).iter().any(|q| chon[*q])).collect();
        if tim {
            lan_tim = luc;
        }
        let mut can = chon.clone();
        for v in nay.iter().zip(&xem_lai).filter(|v| *v.1).map(|v| v.0) {
            let b = khung(&v.v).map(|t| t.max(0.0) as usize / O);
            (b[1].min(bh - 1)..=b[3].min(bh - 1)).for_each(|j| can[j * bw + b[0].min(bw - 1)..=j * bw + b[2].min(bw - 1)].fill(true));
        }
        let vs: Vec<Da> = (0..nay.len()).filter(|i| !xem_lai[*i] && !mat(*i)).map(|i| nay[i].v.clone()).collect();
        // có gì động lại, ở camera nào cũng vậy, thì bỏ dở việc khoanh kỹ mà theo ngay
        let thoi = || c.cam.iter().any(|c| c.m.try_lock().is_ok_and(|m| dang_dong(&m)));
        let (mut moi, sot): (Vec<(Da, f32, bool, Option<&'static str>)>, Vec<(f64, f64)>) = match k {
            May::Yolo(k) => (khoanh_yolo(k, &a, &vs, &can)?, vec![]),
            May::Sam(k) => {
                let Some((v, sot)) = khoanh_het(k, &a, cc, luoi_giay, &vs, &can, !ky, thoi)? else { continue };
                (v.into_iter().map(|(v, tin, mo)| (v, tin, mo, None)).collect(), sot)
            }
        };
        {
            // mẩu lớn xét trước: nó nhận lại số của vật cũ
            moi.sort_by(|a, b| dien_tich(&b.0).abs().total_cmp(&dien_tich(&a.0).abs()));
            // mảng lớn mà mờ: vật trong suốt đã biết thì nhận, không thì có thể chỉ là bóng tay trên giấy
            let moi: Vec<(Vat, bool)> = moi.into_iter().map(|(v, tin, mo, ten)| {
                let mut v = Vat::moi(v, tin, &q, &a, &hi);
                v.dat(&hi);
                (v.mo, v.chac, v.ten) = (mo, ky, ten);
                let la = mo && dien_tich(&v.giay).abs() > 20.0 && !dang(&v).is_some_and(|d| c.nho.lock().unwrap().quen(thu, d));
                (v, la)
            }).collect();
            // chỗ của vật này đang có thứ khác nằm đè lên không
            let bi_de = |i: usize| {
                let x = &nay[i];
                let de = |n: &Vat| {
                    let (g, to, be) = chong(&n.v, &x.v);
                    g > 0.5 * be && !giong(n, x, g, to, be)
                };
                moi.iter().any(|n| de(&n.0)) || (0..nay.len()).any(|j| j != i && !mat(j) && de(&nay[j]))
            };
            let di: Vec<u64> = (0..nay.len()).filter(|i| (lai[*i] == Lai::Khuat || t_ai.is_none() && nay[*i].bam.che) && nay[*i].vang.is_none() && !het[*i] && yen_cho[*i] && !bi_de(*i)).map(|i| nay[i].ma).collect();
            let vien_moi: Vec<Da> = moi.iter().map(|n| n.0.v.clone()).collect();
            // vật cũ đã được thay bằng viền nhỏ hơn trong lượt này
            let mut thay: Vec<u64> = vec![];
            let mut m = cam.m.lock().unwrap();
            let gio = m.q.clone();
            let (mut ra, mut vang) = (std::mem::take(&mut m.vat), std::mem::take(&mut m.vang));
            // chỗ đã yên mà không thấy vật, cũng không có gì đè lên: nó đã rời chỗ
            for mut v in std::mem::take(&mut ra) {
                if v.bam.che && di.contains(&v.ma) {
                    v.vang = Some(luc);
                    vang.push(v);
                } else {
                    ra.push(v);
                }
            }
            for (mut n, la) in moi {
                let o = o_cua(&n);
                if o.iter().filter(|q| tay[**q]).count() * 5 > o.len() {
                    continue;
                }
                if !ky {
                    // mẩu dính liền một vật đã biết thì là đầu bút, đầu ống tiêm
                    if la || (0..nay.len()).any(|i| !xem_lai[i] && !mat(i) && dinh_lien(&n.goc, &nay[i].v)) {
                        continue;
                    }
                }
                let mut dinh: Vec<(f64, &Vat)> = vec![];
                let mut to = 0.0;
                for (i, x) in nay.iter().enumerate().filter(|(i, _)| xem_lai[*i] || lai[*i] == Lai::Khuat && !het[*i] && yen_cho[*i]) {
                    let (g, a, b) = chong(&n.v, &x.v);
                    to = a;
                    // thứ khác nằm đè lên vật đang khuất thì không được lấy số của nó
                    if g > 0.5 * a.min(b) && (lai[i] != Lai::Khuat || giong(&n, x, g, a, b)) {
                        dinh.push((b, x));
                    }
                }
                // hai vật nằm sát nhau mà lần này khoanh dính làm một: giữ hai viền đang có
                if dinh.iter().filter(|d| d.1.chac && ra.iter().any(|v| v.ma == d.1.ma)).count() > 1 {
                    continue;
                }
                if let Some((b, x)) = dinh.iter().max_by(|a, b| a.0.total_cmp(&b.0)) {
                    // chỉ là một mẩu của vật đã có. Trừ khi phần thừa của viền cũ giờ là giấy trống: viền cũ mới là viền sai (dính tay lúc vật đang dời)
                    let nho_hon = to < 0.7 * b && ra.iter().any(|v| v.ma == x.ma);
                    let da_thay = thay.contains(&x.ma);
                    if nho_hon && !da_thay && !(ky && phan_thua(&x.v, &vien_moi).is_some_and(|t| la_giay(&a, &cc.chuan, &t) == Some(true))) {
                        continue;
                    }
                    // mẩu thứ hai trong viền cũ ấy là vật riêng, để nó mang số mới
                    if !da_thay {
                        if nho_hon {
                            thay.push(x.ma);
                            println!("  viền cũ thừa ra giấy trống: thay bằng viền mới, còn {:.0}%", 100.0 * to / b);
                        }
                        (n.so, n.ma, n.sinh, n.nho, n.chac) = (x.so, x.ma, x.sinh, x.nho.clone(), n.chac || x.chac);
                        ra.retain(|v| !dinh.iter().any(|d| d.1.ma == v.ma));
                    }
                } else {
                    // chỗ này trước không có gì: chính là vật vừa rời chỗ kia, nếu trông giống
                    let cu = |v: &Vat| cung_dang(&n, v).map(|l| (l, v.ma));
                    let x = vang.iter().filter_map(cu).chain(ra.iter().filter(|v| v.bam.che).filter_map(cu)).min_by(|a, b| a.0.total_cmp(&b.0));
                    if let Some((_, ma)) = x {
                        let x = vang.iter().chain(&ra).find(|v| v.ma == ma).unwrap();
                        (n.so, n.ma, n.sinh, n.nho, n.chac) = (x.so, x.ma, x.sinh, x.nho.clone(), n.chac || x.chac);
                        vang.retain(|v| v.ma != ma);
                        ra.retain(|v| v.ma != ma);
                    }
                }
                n.bam.theo_xa(&gio);
                n.dat(&hi);
                // mẩu vụn, hay thứ không đứng trên lưới thì bỏ
                if dien_tich(&n.giay).abs() > VUN && dung_tren_luoi(&n.v, &hi, luoi) {
                    ra.push(n);
                }
            }
            bo_trung(&mut ra);
            (m.vat, m.vang) = (ra, vang);
            m.cho = if ky { cho.iter().zip(&tay).map(|(c, t)| *c && *t).collect() } else { cho.iter().zip(&vung).map(|(c, v)| *c && !(tim && *v)).collect() };
            // còn tay động thì chỗ sót để lượt sau; yên cả rồi thì lượt khoanh kỹ lo
            if tim && cam::bay_gio() - m.yen_tu < YEN {
                sot.iter().for_each(|p| m.cho[(p.1 as usize / O).min(bh - 1) * bw + (p.0 as usize / O).min(bw - 1)] = true);
            }
            if ky {
                m.ban = ban.iter().zip(&tay).map(|(b, t)| *b && *t).collect();
            }
            m.lan += 1;
            println!("Cam {}: {} viền sau khi khoanh lại, {:.0} ms", cam.g.so, m.vat.len(), (cam::bay_gio() - t) * 1000.0);
        }
        ghep(c);
        c.bao_moi();
        ghi_nho(cam, t_ai)?;
    }
    Ok(())
}

fn tt_cam(c: &Cam, m: &Mat) -> Value {
    json!({"so": c.g.so, "fps": m.fps.round(), "loi": m.loi.as_ref().or(m.loi_giay.as_ref()), "ms": m.ms.round(), "tre": m.tre.round(), "bam": m.tre_bam.round(), "lan": m.lan, "dong": cam::bay_gio() - m.yen_tu < YEN, "khac": m.khac,
        "toi": c.toi.load(Ordering::Relaxed), "toi_som": c.toi_som.load(Ordering::Relaxed), "bo_qua": c.bo_qua.load(Ordering::Relaxed), "nan": if m.nan_gpu { "gpu" } else { "cpu" }, "nhip": m.nhip.iter().map(|n| json!({"cach": n.cach, "tre": n.tre})).collect::<Vec<_>>(),
        "hi": m.hi.map(|h| h.to_vec()), "vat": m.vat.iter().filter(|v| v.so > 0).map(|v| json!({"so": v.so, "tin": v.tin, "ten": v.ten, "che": v.bam.che, "v": v.v.iter().map(|p| [p.0.round(), p.1.round()]).collect::<Vec<_>>()})).collect::<Vec<_>>()})
}

fn trang_thai(c: &Chung) -> Value {
    // đọc số lần trước rồi mới đọc trạng thái: có gì đổi giữa chừng thì lần hỏi sau vẫn thấy là mới
    let ban = *c.moi.0.lock().unwrap();
    let cam: Vec<Value> = c.cam.iter().map(|c| tt_cam(c, &c.m.lock().unwrap())).collect();
    json!({"ban": ban, "cam": cam, "tam": TAM.load(Ordering::Relaxed), "luoi": co_luoi(c), "vat": *c.ds.lock().unwrap()})
}

fn co_luoi(c: &Chung) -> [i32; 2] {
    [c.cam[0].g.go.luoi.cot, c.cam[0].g.go.luoi.hang]
}

/// Ảnh nhỏ đi một nửa, cho trang web.
fn nua_anh(a: &AnhYuv) -> AnhYuv {
    // chỉ gửi phần camera đưa ra; ngoài đó là màu xám đều
    let [x0, y0, rong, cao] = cam::NHANH;
    let (w, h) = (rong / 2, cao / 2);
    let mut r = AnhYuv { w, h, y: vec![0; w * h], uv: vec![0; w * h / 2] };
    for (j, o) in r.y.chunks_exact_mut(w).enumerate() {
        let (p, q) = (&a.y[(y0 + 2 * j) * a.w + x0..][..2 * w], &a.y[(y0 + 2 * j + 1) * a.w + x0..][..2 * w]);
        o.iter_mut().zip(p.chunks_exact(2)).zip(q.chunks_exact(2)).for_each(|((o, p), q)| *o = ((p[0] as u16 + p[1] as u16 + q[0] as u16 + q[1] as u16 + 2) >> 2) as u8);
    }
    for (j, o) in r.uv.chunks_exact_mut(w).enumerate() {
        let (p, q) = (&a.uv[(y0 / 2 + 2 * j) * a.w + x0..][..2 * w], &a.uv[(y0 / 2 + 2 * j + 1) * a.w + x0..][..2 * w]);
        for ((o, p), q) in o.chunks_exact_mut(2).zip(p.chunks_exact(4)).zip(q.chunks_exact(4)) {
            (0..2).for_each(|c| o[c] = ((p[c] as u16 + p[c + 2] as u16 + q[c] as u16 + q[c + 2] as u16 + 2) >> 2) as u8);
        }
    }
    r
}

/// Còn bao nhiêu byte đã đưa cho hệ điều hành mà máy xem chưa nhận.
fn con_don(s: &TcpStream) -> i32 {
    let mut n = 0;
    // SAFETY: ổ cắm còn mở, n đủ chỗ cho kết quả
    unsafe { libc::ioctl(s.as_raw_fd(), libc::TIOCOUTQ, &mut n) };
    n
}

/// Một dòng chung cho trang web. Mỗi gói: độ dài JSON, độ dài JPEG (4 byte mỗi số), rồi trạng thái của một camera và hình của nó. Viền là viền của đúng khung
/// hình đó. Đường truyền chậm thì bỏ bớt khung chứ không để dồn lại.
fn dong_hinh(c: &Chung, s: &mut TcpStream) -> std::io::Result<()> {
    s.write_all(b"HTTP/1.1 200 OK\r\nContent-Type: application/octet-stream\r\nCache-Control: no-store\r\nConnection: close\r\n\r\n")?;
    let mut cu = vec![0; c.cam.len()];
    let mut da = 0;
    while !DUNG.load(Ordering::Relaxed) {
        let mut gui = false;
        for (i, cam) in c.cam.iter().enumerate() {
            if con_don(s) > DON_TOI_DA {
                break;
            }
            let (stt, a, t) = {
                let m = cam.m.lock().unwrap();
                let Some(a) = m.anh.clone().filter(|_| m.stt != cu[i]) else { continue };
                (m.stt, a, tt_cam(cam, &m))
            };
            cu[i] = stt;
            let hinh = {
                let mut n = cam.nen.lock().unwrap();
                if n.0 != stt {
                    let d = n.2.jpeg(&nua_anh(&a));
                    (n.0, n.1) = (stt, Arc::new(d));
                }
                n.1.clone()
            };
            let j = json!({"i": i, "cam": t, "luoi": co_luoi(c), "vat": *c.ds.lock().unwrap()}).to_string();
            let mut g = Vec::with_capacity(8 + j.len() + hinh.len());
            g.extend_from_slice(&(j.len() as u32).to_le_bytes());
            g.extend_from_slice(&(hinh.len() as u32).to_le_bytes());
            g.extend_from_slice(j.as_bytes());
            g.extend_from_slice(&hinh);
            s.write_all(&g)?;
            gui = true;
        }
        if !gui {
            da = c.cho_moi(da, 0.25);
        }
    }
    Ok(())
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
    let (duong, them) = dau.split(' ').nth(1).unwrap_or("/").split_once('?').unwrap_or((dau.split(' ').nth(1).unwrap_or("/"), ""));
    let duong = duong.to_string();
    // /vien.json?sau=<ban>: chờ tới khi có gì mới hơn lần đó rồi mới trả lời, lâu nhất nửa giây. Người hỏi khỏi phải hỏi dồn
    if let Some(n) = them.strip_prefix("sau=").and_then(|v| v.parse().ok()) {
        c.cho_moi(n, 0.5);
    }
    let mut tra = |ma: &str, kieu: &str, t: &[u8]| {
        s.write_all(format!("HTTP/1.1 {ma}\r\nContent-Type: {kieu}\r\nContent-Length: {}\r\nCache-Control: no-store\r\nConnection: close\r\n\r\n", t.len()).as_bytes()).and_then(|_| s.write_all(t))
    };
    match duong.as_str() {
        "/" => tra("200 OK", "text/html; charset=utf-8", include_bytes!("../web/vien.html")),
        "/vien.json" => tra("200 OK", "application/json", trang_thai(c).to_string().as_bytes()),
        "/dong" => dong_hinh(c, &mut s),
        "/luong0" | "/luong1" | "/anh0.jpg" | "/anh1.jpg" => {
            let i = duong.contains('1') as usize;
            let Some(cam) = c.cam.get(i) else { return tra("404 Not Found", "text/plain", b"") };
            if duong.ends_with("jpg") {
                // /anh0.jpg?moi: cân chỉnh lấy trung bình nhiều ảnh, nên trong một giây tới khung nào cũng phải làm, dù hình không đổi
                if them == "moi" {
                    cam.thuc.store((cam::bay_gio() + 1.0).to_bits(), Ordering::Relaxed);
                }
                let (stt, a, v) = {
                    let m = cam.m.lock().unwrap();
                    (m.stt, m.anh.clone(), m.vat.iter().filter(|v| v.so > 0).map(|v| json!({"so": v.so, "tin": v.tin, "ten": v.ten, "che": v.bam.che, "v": v.v.iter().map(|p| [p.0.round(), p.1.round()]).collect::<Vec<_>>()})).collect::<Vec<_>>())
                };
                let Some(a) = a else { return tra("503 Service Unavailable", "text/plain", b"") };
                let hinh = {
                    let mut n = cam.nen_to.lock().unwrap();
                    if n.0 != stt {
                        let d = n.2.jpeg(&a);
                        (n.0, n.1) = (stt, Arc::new(d));
                    }
                    n.1.clone()
                };
                // viền của đúng khung hình này, để xem nó có dính vào vật không
                return tra("200 OK", &format!("image/jpeg\r\nX-Vien: {}", json!(v)), &hinh);
            }
            let mut n = nen::BoNen::moi(80);
            s.write_all(b"HTTP/1.1 200 OK\r\nContent-Type: multipart/x-mixed-replace; boundary=khung\r\nCache-Control: no-store\r\n\r\n--khung\r\n")?;
            let (mut cu, mut da) = (0, 0);
            while !DUNG.load(Ordering::Relaxed) {
                da = c.cho_moi(da, 0.5);
                let (stt, a) = {
                    let m = cam.m.lock().unwrap();
                    (m.stt, m.anh.clone())
                };
                if let Some(a) = a.filter(|_| stt != cu && con_don(&s) < 3 * DON_TOI_DA) {
                    cu = stt;
                    let j = n.jpeg(&a);
                    s.write_all(format!("Content-Type: image/jpeg\r\nContent-Length: {}\r\n\r\n", j.len()).as_bytes())?;
                    s.write_all(&j)?;
                    s.write_all(b"\r\n--khung\r\n")?;
                }
                std::thread::sleep(Duration::from_millis(5));
            }
            Ok(())
        }
        _ => tra("404 Not Found", "text/plain", b""),
    }
}

fn main() {
    TAM.store(!std::env::var("TAM_GO_TAM").is_ok_and(|v| v == "0"), Ordering::SeqCst);
    NAN_GPU.store(!std::env::var("TAM_GO_NAN").is_ok_and(|v| v == "cpu"), Ordering::SeqCst);
    let r = (|| -> Result<(), String> {
        let goc: PathBuf = [std::env::current_dir().ok(), std::env::current_exe().ok()].iter().flatten().flat_map(|p| p.ancestors()).find(|p| p.join("du_lieu/hai_cam.json").exists()).ok_or("Chạy trong thư mục toa_do_tam_go")?.into();
        let nhom = |n: usize, bac: i32| rayon::ThreadPoolBuilder::new().num_threads(n).start_handler(move |_| nhuong(bac)).build().map_err(|e| e.to_string());
        rayon::ThreadPoolBuilder::new().start_handler(|_| nhuong(5)).build_global().map_err(|e| e.to_string())?;
        let k = vung_hinh().map(|v| v as f64);
        let _ = tam_go::giay::KHUNG_THAT.set([k[0], k[1], k[0] + k[2], k[1] + k[3]]);
        let h = HaiCam::doc(&goc.join("du_lieu"))?;
        // TAM_GO_TAT=0: không chạy camera số 0 (camera phải), nhường máy cho camera kia. Vẫn giữ chỗ của nó trong /vien.json để các trang đọc như cũ
        let tat: Vec<i32> = std::env::var("TAM_GO_TAT").unwrap_or_default().split(',').filter_map(|v| v.trim().parse().ok()).collect();
        let c = Arc::new(Chung { ghi: goc.join("du_lieu/rieng"), cam: h.cam.into_iter().map(|g| Cam { tat: tat.contains(&g.so), g, m: Mutex::default(), nen: Mutex::new((0, Arc::default(), nen::BoNen::moi(78))), nen_to: Mutex::new((0, Arc::default(), nen::BoNen::moi(80))), kho: Mutex::default(), can_huong: AtomicBool::new(false), toi: AtomicU64::new(0), toi_som: AtomicU64::new(0), bo_qua: AtomicU64::default(), toi_luc: AtomicU64::default(), thuc: AtomicU64::default() }).collect(), ds: Mutex::default(), nho: Mutex::default(), cap: Mutex::default(), tho: nhom(3, 8)?, hinh: nhom(7, 0)?, moi: Default::default() });
        unsafe {
            for s in [libc::SIGINT, libc::SIGTERM] {
                libc::signal(s, bao_dung as extern "C" fn(i32) as libc::sighandler_t);
            }
            libc::signal(libc::SIGUSR2, doi_tam as extern "C" fn(i32) as libc::sighandler_t);
            libc::signal(libc::SIGUSR1, doi_nan as extern "C" fn(i32) as libc::sighandler_t);
        }
        c.cam.iter().filter(|c| c.tat).for_each(|c| c.m.lock().unwrap().loi = Some("đã tắt".into()));
        if c.cam.iter().all(|c| c.tat) {
            return Err("TAM_GO_TAT tắt hết camera".into());
        }
        // TAM_GO_NGHE=127.0.0.1:8093: chỉ cho chương trình trên máy này đọc, người xem thì vào trang chung
        let nghe = std::env::var("TAM_GO_NGHE").unwrap_or_else(|_| "0.0.0.0:8093".into());
        let l = TcpListener::bind(&nghe).map_err(|e| format!("Không mở được cổng {nghe}: {e}"))?;
        println!("Xem ở cổng {nghe}");
        let w = c.clone();
        std::thread::spawn(move || l.incoming().flatten().for_each(|s| {
            let w = w.clone();
            std::thread::spawn(move || khach(&w, s));
        }));
        std::thread::scope(|s| {
            for i in (0..c.cam.len()).filter(|i| !c.cam[*i].tat) {
                let c = &c;
                // không để khung nào xếp hàng: khung chờ là khung cũ đi
                let (ra, vao) = std::sync::mpsc::sync_channel(0);
                s.spawn(move || c.hinh.install(|| luong_cam(&c.cam[i], ra)));
                s.spawn(move || c.hinh.install(|| luong_bam(c, &c.cam[i], vao)));
            }
            let mang = goc.join("du_lieu/mang");
            let con = std::env::var("TAM_GO_KHOANH").unwrap_or_default();
            let k = if con == "sam" { khoanh::Khoanh::mo(&mang).map(|k| May::Sam(Mutex::new(k))) } else { yolo::Yolo::mo(&mang, con == "mini").map(|k| May::Yolo(Mutex::new(k))) };
            println!("Khoanh vật bằng: {}", if con == "sam" || con == "mini" { &con } else { "yolo" });
            let k = match k {
                Ok(k) => k,
                Err(e) => {
                    DUNG.store(true, Ordering::SeqCst);
                    return Err(e);
                }
            };
            let t = match TAM.load(Ordering::Relaxed).then(|| edgetam::EdgeTam::mo(&goc.join("du_lieu/mang"), cam::NHANH)).transpose() {
                Ok(t) => t,
                Err(e) => {
                    DUNG.store(true, Ordering::SeqCst);
                    return Err(e);
                }
            };
            let (k, t) = (&k, t.as_ref());
            std::thread::scope(|s| {
                let l: Vec<_> = c.cam.iter().filter(|m| !m.tat).map(|m| { let c = &c; s.spawn(move || { let r = luong_ai(c, m, k, t); DUNG.store(true, Ordering::SeqCst); r }) }).collect();
                l.into_iter().map(|l| l.join().unwrap_or(Err("luồng AI hỏng".into()))).collect::<Result<Vec<_>, _>>().map(|_| ())
            })
        })
    })();
    if let Err(e) = r {
        eprintln!("{e}");
        std::process::exit(1);
    }
}

#[cfg(test)]
mod thu {
    /// So với bản Python: YOLO_THU=<tệp NV12 dải đủ, RONG x CAO>. In lớp, điểm, viền.
    #[test]
    #[ignore]
    fn yolo_tren_hinh() {
        let muc = std::path::PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/../du_lieu/mang"));
        let k = std::sync::Mutex::new(super::yolo::Yolo::mo(&muc, std::env::var("TAM_GO_KHOANH").is_ok_and(|v| v == "mini")).unwrap());
        for t in std::env::var("YOLO_THU").unwrap().split(',') {
            let d = std::fs::read(t).unwrap();
            let (y, uv) = d.split_at(super::RONG * super::CAO);
            let a = super::AnhYuv { w: super::RONG, h: super::CAO, y: y.to_vec(), uv: uv.to_vec() };
            let can = vec![true; super::RONG / super::O * (super::CAO / super::O)];
            let r = super::khoanh_yolo(&k, &a, &[], &can).unwrap();
            println!("KQ {}", serde_json::json!({"tep": t, "vat": r.iter().map(|v| serde_json::json!({"ten": v.3, "tin": v.1, "v": v.0})).collect::<Vec<_>>()}));
        }
    }

    use super::*;

    fn o(x0: f64, y0: f64, x1: f64, y1: f64) -> Da {
        vec![(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    }

    #[test]
    fn phan_thua_cua_vien_cu() {
        let cu = o(400.0, 400.0, 800.0, 460.0);
        // viền mới chỉ phủ nửa trái: thừa nửa phải
        let t = phan_thua(&cu, &[o(400.0, 400.0, 600.0, 460.0)]).unwrap();
        let k = khung(&t);
        assert!(k[0] > 600.0 && k[2] > 780.0 && k[2] <= 802.0, "{k:?}");
        // phủ gần hết, hay hai mẩu cộng lại phủ hết: không thừa gì
        assert!(phan_thua(&cu, &[o(402.0, 398.0, 790.0, 458.0)]).is_none());
        assert!(phan_thua(&cu, &[o(400.0, 400.0, 600.0, 460.0), o(604.0, 400.0, 800.0, 460.0)]).is_none());
    }
}
