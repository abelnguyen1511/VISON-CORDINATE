//! Vòng chạy chính. Luồng hình: mỗi khung hình khử méo, lọc nhiễu, tách vật, theo dõi rồi công bố ngay. Luồng dựng hình: chỉ khi có vật mới
//! (hoặc vật đổi dáng) nằm yên mới chạy mạng đo độ sâu và khớp khối 3D, nên không làm chậm luồng hình.
use crate::cam::{bay_gio, m3, Nguon, CAO, RONG};
use crate::mang::Mang;
use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc::{sync_channel, Receiver, SyncSender, TryRecvError};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};
use tam_go::anh::{co, danh_so, no, to_da_giac};
use tam_go::canh::{khung_cat, xam, Canh, GoTrong, Loai, Loc, LE, O};
use tam_go::do_sau::Sau;
use tam_go::hinh_hoc::{chieu, nghich_dao, nhan, M3};
use tam_go::hinh_vat::{dung_hinh, mot_khoi, tach_dung, HinhVat};
use tam_go::khop::{CaiDat, GocNhin};
use tam_go::luoi::{bam, con_do, tim, tim_lai, Con, Luoi, COT, HANG};
use tam_go::mat_na::MatNa;
use tam_go::meo::{KhuMeo, Lop, Meo};
use tam_go::quanh_go::{QuanhGo, CHUA_BIET, CO_VAT, NEN};
use tam_go::tach::{self, tai_nua, AnhYuv, DacTrung, Manh, Nguong};
use tam_go::theo::{bong, doi_luoi, Bong, ChuaRo, GocCu, Khung, MauVat, SoVat, TinhTrang, VatXuat, ViTri};

/// Vật nhỏ nhất, tính bằng pixel ở nửa độ phân giải.
const NHO_NHAT: usize = 30;
/// Phải yên chừng này khung mới dựng hình.
const YEN: u16 = 6;

pub struct CauHinh {
    pub k: M3,
    pub d: Meo,
    /// Engine TensorRT của mạng đo độ sâu. Không có thì dựng hình chỉ theo bóng, kém chính xác hơn
    pub mang: Option<PathBuf>,
    /// Ảnh mặt gỗ trống do người dùng chụp (có thì dùng trước), và ảnh kèm sẵn
    pub go_rieng: PathBuf,
    pub go_san: PathBuf,
    /// Vị trí lưới lần trước, để mở máy lên là thấy ngay; tệp đầu là nơi ghi
    pub tep_luoi: Vec<PathBuf>,
}

pub enum Lenh {
    TimLuoi,
    /// Lấy mặt gỗ lúc này làm ảnh chuẩn (người dùng chịu trách nhiệm là gỗ đang trống)
    ChupGo,
    /// Bỏ ảnh tự chụp, dùng lại ảnh kèm sẵn
    BoGo,
}

/// Việc luồng hình phải tự làm. Đọc ghi tệp thì để luồng ra lệnh làm: ổ đĩa mà đứng thì hình vẫn chạy.
enum Bao {
    TimLuoi,
    XinGo,
    DoiGo(GoTrong),
}

type TraLoi = Result<Option<GoTrong>, String>;

/// Tất cả những gì biết được ở một khung hình.
#[derive(Clone, Default)]
pub struct Xuat {
    pub stt: u64,
    /// Lúc chụp và lúc tính xong (CLOCK_MONOTONIC, giây)
    pub luc: f64,
    pub xong: f64,
    pub trang_thai: String,
    /// Thấy lưới và tấm gỗ đang đứng yên: các số đo dùng được
    pub hop_le: bool,
    pub loi: Option<String>,
    pub fps: f64,
    pub canh: Option<Arc<Canh>>,
    pub vat: Vec<VatXuat>,
    /// Đường viền của tay (hay tay robot) và của những mảng chưa dựng hình
    pub tay: Vec<Vec<(f64, f64)>>,
    pub chua_ro: Vec<Vec<(f64, f64)>>,
    /// Mỗi khâu mất bao nhiêu mili giây (trung bình trượt), theo thứ tự `KHAU`
    pub ms: [f64; KHAU.len()],
    /// Có đang dùng mạng đo độ sâu không
    pub co_sau: bool,
}

pub const KHAU: [&str; 6] = ["Khử méo", "Lọc nhiễu", "Tách vật", "Theo dõi", "Đo độ sâu", "Dựng hình"];

#[derive(Default)]
struct Chung {
    xuat: Arc<Xuat>,
    /// Ảnh của khung mới nhất, chỉ chép ra khi có người xem
    anh: Arc<AnhYuv>,
}

pub struct May {
    pub ch: CauHinh,
    chung: Mutex<Chung>,
    cv: Condvar,
    lenh: Mutex<Vec<(Bao, SyncSender<TraLoi>)>>,
    /// Số người đang xem hình
    pub nguoi: AtomicUsize,
    pub dung: AtomicBool,
}

impl May {
    pub fn moi(ch: CauHinh) -> May {
        May { ch, chung: Mutex::default(), cv: Condvar::new(), lenh: Mutex::default(), nguoi: AtomicUsize::new(0), dung: AtomicBool::new(false) }
    }

    /// Làm một lệnh của người dùng, xong mới trả về.
    pub fn lam(&self, l: Lenh) -> Result<(), String> {
        match l {
            Lenh::TimLuoi => self.bao(Bao::TimLuoi).map(|_| ()),
            Lenh::ChupGo => {
                let g = self.bao(Bao::XinGo)?.ok_or("Chưa chụp được")?;
                let t = &self.ch.go_rieng;
                ghi_luoi(&t.with_extension("json"), &g.luoi).map_err(|e| e.to_string())?;
                g.ghi(t)?;
                self.bao(Bao::DoiGo(g)).map(|_| ())
            }
            Lenh::BoGo => {
                let t = &self.ch.go_rieng;
                for t in [t.clone(), t.with_extension("json")] {
                    if t.exists() {
                        std::fs::remove_file(&t).map_err(|e| format!("Không xoá được {}: {e}", t.display()))?;
                    }
                }
                self.bao(Bao::DoiGo(GoTrong::doc_tot_nhat(&self.ch)?)).map(|_| ())
            }
        }
    }

    /// Giao một việc cho luồng hình và chờ nó làm xong.
    fn bao(&self, l: Bao) -> TraLoi {
        let (gui, nhan) = sync_channel(1);
        self.lenh.lock().unwrap().push((l, gui));
        nhan.recv_timeout(Duration::from_secs(6)).unwrap_or_else(|_| Err("Máy chưa nhận được hình nên chưa làm được".into()))
    }

    pub fn moi_nhat(&self) -> Arc<Xuat> {
        self.chung.lock().unwrap().xuat.clone()
    }

    /// Chờ khung mới hơn `stt`, tối đa `cho`. Trả về kết quả và ảnh của khung đó.
    pub fn cho_moi(&self, stt: u64, cho: Duration) -> (Arc<Xuat>, Arc<AnhYuv>) {
        let c = self.cv.wait_timeout_while(self.chung.lock().unwrap(), cho, |c| c.xuat.stt <= stt).unwrap().0;
        (c.xuat.clone(), c.anh.clone())
    }

    /// Chạy tới khi hết hình (tệp ghi sẵn) hoặc bị bảo dừng. Lỗi thì báo lên màn hình rồi thử lại sau 2 giây. moi_khung được gọi sau mỗi khung hình.
    pub fn chay(self: &Arc<May>, mut nguon: Box<dyn Nguon>, mut moi_khung: impl FnMut(&Arc<Xuat>)) {
        let (gui, nhan_viec) = sync_channel::<Viec>(1);
        let (tra, nhan_kq) = sync_channel::<KetQua>(64);
        let (xong, cho_xong) = sync_channel::<()>(1);
        let m = self.clone();
        let dung = std::thread::Builder::new().name("dung-hinh".into()).spawn(move || luong_dung(&m, nhan_viec, tra, xong)).expect("không mở được luồng");
        if nguon.doi_duoc() {
            let _ = cho_xong.recv_timeout(Duration::from_secs(60));
        }
        let mut stt = 0;
        while !self.dung.load(Ordering::Relaxed) {
            let r = GoTrong::doc_tot_nhat(&self.ch).and_then(|go| {
                let mut v = Vong::moi(self, go, &gui, &nhan_kq);
                v.stt = stt;
                let r = v.chay(nguon.as_mut(), &mut moi_khung);
                stt = v.stt;
                r
            });
            nguon.dong();
            let Err(e) = r else { break };
            stt += 1;
            self.cong_bo(Xuat { stt, luc: bay_gio(), loi: Some(e), ..Default::default() }, None);
            for _ in 0..20 {
                if !self.dung.load(Ordering::Relaxed) {
                    std::thread::sleep(Duration::from_millis(100));
                }
            }
        }
        // luồng dựng hình phải nhả GPU xong thì mới được thoát
        drop(gui);
        while nhan_kq.recv().is_ok() {}
        let _ = dung.join();
    }

    fn cong_bo(&self, mut x: Xuat, anh: Option<&AnhYuv>) -> Arc<Xuat> {
        x.xong = bay_gio();
        let x = Arc::new(x);
        let anh = anh.map(|a| Arc::new(a.clone()));
        let mut c = self.chung.lock().unwrap();
        c.xuat = x.clone();
        if let Some(a) = anh {
            c.anh = a;
        }
        self.cv.notify_all();
        x
    }
}

trait DocGo: Sized {
    fn doc_tot_nhat(ch: &CauHinh) -> Result<Self, String>;
}

impl DocGo for GoTrong {
    /// Ảnh gỗ trống người dùng tự chụp nếu có, không thì ảnh kèm sẵn.
    fn doc_tot_nhat(ch: &CauHinh) -> Result<GoTrong, String> {
        for t in [&ch.go_rieng, &ch.go_san] {
            if t.exists() {
                let l = t.with_extension("json");
                let co = doc_luoi(&l);
                let g = GoTrong::doc(t, co, &ch.k)?;
                if co.is_none() {
                    // nhớ lại cho lần sau khỏi tìm; không ghi được cũng không sao
                    let _ = ghi_luoi(&l, &g.luoi);
                }
                return Ok(g);
            }
        }
        Err(format!("Thiếu ảnh mặt gỗ trống {}", ch.go_san.display()))
    }
}

pub fn doc_luoi(t: &Path) -> Option<Luoi> {
    let j: serde_json::Value = serde_json::from_slice(&std::fs::read(t).ok()?).ok()?;
    Some(Luoi { h: m3(&j["H"])?, cot: j["cot"].as_i64()? as i32, hang: j["hang"].as_i64()? as i32 })
}

pub fn ghi_luoi(t: &Path, l: &Luoi) -> std::io::Result<()> {
    if let Some(c) = t.parent() {
        std::fs::create_dir_all(c)?;
    }
    let h: Vec<&[f64]> = l.h.chunks(3).collect();
    std::fs::write(t, serde_json::json!({"H": h, "cot": l.cot, "hang": l.hang}).to_string())
}

/// Một thứ cần dựng hình.
struct CanDung {
    khung: [i32; 4],
    /// Mảng còn dính vật đã biết, chỉ lấy phần trong `khung`
    dinh: bool,
    /// Có thể là tay: chỉ nhận khi khớp hẳn một khối đơn
    nghi: bool,
    /// Nó đang chạy: lúc dựng xong thì đã ở chỗ khác
    chay: bool,
    /// Dựng lại vật đã có
    so: Option<u32>,
    /// Các góc nhìn cũ của vật đó
    goc: Vec<GocCu>,
    /// Dựng lại vật đã có: lúc giao việc thì nó đứng đâu, dáng cũ lệch bao nhiêu
    cu: Option<(ViTri, f64)>,
}

struct Viec {
    stt: u64,
    anh: AnhYuv,
    canh: Arc<Canh>,
    can: Vec<CanDung>,
    /// Bóng các vật đã biết
    biet: Vec<(u32, Bong)>,
    /// Ngoài tấm gỗ chỗ nào là cảnh nền (xem `quanh_go`)
    quanh: Vec<u8>,
}

struct Dung {
    khung: [i32; 4],
    /// Dựng lại vật số mấy
    so: Option<u32>,
    chay: bool,
    cu: Option<(ViTri, f64)>,
    kq: Vec<(GocNhin, HinhVat, MauVat)>,
}

/// Mỗi vật dựng xong là gửi ngay một kết quả, vật dễ không phải chờ vật khó. Cuối mẻ gửi thêm một kết quả không có vật.
struct KetQua {
    stt: u64,
    canh: Arc<Canh>,
    vat: Option<Dung>,
    ms_sau: f64,
    ms_dung: f64,
    co_sau: bool,
}

/// Luồng dựng hình 3D.
fn luong_dung(may: &May, viec: Receiver<Viec>, tra: SyncSender<KetQua>, xong: SyncSender<()>) {
    let mut mang = may.ch.mang.as_ref().and_then(|t| match Mang::mo(t) {
        Ok(m) => Some(m),
        Err(e) => {
            eprintln!("Không dùng được mạng đo độ sâu ({e}). Vẫn dựng hình theo bóng, kém chính xác hơn");
            None
        }
    });
    // lần đầu GPU còn phải chuẩn bị: chạy nháp một lần cho vật đầu tiên khỏi phải chờ
    if let Some(m) = &mut mang {
        let _ = m.chay(&AnhYuv { w: 64, h: 64, y: vec![128; 64 * 64], uv: vec![128; 64 * 32] }, [0.0, 0.0, 64.0, 64.0]);
    }
    let _ = xong.try_send(());
    // nhường CPU cho luồng hình
    let nhom = rayon::ThreadPoolBuilder::new().thread_name(|i| format!("khop-{i}")).start_handler(|_| unsafe {
        libc::setpriority(libc::PRIO_PROCESS, libc::syscall(libc::SYS_gettid) as u32, 10);
    }).build().expect("không mở được luồng");
    while let Ok(v) = viec.recv() {
        if !nhom.install(|| dung(&v, &mut mang, &tra)) {
            return;
        }
    }
}

/// Làm một mẻ việc. Trả về false nếu không còn ai nhận kết quả.
fn dung(v: &Viec, mang: &mut Option<Mang>, tra: &SyncSender<KetQua>) -> bool {
    let c = &v.canh;
    let (w, h) = (c.w, c.h);
    let (hw, hh) = (w / 2, h / 2);
    let t0 = Instant::now();
    let q = mang.as_mut().and_then(|m| Some((m.chay(&v.anh, c.khung_sau).ok()?, m.w, m.h)));
    let ms_sau = t0.elapsed().as_secs_f64() * 1e3;
    let t0 = Instant::now();
    let sau = |vat: &dyn Fn(f64, f64) -> bool| q.as_ref().and_then(|(q, qw, qh)| Sau::moi(q, *qw, *qh, c.khung_sau, c.tt, c.luoi.cot as f64, c.luoi.hang as f64, vat));
    let (ds, _) = tach::tim(&v.anh, &c.chuan, &Nguong::default(), NHO_NHAT, |m| {
        // phần thò ra ngoài tấm gỗ: đã nhớ cảnh nền thì so với nền, chỗ chưa biết mới dựa vào độ sâu
        let s = sau(&|u, v| tai_nua(m, hw, hh, u, v));
        if s.is_none() && !v.quanh.contains(&CO_VAT) {
            return None;
        }
        Some((0..hw * hh).map(|k| {
            let q = v.quanh.get(k).copied().unwrap_or(CHUA_BIET);
            if c.chuan.vung[k] > 0 || q == NEN {
                return 0.0;
            }
            let z = s.as_ref().map(|s| s.tren_go((k % hw) as f64 * 2.0 + 0.5, (k / hw) as f64 * 2.0 + 0.5, if q == CO_VAT { 3.0 } else { 0.7 }) as f32);
            match z {
                Some(z) if q == CO_VAT && z > -0.9 => z.max(1.0),
                Some(z) => z,
                None => (q == CO_VAT) as u8 as f32,
            }
        }).collect())
    });
    let mut nhan = vec![0u8; w * h];
    ve_nhan(&ds, w, h, &mut nhan);
    // vật đã biết và không phải dựng lại: chỗ nó đứng coi như chưa rõ là gì
    let mut biet = vec![0u8; w * h];
    for d in v.biet.iter().filter(|b| !v.can.iter().any(|c| c.so == Some(b.0))).flat_map(|b| &b.1) {
        to_da_giac(std::slice::from_ref(d), w, h, 0, 0, |j, a, b| biet[j * w + a..j * w + b].fill(1));
    }
    if biet.contains(&1) {
        nhan.iter_mut().zip(no(&biet, w, h, 4, 4)).filter(|t| t.1 > 0).for_each(|t| *t.0 = CHUA_RO);
    }
    let tai = |u: f64, v: f64| {
        let (i, j) = ((u + 0.5) as isize, (v + 0.5) as isize);
        if i < 0 || j < 0 || i >= w as isize || j >= h as isize { 0 } else { nhan[j as usize * w + i as usize] }
    };
    let s = sau(&|u, v| tai(u, v) > 0);
    let mau = |i: i32, j: i32| {
        let (i, j) = (i as usize, j as usize);
        let q = (j / 2 * (w / 2) + i / 2) * 2;
        [v.anh.y[j * w + i] as f32 - 16.0, v.anh.uv[q] as f32 - 128.0, v.anh.uv[q + 1] as f32 - 128.0]
    };
    let mot = |y: &CanDung| -> Vec<(GocNhin, HinhVat, MauVat)> {
        // mảng chiếm nhiều nhất trong khung
        let [x0, y0, x1, y1] = [y.khung[0].clamp(0, w as i32), y.khung[1].clamp(0, h as i32), y.khung[2].clamp(0, w as i32), y.khung[3].clamp(0, h as i32)].map(|t| t as usize);
        let mut dem = [0u32; 256];
        (y0..y1).for_each(|j| nhan[j * w + x0..j * w + x1].iter().for_each(|&s| dem[s as usize] += 1));
        let Some(so) = (1..CHUA_RO).max_by_key(|&s| dem[s as usize]).filter(|&s| dem[s as usize] > 40) else { return vec![] };
        let Some(mut m) = MatNa::tu_nhan(&nhan, w, h, so, 4) else { return vec![] };
        if y.dinh {
            // chỉ giữ mảnh trong khung, các mẩu vụn quanh vật cũ thì bỏ
            let (nh, vg) = danh_so(&tam_go::anh::mo(&m.m, m.w, m.h, 1), m.w, m.h, true);
            let trong = |v: &tam_go::anh::Vung| {
                let (a, b) = ((v.x0 as i32 + m.x0).max(x0 as i32), (v.x1 as i32 + m.x0).min(x1 as i32));
                let (c, d) = ((v.y0 as i32 + m.y0).max(y0 as i32), (v.y1 as i32 + m.y0).min(y1 as i32));
                (b - a).max(0) as usize * (d - c).max(0) as usize * v.n
            };
            let Some(i) = (0..vg.len()).max_by_key(|&i| trong(&vg[i])) else { return vec![] };
            let (mut a, mut r) = (m.m.clone(), m.ro.clone());
            for k in 0..a.len() {
                if a[k] > 0 && nh[k] != i as u32 + 1 {
                    (a[k], r[k]) = (0, 0);
                }
            }
            m = MatNa::moi(m.x0, m.y0, m.w, m.h, a, r);
        }
        let cao = s.as_ref().map(|s| {
            let p = s.rieng(|u, v| {
                let (i, j) = ((u + 0.5) as i32 - m.x0, (v + 0.5) as i32 - m.y0);
                i >= 0 && j >= 0 && i < m.w as i32 && j < m.h as i32 && m.m[j as usize * m.w + i as usize] > 0
            });
            (0..m.w * m.h).map(|k| if m.m[k] > 0 { s.cao((m.x0 + (k % m.w) as i32) as f64, (m.y0 + (k / m.w) as i32) as f64, &p) as f32 } else { 0.0 }).collect::<Vec<f32>>()
        });
        let cd = CaiDat::default();
        let g = GocNhin::moi(c.tt, m, cao.as_deref());
        // vật đã biết mà đang chạy thì mép nhoè, khớp vừa vừa cũng lấy: `doi_dang` còn so với dáng cũ
        let mut kq = if y.nghi { mot_khoi(g, cd, &mau, if y.so.is_some() { 7.0 } else { 2.0 }).into_iter().collect() } else { tach_dung(g, cd, &mau) };
        if kq.len() == 1 && !y.goc.is_empty() {
            // nhìn thêm từ các góc cũ: cùng một hình phải khớp mọi góc
            let (g, _) = kq.pop().unwrap();
            let mut goc = vec![g];
            goc.extend(y.goc.iter().map(|g| g.goc_nhin()));
            if let Some(h) = dung_hinh(&goc, cd) {
                kq.push((goc.swap_remove(0), h));
            }
        }
        kq.into_iter().map(|(g, h)| {
            let mau = MauVat::hoc(&v.anh, &g.m);
            (g, h, mau)
        }).collect()
    };
    use rayon::prelude::*;
    let gui = |vat| tra.send(KetQua { stt: v.stt, canh: c.clone(), vat, ms_sau, ms_dung: t0.elapsed().as_secs_f64() * 1e3, co_sau: q.is_some() }).is_ok();
    v.can.par_iter().for_each(|y| {
        gui(Some(Dung { khung: y.khung, so: y.so, chay: y.chay, cu: y.cu, kq: mot(y) }));
    });
    gui(None)
}

const CHUA_RO: u8 = 250;

fn ve_nhan(ds: &[Manh], w: usize, h: usize, nhan: &mut [u8]) {
    for (i, m) in ds.iter().enumerate().take(CHUA_RO as usize - 1) {
        to_da_giac(&m.vien, w, h, 0, 0, |j, a, b| nhan[j * w + a..j * w + b].fill(i as u8 + 1));
    }
}

/// Chỗ vừa thử dựng mà không ra: đợi lâu dần rồi mới thử lại.
struct DaThu {
    khung: [i32; 4],
    lan: u32,
    luc: f64,
}

/// Trạng thái của luồng hình từ lúc mở nguồn.
struct Vong<'a> {
    may: &'a Arc<May>,
    go: GoTrong,
    gui: &'a SyncSender<Viec>,
    nhan_kq: &'a Receiver<KetQua>,
    /// Ma trận camera của ảnh đang xét
    k: M3,
    khu: Option<KhuMeo>,
    canh: Option<Arc<Canh>>,
    canh_cu: Option<Arc<Canh>>,
    /// Lưới trên trọn khung hình đã khử méo
    luoi: Option<Luoi>,
    loc: Loc,
    quanh: QuanhGo,
    tho: AnhYuv,
    sach: AnhYuv,
    nhan: Vec<u8>,
    ds: Vec<Manh>,
    loai: Vec<Loai>,
    so: SoVat,
    chua_ro: Vec<ChuaRo>,
    da_thu: Vec<DaThu>,
    dang_dung: bool,
    stt: u64,
    moc: VecDeque<f64>,
    ms: [f64; KHAU.len()],
    co_sau: bool,
    /// Vừa nhận hình mới: phải xét lại dù không có gì động
    xet_lai: bool,
    /// Số khung liền nhau không có gì động trên tấm gỗ
    yen: u16,
    /// Số khung liền nhau mà phần lớn tấm gỗ nằm yên (tay đang làm gì đó ở một chỗ thì vẫn tính)
    yen_go: u16,
    /// Cả tấm gỗ vừa bị dời (hay camera bị lay), chưa xem lại lưới
    go_dong: bool,
    xem_luc: f64,
    nghi: Option<M3>,
    khong_thay: u32,
    /// Chưa thấy lưới: còn chừng này khung nữa mới tìm lại
    cho_tim: u32,
    /// Có vật lạ từ lúc nào, và lần gần nhất dựng một vật đang chạy
    la_tu: f64,
    la_dung: f64,
}

impl<'a> Vong<'a> {
    fn moi(may: &'a Arc<May>, go: GoTrong, gui: &'a SyncSender<Viec>, nhan_kq: &'a Receiver<KetQua>) -> Vong<'a> {
        Vong {
            may, go, gui, nhan_kq, k: may.ch.k, khu: None, canh: None, canh_cu: None, luoi: may.ch.tep_luoi.iter().find_map(|t| doc_luoi(t)), loc: Loc::default(), quanh: QuanhGo::default(),
            tho: AnhYuv::default(), sach: AnhYuv::default(), nhan: vec![], ds: vec![], loai: vec![], so: SoVat::default(), chua_ro: vec![], da_thu: vec![], dang_dung: false,
            stt: 0, moc: VecDeque::new(), ms: [0.0; KHAU.len()], co_sau: may.ch.mang.is_some(), xet_lai: false, yen: 0, yen_go: 0, go_dong: false, xem_luc: 0.0, nghi: None, khong_thay: 0, cho_tim: 0, la_tu: 0.0, la_dung: 0.0,
        }
    }

    fn do_ms(&mut self, i: usize, ms: f64) {
        self.ms[i] = if self.ms[i] == 0.0 { ms } else { self.ms[i] + 0.1 * (ms - self.ms[i]) };
    }

    fn bao(&self, trang_thai: &str) {
        self.may.cong_bo(Xuat { stt: self.stt, luc: bay_gio(), trang_thai: trang_thai.into(), co_sau: self.co_sau, ..Default::default() }, None);
    }

    fn chay(&mut self, nguon: &mut dyn Nguon, moi_khung: &mut impl FnMut(&Arc<Xuat>)) -> Result<(), String> {
        self.stt += 1;
        self.bao("Đang mở camera");
        let mut thang = nguon.mo()?;
        // kết quả dựng dở của lần mở trước không còn đúng chỗ
        while self.nhan_kq.try_recv().is_ok() {}
        if thang.is_none() {
            // chờ camera tự chỉnh sáng xong
            for _ in 0..15 {
                nguon.lay(&mut |_, _, _| {})?;
            }
        }
        let ca = KhuMeo::moi(&self.may.ch.k, &self.may.ch.d, 0, 0, RONG, CAO);
        let mut tron = AnhYuv::default();
        while !self.may.dung.load(Ordering::Relaxed) {
            let ds = std::mem::take(&mut *self.may.lenh.lock().unwrap());
            for (l, tra) in ds {
                let _ = tra.send(match l {
                    Bao::TimLuoi => {
                        self.luoi = None;
                        self.bo_luoi(None);
                        Ok(None)
                    }
                    Bao::XinGo => self.chup_go().map(Some),
                    Bao::DoiGo(g) => {
                        self.doi_go(g);
                        Ok(None)
                    }
                });
            }
            let (mut luc, mut kho) = (0.0, false);
            let t0 = Instant::now();
            let mut cho = 0.0;
            let (khu, tho, trong) = (&self.khu, &mut self.tho, self.canh.is_none());
            let con = nguon.lay(&mut |y: Lop, uv: Lop, l| {
                cho = t0.elapsed().as_secs_f64();
                luc = l;
                match (&thang, khu) {
                    (Some(_), _) => {
                        kho = (tho.w, tho.h) != (y.w & !1, y.h & !1) && tho.w > 0;
                        chep(y, uv, tho);
                    }
                    (None, Some(m)) if !trong => m.ca(y, uv, tho),
                    _ => ca.ca(y, uv, &mut tron),
                }
            })?;
            if !con {
                return Ok(());
            }
            let ms = (t0.elapsed().as_secs_f64() - cho) * 1e3;
            self.do_ms(0, ms);
            // khựng lâu bất thường thì nói rõ ở khâu nào, khỏi phải đoán
            if self.stt > 3 && t0.elapsed().as_secs_f64() > 1.5 {
                eprintln!("Khung {}: chờ và lấy hình mất {:.1} giây", self.stt + 1, t0.elapsed().as_secs_f64());
            }
            self.stt += 1;
            if kho {
                // chương trình kia vừa cắt lại khung hình khác
                thang = nguon.mo()?;
                self.bo_luoi(None);
                self.tho = AnhYuv::default();
                continue;
            }
            if self.canh.is_none() {
                // cộng dồn vài khung cho bớt nhiễu: phòng tối thì một khung chưa chắc thấy hết đường kẻ
                self.loc.them(if thang.is_some() { &self.tho } else { &tron }, &mut self.sach);
                let thu = self.cho_tim == 0;
                self.cho_tim = if thu { 8 } else { self.cho_tim - 1 };
                let a = self.sach.clone();
                let ok = thu && match &thang {
                    Some(t) => {
                        self.k = t.k;
                        let l = Luoi { h: t.h, cot: t.cot, hang: t.hang };
                        tim_luoi(&a, &t.k, Some(&l)).is_some_and(|l| self.dat(l, &a, luc))
                    }
                    None => self.dat_tron(&a, luc),
                };
                if !ok {
                    self.khong_thay += thu as u32;
                    let x = Xuat {
                        stt: self.stt, luc, trang_thai: "Đang tìm lưới".into(), co_sau: self.co_sau,
                        loi: (self.khong_thay > 2).then(|| format!("Không thấy trọn lưới {HANG} x {COT} ô. Để cả tấm gỗ nằm trong hình, bỏ bớt đồ che")),
                        ..Default::default()
                    };
                    moi_khung(&self.may.cong_bo(x, Some(&a)));
                    if thang.is_some() && thu && self.khong_thay % 5 == 0 {
                        // có thể chương trình kia đã tìm lại lưới ở chỗ khác
                        thang = nguon.mo()?;
                    }
                    continue;
                }
                (self.khong_thay, self.cho_tim) = (0, 0);
                if thang.is_none() {
                    // khung cắt vừa đổi, chờ khung hình sau
                    continue;
                }
            }
            let t0 = Instant::now();
            let x = self.khung(luc);
            moi_khung(&x);
            if t0.elapsed().as_secs_f64() > 0.7 {
                eprintln!("Khung {}: tính mất {:.1} giây", self.stt, t0.elapsed().as_secs_f64());
            }
        }
        Ok(())
    }

    /// Bỏ lưới đang dùng để tìm lại. goi_y: chỗ nhiều khả năng nhất.
    fn bo_luoi(&mut self, goi_y: Option<Luoi>) {
        if let Some(c) = self.canh.take() {
            self.canh_cu = Some(c);
        }
        if goi_y.is_some() {
            self.luoi = goi_y;
        }
        self.nghi = None;
    }

    /// Tìm lưới trên trọn khung hình rồi chọn khung cắt quanh tấm gỗ.
    fn dat_tron(&mut self, tron: &AnhYuv, luc: f64) -> bool {
        let k = self.may.ch.k;
        let Some(l) = tim_luoi(tron, &k, self.luoi.as_ref()) else { return false };
        let t = self.may.ch.tep_luoi[0].clone();
        std::thread::spawn(move || ghi_luoi(&t, &l));
        self.luoi = Some(l);
        let [x0, y0, w, h] = khung_cat(&l, RONG, CAO);
        let doi = |m: &M3| nhan(&[1.0, 0.0, -(x0 as f64), 0.0, 1.0, -(y0 as f64), 0.0, 0.0, 1.0], m);
        self.k = doi(&k);
        self.khu = Some(KhuMeo::moi(&k, &self.may.ch.d, x0, y0, w, h));
        let a = cat(tron, x0, y0, w, h);
        self.dat(Luoi { h: doi(&l.h), ..l }, &a, luc)
    }

    /// Nhận lưới mới trên ảnh a.
    fn dat(&mut self, l: Luoi, a: &AnhYuv, luc: f64) -> bool {
        let c = Arc::new(Canh::moi(l, &self.k, a, &self.go));
        let nhe = self.canh.as_ref().is_some_and(|cu| cung_cho(cu, &c));
        if let Some(cu) = self.canh.take().or(self.canh_cu.take()) {
            self.so.doi_the(&c.tu(&cu), luc, nhe);
        }
        self.canh = Some(c);
        if !nhe {
            self.quanh.quen();
        }
        self.da_thu.clear();
        (self.go_dong, self.yen, self.nghi, self.xem_luc) = (false, 0, None, luc);
        true
    }

    /// Xử lý một khung hình đã khử méo (self.tho) rồi công bố.
    fn khung(&mut self, luc: f64) -> Arc<Xuat> {
        let canh = self.canh.clone().unwrap();
        let t = Instant::now();
        let vua_mo = (self.sach.w, self.sach.h) != (self.tho.w, self.tho.h);
        self.loc.them(&self.tho, &mut self.sach);
        self.do_ms(1, t.elapsed().as_secs_f64() * 1e3);
        // khung đầu tiên thì chưa có gì để so nên chưa biết chỗ nào động
        let (dong, ti_le, it_nhat) = if vua_mo { (1, 0.0, 0.0) } else { self.khoi_dong(&canh) };
        self.yen = if dong == 0 { self.yen.saturating_add(1) } else { 0 };
        self.yen_go = if ti_le < 0.2 { self.yen_go.saturating_add(1) } else { 0 };
        let mut tt = "Đang xem";
        self.nhan_ket_qua(&canh, luc);
        if self.go_dong {
            self.dung_lai(luc);
        } else if self.yen < 12 || self.stt % 15 == 0 || std::mem::take(&mut self.xet_lai) || !self.so.yen_ca() {
            // trên gỗ không có gì động suốt 12 khung thì kết quả vẫn y nguyên, thỉnh thoảng mới tính lại
            let t = Instant::now();
            let dt;
            (self.ds, dt) = tach::tim(&self.sach, &canh.chuan, &Nguong::default(), NHO_NHAT, |_| None);
            self.ds.truncate(CHUA_RO as usize - 1);
            self.nhan.clear();
            self.nhan.resize(canh.w * canh.h, 0);
            ve_nhan(&self.ds, canh.w, canh.h, &mut self.nhan);
            if ti_le > 0.12 {
                // nhiều chỗ động: hoặc tay vung qua, hoặc chính gỗ (hay camera) bị dời. Đường kẻ ở chỗ gỗ trống cho biết là bên nào
                self.go_dong = match self.xem_luoi(&canh) {
                    Con::Thay(_, e) => e > 1.0,
                    Con::Mat => true,
                    Con::KhongRo => ti_le > 0.45 && it_nhat > 0.25,
                };
                if self.go_dong {
                    self.dung_lai(luc);
                }
            }
            let biet: Bong = self.so.ds.iter().flat_map(|v| bong(&v.hinh, &v.vt, &canh.tt)).collect();
            if !self.go_dong {
                let vat: Vec<_> = self.so.ds.iter().flat_map(|v| bong(&v.hinh, &v.vt, &canh.tt).into_iter().map(|d| (d, v.tinh_trang == TinhTrang::Yen))).collect();
                self.quanh.cap_nhat(&self.sach, &canh.chuan.vung, &self.loc, &vat);
            }
            self.loai = self.ds.iter().map(|m| canh.xep(m)).collect();
            let vao = if self.ds.iter().any(|m| m.cham_mep) {
                let vat: Vec<_> = self.so.ds.iter().flat_map(|v| bong(&v.hinh, &v.vt, &canh.tt).into_iter().map(|d| (d, &v.mau))).collect();
                self.quanh.tho_vao(&self.sach, &canh.chuan.vung, &vat)
            } else {
                vec![]
            };
            self.loai = (0..self.ds.len()).map(|s| self.xep_lai(s, &canh, &dt, &biet, &vao)).collect();
            let ngoai: Vec<bool> = self.loai.iter().map(|l| *l != Loai::Vat).collect();
            self.do_ms(2, t.elapsed().as_secs_f64() * 1e3);
            if !self.go_dong {
                let t = Instant::now();
                let (loc, sach) = (&self.loc, &self.sach);
                self.chua_ro = self.so.cap_nhat(&Khung { go: (canh.luoi.cot as f64, canh.luoi.hang as f64), ds: &self.ds, nhan: &self.nhan, anh: sach, vung: &canh.chuan.vung, quanh: &self.quanh.tt, ngoai: &ngoai, tt: &canh.tt, luc, yen: &|k| yen_quanh(loc, sach, &k, 0) });
                self.do_ms(3, t.elapsed().as_secs_f64() * 1e3);
            }
        } else {
            self.so.van_yen(luc);
        }
        if self.go_dong {
            tt = "Tấm gỗ đang bị dời";
        } else {
            self.giao_viec(&canh, luc);
        }
        self.xem_go(&canh, luc);
        if tt == "Đang xem" {
            if self.dang_dung {
                tt = "Đang dựng hình 3D";
            } else if self.loai.iter().any(|l| matches!(l, Loai::Ngoai | Loai::Nghi)) {
                tt = "Có tay hoặc vật thò từ ngoài vào";
            }
        }
        self.moc.push_back(luc);
        while self.moc.len() > 2 && luc - self.moc[0] > 2.0 {
            self.moc.pop_front();
        }
        let fps = if self.moc.len() > 1 { (self.moc.len() - 1) as f64 / (luc - self.moc[0]).max(1e-3) } else { 0.0 };
        let tay = self.ds.iter().zip(&self.loai).filter(|t| matches!(t.1, Loai::Ngoai | Loai::Nghi)).map(|t| t.0.vien[0].clone()).collect();
        let x = Xuat {
            stt: self.stt, luc, xong: 0.0, trang_thai: tt.into(), hop_le: !self.go_dong && self.canh.is_some(), loi: None, fps,
            canh: self.canh.clone(),
            vat: self.so.ds.iter().map(|v| v.xuat()).collect(),
            tay,
            chua_ro: self.chua_ro.iter().filter(|c| !c.dinh).map(|c| self.ds[c.manh as usize - 1].vien[0].clone()).collect(),
            ms: self.ms,
            co_sau: self.co_sau,
        };
        let anh = (self.may.nguoi.load(Ordering::Relaxed) > 0).then_some(&self.tho);
        self.may.cong_bo(x, anh)
    }

    /// Gỗ hay camera đang bị dời: giữ nguyên mọi vật, chờ yên rồi xem lại lưới.
    fn dung_lai(&mut self, luc: f64) {
        self.so.giu(luc);
        (self.ds, self.loai, self.chua_ro) = (vec![], vec![], vec![]);
    }

    /// Trên mặt gỗ: (số khối đang động, tỉ lệ khối động, tỉ lệ khối động ở vùng yên thứ tư từ dưới lên khi chia gỗ thành 4 x 4 vùng).
    /// Gỗ hay camera bị dời thì vùng nào cũng động; vật hay tay chạy qua dù to cũng chừa lại nhiều vùng yên.
    fn khoi_dong(&self, c: &Canh) -> (usize, f64, f64) {
        let mut v = [(0usize, 0usize); 16];
        let hi = nghich_dao(&c.luoi.h);
        let hw = c.w / 2;
        for j in 0..self.loc.bh {
            for i in 0..self.loc.bw {
                let (x, y) = ((i * O + O / 2) / 2, (j * O + O / 2) / 2);
                if x < hw && y < c.h / 2 && c.chuan.vung[y * hw + x] > 0 {
                    let (p, q) = chieu(&hi, 2.0 * x as f64, 2.0 * y as f64);
                    let o = |t: f64, n: i32| ((t / n as f64 * 4.0) as usize).min(3);
                    let v = &mut v[o(q, c.luoi.hang) * 4 + o(p, c.luoi.cot)];
                    v.1 += 1;
                    v.0 += (self.loc.yen[j * self.loc.bw + i] == 0) as usize;
                }
            }
        }
        let (dong, tong) = v.iter().fold((0, 0), |t, v| (t.0 + v.0, t.1 + v.1));
        let mut tl = v.map(|v| v.0 as f64 / v.1.max(1) as f64);
        tl.sort_by(f64::total_cmp);
        (dong, dong as f64 / tong.max(1) as f64, tl[3])
    }

    /// Mảng chạm mép gỗ thì xem phần không thuộc vật nào đã biết: chẳng còn gì thì cả mảng là vật; nối liền với thứ thò từ ngoài khung hình vào (`vao`),
    /// hoặc màu da và chạm mép, thì có tay trong đó.
    fn xep_lai(&self, s: usize, c: &Canh, d: &DacTrung, bong_biet: &Bong, vao: &[u8]) -> Loai {
        let (m, cu) = (&self.ds[s], self.loai[s]);
        if !m.cham_mep || cu == Loai::Ria {
            return cu;
        }
        let (w4, h4) = (c.w as i32 / 4, c.h as i32 / 4);
        let tay = !vao.is_empty() && m.vien[0].iter().filter(|p| {
            let (x, y) = ((p.0 as i32 + 2) / 4, (p.1 as i32 + 2) / 4);
            (0..25).any(|k| {
                let (x, y) = (x + k % 5 - 2, y + k / 5 - 2);
                x >= 0 && y >= 0 && x < w4 && y < h4 && vao[(y * w4 + x) as usize] > 0
            })
        }).count() >= 4;
        if bong_biet.is_empty() {
            return if tay { Loai::Ngoai } else { cu };
        }
        // làm ở nửa độ phân giải
        let v = &m.khung;
        let (w, h, hw) = (v.x1 - v.x0, v.y1 - v.y0, c.w / 2);
        let mut biet = vec![0u8; w * h];
        for q in bong_biet {
            let q: Vec<(f64, f64)> = q.iter().map(|p| ((p.0 - 0.5) * 0.5, (p.1 - 0.5) * 0.5)).collect();
            to_da_giac(&[q], w, h, v.x0 as i32, v.y0 as i32, |j, a, b| biet[j * w + a..j * w + b].fill(1));
        }
        let biet = no(&biet, w, h, 3, 3);
        let la: Vec<u8> = (0..w * h).map(|k| (biet[k] == 0 && self.nhan[2 * (v.y0 + k / w) * c.w + 2 * (v.x0 + k % w)] == s as u8 + 1) as u8).collect();
        let (nh, vg) = danh_so(&co(&la, w, h, 1, 1), w, h, true);
        let Some((so, to)) = vg.iter().enumerate().max_by_key(|t| t.1.n) else { return Loai::Vat };
        // đã thấy nó nối liền với thứ thò vào thì một đầu ngón tay cũng tính
        if to.n < if tay { 60 } else { 60.max(v.n / 25) } {
            return Loai::Vat;
        }
        let k = &c.chuan.khung;
        let (mut da, mut mep) = (0, 0);
        for i in (0..w * h).filter(|&i| nh[i] == so as u32 + 1) {
            let (x, y) = (v.x0 + i % w, v.y0 + i / w);
            if (k.x0..k.x1).contains(&x) && (k.y0..k.y1).contains(&y) {
                da += d.la_da((y - k.y0) * (k.x1 - k.x0) + x - k.x0) as usize;
            }
            let ngoai = |x: usize, y: usize| x >= hw || y >= c.h / 2 || c.chuan.vung[y * hw + x] == 0;
            mep += (x < 3 || y < 3 || ngoai(x - 3, y) || ngoai(x + 3, y) || ngoai(x, y - 3) || ngoai(x, y + 3)) as usize;
        }
        // màu da mà không dính vật nào đã biết thì chưa chắc là tay, có khi là cái lon đỏ: để nguyên cách xếp lúc đầu
        let rieng = la.iter().filter(|v| **v > 0).count() * 100 > 97 * v.n;
        if mep > 6 && (tay || !rieng && da as f64 > 0.4 * to.n as f64) { Loai::Ngoai } else { cu }
    }

    /// Mọi khối quanh khung này đã yên mấy khung hình.
    fn yen_quanh(&self, k: &[i32; 4], le: i32) -> u16 {
        yen_quanh(&self.loc, &self.sach, k, le)
    }

    /// Nhận các hình vừa dựng xong, miễn là chỗ đó chưa động đậy từ lúc giao việc.
    fn nhan_ket_qua(&mut self, canh: &Arc<Canh>, luc: f64) {
        loop {
            let kq = match self.nhan_kq.try_recv() {
                Ok(k) => k,
                Err(TryRecvError::Empty | TryRecvError::Disconnected) => return,
            };
            self.xet_lai = true;
            self.dang_dung &= kq.vat.is_some();
            self.co_sau = kq.co_sau;
            self.do_ms(4, kq.ms_sau);
            self.do_ms(5, kq.ms_dung);
            // trong lúc dựng mà tấm gỗ đã dời thì bỏ, chỉ mới đo lại lưới thì đổi sang lưới mới
            let m = canh.tu(&kq.canh);
            if !Arc::ptr_eq(&kq.canh, canh) && !cung_cho(&kq.canh, canh) {
                continue;
            }
            if let Some(mut d) = kq.vat {
                if !Arc::ptr_eq(&kq.canh, canh) {
                    d.kq = d.kq.into_iter().map(|(g, h, mau)| { let (h, g) = doi_luoi(h, g, &m); (g, h, mau) }).collect();
                    d.cu.iter_mut().for_each(|c| c.0.doi(&m));
                }
                if d.chay {
                    for (g, h, mau) in d.kq {
                        match d.so.zip(d.cu) {
                            Some((so, cu)) => self.so.doi_dang(so, &cu, h, g, mau, luc, true),
                            None => self.so.nho(h, g, mau, luc),
                        }
                    }
                    continue;
                }
                if (self.yen_quanh(&d.khung, 0) as u64) + 1 < self.stt - kq.stt {
                    // chỗ đó đã động đậy. Vật chưa biết thì thôi; vật đã biết thì vẫn theo dấu nó được, chỉ cần dáng
                    if let (Some(so), Some(cu), 1) = (d.so, d.cu, d.kq.len()) {
                        let (g, h, mau) = d.kq.pop().unwrap();
                        self.so.doi_dang(so, &cu, h, g, mau, luc, false);
                    }
                    continue;
                }
                if !d.kq.is_empty() {
                    self.da_thu.retain(|t| trung(&t.khung, &d.khung) < 0.3);
                }
                for (g, h, mau) in d.kq {
                    let (_, v) = h.chuan();
                    if d.so.is_none() && self.so.co_vat(&v) {
                        // trong lúc dựng thì đã nhận ra đó là vật cũ
                        continue;
                    }
                    if (-LE..canh.luoi.cot as f64 + LE).contains(&v.x) && (-LE..canh.luoi.hang as f64 + LE).contains(&v.y) {
                        self.so.nhan_hinh(h, g, mau, luc);
                    }
                }
            }
        }
    }

    fn thu_hong(&mut self, khung: [i32; 4], luc: f64) {
        match self.da_thu.iter_mut().find(|t| trung(&t.khung, &khung) > 0.7) {
            Some(t) => *t = DaThu { khung, lan: t.lan + 1, luc },
            None => self.da_thu.push(DaThu { khung, lan: 1, luc }),
        }
    }

    /// Có vật mới nằm yên, vật đổi dáng, hay vật vừa được nhìn từ góc khác: giao cho luồng dựng hình.
    fn giao_viec(&mut self, canh: &Arc<Canh>, luc: f64) {
        self.da_thu.retain(|t| luc - t.luc < 60.0);
        if self.dang_dung {
            return;
        }
        let mut can = vec![];
        let cho = |k: &[i32; 4]| self.da_thu.iter().filter(|t| trung(&t.khung, k) > 0.7).any(|t| luc - t.luc < 0.5 * f64::from(1u32 << t.lan.min(6)));
        for c in &self.chua_ro {
            if !cho(&c.khung) && self.yen_quanh(&c.khung, 8) >= YEN {
                can.push(CanDung { khung: c.khung, dinh: c.dinh, nghi: false, chay: false, so: None, goc: vec![], cu: None });
            }
        }
        for (m, _) in self.ds.iter().zip(&self.loai).filter(|t| *t.1 == Loai::Nghi) {
            let k = [m.khung.x0, m.khung.y0, m.khung.x1, m.khung.y1].map(|t| 2 * t as i32);
            if !cho(&k) && self.yen_quanh(&k, 0) >= YEN {
                can.push(CanDung { khung: k, dinh: false, nghi: true, chay: false, so: None, goc: vec![], cu: None });
            }
        }
        let mut biet = vec![];
        for v in &self.so.ds {
            let b = bong(&v.hinh, &v.vt, &canh.tt);
            let k = bao(&b);
            if v.can_dung || v.tinh_trang == TinhTrang::Yen && v.goc.iter().all(|g| g.lech(&canh.tt) > 0.17) {
                if !cho(&k) && self.yen_quanh(&k, if v.can_dung { 0 } else { 8 }) >= YEN {
                    // dáng cũ sai thì góc nhìn cũ cũng không dùng được
                    let goc = if v.can_dung { vec![] } else { v.goc.iter().filter(|_| v.lech < 0.15).cloned().collect() };
                    can.push(CanDung { khung: k, dinh: false, nghi: false, chay: false, so: Some(v.so), goc, cu: Some((v.vt, v.lech)) });
                }
            }
            biet.push((v.so, b));
        }
        // vật lạ mãi không chịu nằm yên thì dựng luôn trong lúc nó chạy: có dáng rồi thì theo được
        if self.chua_ro.iter().all(|c| c.dinh) {
            self.la_tu = luc;
        }
        if can.is_empty() && luc - self.la_tu > 0.6 && luc - self.la_dung > 1.0 {
            can.extend(self.chua_ro.iter().filter(|c| !c.dinh).map(|c| CanDung { khung: c.khung, dinh: false, nghi: true, chay: true, so: None, goc: vec![], cu: None }));
            self.la_dung = luc;
        }
        // vật đã biết mà đi một đoạn mới lộ ra là dựng sai dáng (hộp nhìn thẳng mặt trông y như trụ nằm): dựng lại luôn, khỏi đợi nó dừng
        if can.is_empty() && luc - self.la_dung > 1.0 {
            can.extend(self.so.ds.iter().filter(|v| v.sai_dang()).map(|v| CanDung { khung: bao(&bong(&v.hinh, &v.vt, &canh.tt)), dinh: false, nghi: true, chay: true, so: Some(v.so), goc: vec![], cu: Some((v.vt, v.lech)) }));
            if !can.is_empty() {
                self.la_dung = luc;
            }
        }
        if can.is_empty() {
            return;
        }
        // tạm ghi là đã thử, nhận được hình thì xoá
        for c in can.iter().filter(|c| !c.chay) {
            self.thu_hong(c.khung, luc);
        }
        if std::env::var_os("TAM_GO_SOI").is_some() {
            eprintln!("  giao việc khung {}: {:?}", self.stt, can.iter().map(|c| (c.khung, c.dinh, c.so, c.goc.len())).collect::<Vec<_>>());
        }
        if self.gui.try_send(Viec { stt: self.stt, anh: self.sach.clone(), canh: canh.clone(), can, biet, quanh: self.quanh.tt.clone() }).is_ok() {
            self.dang_dung = true;
        }
    }

    /// Vài giây một lần, và mỗi khi vừa yên trở lại: lưới còn ở chỗ cũ không?
    fn xem_go(&mut self, canh: &Arc<Canh>, luc: f64) {
        if self.yen_go < 4 || !(self.yen == 5 || self.go_dong || self.nghi.is_some() || luc - self.xem_luc > 2.0) {
            return;
        }
        self.xem_luc = luc;
        if self.go_dong {
            // lúc gỗ đang dời thì bỏ các mảng, giờ mới xem lại chỗ nào là gỗ trống
            let (ds, _) = tach::tim(&self.sach, &canh.chuan, &Nguong::default(), NHO_NHAT, |_| None);
            self.nhan.clear();
            self.nhan.resize(canh.w * canh.h, 0);
            ve_nhan(&ds, canh.w, canh.h, &mut self.nhan);
        }
        match self.xem_luoi(canh) {
            Con::Thay(_, e) if e < 0.4 => {
                (self.go_dong, self.nghi, self.khong_thay) = (false, None, 0);
            }
            Con::Thay(h, e) if e < 2.0 => {
                // lệch rất ít có thể chỉ vì vật che bớt đường kẻ: hai lần ra cùng một chỗ mới tin
                self.khong_thay = 0;
                if self.nghi.is_some_and(|n| xa(&n, &h, &canh.luoi) < 0.3) {
                    let s = std::mem::take(&mut self.sach);
                    self.dat(Luoi { h, ..canh.luoi }, &s, luc);
                    self.sach = s;
                } else {
                    self.nghi = Some(h);
                    self.go_dong = false;
                }
            }
            r => {
                // tay che gần hết thì chờ; nhưng cả khung hình đã khác hẳn mà mãi không thấy gỗ thì cũng phải tìm lại
                self.khong_thay += 1;
                if matches!(r, Con::Mat) {
                    self.go_dong = true;
                }
                let cho = match r {
                    Con::KhongRo if !self.go_dong => u32::MAX,
                    Con::KhongRo => 45,
                    _ => 3,
                };
                if self.khong_thay >= cho {
                    self.khong_thay = 0;
                    let goi_y = self.luoi;
                    self.bo_luoi(goi_y);
                }
            }
        }
    }

    /// Lưới còn ở chỗ cũ không, chỉ nhìn những chỗ là gỗ trống và đang yên.
    fn xem_luoi(&self, c: &Canh) -> Con {
        con_do(&xam(&self.sach), &c.luoi, |x, y| {
            let (i, j) = (x as usize, y as usize);
            x >= 0.0 && y >= 0.0 && i < c.w && j < c.h && self.nhan[j * c.w + i] == 0 && c.chuan.vung[j / 2 * (c.w / 2) + i / 2] > 0 && self.loc.yen[j / O * self.loc.bw + i / O] > 0
        })
    }

    /// Lấy ảnh lúc này làm ảnh mặt gỗ trống. Chỗ ngoài tấm gỗ xoá đi, chỉ lưu ở máy này.
    fn chup_go(&self) -> Result<GoTrong, String> {
        let c = self.canh.clone().ok_or("Chưa thấy lưới nên chưa chụp được")?;
        if self.yen < 8 || self.loai.iter().any(|l| matches!(l, Loai::Ngoai | Loai::Nghi)) {
            return Err("Trên tấm gỗ còn thứ đang động hoặc có tay. Chờ yên rồi bấm lại".into());
        }
        let mut a = self.sach.clone();
        let hi = nghich_dao(&c.luoi.h);
        for k in 0..a.w * a.h {
            let (x, y) = chieu(&hi, (k % a.w) as f64, (k / a.w) as f64);
            if !(-1.2..c.luoi.cot as f64 + 1.2).contains(&x) || !(-1.2..c.luoi.hang as f64 + 1.2).contains(&y) {
                a.y[k] = 126;
                let q = k / a.w / 2 * a.w + (k % a.w) / 2 * 2;
                (a.uv[q], a.uv[q + 1]) = (128, 128);
            }
        }
        Ok(GoTrong { anh: a, luoi: c.luoi })
    }

    /// Đổi ảnh chuẩn thì xem lại mọi vật từ đầu.
    fn doi_go(&mut self, g: GoTrong) {
        self.go = g;
        self.so = SoVat::default();
        if let Some(c) = self.canh.clone() {
            let s = std::mem::take(&mut self.sach);
            self.dat(c.luoi, &s, bay_gio());
            self.sach = s;
        }
    }
}

fn yen_quanh(loc: &Loc, a: &AnhYuv, k: &[i32; 4], le: i32) -> u16 {
    let f = |v: i32, t: usize| v.clamp(0, t as i32) as usize;
    loc.yen_trong(f(k[0] - le, a.w), f(k[1] - le, a.h), f(k[2] + le, a.w), f(k[3] + le, a.h))
}

/// Hai khung chữ nhật trùng nhau bao nhiêu (IoU).
fn trung(a: &[i32; 4], b: &[i32; 4]) -> f64 {
    let s = |k: &[i32; 4]| (k[2] - k[0]).max(0) as f64 * (k[3] - k[1]).max(0) as f64;
    let g = s(&[a[0].max(b[0]), a[1].max(b[1]), a[2].min(b[2]), a[3].min(b[3])]);
    g / (s(a) + s(b) - g).max(1.0)
}

fn bao(b: &Bong) -> [i32; 4] {
    let mut k = [f64::MAX, f64::MAX, f64::MIN, f64::MIN];
    for p in b.iter().flatten() {
        k = [k[0].min(p.0), k[1].min(p.1), k[2].max(p.0), k[3].max(p.1)];
    }
    [k[0] as i32, k[1] as i32, k[2] as i32 + 1, k[3] as i32 + 1]
}

/// Tấm gỗ vẫn nằm đúng chỗ đó, chỉ là lưới được đo lại, xê dịch không quá 2 pixel.
fn cung_cho(a: &Canh, b: &Canh) -> bool {
    (a.w, a.h, a.luoi.cot, a.luoi.hang) == (b.w, b.h, b.luoi.cot, b.luoi.hang) && xa(&a.luoi.h, &b.luoi.h, &b.luoi) < 3.0
}

/// Hai lưới lệch nhau nhiều nhất bao nhiêu pixel ở bốn góc.
fn xa(a: &M3, b: &M3, l: &Luoi) -> f64 {
    [(0, 0), (l.cot, 0), (0, l.hang), (l.cot, l.hang)].iter().map(|&(x, y)| {
        let (p, q) = (chieu(a, x as f64, y as f64), chieu(b, x as f64, y as f64));
        (p.0 - q.0).hypot(p.1 - q.1)
    }).fold(0.0, f64::max)
}

/// Tìm lưới trên ảnh: thử chỗ cũ trước, rồi quanh chỗ cũ, cuối cùng mới tìm từ đầu.
fn tim_luoi(a: &AnhYuv, k: &M3, goi_y: Option<&Luoi>) -> Option<Luoi> {
    let x = xam(a);
    let cu = goi_y.and_then(|l| match bam(&x, l) {
        Some((h, e)) if e < 2.0 => Some(Luoi { h, ..*l }),
        _ => tim_lai(&x, l),
    });
    let l = cu.or_else(|| tim(&x, k))?;
    // bám thêm một lượt cho chắc số lẻ của pixel
    Some(match bam(&x, &l) {
        Some((h, e)) if e < 1.0 => Luoi { h, ..l },
        _ => l,
    })
}

fn cat(a: &AnhYuv, x0: usize, y0: usize, w: usize, h: usize) -> AnhYuv {
    let y = (0..h).flat_map(|j| &a.y[(y0 + j) * a.w + x0..][..w]).copied().collect();
    let uv = (0..h / 2).flat_map(|j| &a.uv[(y0 / 2 + j) * a.w + x0..][..w]).copied().collect();
    AnhYuv { w, h, y, uv }
}

/// Chép ảnh NV12, bỏ phần thừa cuối hàng, cắt cho chẵn.
fn chep(y: Lop, uv: Lop, ra: &mut AnhYuv) {
    (ra.w, ra.h) = (y.w & !1, y.h & !1);
    ra.y.resize(ra.w * ra.h, 0);
    ra.uv.resize(ra.w * ra.h / 2, 0);
    let w = ra.w;
    ra.y.chunks_exact_mut(w).enumerate().for_each(|(j, o)| o.copy_from_slice(&y.d[j * y.buoc..][..w]));
    ra.uv.chunks_exact_mut(w).enumerate().for_each(|(j, o)| o.copy_from_slice(&uv.d[j * uv.buoc..][..w]));
}
