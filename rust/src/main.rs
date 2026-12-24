//! Chương trình chính: nhìn tấm gỗ có lưới bằng một camera, cho biết vị trí và hình 3D của từng vật, và đưa chúng cho AI dưới dạng input đã
//! chuẩn hoá.
mod cam;
mod mang;
mod may;
mod nen;
mod phat;
mod web;

use may::{CauHinh, May, Xuat};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use tam_go::hinh_hoc::M3;
use tam_go::quan_sat::HoSo;

const TRO_GIUP: &str = "\
Đặt vật lên tấm gỗ có lưới, máy cho biết vị trí và hình 3D của từng vật, và đưa cho AI đọc.

    tam-go                          camera 1, xem ở http://<ip-jetson>:8093
    tam-go --ho-so ho_so/isaac_lab_3.json    đổi cách chuẩn hoá input cho AI

Nguồn hình (mặc định là camera CSI):
    --cam <số>            camera số mấy (mặc định 1)
    --fps <số>            số hình mỗi giây (mặc định 30)
    --xem-ke [địa chỉ]    xem ké hình của chương trình 2D đang chạy (mặc định http://127.0.0.1:8092), không giành camera
    --tep <thư mục>       phát lại đoạn đã ghi; thêm --lap để phát đi phát lại
    --ong <mo_ta.json>    nhận hình qua đầu vào chuẩn từ chương trình khác, như bộ mô phỏng (xem thu_nghiem/vong_kin.py)

Đầu ra:
    --cong <số>           cổng web (mặc định 8093, 0 là không mở web)
    --dia-chi <ip>        127.0.0.1: chỉ máy này xem được (mặc định 0.0.0.0)
    --ho-so <tệp>         hồ sơ chuẩn hoá input (mặc định ho_so/mac_dinh.json)
    --chia-se <tên>       tên bộ nhớ chung trong /dev/shm (mặc định tam_go, \"\" là không dùng)
    --nhat-ky <tệp>       ghi kết quả từng khung hình, mỗi dòng một JSON

Khác:
    --mang <tệp>          engine TensorRT của mạng đo độ sâu (mặc định du_lieu/mang/do_sau.engine)
    --khong-mang          không dùng mạng đo độ sâu: nhẹ hơn, dựng hình kém chính xác hơn
    --thu-muc <đường dẫn> thư mục của chương trình (chứa du_lieu/)
    --ghi <thư mục> [--so-khung <số>]    chỉ ghi hình lại để phát sau, rồi thoát
    --tro-giup            in bảng này
";

static DUNG: AtomicBool = AtomicBool::new(false);

/// Lúc nhận tín hiệu dừng đầu tiên (ms, CLOCK_MONOTONIC), 0 là chưa.
static LUC_DUNG: AtomicU64 = AtomicU64::new(0);

extern "C" fn bao_dung(_: i32) {
    let mut t = libc::timespec { tv_sec: 0, tv_nsec: 0 };
    unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut t) };
    let ms = t.tv_sec as u64 * 1000 + t.tv_nsec as u64 / 1_000_000;
    match LUC_DUNG.compare_exchange(0, ms, Ordering::SeqCst, Ordering::SeqCst) {
        Ok(_) => DUNG.store(true, Ordering::SeqCst),
        // bấm lần nữa thì thoát ngay, nhưng lệnh `timeout` gửi hai tín hiệu liền nhau: đó vẫn chỉ là một lần
        Err(dau) if ms > dau + 500 => unsafe { libc::_exit(130) },
        Err(_) => {}
    }
}

struct Chon {
    cam: i32,
    fps: i32,
    xem_ke: Option<String>,
    tep: Option<PathBuf>,
    ong: Option<PathBuf>,
    lap: bool,
    cong: u16,
    dia_chi: String,
    ho_so: Option<PathBuf>,
    chia_se: String,
    nhat_ky: Option<PathBuf>,
    mang: Option<PathBuf>,
    khong_mang: bool,
    thu_muc: Option<PathBuf>,
    ghi: Option<PathBuf>,
    so_khung: usize,
}

fn doc_lenh() -> Result<Chon, String> {
    let mut c = Chon {
        cam: 1, fps: 30, xem_ke: None, tep: None, ong: None, lap: false, cong: 8093, dia_chi: "0.0.0.0".into(), ho_so: None, chia_se: "tam_go".into(), nhat_ky: None, mang: None,
        khong_mang: false, thu_muc: None, ghi: None, so_khung: 300,
    };
    let mut a = std::env::args().skip(1).peekable();
    while let Some(t) = a.next() {
        let mut sau = || a.next().ok_or(format!("{t} thiếu giá trị"));
        let so = |v: String| v.parse::<i64>().map_err(|_| format!("{t} phải là số, không phải \"{v}\""));
        match t.as_str() {
            "--cam" => c.cam = so(sau()?)? as i32,
            "--fps" => c.fps = so(sau()?)?.clamp(1, 60) as i32,
            "--xem-ke" => c.xem_ke = Some(a.next_if(|v| !v.starts_with("--")).unwrap_or("http://127.0.0.1:8092".into()).trim_end_matches('/').into()),
            "--tep" => c.tep = Some(sau()?.into()),
            "--ong" => c.ong = Some(sau()?.into()),
            "--lap" => c.lap = true,
            "--cong" => c.cong = u16::try_from(so(sau()?)?).map_err(|_| "--cong từ 0 đến 65535")?,
            "--dia-chi" => c.dia_chi = sau()?,
            "--ho-so" => c.ho_so = Some(sau()?.into()),
            "--chia-se" => c.chia_se = sau()?,
            "--nhat-ky" => c.nhat_ky = Some(sau()?.into()),
            "--mang" => c.mang = Some(sau()?.into()),
            "--khong-mang" => c.khong_mang = true,
            "--thu-muc" => c.thu_muc = Some(sau()?.into()),
            "--ghi" => c.ghi = Some(sau()?.into()),
            "--so-khung" => c.so_khung = so(sau()?)?.max(1) as usize,
            "--tro-giup" | "--help" | "-h" => {
                print!("{TRO_GIUP}");
                std::process::exit(0);
            }
            _ => return Err(format!("Không có tuỳ chọn {t}. Xem: tam-go --tro-giup")),
        }
    }
    Ok(c)
}

/// Thư mục của chương trình: chỗ có du_lieu/cam.json, tìm từ tệp chạy và từ thư mục hiện tại đi ngược lên.
fn tim_goc() -> Option<PathBuf> {
    let noi = [std::env::current_exe().ok(), std::env::current_dir().ok()];
    noi.iter().flatten().flat_map(|p| p.ancestors()).find(|p| p.join("du_lieu/cam.json").exists()).map(Path::to_path_buf)
}

fn thong_so(tep: &Path, cam: i32) -> Result<(M3, [f64; 5]), String> {
    let j: serde_json::Value = serde_json::from_slice(&std::fs::read(tep).map_err(|e| format!("{}: {e}", tep.display()))?).map_err(|e| format!("{}: {e}", tep.display()))?;
    let c = &j[cam.to_string()];
    let mut d = [0.0; 5];
    let ok = c["D"].as_array().is_some_and(|a| a.len() == 5 && a.iter().zip(&mut d).all(|(a, d)| a.as_f64().map(|a| *d = a).is_some()));
    cam::m3(&c["K"]).filter(|_| ok).map(|k| (k, d)).ok_or(format!("{} không có thông số của camera {cam}", tep.display()))
}

fn dong_nhat_ky(x: &Xuat) -> serde_json::Value {
    serde_json::json!({
        "stt": x.stt, "luc": x.luc, "xong": x.xong, "trang_thai": x.trang_thai, "loi": x.loi, "hop_le": x.hop_le, "tay": x.tay.len(), "chua_ro": x.chua_ro.len(), "ms": x.ms,
        "H": x.canh.as_ref().map(|c| c.luoi.h),
        "vat": x.vat.iter().map(|v| serde_json::json!({
            "so": v.so, "ban": v.ban, "vt": [v.vt.x, v.vt.y, v.vt.z, v.vt.goc], "v": v.v, "tinh_trang": v.tinh_trang as i32, "do_luc": v.do_luc, "lech": v.lech, "so_goc": v.so_goc,
            "sai": tam_go::quan_sat::sai_so(v, &[0.0, 1.0, 0.0], (x.luc - v.do_luc).max(0.0)).0, "chan_ro": v.chan_ro,
            "khoi": v.hinh.cac.iter().map(|k| serde_json::json!([k.dang as i32, k.p])).collect::<Vec<_>>(),
        })).collect::<Vec<_>>(),
    })
}

fn chay() -> Result<(), String> {
    let c = doc_lenh()?;
    let goc = c.thu_muc.clone().or_else(tim_goc).ok_or("Không thấy thư mục du_lieu của chương trình. Chỉ ra bằng --thu-muc")?;
    let dl = goc.join("du_lieu");
    let (k, d) = thong_so(&dl.join("cam.json"), c.cam)?;
    let luoi_2d = dl.join(format!("luoi_cam{}.json", c.cam));
    // phát lại: lúc bắt đầu phát, để đối chiếu nhật ký với đáp án
    let mut bat_dau = None;
    // (nguồn hình, tên để hiện trên trang web, giờ chụp là giờ thật của máy này nên tính được độ trễ)
    let (mut nguon, ten, gio_that): (Box<dyn cam::Nguon>, String, bool) = if let Some(u) = &c.xem_ke {
        (Box::new(cam::XemKe::moi(u.clone(), luoi_2d.clone(), k)), format!("cam {} (xem ké)", c.cam), false)
    } else if let Some(t) = &c.tep {
        let n = cam::Tep::moi(t, c.lap);
        bat_dau = Some(n.goc.clone());
        (Box::new(n), "đoạn đã ghi".into(), false)
    } else if let Some(t) = &c.ong {
        (Box::new(cam::TuOng::moi(t)), "chương trình khác gửi tới".into(), true)
    } else {
        (Box::new(cam::CamCsi::moi(c.cam, c.fps)), format!("cam {}", c.cam), true)
    };
    if let Some(t) = &c.ghi {
        return cam::ghi(nguon.as_mut(), t, c.so_khung);
    }
    let mang = c.mang.clone().unwrap_or_else(|| dl.join("mang/do_sau.engine"));
    if !c.khong_mang && !mang.exists() {
        eprintln!("Không có {}: dựng hình chỉ theo bóng, kém chính xác hơn (xem README, mục Mạng đo độ sâu)", mang.display());
    }
    let rieng = dl.join("rieng");
    let ch = CauHinh {
        k, d, mang: (!c.khong_mang && mang.exists()).then_some(mang), go_rieng: rieng.join("go_trong_moi.png"), go_san: dl.join("go_trong.png"),
        tep_luoi: vec![rieng.join(format!("luoi_3d_cam{}.json", c.cam)), luoi_2d],
    };
    let hs = HoSo::doc(&c.ho_so.clone().unwrap_or_else(|| goc.join("ho_so/mac_dinh.json")))?;
    let may = Arc::new(May::moi(ch));
    let phat = Arc::new(phat::Phat::moi(hs, (!c.chia_se.is_empty()).then_some(&c.chia_se), ten, gio_that, may.ch.go_rieng.clone())?);
    // nhật ký ghi ở luồng riêng: ổ đĩa có đứng thì hình vẫn chạy
    let mut nhat_ky = None;
    if let Some(t) = &c.nhat_ky {
        let mut f = std::io::BufWriter::new(std::fs::File::create(t).map_err(|e| format!("{}: {e}", t.display()))?);
        let (gui, nhan) = std::sync::mpsc::channel::<Arc<Xuat>>();
        let bat_dau = bat_dau.take();
        nhat_ky = Some((gui, std::thread::spawn(move || -> std::io::Result<()> {
            let mut bat_dau = bat_dau;
            for x in nhan {
                if let Some(g) = bat_dau.take() {
                    writeln!(f, "{}", serde_json::json!({"bat_dau": *g.lock().unwrap()}))?;
                }
                writeln!(f, "{}", dong_nhat_ky(&x))?;
            }
            f.flush()
        })));
    }
    unsafe {
        for s in [libc::SIGINT, libc::SIGTERM] {
            libc::signal(s, bao_dung as extern "C" fn(i32) as libc::sighandler_t);
        }
        libc::signal(libc::SIGPIPE, libc::SIG_IGN);
    }
    if c.cong > 0 {
        web::Web::mo(may.clone(), phat.clone(), &c.dia_chi, c.cong)?;
        println!("Xem ở http://{}:{}", if c.dia_chi == "0.0.0.0" { ten_may() } else { c.dia_chi.clone() }, c.cong);
    }
    if let Some(t) = &phat.tep {
        println!("AI đọc input ở {t} (hồ sơ {})", c.ho_so.as_ref().map_or("ho_so/mac_dinh.json".into(), |p| p.display().to_string()));
    }
    println!("Dừng bằng Ctrl+C");
    let (m, p) = (may.clone(), phat.clone());
    let cong_bo = std::thread::Builder::new().name("cong-bo".into()).spawn(move || p.chay(&m)).map_err(|e| e.to_string())?;
    let m = may.clone();
    std::thread::spawn(move || {
        // tín hiệu chỉ dựng được một lá cờ; ở đây chuyển nó cho các luồng. In tình trạng mỗi khi đổi
        let mut truoc = String::new();
        loop {
            std::thread::sleep(std::time::Duration::from_millis(50));
            if DUNG.load(Ordering::SeqCst) {
                m.dung.store(true, Ordering::Relaxed);
                return;
            }
            let x = m.moi_nhat();
            let s = x.loi.clone().unwrap_or_else(|| x.trang_thai.clone());
            if s != truoc && (x.loi.is_some() || x.trang_thai.starts_with("Đang mở") || x.trang_thai.starts_with("Đang tìm") || truoc.is_empty()) {
                println!("{s}");
                truoc = s;
            }
        }
    });
    may.clone().chay(nguon, |x| {
        if let Some((g, _)) = &nhat_ky {
            let _ = g.send(x.clone());
        }
    });
    may.dung.store(true, Ordering::Relaxed);
    let _ = cong_bo.join();
    match nhat_ky.map(|(g, l)| {
        drop(g);
        l.join()
    }) {
        Some(Ok(Err(e))) => Err(format!("Không ghi được nhật ký: {e}")),
        _ => Ok(()),
    }
}

/// Địa chỉ của máy trong mạng nhà, để in ra cho người dùng bấm.
fn ten_may() -> String {
    // chưa gửi gói nào đi: chỉ hỏi hệ điều hành xem sẽ ra bằng địa chỉ nào
    std::net::UdpSocket::bind("0.0.0.0:0").and_then(|s| s.connect("192.0.2.1:9").and_then(|_| s.local_addr())).map_or("<ip-jetson>".into(), |a| a.ip().to_string())
}

fn main() {
    if let Err(e) = chay() {
        eprintln!("{e}");
        std::process::exit(1);
    }
}
