//! Hệ thống định vị vật bằng hai camera trên lưới chuẩn: một chương trình làm trọn từ hình camera tới điểm gắp và trang xem (vi_tri/). he_thong/chay.py mở nó và trông chừng.
//!   BO  thư mục số liệu      NGUON_NGANG, NGUON_TREN  hai camera (vi_tri/hinh.rs)      NGHE, CONG, TRANG_ONG  chỗ nghe của trang (vi_tri/trang.rs)
//!   CAN_CHINH  lệnh gọi can_chinh.py, mỗi dòng một phần      TAM_GO_KHOANH=mini, TAM_GO_TRON=1 luôn bật
#[allow(dead_code)]
mod cam;
#[allow(dead_code)]
mod nen;
mod vi_tri;
#[allow(dead_code)]
mod yolo;

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};

static DUNG: AtomicBool = AtomicBool::new(false);
extern "C" fn bao_dung(_: i32) {
    DUNG.store(true, Ordering::SeqCst);
}

fn main() {
    // SAFETY: chưa có luồng nào khác; mallopt chỉ giới hạn số vùng nhớ của malloc cho đỡ tốn RAM
    unsafe {
        std::env::set_var("TAM_GO_TRON", "1");
        std::env::set_var("TAM_GO_NEN", "cpu"); // hình nhỏ, ít khung: nén bằng CPU rẻ hơn nạp cả bộ GStreamer
        libc::mallopt(libc::M_ARENA_MAX, 2);
        for s in [libc::SIGINT, libc::SIGTERM] {
            libc::signal(s, bao_dung as extern "C" fn(i32) as libc::sighandler_t);
        }
        libc::setpriority(libc::PRIO_PROCESS, 0, 3);
    }
    let r = (|| {
        let bo = PathBuf::from(std::env::var("BO").map_err(|_| "Thiếu BO: thư mục số liệu")?);
        let c = vi_tri::mo_xem(bo.clone());
        vi_tri::mo(&c)?;
        let mut mang = yolo::Yolo::mo(&bo.join("du_lieu/mang"), true)?;
        println!("Đã nạp mạng khoanh vật");
        vi_tri::chay(&c, &mut mang);
        Ok::<(), String>(())
    })();
    if let Err(e) = r {
        eprintln!("{e}");
        std::process::exit(1);
    }
}
