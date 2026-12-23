//! Chương trình chính: nhìn tấm gỗ có lưới bằng một camera, cho biết vị trí và hình 3D của từng vật.
mod cam;
mod mang;
mod may;

use std::path::PathBuf;
use std::sync::Arc;

fn main() {
    let goc = PathBuf::from("/home/ollama002/PROJECT/Visual-embedding/toa_do_tam_go");
    let k = [1212.371489167986, 0.0, 853.8515691349725, 0.0, 1212.371489167986, 648.2117261566617, 0.0, 0.0, 1.0];
    let d = [0.06383887387475831, -0.10444290869287612, 0.00010017668055710924, 0.0011573039053213172, 0.0];
    let dl = goc.join("du_lieu");
    let ch = may::CauHinh { k, d, mang: Some("/home/ollama002/PROJECT/aiv2/models/da2_s_518x392_fp16.engine".into()), go_rieng: dl.join("rieng/go_trong_moi.png"), go_san: dl.join("go_trong.png"),
        tep_luoi: vec![dl.join("rieng/luoi_3d_cam1.json"), dl.join("luoi_cam1.json")] };
    let a: Vec<String> = std::env::args().collect();
    if a.len() > 3 && a[1] == "ghi" {
        cam::ghi(&mut cam::XemKe::moi("http://127.0.0.1:8092".into(), dl.join("luoi_cam1.json"), k), a[2].as_ref(), a[3].parse().unwrap()).unwrap();
        return;
    }
    let m = Arc::new(may::May::moi(ch));
    let ng: Box<dyn cam::Nguon> = match std::env::args().nth(1).as_deref() {
        Some("ke") => Box::new(cam::XemKe::moi("http://127.0.0.1:8092".into(), dl.join("luoi_cam1.json"), k)),
        Some(t) => Box::new(cam::Tep::moi(t.as_ref(), true, false)),
        None => Box::new(cam::CamCsi::moi(1, 30)),
    };
    let t0 = cam::bay_gio();
    let m2 = m.clone();
    std::thread::spawn(move || { let mut s = 0; loop { let (x, _) = m2.cho_moi(s, std::time::Duration::from_secs(1)); s = x.stt; if x.loi.is_some() || x.canh.is_none() { println!("{:.2} {} {:?}", x.luc - t0, x.trang_thai, x.loi); } } });
    let mut truoc = String::new();
    m.chay(ng, |x| {
        let s = format!("{} | {}", x.trang_thai, x.vat.iter().map(|v| format!("#{} {:?} ({:.2} {:.2} {:.2} {:.0}°) {:?} lệch {:.3} góc {}", v.so, v.hinh.cac.iter().map(|k| k.dang).collect::<Vec<_>>(), v.vt.x, v.vt.y, v.vt.z, v.vt.goc.to_degrees(), v.tinh_trang, v.lech, v.so_goc)).collect::<Vec<_>>().join("; "));
        if s != truoc || x.stt % 60 == 0 {
            println!("{:.2} [{:.0} fps, trễ {:.0} ms, {}] {s}", x.luc - t0, x.fps, (x.xong - x.luc) * 1e3, x.ms.iter().map(|v| format!("{v:.1}")).collect::<Vec<_>>().join(" "));
            truoc = s;
        }
    });
}
