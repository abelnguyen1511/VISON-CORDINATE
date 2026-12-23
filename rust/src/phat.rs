//! Công bố kết quả: luồng riêng, sau mỗi khung hình và đều đặn ở giữa hai khung, ghi input đã chuẩn hoá vào bộ nhớ chung cho AI đọc.
use crate::cam::bay_gio;
use crate::may::{May, Xuat, KHAU};
use serde_json::{json, Value};
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tam_go::canh::Canh;
use tam_go::chia_se::ChiaSe;
use tam_go::mjcf;
use tam_go::quan_sat::{rgb, sai_so, BoQuanSat, CanhVao, HoSo, TEN_DANG};
use tam_go::theo::bong;

/// Tên tình trạng cho người đọc.
const TINH_TRANG: [&str; 4] = ["nằm yên", "đang dời", "đã nhấc lên", "bị che"];

struct Bo {
    qs: BoQuanSat,
    cs: Option<ChiaSe>,
    /// Lưới và tư thế camera dùng được gần nhất
    canh: Option<Arc<Canh>>,
    xuat: Arc<Xuat>,
}

pub struct Phat {
    bo: Mutex<Bo>,
    /// Trạng thái cho trang web, làm sẵn một lần cho mọi người xem
    web: Mutex<(u64, Arc<str>)>,
    ten_cam: String,
    /// Giờ của khung hình là giờ chụp thật (camera cắm vào máy này), nên tính được độ trễ
    gio_that: bool,
    /// Ảnh mặt gỗ trống người dùng tự chụp
    go_rieng: std::path::PathBuf,
    ho_so: String,
    /// Tệp bộ nhớ chung
    pub tep: Option<String>,
}

/// Mất lưới hay mất camera thì coi như không có vật nào, và số đo không dùng được.
fn vao<'a>(canh: &'a Option<Arc<Canh>>, x: &'a Xuat) -> Option<CanhVao<'a>> {
    let c = canh.as_deref()?;
    let co = x.canh.is_some();
    Some(CanhVao {
        khung: x.stt, luc: x.luc, vat: if co { &x.vat } else { &[] }, tay: if co { &x.tay } else { &[] }, hop_le: co && x.hop_le, tt: &c.tt,
        co_anh: (c.w, c.h), go: (c.luoi.cot as f64, c.luoi.hang as f64),
    })
}

fn tron(v: f64, n: i32) -> f64 {
    let k = 10f64.powi(n);
    (v * k).round() / k
}

impl Phat {
    /// ten: tên bộ nhớ chung, None là không dùng.
    pub fn moi(hs: HoSo, ten: Option<&str>, ten_cam: String, gio_that: bool, go_rieng: std::path::PathBuf) -> Result<Phat, String> {
        let ho_so = hs.ten.clone();
        let qs = BoQuanSat::moi(hs)?;
        let mut nhom = vec![("nhanh", &qs.nhanh)];
        if !qs.day.mang.is_empty() {
            nhom.push(("day", &qs.day));
        }
        let cs = ten.map(|t| ChiaSe::moi(t, &nhom, &qs.dac_ta(), bay_gio())).transpose()?;
        let tep = cs.as_ref().map(|c| c.tep().display().to_string());
        Ok(Phat { bo: Mutex::new(Bo { qs, cs, canh: None, xuat: Arc::default() }), web: Mutex::new((0, "{}".into())), ten_cam, gio_that, go_rieng, ho_so, tep })
    }

    /// Chạy tới khi máy dừng.
    pub fn chay(&self, may: &May) {
        let nhip = Duration::from_secs_f64(1.0 / self.bo.lock().unwrap().qs.hs.tan_so);
        let mut stt = 0;
        while !may.dung.load(Ordering::Relaxed) {
            let (x, _) = may.cho_moi(stt, nhip);
            let moi = x.stt > stt;
            stt = x.stt;
            let mut khoa = self.bo.lock().unwrap();
            let b = &mut *khoa;
            if moi {
                b.canh = x.canh.clone().or(b.canh.take());
                b.xuat = x;
            }
            if let Some(v) = vao(&b.canh, &b.xuat) {
                let luc = bay_gio();
                let ngoi = b.qs.lap(&v, luc);
                let day = b.qs.lap_day(&v, &ngoi);
                if let Some(cs) = &mut b.cs {
                    if day {
                        cs.ghi(1, &b.qs.day, luc);
                    }
                    cs.ghi(0, &b.qs.nhanh, luc);
                }
            }
            if moi {
                let j = self.trang_thai(b);
                *self.web.lock().unwrap() = (stt, j.to_string().into());
            }
        }
        // nhả bộ nhớ chung: người đang đọc biết là đã tắt
        self.bo.lock().unwrap().cs = None;
    }

    /// Trạng thái mới nhất dưới dạng JSON, kèm số thứ tự khung hình.
    pub fn web(&self) -> (u64, Arc<str>) {
        self.web.lock().unwrap().clone()
    }

    pub fn dac_ta(&self) -> Value {
        let b = self.bo.lock().unwrap();
        let mut j = b.qs.dac_ta();
        j["nhom"] = json!([{"ten": "nhanh", "co": b.qs.nhanh.byte().len(), "mang": b.qs.nhanh.dac_ta()}, {"ten": "day", "co": b.qs.day.byte().len(), "mang": b.qs.day.dac_ta()}]);
        j["bo_nho_chung"] = json!(self.tep);
        j
    }

    pub fn nhanh_json(&self) -> Value {
        self.bo.lock().unwrap().qs.nhanh.json()
    }

    pub fn byte(&self, day: bool) -> Vec<u8> {
        let b = self.bo.lock().unwrap();
        if day { b.qs.day.byte().to_vec() } else { b.qs.nhanh.byte().to_vec() }
    }

    pub fn mjcf(&self) -> Option<String> {
        let mut khoa = self.bo.lock().unwrap();
        let b = &mut *khoa;
        let v = vao(&b.canh, &b.xuat)?;
        Some(mjcf::canh(&mut b.qs, &v))
    }

    /// Mặt và khung dây của một dáng, trong hệ riêng của vật.
    pub fn hinh(&self, ban: u32) -> Option<Value> {
        let mut khoa = self.bo.lock().unwrap();
        let b = &mut *khoa;
        let v = b.xuat.vat.iter().find(|v| v.ban == ban)?;
        let so = |p: &[[f64; 3]]| p.iter().flatten().map(|v| tron(*v, 4)).collect::<Vec<_>>();
        let day: Vec<_> = v.hinh.cac.iter().flat_map(|k| k.khung_day()).map(|d| so(&d)).collect();
        let m = &b.qs.hinh(v).mat;
        Some(json!({"dinh": so(&m.dinh), "phap": so(&m.phap), "mat": m.mat.concat(), "day": day}))
    }

    /// Các mục cũ (trang_thai, loi, fps, vat[so, x, y, rong, chan, vien], H, anh, cot, hang) giữ nguyên nghĩa như chương trình 2D.
    fn trang_thai(&self, b: &mut Bo) -> Value {
        let x = b.xuat.clone();
        let mut j = json!({
            "stt": x.stt, "luc": x.luc, "trang_thai": x.trang_thai, "loi": x.loi, "fps": tron(x.fps, 1), "cam": self.ten_cam, "o_mm": 10, "ho_so": self.ho_so,
            "tre_ms": self.gio_that.then(|| tron((x.xong - x.luc) * 1e3, 1)), "khau_ms": KHAU.iter().zip(x.ms).map(|(t, v)| (t.to_string(), json!(tron(v, 1)))).collect::<serde_json::Map<_, _>>(),
            "do_sau": x.co_sau, "hop_le": x.hop_le, "go_tu_chup": self.go_rieng.exists(), "vat": [], "tay": [],
        });
        let Some(c) = &x.canh else { return j };
        let k3 = |m: &[f64; 9]| m.chunks(3).map(|r| r.to_vec()).collect::<Vec<_>>();
        let diem = |d: &[(f64, f64)]| d.iter().map(|p| [tron(p.0, 1), tron(p.1, 1)]).collect::<Vec<_>>();
        j["H"] = json!(k3(&c.luoi.h));
        j["K"] = json!(k3(&c.tt.k));
        j["R"] = json!(k3(&c.tt.r));
        j["t"] = json!(c.tt.t);
        j["anh"] = json!([c.w, c.h]);
        (j["cot"], j["hang"]) = (c.luoi.cot.into(), c.luoi.hang.into());
        j["tay"] = x.tay.iter().map(|t| diem(t)).collect();
        j["chua_ro"] = x.chua_ro.iter().map(|t| diem(t)).collect();
        j["vat"] = x.vat.iter().map(|v| {
            let h = b.qs.hinh(v);
            let (s, cs) = v.vt.goc.sin_cos();
            let dat = |a: f64, b: f64| [v.vt.x + a * cs - b * s, v.vt.y + a * s + b * cs];
            let (t, co) = (h.tam, h.co);
            let g = dat(t[0], t[1]);
            let chan: Vec<_> = [(-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5)].iter().map(|(a, b)| dat(t[0] + a * co[0], t[1] + b * co[1]).map(|v| tron(v, 2))).collect();
            let noi = [v.vt.x, v.vt.y, v.vt.z, v.vt.goc].map(|t| tron(t, 4));
            // sai số không phụ thuộc hướng nhìn, chỉ có phương của nó là theo tia nhìn
            let sai = sai_so(v, &[0.0, 1.0, 0.0], (x.luc - v.do_luc).max(0.0)).0;
            let dang = if v.hinh.cac.len() > 1 { 10 } else { v.hinh.cac[0].dang as usize };
            json!({
                "so": v.so, "ban": v.ban, "x": tron(g[0], 2), "y": tron(g[1], 2), "z": tron(v.vt.z, 2), "rong": tron(co[0], 2), "sau": tron(co[1], 2), "cao": tron(co[2], 2),
                "goc_do": tron(v.vt.goc.to_degrees(), 1), "dang": TEN_DANG[dang], "tinh_trang": TINH_TRANG[v.tinh_trang as usize], "van_toc": v.v.map(|t| tron(t, 2)), "khop": tron(1.0 - v.lech, 3),
                "sai_mm": tron(10.0 * sai[0].hypot(sai[1]).hypot(if v.vt.z > 0.3 { sai[2] } else { 0.0 }), 1),
                "the_tich": tron(v.hinh.cac.iter().map(|k| k.the_tich()).sum(), 2), "so_goc": v.so_goc, "mau": rgb(v.mau).map(|c| (c * 255.0) as u8), "dat": noi,
                "chan": chan, "vien": bong(&v.hinh, &v.vt, &c.tt).iter().max_by_key(|d| d.len()).map(|d| diem(d)),
            })
        }).collect();
        j
    }
}
