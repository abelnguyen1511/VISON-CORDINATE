//! Nén JPEG cho hình trên web: bằng khối NVJPG của Jetson, máy không có khối đó thì bằng CPU.
use gst::prelude::*;
use gstreamer as gst;
use gstreamer_app as gst_app;
use gstreamer_video as gst_video;
use tam_go::tach::{ba_lop, AnhYuv};

extern "C" {
    fn nen_jpeg(y: *const u8, u: *const u8, v: *const u8, w: i32, h: i32, buoc: i32, chat_luong: i32, ra: *mut *mut u8) -> libc::c_ulong;
}

pub struct BoNen {
    chat_luong: i32,
    nv: Option<NvJpg>,
    /// Khối NVJPG không có, hay đã hỏng một lần: từ đó chỉ dùng CPU
    bo_nv: bool,
    /// Ba lớp đã tách cho cách nén bằng CPU
    lop: Vec<u8>,
}

impl BoNen {
    pub fn moi(chat_luong: i32) -> BoNen {
        // TAM_GO_NEN=cpu: để so hai cách
        BoNen { chat_luong, nv: None, bo_nv: std::env::var("TAM_GO_NEN").is_ok_and(|v| v == "cpu"), lop: vec![] }
    }

    pub fn jpeg(&mut self, a: &AnhYuv) -> Vec<u8> {
        if a.w < 2 || a.h < 2 {
            return vec![];
        }
        // khối NVJPG không nhận ảnh nhỏ hơn 16 pixel
        if !self.bo_nv && a.w.min(a.h) >= 16 {
            if self.nv.as_ref().is_none_or(|n| (n.tt.width() as usize, n.tt.height() as usize) != (a.w, a.h)) {
                self.nv = None;
                self.nv = NvJpg::moi(a.w as u32, a.h as u32, self.chat_luong);
            }
            if let Some(d) = self.nv.as_ref().and_then(|n| n.nen(a)) {
                return d;
            }
            (self.nv, self.bo_nv) = (None, true);
        }
        self.bang_cpu(a)
    }

    fn bang_cpu(&mut self, a: &AnhYuv) -> Vec<u8> {
        let (w, h) = (a.w.next_multiple_of(16), a.h.next_multiple_of(16));
        self.lop.resize(w * h * 3 / 2, 0);
        let (y, c) = self.lop.split_at_mut(w * h);
        let (u, v) = c.split_at_mut(w * h / 4);
        ba_lop(a, y, w, u, v, w / 2);
        let mut p = std::ptr::null_mut();
        // SAFETY: ba lớp đã đủ w * h và w * h / 4 byte, w và h là bội của 16; vùng trả về do malloc cấp, chép ra rồi trả lại
        unsafe {
            let n = nen_jpeg(y.as_ptr(), u.as_ptr(), v.as_ptr(), a.w as i32, a.h as i32, w as i32, self.chat_luong, &mut p);
            if p.is_null() {
                return vec![];
            }
            let v = std::slice::from_raw_parts(p, n as usize).to_vec();
            libc::free(p as *mut libc::c_void);
            v
        }
    }
}

/// Khối nén JPEG riêng của Jetson, gọi qua GStreamer.
struct NvJpg {
    ong: gst::Pipeline,
    vao: gst_app::AppSrc,
    ra: gst_app::AppSink,
    /// Vùng nhớ ảnh vào dùng đi dùng lại, khỏi xin mới mỗi khung
    kho: gst::BufferPool,
    tt: gst_video::VideoInfo,
}

impl NvJpg {
    fn moi(w: u32, h: u32, chat_luong: i32) -> Option<NvJpg> {
        gst::init().ok()?;
        gst::ElementFactory::find("nvjpegenc")?;
        let tt = gst_video::VideoInfo::builder(gst_video::VideoFormat::I420, w, h).fps(gst::Fraction::new(30, 1)).build().ok()?;
        let kieu = tt.to_caps().ok()?;
        let ong = gst::parse::launch(&format!("appsrc name=vao format=time ! nvjpegenc quality={chat_luong} ! appsink name=ra sync=false max-buffers=1")).ok()?.downcast::<gst::Pipeline>().ok()?;
        let vao = ong.by_name("vao")?.downcast::<gst_app::AppSrc>().ok()?;
        let ra = ong.by_name("ra")?.downcast::<gst_app::AppSink>().ok()?;
        vao.set_caps(Some(&kieu));
        let kho = gst::BufferPool::new();
        let mut c = kho.config();
        c.set_params(Some(&kieu), tt.size() as u32, 2, 0);
        kho.set_config(c).ok()?;
        kho.set_active(true).ok()?;
        let n = NvJpg { ong, vao, ra, kho, tt };
        n.ong.set_state(gst::State::Playing).ok()?;
        Some(n)
    }

    fn nen(&self, a: &AnhYuv) -> Option<Vec<u8>> {
        let mut b = self.kho.acquire_buffer(None).ok()?;
        {
            let mut m = b.get_mut()?.map_writable().ok()?;
            let (buoc, cho) = (self.tt.stride(), self.tt.offset());
            let (y, c) = m.as_mut_slice().split_at_mut(cho[1]);
            let (u, v) = c.split_at_mut(cho[2] - cho[1]);
            ba_lop(a, y, buoc[0] as usize, u, v, buoc[1] as usize);
        }
        self.vao.push_buffer(b).ok()?;
        let m = self.ra.try_pull_sample(gst::ClockTime::from_seconds(2))?;
        let d = m.buffer()?.map_readable().ok()?;
        (d.starts_with(&[0xff, 0xd8]) && d.len() > 200).then(|| d.to_vec())
    }
}

impl Drop for NvJpg {
    fn drop(&mut self) {
        let _ = self.ong.set_state(gst::State::Null);
        let _ = self.kho.set_active(false);
    }
}

#[cfg(test)]
mod thu {
    use super::*;

    /// Cỡ ảnh ghi trong đầu tệp JPEG.
    fn co(d: &[u8]) -> (usize, usize) {
        let so = |i: usize| u16::from_be_bytes([d[i], d[i + 1]]) as usize;
        let mut i = 2;
        while i + 9 < d.len() {
            if (0xc0..=0xc3).contains(&d[i + 1]) {
                return (so(i + 7), so(i + 5));
            }
            i += 2 + so(i + 2);
        }
        (0, 0)
    }

    #[test]
    fn hai_cach_nen_va_doi_co_anh() {
        // máy không có khối NVJPG thì hai lần nén đều bằng CPU
        let mut b = BoNen::moi(82);
        for (w, h) in [(1162, 700), (640, 482), (18, 34), (1162, 700)] {
            let a = AnhYuv { w, h, y: (0..w * h).map(|k| (40 + (k % w + k / w) % 160) as u8).collect(), uv: vec![140; w * h / 2] };
            let (x, y) = (b.jpeg(&a), b.bang_cpu(&a));
            for d in [&x, &y] {
                assert!(d.starts_with(&[0xff, 0xd8]) && d.ends_with(&[0xff, 0xd9]));
                assert_eq!(co(d), (w, h));
            }
            assert!(x.len() < 2 * y.len() + 500 && y.len() < 2 * x.len() + 500, "{} {}", x.len(), y.len());
        }
        assert!(b.jpeg(&AnhYuv::default()).is_empty());
    }
}
