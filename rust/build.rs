//! Dịch phần C, C++ (gọi TensorRT, nén JPEG), chỉ khi dựng chương trình chính (tính năng "may").
fn main() {
    println!("cargo:rerun-if-changed=cpp");
    #[cfg(feature = "may")]
    {
        let cuda = std::env::var("CUDA_HOME").unwrap_or("/usr/local/cuda".into());
        cc::Build::new().cpp(true).std("c++17").file("cpp/mang.cpp").file("cpp/khoanh.cpp").file("cpp/edgetam.cpp").file("cpp/nan.cpp").file("cpp/yolo.cpp").include("/opt/nvidia/vpi3/include").include(format!("{cuda}/include")).flag_if_supported("-Wno-deprecated-declarations").compile("mang");
        cc::Build::new().file("cpp/nen.c").opt_level(3).compile("nen");
        println!("cargo:rustc-link-search=native={cuda}/lib64");
        println!("cargo:rustc-link-arg-bins=-Wl,-rpath,{cuda}/lib64");
        println!("cargo:rustc-link-lib=nvinfer");
        // VPI: nắn ảnh trên GPU
        println!("cargo:rustc-link-search=native=/opt/nvidia/vpi3/lib/aarch64-linux-gnu");
        println!("cargo:rustc-link-arg-bins=-Wl,-rpath,/opt/nvidia/vpi3/lib/aarch64-linux-gnu");
        println!("cargo:rustc-link-lib=nvvpi");
        println!("cargo:rustc-link-lib=cudart");
        // nối tĩnh: khối NVJPG của NVIDIA kéo theo một bản libjpeg khác trùng tên hàm, để lộ hàm của bản này ra là nó gọi nhầm rồi tự thoát
        println!("cargo:rustc-link-search=native=/usr/lib/aarch64-linux-gnu");
        println!("cargo:rustc-link-lib=static=jpeg");
    }
}
