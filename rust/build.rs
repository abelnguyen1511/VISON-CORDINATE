//! Dịch phần C++ gọi TensorRT, chỉ khi dựng chương trình chính (tính năng "may").
fn main() {
    println!("cargo:rerun-if-changed=trt/mang.cpp");
    if std::env::var_os("CARGO_FEATURE_MAY").is_none() {
        return;
    }
    let cuda = std::env::var("CUDA_HOME").unwrap_or("/usr/local/cuda".into());
    cc::Build::new().cpp(true).std("c++17").file("trt/mang.cpp").include(format!("{cuda}/include")).flag_if_supported("-Wno-deprecated-declarations").compile("mang");
    println!("cargo:rustc-link-search=native={cuda}/lib64");
    println!("cargo:rustc-link-arg-bins=-Wl,-rpath,{cuda}/lib64");
    println!("cargo:rustc-link-lib=nvinfer");
    println!("cargo:rustc-link-lib=cudart");
}
