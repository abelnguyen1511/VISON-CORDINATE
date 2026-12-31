/// Bộ vẽ và bộ nén viết bằng C (NEON), dịch theo đúng con chip đang dùng.
fn main() {
    for t in ["ve_nhanh.c", "nen_anh.c", "nen_anh.h"] { println!("cargo:rerun-if-changed={t}"); }
    cc::Build::new().files(["ve_nhanh.c", "nen_anh.c"]).opt_level(3).flag("-march=native").flag("-ffast-math").flag("-fno-finite-math-only").flag_if_supported("-Wno-misleading-indentation").compile("ve");
}
