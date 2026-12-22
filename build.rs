use std::env;
use std::path::PathBuf;

fn main() {
    if env::var("CARGO_FEATURE_CUDA").is_err() {
        return;
    }

    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let cuda_dir = manifest_dir.join("cuda");
    let lib_path = cuda_dir.join("vyrion_vanity_cuda.lib");

    println!("cargo:rerun-if-changed={}", cuda_dir.join("vanity_cuda.cu").display());
    println!("cargo:rerun-if-changed={}", lib_path.display());

    if !lib_path.exists() {
        panic!(
            "CUDA library not found at {}. Compile it first with nvcc -O3 -arch=sm_120 -lib vanity_cuda.cu -o vyrion_vanity_cuda.lib",
            lib_path.display()
        );
    }

    println!("cargo:rustc-link-search=native={}", cuda_dir.display());
    println!("cargo:rustc-link-lib=static=vyrion_vanity_cuda");

    // Link static CUDA runtime so no cudart DLL is required at runtime.
    let cuda_root = env::var("CUDA_PATH")
        .unwrap_or_else(|_| r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5".to_string());
    let cuda_lib = PathBuf::from(cuda_root).join("lib").join("x64");
    println!("cargo:rustc-link-search=native={}", cuda_lib.display());
    println!("cargo:rustc-link-lib=static=cudart_static");
    println!("cargo:rustc-link-lib=advapi32");
    println!("cargo:rustc-link-lib=user32");
    println!("cargo:rustc-link-lib=shell32");
}
