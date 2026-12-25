//! Compiles the C++ of meshoptimizer that Engine uses, for a page. Needs
//! clang and llvm-ar (`tools/web.py` says so when they are missing).

fn main() {
    println!("cargo:rerun-if-changed=vendor");
    println!("cargo:rerun-if-changed=include_wasm32");
    // The library is for web builds alone; elsewhere there is nothing to do.
    if std::env::var("CARGO_CFG_TARGET_ARCH").as_deref() != Ok("wasm32") {
        return;
    }
    let mut build = cc::Build::new();
    build
        .cpp(true)
        .cpp_link_stdlib(None)
        // A page has no C or C++ library: the few functions needed come from
        // these headers, by way of LLVM.
        .flag("-isystem")
        .flag("include_wasm32")
        .define("NDEBUG", None);
    if std::env::var_os("AR_wasm32_unknown_unknown").is_none() {
        build.archiver("llvm-ar");
    }
    for file in [
        "allocator",
        "indexcodec",
        "indexgenerator",
        "simplifier",
        "vertexcodec",
    ] {
        build.file(format!("vendor/src/{file}.cpp"));
    }
    build.compile("meshopt_cpp");
}
