// SPDX-License-Identifier: Apache-2.0
use std::env;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=csrc/roce_rdma_xfer.c");
    println!("cargo:rerun-if-changed=csrc/roce_rdma_xfer.h");
    println!("cargo:rerun-if-env-changed=CC");
    println!("cargo:rerun-if-env-changed=MAG_ROCE_LINK_IBVERBS");

    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR must be set"));
    let obj_path = out_dir.join("roce_rdma_xfer.o");
    let lib_path = out_dir.join("libroce_rdma_xfer.a");
    let cc = env::var("CC").unwrap_or_else(|_| "gcc".to_string());
    let link_ibverbs = env::var("MAG_ROCE_LINK_IBVERBS")
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false);

    let mut cmd = Command::new(&cc);
    cmd.args([
        "-std=gnu11",
        "-O2",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-fPIC",
        "-fstack-protector-strong",
        "-D_FORTIFY_SOURCE=2",
        "-c",
        "csrc/roce_rdma_xfer.c",
        "-o",
    ])
    .arg(&obj_path);

    if link_ibverbs {
        cmd.arg("-DMAG_ROCE_USE_SYSTEM_VERBS");
    }

    let status = cmd
        .status()
        .unwrap_or_else(|err| panic!("failed to invoke C compiler '{cc}': {err}"));
    assert!(
        status.success(),
        "C compiler '{cc}' failed building csrc/roce_rdma_xfer.c (exit {status})"
    );

    let ar = env::var("AR").unwrap_or_else(|_| "ar".to_string());
    let ar_status = Command::new(&ar)
        .args(["rcs"])
        .arg(&lib_path)
        .arg(&obj_path)
        .status()
        .unwrap_or_else(|err| panic!("failed to invoke archiver '{ar}': {err}"));
    assert!(
        ar_status.success(),
        "archiver '{ar}' failed building libroce_rdma_xfer.a (exit {ar_status})"
    );

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=roce_rdma_xfer");
    println!("cargo:rustc-link-lib=pthread");
    println!("cargo:rustc-link-lib=dl");
    if link_ibverbs {
        println!("cargo:rustc-link-lib=ibverbs");
    }
}
