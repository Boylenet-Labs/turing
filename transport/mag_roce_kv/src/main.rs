// SPDX-License-Identifier: Apache-2.0
//! CLI benchmark harness for Magnitude Phase-0 25GbE RoCEv2 & TCP KV-cache
//! snapshot transfers (`mag-roce-kv-bench`).

use mag_roce_kv::kv_snapshot_codec::{
    generate_synthetic_snapshot, KvEncoding, KvShape, ModelProfile,
};
use mag_roce_kv::rocev2_endpoint::{
    probe_roce_rdma, BackendKind, MemoryHostStagedBridge, RdmaRoceV2Transport, RoceConfig,
    RoceV2HostStagedEndpoint, TcpFallbackTransport, TransferMetrics, TransportKind,
    DEFAULT_MAX_SNAPSHOT_BYTES, DEFAULT_NUM_SLOTS, DEFAULT_SLOT_BYTES, DEFAULT_TIMEOUT_S,
};
use serde::Serialize;
use std::env;
use std::fs;
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::PathBuf;
use std::process::ExitCode;
use std::str::FromStr;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mode {
    Server,
    Client,
    Probe,
}

#[derive(Debug)]
struct Cli {
    mode: Mode,
    transport: TransportKind,
    ib_dev: String,
    gid_idx: Option<u32>,
    bind: Option<SocketAddr>,
    connect: Option<SocketAddr>,
    encoding: KvEncoding,
    profile: ModelProfile,
    layers: Option<u32>,
    kv_heads: Option<u32>,
    head_dim: Option<u32>,
    seq_len: u32,
    iters: u32,
    slot_bytes: u32,
    num_slots: u32,
    timeout_s: i32,
    seed: u64,
    session: String,
    json_out: Option<PathBuf>,
}

#[derive(Serialize)]
struct SummaryMetrics {
    iters: usize,
    all_sha256_match: bool,
    payload_bytes: u64,
    payload_mib: f64,
    min_wall_ms: f64,
    median_wall_ms: f64,
    max_wall_ms: f64,
    median_throughput_gbps: f64,
    max_throughput_gbps: f64,
    median_rdma_only_gbps: f64,
}

#[derive(Serialize)]
struct BenchReport {
    mode: String,
    transport: TransportKind,
    encoding: String,
    magnitude_codec_identity: String,
    profile: String,
    shape: KvShape,
    ib_dev: String,
    gid_idx: Option<u32>,
    slot_bytes: u32,
    num_slots: u32,
    summary: SummaryMetrics,
    iterations: Vec<TransferMetrics>,
}

fn usage() -> &'static str {
    "Usage: mag-roce-kv-bench --mode server|client|probe [OPTIONS]

Options:
  --mode server|client|probe      Execution role (required)
  --transport rdma|tcp            Wire transport, no silent fallback (default: tcp)
  --ib-dev <name|auto>            RDMA device name, e.g. rocep5s0 (default: auto)
  --gid-idx <0..255>              Explicit RoCE v2 GID table index (optional)
  --bind <ip:port>                Server TCP OOB / data bind address
  --connect <ip:port>             Client target TCP OOB / data address
  --encoding fp16|k8v4|k4v4|k3v2      KV wire encoding (default: fp16)
  --profile <name>                llama-8b | qwen4-32b | gemma4-27b | tiny (default: qwen4-32b)
  --layers <n>                    Override profile layer count
  --kv-heads <n>                  Override profile KV head count
  --head-dim <n>                  Override profile head dimension
  --seq-len <n>                   KV sequence length in tokens (default: 4096)
  --iters <n>                     Number of snapshot transfers (default: 5)
  --slot-bytes <n>                RDMA slot size in bytes, 4096-aligned (default: 2097152)
  --num-slots <n>                 RDMA pipeline slots 1..64 (default: 8)
  --timeout-s <n>                 RDMA CQ poll timeout in seconds (default: 30)
  --seed <n>                      Synthetic KV slab PRNG seed (default: 42)
  --session <token>               OOB session identifier (default: mag-kv-p0)
  --json-out <path>               Write structured JSON benchmark report
  -h, --help                      Print this help message"
}

fn take_val(args: &[String], idx: &mut usize, flag: &str) -> Result<String, String> {
    *idx += 1;
    args.get(*idx)
        .cloned()
        .ok_or_else(|| format!("missing value for {flag}"))
}

fn parse_cli() -> Result<Cli, String> {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() || args.iter().any(|a| a == "-h" || a == "--help") {
        return Err(usage().to_string());
    }
    let mut mode: Option<Mode> = None;
    let mut transport = TransportKind::TcpFallback;
    let mut ib_dev = "auto".to_string();
    let mut gid_idx: Option<u32> = None;
    let mut bind: Option<SocketAddr> = None;
    let mut connect: Option<SocketAddr> = None;
    let mut encoding = KvEncoding::DenseFp16;
    let mut profile = ModelProfile::Qwen4_32B;
    let mut layers: Option<u32> = None;
    let mut kv_heads: Option<u32> = None;
    let mut head_dim: Option<u32> = None;
    let mut seq_len = 4096u32;
    let mut iters = 5u32;
    let mut slot_bytes = DEFAULT_SLOT_BYTES;
    let mut num_slots = DEFAULT_NUM_SLOTS;
    let mut timeout_s = DEFAULT_TIMEOUT_S;
    let mut seed = 42u64;
    let mut session = "mag-kv-p0".to_string();
    let mut json_out: Option<PathBuf> = None;

    let mut i = 0usize;
    while i < args.len() {
        let arg = args[i].as_str();
        match arg {
            "--mode" => {
                let v = take_val(&args, &mut i, arg)?;
                mode = Some(match v.as_str() {
                    "server" => Mode::Server,
                    "client" => Mode::Client,
                    "probe" => Mode::Probe,
                    _ => {
                        return Err(format!(
                            "invalid --mode '{v}' (expected server|client|probe)"
                        ))
                    }
                });
            }
            "--transport" => {
                let v = take_val(&args, &mut i, arg)?;
                transport = match v.as_str() {
                    "rdma" => TransportKind::RoceV2Rdma,
                    "tcp" => TransportKind::TcpFallback,
                    _ => return Err(format!("invalid --transport '{v}' (expected rdma|tcp)")),
                };
            }
            "--ib-dev" => ib_dev = take_val(&args, &mut i, arg)?,
            "--gid-idx" => {
                let v = take_val(&args, &mut i, arg)?;
                let g = v
                    .parse::<u32>()
                    .map_err(|_| format!("invalid --gid-idx '{v}'"))?;
                if g > 255 {
                    return Err("--gid-idx must be in 0..=255".into());
                }
                gid_idx = Some(g);
            }
            "--bind" => {
                let v = take_val(&args, &mut i, arg)?;
                bind = Some(
                    v.parse::<SocketAddr>()
                        .map_err(|e| format!("invalid --bind '{v}': {e}"))?,
                );
            }
            "--connect" => {
                let v = take_val(&args, &mut i, arg)?;
                connect = Some(
                    v.parse::<SocketAddr>()
                        .map_err(|e| format!("invalid --connect '{v}': {e}"))?,
                );
            }
            "--encoding" => {
                let v = take_val(&args, &mut i, arg)?;
                encoding = KvEncoding::from_str(&v).map_err(|e| e.to_string())?;
            }
            "--profile" => {
                let v = take_val(&args, &mut i, arg)?;
                profile = ModelProfile::from_str(&v).map_err(|e| e.to_string())?;
            }
            "--layers" => {
                let v = take_val(&args, &mut i, arg)?;
                layers = Some(v.parse().map_err(|_| format!("invalid --layers '{v}'"))?);
            }
            "--kv-heads" => {
                let v = take_val(&args, &mut i, arg)?;
                kv_heads = Some(v.parse().map_err(|_| format!("invalid --kv-heads '{v}'"))?);
            }
            "--head-dim" => {
                let v = take_val(&args, &mut i, arg)?;
                head_dim = Some(v.parse().map_err(|_| format!("invalid --head-dim '{v}'"))?);
            }
            "--seq-len" => {
                let v = take_val(&args, &mut i, arg)?;
                seq_len = v.parse().map_err(|_| format!("invalid --seq-len '{v}'"))?;
            }
            "--iters" => {
                let v = take_val(&args, &mut i, arg)?;
                iters = v.parse().map_err(|_| format!("invalid --iters '{v}'"))?;
                if iters == 0 {
                    return Err("--iters must be >= 1".into());
                }
            }
            "--slot-bytes" => {
                let v = take_val(&args, &mut i, arg)?;
                slot_bytes = v
                    .parse()
                    .map_err(|_| format!("invalid --slot-bytes '{v}'"))?;
            }
            "--num-slots" => {
                let v = take_val(&args, &mut i, arg)?;
                num_slots = v
                    .parse()
                    .map_err(|_| format!("invalid --num-slots '{v}'"))?;
            }
            "--timeout-s" => {
                let v = take_val(&args, &mut i, arg)?;
                timeout_s = v
                    .parse()
                    .map_err(|_| format!("invalid --timeout-s '{v}'"))?;
                if timeout_s <= 0 {
                    return Err("--timeout-s must be >= 1".into());
                }
            }
            "--seed" => {
                let v = take_val(&args, &mut i, arg)?;
                seed = v.parse().map_err(|_| format!("invalid --seed '{v}'"))?;
            }
            "--session" => session = take_val(&args, &mut i, arg)?,
            "--json-out" => json_out = Some(PathBuf::from(take_val(&args, &mut i, arg)?)),
            other => return Err(format!("unknown argument '{other}'\n\n{}", usage())),
        }
        i += 1;
    }

    let mode = mode.ok_or_else(|| format!("--mode is required\n\n{}", usage()))?;
    if mode == Mode::Server && bind.is_none() {
        return Err("--bind <ip:port> is required in --mode server".into());
    }
    if mode == Mode::Client && connect.is_none() {
        return Err("--connect <ip:port> is required in --mode client".into());
    }

    Ok(Cli {
        mode,
        transport,
        ib_dev,
        gid_idx,
        bind,
        connect,
        encoding,
        profile,
        layers,
        kv_heads,
        head_dim,
        seq_len,
        iters,
        slot_bytes,
        num_slots,
        timeout_s,
        seed,
        session,
        json_out,
    })
}

fn resolve_shape(cli: &Cli) -> KvShape {
    let mut shape = cli.profile.shape(cli.seq_len);
    if let Some(v) = cli.layers {
        shape.num_layers = v;
    }
    if let Some(v) = cli.kv_heads {
        shape.num_kv_heads = v;
    }
    if let Some(v) = cli.head_dim {
        shape.head_dim = v;
    }
    shape
}

fn median(values: &mut [f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    values.sort_by(|a, b| a.total_cmp(b));
    let mid = values.len() / 2;
    if values.len() % 2 == 1 {
        values[mid]
    } else {
        0.5 * (values[mid - 1] + values[mid])
    }
}

fn summarize(results: &[TransferMetrics]) -> SummaryMetrics {
    let mut walls: Vec<f64> = results.iter().map(|r| r.wall_ms).collect();
    let mut gbps: Vec<f64> = results.iter().map(|r| r.throughput_gbps).collect();
    let mut rdma_gbps: Vec<f64> = results.iter().map(|r| r.rdma_only_gbps).collect();
    let min_wall = walls.iter().copied().fold(f64::INFINITY, f64::min);
    let max_wall = walls.iter().copied().fold(0.0, f64::max);
    let max_gbps = gbps.iter().copied().fold(0.0, f64::max);
    let payload_bytes = results.first().map_or(0, |r| r.payload_bytes);
    SummaryMetrics {
        iters: results.len(),
        all_sha256_match: results.iter().all(|r| r.sha256_match),
        payload_bytes,
        payload_mib: payload_bytes as f64 / (1024.0 * 1024.0),
        min_wall_ms: if min_wall.is_finite() { min_wall } else { 0.0 },
        median_wall_ms: median(&mut walls),
        max_wall_ms: max_wall,
        median_throughput_gbps: median(&mut gbps),
        max_throughput_gbps: max_gbps,
        median_rdma_only_gbps: median(&mut rdma_gbps),
    }
}

fn emit_report(cli: &Cli, shape: KvShape, iterations: Vec<TransferMetrics>) -> Result<(), String> {
    let mode_str = match cli.mode {
        Mode::Server => "server",
        Mode::Client => "client",
        Mode::Probe => "probe",
    };
    let summary = summarize(&iterations);
    println!(
        "[{mode_str}] transport={} encoding={} profile={} seq={} payload={:.2} MiB iters={} median_wall={:.2} ms median_bw={:.2} Gbps max_bw={:.2} Gbps sha256_match={}",
        cli.transport.as_str(),
        cli.encoding.cli_name(),
        cli.profile.cli_name(),
        shape.seq_len,
        summary.payload_mib,
        summary.iters,
        summary.median_wall_ms,
        summary.median_throughput_gbps,
        summary.max_throughput_gbps,
        summary.all_sha256_match
    );
    let report = BenchReport {
        mode: mode_str.to_string(),
        transport: cli.transport,
        encoding: cli.encoding.cli_name().to_string(),
        magnitude_codec_identity: cli.encoding.magnitude_identity().to_string(),
        profile: cli.profile.cli_name().to_string(),
        shape,
        ib_dev: cli.ib_dev.clone(),
        gid_idx: cli.gid_idx,
        slot_bytes: cli.slot_bytes,
        num_slots: cli.num_slots,
        summary,
        iterations,
    };
    if let Some(path) = &cli.json_out {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)
                    .map_err(|e| format!("failed creating parent dir {}: {e}", parent.display()))?;
            }
        }
        let body = serde_json::to_string_pretty(&report)
            .map_err(|e| format!("failed serializing JSON report: {e}"))?;
        fs::write(path, body + "\n")
            .map_err(|e| format!("failed writing {}: {e}", path.display()))?;
    }
    if !report.summary.all_sha256_match {
        return Err("one or more iterations failed SHA-256 verification".into());
    }
    Ok(())
}

fn roce_config(cli: &Cli, preferred_ip: Option<String>) -> RoceConfig {
    RoceConfig {
        ib_dev: cli.ib_dev.clone(),
        gid_idx: cli.gid_idx,
        preferred_ip,
        slot_bytes: cli.slot_bytes,
        num_slots: cli.num_slots,
        timeout_s: cli.timeout_s,
        session: cli.session.clone(),
        max_frame_bytes: DEFAULT_MAX_SNAPSHOT_BYTES,
    }
}

fn run_server(cli: &Cli, shape: KvShape) -> Result<(), String> {
    let bind = cli.bind.expect("validated");
    let listener = TcpListener::bind(bind).map_err(|e| format!("failed binding {bind}: {e}"))?;
    let local_addr = listener
        .local_addr()
        .map_err(|e| format!("failed querying local_addr: {e}"))?;
    println!(
        "{}",
        serde_json::json!({
            "event": "listening",
            "transport": cli.transport.as_str(),
            "bind": local_addr.to_string(),
        })
    );
    let (stream, peer) = listener
        .accept()
        .map_err(|e| format!("accept failed on {local_addr}: {e}"))?;
    eprintln!("[server] accepted peer {peer}");

    let mut results = Vec::with_capacity(cli.iters as usize);
    match cli.transport {
        TransportKind::TcpFallback => {
            let transport = TcpFallbackTransport::new(stream).map_err(|e| e.to_string())?;
            let bridge = MemoryHostStagedBridge::new("server-tcp", Vec::new());
            let mut ep = RoceV2HostStagedEndpoint::new(BackendKind::Cpu, bridge, transport);
            for iter in 0..cli.iters {
                let (_frame, m) = ep.recv_kv_snapshot(iter).map_err(|e| e.to_string())?;
                println!(
                    "[server] iter={iter} bytes={} wall_ms={:.3} gbps={:.3} sha256={} match={}",
                    m.payload_bytes,
                    m.wall_ms,
                    m.throughput_gbps,
                    &m.sha256_hex[..16],
                    m.sha256_match
                );
                results.push(m);
            }
        }
        TransportKind::RoceV2Rdma => {
            let pref_ip = match bind.ip() {
                std::net::IpAddr::V4(v4) if !v4.is_unspecified() && !v4.is_loopback() => {
                    Some(v4.to_string())
                }
                _ => None,
            };
            let transport = RdmaRoceV2Transport::open(stream, roce_config(cli, pref_ip), true)
                .map_err(|e| e.to_string())?;
            let bridge = MemoryHostStagedBridge::new(&cli.ib_dev, Vec::new());
            let mut ep = RoceV2HostStagedEndpoint::new(BackendKind::Cpu, bridge, transport);
            for iter in 0..cli.iters {
                let (_frame, m) = ep.recv_kv_snapshot(iter).map_err(|e| e.to_string())?;
                println!(
                    "[server] iter={iter} bytes={} wall_ms={:.3} rdma_ms={:.3} gbps={:.3} mtu={:?} mr_reused={} sha256={} match={}",
                    m.payload_bytes,
                    m.wall_ms,
                    m.rdma_only_ms,
                    m.throughput_gbps,
                    m.mtu,
                    m.mr_reused,
                    &m.sha256_hex[..16],
                    m.sha256_match
                );
                results.push(m);
            }
        }
    }
    emit_report(cli, shape, results)
}

fn run_client(cli: &Cli, shape: KvShape) -> Result<(), String> {
    let connect = cli.connect.expect("validated");
    shape.validate(cli.encoding).map_err(|e| e.to_string())?;
    let model_hash = cli.profile.model_hash();
    let frame = generate_synthetic_snapshot(shape, cli.encoding, model_hash, cli.seed)
        .map_err(|e| e.to_string())?;
    eprintln!(
        "[client] generated synthetic {} snapshot ({:.2} MiB), connecting to {connect} via {}",
        cli.encoding.cli_name(),
        frame.len() as f64 / (1024.0 * 1024.0),
        cli.transport.as_str()
    );
    let stream =
        TcpStream::connect(connect).map_err(|e| format!("failed connecting to {connect}: {e}"))?;

    let mut results = Vec::with_capacity(cli.iters as usize);
    match cli.transport {
        TransportKind::TcpFallback => {
            let transport = TcpFallbackTransport::new(stream).map_err(|e| e.to_string())?;
            let bridge = MemoryHostStagedBridge::new("client-tcp", Vec::new());
            let mut ep = RoceV2HostStagedEndpoint::new(BackendKind::Cpu, bridge, transport);
            for iter in 0..cli.iters {
                let m = ep
                    .push_kv_snapshot(iter, &frame)
                    .map_err(|e| e.to_string())?;
                println!(
                    "[client] iter={iter} bytes={} wall_ms={:.3} gbps={:.3} sha256={} match={}",
                    m.payload_bytes,
                    m.wall_ms,
                    m.throughput_gbps,
                    &m.sha256_hex[..16],
                    m.sha256_match
                );
                results.push(m);
            }
        }
        TransportKind::RoceV2Rdma => {
            let transport = RdmaRoceV2Transport::open(stream, roce_config(cli, None), false)
                .map_err(|e| e.to_string())?;
            let bridge = MemoryHostStagedBridge::new(&cli.ib_dev, Vec::new());
            let mut ep = RoceV2HostStagedEndpoint::new(BackendKind::Cpu, bridge, transport);
            for iter in 0..cli.iters {
                let m = ep
                    .push_kv_snapshot(iter, &frame)
                    .map_err(|e| e.to_string())?;
                println!(
                    "[client] iter={iter} bytes={} wall_ms={:.3} rdma_ms={:.3} gbps={:.3} rdma_gbps={:.3} mtu={:?} mr_reused={} sha256={} match={}",
                    m.payload_bytes,
                    m.wall_ms,
                    m.rdma_only_ms,
                    m.throughput_gbps,
                    m.rdma_only_gbps,
                    m.mtu,
                    m.mr_reused,
                    &m.sha256_hex[..16],
                    m.sha256_match
                );
                results.push(m);
            }
        }
    }
    emit_report(cli, shape, results)
}

fn run() -> Result<(), String> {
    let cli = parse_cli()?;
    if cli.mode == Mode::Probe {
        let probe = probe_roce_rdma(&cli.ib_dev, cli.gid_idx, None).map_err(|e| e.to_string())?;
        println!(
            "{}",
            serde_json::to_string_pretty(&probe).map_err(|e| e.to_string())?
        );
        return Ok(());
    }
    let shape = resolve_shape(&cli);
    match cli.mode {
        Mode::Server => run_server(&cli, shape),
        Mode::Client => run_client(&cli, shape),
        Mode::Probe => unreachable!(),
    }
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(msg) => {
            eprintln!("error: {msg}");
            ExitCode::FAILURE
        }
    }
}
