// SPDX-License-Identifier: Apache-2.0

use mag_roce_kv::kv_snapshot_codec::{
    decode_view, encode_snapshot, generate_synthetic_snapshot, parse_header, sha256_hex,
    CodecError, KvEncoding, KvShape, ModelProfile, HEADER_LEN, SLAB_ALIGN,
};
use mag_roce_kv::rocev2_endpoint::{
    format_oob_handshake, parse_oob_handshake, probe_roce_rdma, BackendKind, EndpointError,
    HostStagedEndpoint, KvSnapshotTransport, MemoryHostStagedBridge, OobHandshake,
    RoceV2HostStagedEndpoint, TcpFallbackTransport, TransportKind, DEFAULT_MAX_SNAPSHOT_BYTES,
    MAX_RECEIPT_BYTES, TCP_MAGIC,
};
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::process::{Command, Stdio};
use std::thread;

fn tiny_shape() -> KvShape {
    ModelProfile::Tiny.shape(32)
}

#[test]
fn codec_roundtrip_all_encodings_and_zero_copy() {
    let shape = tiny_shape();
    let model_hash = ModelProfile::Tiny.model_hash();
    for encoding in [
        KvEncoding::DenseFp16,
        KvEncoding::AffineK8V4,
        KvEncoding::RotatedK4V4,
    ] {
        let (k_len, v_len, m_len) = shape.slab_sizes(encoding).expect("sizes");
        let key: Vec<u8> = (0..k_len as usize)
            .map(|i| (i.wrapping_mul(31) ^ 0x5a) as u8)
            .collect();
        let val: Vec<u8> = (0..v_len as usize)
            .map(|i| (i.wrapping_mul(17) ^ 0xa5) as u8)
            .collect();
        let meta: Vec<u8> = (0..m_len as usize)
            .map(|i| (i.wrapping_mul(13) ^ 0x3c) as u8)
            .collect();

        let frame =
            encode_snapshot(encoding, model_hash, shape, &key, &val, &meta).expect("encode");
        assert_eq!(frame.len() % SLAB_ALIGN, 0);

        let view = decode_view(&frame).expect("decode");
        assert_eq!(view.header().encoding, encoding);
        assert_eq!(view.header().model_hash, model_hash);
        assert_eq!(view.header().shape, shape);
        assert_eq!(view.key_slab(), key.as_slice());
        assert_eq!(view.value_slab(), val.as_slice());
        assert_eq!(view.meta_slab(), meta.as_slice());

        // Zero-copy pointer proof: slab slices borrow straight out of `frame`.
        let base = frame.as_ptr() as usize;
        assert_eq!(
            view.key_slab().as_ptr() as usize,
            base + view.header().key_offset as usize
        );
        assert_eq!(
            view.value_slab().as_ptr() as usize,
            base + view.header().value_offset as usize
        );
        if !meta.is_empty() {
            assert_eq!(
                view.meta_slab().as_ptr() as usize,
                base + view.header().meta_offset as usize
            );
        }
        assert_eq!(
            view.header().group_size,
            encoding.group_size_for(shape.head_dim)
        );
    }
}

#[test]
fn magnitude_4k_16k_32k_tensor_sizing() {
    let qwen4_4k = ModelProfile::Qwen4_32B.shape(4096);
    let (k, v, m) = qwen4_4k.slab_sizes(KvEncoding::DenseFp16).unwrap();
    assert_eq!(k + v + m, 1024 * 1024 * 1024); // 1024 MiB FP16

    let (k, v, m) = qwen4_4k.slab_sizes(KvEncoding::AffineK8V4).unwrap();
    assert_eq!(k + v + m, 448 * 1024 * 1024); // 256K + 128V + 64M = 448 MiB

    let (k, v, m) = qwen4_4k.slab_sizes(KvEncoding::RotatedK4V4).unwrap();
    assert_eq!(k + v + m, 268 * 1024 * 1024); // 128K + 128V + 12M = 268 MiB

    let qwen4_16k = ModelProfile::Qwen4_32B.shape(16_384);
    assert_eq!(
        qwen4_16k
            .layout(KvEncoding::DenseFp16)
            .unwrap()
            .total_frame_len,
        4 * 1024 * 1024 * 1024 + HEADER_LEN as u64
    );

    let qwen4_32k = ModelProfile::Qwen4_32B.shape(32_768);
    assert_eq!(
        qwen4_32k
            .layout(KvEncoding::DenseFp16)
            .unwrap()
            .total_frame_len,
        8 * 1024 * 1024 * 1024 + HEADER_LEN as u64
    );

    let llama_4k = ModelProfile::Llama3_8B.shape(4096);
    let (lk, lv, lm) = llama_4k.slab_sizes(KvEncoding::DenseFp16).unwrap();
    assert_eq!(lk + lv + lm, 512 * 1024 * 1024);

    let gemma_4k = ModelProfile::Gemma4_27B.shape(4096);
    let (gk, gv, gm) = gemma_4k.slab_sizes(KvEncoding::DenseFp16).unwrap();
    assert_eq!(gk + gv + gm, 736 * 1024 * 1024);

    assert_eq!(KvEncoding::DenseFp16.magnitude_identity(), "dense");
    assert_eq!(
        KvEncoding::AffineK8V4.magnitude_identity(),
        "affine_k8_uniform_v4"
    );
    assert_eq!(
        KvEncoding::RotatedK4V4.magnitude_identity(),
        "rotated_k4_uniform_v4"
    );
}

#[test]
fn codec_rejects_corruption_truncation_and_invalid_headers() {
    let shape = tiny_shape();
    let frame = generate_synthetic_snapshot(
        shape,
        KvEncoding::AffineK8V4,
        ModelProfile::Tiny.model_hash(),
        99,
    )
    .expect("generate");

    // Truncated header & payload
    assert!(matches!(
        decode_view(&frame[..10]),
        Err(CodecError::TooShort { .. })
    ));
    assert!(matches!(
        decode_view(&frame[..frame.len() - 1]),
        Err(CodecError::LengthMismatch { .. })
    ));

    // Trailing byte
    let mut extra = frame.clone();
    extra.push(0);
    assert!(matches!(
        decode_view(&extra),
        Err(CodecError::LengthMismatch { .. })
    ));

    // Bad magic
    let mut bad_magic = frame.clone();
    bad_magic[0] ^= 0xff;
    assert!(matches!(decode_view(&bad_magic), Err(CodecError::BadMagic)));

    // Unsupported version
    let mut bad_ver = frame.clone();
    bad_ver[8..12].copy_from_slice(&2u32.to_le_bytes());
    assert!(matches!(
        decode_view(&bad_ver),
        Err(CodecError::UnsupportedVersion(2))
    ));

    // Unknown encoding
    let mut bad_enc = frame.clone();
    bad_enc[12..16].copy_from_slice(&7u32.to_le_bytes());
    assert!(matches!(
        decode_view(&bad_enc),
        Err(CodecError::UnknownEncoding(7))
    ));

    // Non-zero flags
    let mut bad_flags = frame.clone();
    bad_flags[124..128].copy_from_slice(&1u32.to_le_bytes());
    assert!(matches!(
        decode_view(&bad_flags),
        Err(CodecError::InvalidFlags(1))
    ));

    // Non-zero reserved byte
    let mut bad_res = frame.clone();
    bad_res[165] = 1;
    assert!(matches!(
        decode_view(&bad_res),
        Err(CodecError::NonZeroReserved)
    ));

    // Invalid group_size
    let mut bad_grp = frame.clone();
    bad_grp[120..124].copy_from_slice(&16u32.to_le_bytes());
    assert!(matches!(
        decode_view(&bad_grp),
        Err(CodecError::InvalidGroupSize { .. })
    ));

    // Bit flip in key slab, value slab, meta slab -> SHA-256 mismatch
    let hdr = parse_header(&frame).unwrap();
    for off in [
        hdr.key_offset as usize + 3,
        hdr.value_offset as usize + 7,
        hdr.meta_offset as usize + 1,
        128 + 5, // inside checksum field itself
    ] {
        let mut flipped = frame.clone();
        flipped[off] ^= 0x01;
        assert!(
            matches!(
                decode_view(&flipped),
                Err(CodecError::ChecksumMismatch { .. })
            ),
            "offset {off} flip must fail SHA-256"
        );
    }

    // Invalid shapes
    assert!(matches!(
        KvShape {
            num_layers: 2,
            num_kv_heads: 2,
            head_dim: 48,
            seq_len: 16,
        }
        .validate(KvEncoding::AffineK8V4),
        Err(CodecError::InvalidShape(_))
    ));
    assert!(matches!(
        KvShape {
            num_layers: 2,
            num_kv_heads: 2,
            head_dim: 31,
            seq_len: 16,
        }
        .validate(KvEncoding::RotatedK4V4),
        Err(CodecError::InvalidShape(_))
    ));

    // Non-zero padding byte check using a shape producing slab alignment padding
    let padded_shape = KvShape {
        num_layers: 1,
        num_kv_heads: 1,
        head_dim: 32,
        seq_len: 1,
    };
    let mut padded =
        generate_synthetic_snapshot(padded_shape, KvEncoding::AffineK8V4, [0x11; 32], 7).unwrap();
    let ph = parse_header(&padded).unwrap();
    assert!((ph.key_offset + ph.key_len) < ph.value_offset);
    padded[(ph.key_offset + ph.key_len) as usize] = 0xaa;
    assert!(matches!(
        decode_view(&padded),
        Err(CodecError::NonZeroPadding(_))
    ));
}

fn sample_ready_oob() -> OobHandshake {
    OobHandshake {
        role: "ready".into(),
        session: "sess-1".into(),
        iter: 0,
        qpn: 0x1234,
        psn: 0x5678,
        lid: 0,
        gid: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xff, 0xff, 192, 0, 2, 2],
        gid_index: 3,
        mtu: 4096,
        total_bytes: 1024,
        slot_bytes: 4096,
        num_slots: 4,
        raddr: 0x7f00_0000_1000,
        rkey: 0xdead_beef,
        mr_len: 16_384,
        sha256: "a".repeat(64),
        rdma_dev: "rocep5s0".into(),
    }
}

#[test]
fn oob_handshake_validation_and_rejection() {
    let ok = sample_ready_oob();
    let wire = format_oob_handshake(&ok).expect("format");
    let parsed =
        parse_oob_handshake(&wire, Some("ready"), DEFAULT_MAX_SNAPSHOT_BYTES).expect("parse");
    assert_eq!(parsed, ok);

    // Role mismatch
    assert!(parse_oob_handshake(&wire, Some("sender"), DEFAULT_MAX_SNAPSHOT_BYTES).is_err());

    // Duplicate key
    let mut dup = wire.clone();
    dup.extend_from_slice(b"mtu=4096\n");
    assert!(parse_oob_handshake(&dup, None, DEFAULT_MAX_SNAPSHOT_BYTES).is_err());

    // Unknown key
    let mut unk = wire.clone();
    unk.extend_from_slice(b"evil=1\n");
    assert!(parse_oob_handshake(&unk, None, DEFAULT_MAX_SNAPSHOT_BYTES).is_err());

    // CR/NUL injection
    let text = String::from_utf8(wire.clone()).unwrap();
    let crlf = text.replace('\n', "\r\n").into_bytes();
    assert!(parse_oob_handshake(&crlf, None, DEFAULT_MAX_SNAPSHOT_BYTES).is_err());

    // Zero GID
    let mut bad = ok.clone();
    bad.gid = [0; 16];
    assert!(format_oob_handshake(&bad).is_err());

    // Unaligned raddr / rkey=0 / overflow
    let mut bad = ok.clone();
    bad.raddr += 8;
    assert!(format_oob_handshake(&bad).is_err());

    let mut bad = ok.clone();
    bad.rkey = 0;
    assert!(format_oob_handshake(&bad).is_err());

    let mut bad = ok.clone();
    bad.raddr = u64::MAX & !0xfff;
    assert!(format_oob_handshake(&bad).is_err());

    // Invalid MTU
    let mut bad = ok.clone();
    bad.mtu = 1500;
    assert!(format_oob_handshake(&bad).is_err());

    // Sender role must not advertise remote MR
    let mut bad = ok;
    bad.role = "sender".into();
    assert!(format_oob_handshake(&bad).is_err());
}

#[test]
fn loopback_tcp_all_encodings_and_host_staged_endpoint() {
    let shape = ModelProfile::Tiny.shape(128);
    let model_hash = ModelProfile::Tiny.model_hash();
    let encodings = [
        KvEncoding::DenseFp16,
        KvEncoding::AffineK8V4,
        KvEncoding::RotatedK4V4,
    ];

    let frames: Vec<Vec<u8>> = encodings
        .iter()
        .enumerate()
        .map(|(i, &enc)| {
            generate_synthetic_snapshot(shape, enc, model_hash, 100 + i as u64).unwrap()
        })
        .collect();
    let expected_frames = frames.clone();

    let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
    let addr = listener.local_addr().expect("addr");

    let server = thread::spawn(move || {
        let (stream, _) = listener.accept().expect("accept");
        let transport = TcpFallbackTransport::new(stream).expect("transport");
        let max_len = expected_frames.iter().map(|f| f.len()).max().unwrap();
        let bridge = MemoryHostStagedBridge::new("srv-cpu0", vec![0u8; max_len]);
        let mut ep = RoceV2HostStagedEndpoint::new(BackendKind::Cpu, bridge, transport);

        for (iter, expected) in expected_frames.iter().enumerate() {
            let (rx, metrics) = ep.recv_kv_snapshot(iter as u32).expect("recv");
            assert!(metrics.sha256_match);
            assert_eq!(metrics.transport, TransportKind::TcpFallback);
            assert_eq!(&rx, expected);

            // Exercise HostStagedEndpoint scatter/drain/gather contract.
            ep.scatter_from_host(iter, 0, iter as u32, &rx, 0)
                .expect("scatter");
            ep.drain_slot(iter, iter as u32).expect("drain");
            let mut readback = vec![0u8; rx.len()];
            ep.gather_to_host(iter, 0, iter as u32, 0, &mut readback)
                .expect("gather");
            assert_eq!(&readback, expected);
        }
    });

    let stream = TcpStream::connect(addr).expect("connect");
    let transport = TcpFallbackTransport::new(stream).expect("transport");
    let bridge = MemoryHostStagedBridge::new("cli-cpu0", Vec::new());
    let mut ep = RoceV2HostStagedEndpoint::new(BackendKind::Cpu, bridge, transport);
    assert_eq!(ep.info().transport, TransportKind::TcpFallback);

    for (iter, frame) in frames.iter().enumerate() {
        let metrics = ep.push_kv_snapshot(iter as u32, frame).expect("send");
        assert!(metrics.sha256_match);
        assert_eq!(metrics.payload_bytes, frame.len() as u64);
        assert_eq!(metrics.sha256_hex, sha256_hex(frame));
    }
    server.join().expect("server thread");
}

#[test]
fn loopback_tcp_rejects_corrupted_payload() {
    let shape = tiny_shape();
    let frame = generate_synthetic_snapshot(
        shape,
        KvEncoding::RotatedK4V4,
        ModelProfile::Tiny.model_hash(),
        7,
    )
    .unwrap();
    let advertised_sha = sha256_hex(&frame);

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();

    let server = thread::spawn(move || {
        let (stream, _) = listener.accept().unwrap();
        let mut transport = TcpFallbackTransport::new(stream).unwrap();
        transport.recv_snapshot(0)
    });

    let mut client = TcpStream::connect(addr).unwrap();
    let mut bad_frame = frame.clone();
    let last = bad_frame.len() - 1;
    bad_frame[last] ^= 0x80; // flip trailing padding byte while sending original SHA-256

    client.write_all(&TCP_MAGIC).unwrap();
    client
        .write_all(&(bad_frame.len() as u64).to_be_bytes())
        .unwrap();
    let sha_bytes: Vec<u8> = (0..32)
        .map(|i| u8::from_str_radix(&advertised_sha[i * 2..i * 2 + 2], 16).unwrap())
        .collect();
    client.write_all(&sha_bytes).unwrap();
    client.write_all(&bad_frame).unwrap();
    client.flush().unwrap();

    // Server sends a FAIL receipt and returns Sha256Mismatch.
    let mut rlen_be = [0u8; 4];
    client.read_exact(&mut rlen_be).unwrap();
    let rlen = u32::from_be_bytes(rlen_be) as usize;
    assert!(
        (1..=MAX_RECEIPT_BYTES).contains(&rlen),
        "unexpected receipt frame length: {rlen}"
    );
    let mut rbuf = vec![0u8; rlen];
    client.read_exact(&mut rbuf).unwrap();
    let rtext = std::str::from_utf8(&rbuf).expect("receipt must be valid UTF-8");
    #[derive(serde::Deserialize)]
    #[serde(deny_unknown_fields)]
    struct ReceiptView {
        status: String,
        #[allow(dead_code)]
        iter: u32,
        #[allow(dead_code)]
        bytes: u64,
        #[allow(dead_code)]
        frame_sha256: String,
        #[allow(dead_code)]
        header_sha256: String,
        #[allow(dead_code)]
        wall_ms: f64,
        #[allow(dead_code)]
        throughput_gbps: f64,
        #[allow(dead_code)]
        error: Option<String>,
    }
    let receipt: ReceiptView = serde_json::from_str(rtext).unwrap();
    assert_eq!(receipt.status, "FAIL");

    let srv_res = server.join().unwrap();
    assert!(matches!(srv_res, Err(EndpointError::Sha256Mismatch { .. })));
}

#[test]
fn rdma_probe_nonexistent_device_fails_closed() {
    let res = probe_roce_rdma("nonexistent_roce0", Some(3), None);
    assert!(matches!(res, Err(EndpointError::RdmaUnavailable(_))));
}

#[test]
fn cli_end_to_end_tcp_json_report() {
    let bin = env!("CARGO_BIN_EXE_mag-roce-kv-bench");
    let srv_json = std::env::temp_dir().join("mag-roce-kv-test-srv.json");
    let cli_json = std::env::temp_dir().join("mag-roce-kv-test-cli.json");
    let _ = std::fs::remove_file(&srv_json);
    let _ = std::fs::remove_file(&cli_json);

    let mut srv = Command::new(bin)
        .args([
            "--mode",
            "server",
            "--transport",
            "tcp",
            "--bind",
            "127.0.0.1:0",
            "--encoding",
            "k4v4",
            "--profile",
            "tiny",
            "--seq-len",
            "256",
            "--iters",
            "3",
            "--json-out",
        ])
        .arg(&srv_json)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn server");

    use std::io::BufRead;
    let stdout = srv.stdout.take().expect("stdout");
    let mut reader = std::io::BufReader::new(stdout);
    let mut first_line = String::new();
    reader
        .read_line(&mut first_line)
        .expect("read listening line");
    let listen: serde_json::Value = serde_json::from_str(&first_line).expect("listening json");
    let bind_addr = listen["bind"].as_str().expect("bind addr").to_string();

    let cli_status = Command::new(bin)
        .args([
            "--mode",
            "client",
            "--transport",
            "tcp",
            "--connect",
            &bind_addr,
            "--encoding",
            "k4v4",
            "--profile",
            "tiny",
            "--seq-len",
            "256",
            "--iters",
            "3",
            "--json-out",
        ])
        .arg(&cli_json)
        .status()
        .expect("run client");
    assert!(cli_status.success(), "client failed");

    let srv_status = srv.wait().expect("wait server");
    assert!(srv_status.success(), "server failed");

    let report: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&cli_json).unwrap()).unwrap();
    assert_eq!(report["transport"], "tcp");
    assert_eq!(report["encoding"], "k4v4");
    assert_eq!(report["summary"]["iters"], 3);
    assert_eq!(report["summary"]["all_sha256_match"], true);
    let expected_len = ModelProfile::Tiny
        .shape(256)
        .layout(KvEncoding::RotatedK4V4)
        .unwrap()
        .total_frame_len;
    assert_eq!(report["summary"]["payload_bytes"], expected_len);

    let _ = std::fs::remove_file(&srv_json);
    let _ = std::fs::remove_file(&cli_json);
}
