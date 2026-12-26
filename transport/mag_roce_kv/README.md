# mag-roce-kv (Track M2)

Apache-2.0 standalone Rust + C/RDMA prototype for Magnitude Phase-0 25GbE RoCEv2
KV-cache snapshot transfer (`KvSnapshotCodec` + `RoceV2HostStagedEndpoint`).

## Architecture

- **`src/kv_snapshot_codec.rs`**: Binary `MAGKV01\0` wire format (192-byte
  cacheline-aligned header, `DenseFp16` / `AffineK8V4` / `RotatedK4V4` encodings
  matching Magnitude's `KvCodec` geometry plus a local `RotatedK3V2` encoding, 64-byte aligned K/V/metadata slabs,
  zero-copy `KvSnapshotView`, streaming SHA-256 verification, and deterministic
  synthetic KV slab generator matching Llama-8B / Qwen4-32B / Gemma4-27B shapes).
- **`src/k3v2_bitplane.rs`**: Bit-exact 84-byte `K3V2` record packer at
  `head_dim` 128, byte-identical to the Python reference codec.
- **`src/hetero_bitplane.rs`**: Bit-exact `D=128` packers/unpackers across all
  four heterogeneous layer formats (`K3V2` 84 B, `K2V2` 68 B, `K1V2-s_cn` 52 B,
  `K1V1-s_cn` 36 B), overflow-safe `s_cn` 1-bit key scaling, and heterogeneous
  cold KV byte-size calculation, byte-identical to `analyzers/hetero_allocator.py`.
- **`csrc/roce_rdma_xfer.{h,c}`**: Native x86-64 Linux `libibverbs` RC-QP
  `RDMA_WRITE_WITH_IMM` transport shim with credit-based flow control and
  persistent PD/MR reuse. Defaults to `dlopen("libibverbs.so.1")` (using
  `dlvsym(..., "IBVERBS_1.1")`) so builds and CI tests work without
  `libibverbs-dev`; set `MAG_ROCE_LINK_IBVERBS=1` to compile against
  `<infiniband/verbs.h>` and link `-libverbs`.
- **`src/rocev2_endpoint.rs`**: Mirrors Magnitude's `HostStagedEndpoint` and
  `VulkanHostStagedBridge` traits, adds the strict `MAGROCE1` OOB handshake, and
  provides both `RdmaRoceV2Transport` and `TcpFallbackTransport` with **zero
  silent fallback** between them.
- **`src/main.rs`**: `mag-roce-kv-bench` CLI emitting latency (ms), throughput
  (Gbps), payload MiB, and SHA-256 verification JSON reports.

## Build & Test

```sh
cargo test
cargo build --release
```

## Example Usage (RFC 5737 Documentation Addresses)

Loopback TCP smoke test:

```sh
./target/release/mag-roce-kv-bench --mode server --transport tcp \
  --bind 127.0.0.1:43900 --encoding k4v4 --profile tiny --seq-len 256 --iters 5

./target/release/mag-roce-kv-bench --mode client --transport tcp \
  --connect 127.0.0.1:43900 --encoding k4v4 --profile tiny --seq-len 256 --iters 5 \
  --json-out /tmp/mag-kv-tcp.json
```

Native 25GbE RoCEv2 point-to-point pair (`192.0.2.2` receiver, `192.0.2.1` sender):

```sh
# Receiver (example: rocep5s0, RoCE v2 GID index 3)
./target/release/mag-roce-kv-bench --mode server --transport rdma \
  --ib-dev rocep5s0 --gid-idx 3 --bind 192.0.2.2:43900 \
  --encoding fp16 --profile qwen4-32b --seq-len 4096 --iters 5 \
  --json-out /tmp/mag-kv-rdma-srv.json

# Sender (example: rocep3s1, RoCE v2 GID index 3)
./target/release/mag-roce-kv-bench --mode client --transport rdma \
  --ib-dev rocep3s1 --gid-idx 3 --connect 192.0.2.2:43900 \
  --encoding fp16 --profile qwen4-32b --seq-len 4096 --iters 5 \
  --json-out /tmp/mag-kv-rdma-cli.json
```

## License

Licensed under the Apache License, Version 2.0. See [`LICENSE`](LICENSE).
