// SPDX-License-Identifier: Apache-2.0
//! Phase-0 RoCEv2 & TCP loopback transport plus Magnitude-aligned
//! `HostStagedEndpoint` / `HostStagedBridge` trait abstractions.
//!
//! Safety invariants:
//! - Zero silent fallback between `TransportKind::RoceV2Rdma` and
//!   `TransportKind::TcpFallback`.
//! - Strict `MAGROCE1` OOB key=value handshake (4-byte BE length, max 4096 B).
//! - End-to-end SHA-256 verification on both sender receipt and receiver decode.

use crate::kv_snapshot_codec::{bytes_to_hex, decode_view, sha256_hex, CodecError};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::ffi::{CStr, CString};
use std::io::{Read, Write};
use std::net::{IpAddr, TcpStream};
use std::os::raw::{c_char, c_int};
use std::ptr;
use std::time::Instant;
use thiserror::Error;

pub const OOB_PROTO: &str = "MAGROCE1";
pub const TCP_MAGIC: [u8; 8] = *b"MAGTCP01";
pub const MAX_OOB_FRAME_BYTES: usize = 4096;
pub const MAX_RECEIPT_BYTES: usize = 4096;
pub const DEFAULT_MAX_SNAPSHOT_BYTES: u64 = 16 * 1024 * 1024 * 1024;
pub const DEFAULT_SLOT_BYTES: u32 = 2 * 1024 * 1024;
pub const DEFAULT_NUM_SLOTS: u32 = 8;
pub const DEFAULT_TIMEOUT_S: i32 = 30;
pub const PAGE_BYTES: u64 = 4096;
const MAX_QPN_PSN: u32 = 0x00ff_ffff;
const VALID_MTUS: [u32; 5] = [256, 512, 1024, 2048, 4096];

const OOB_KEYS: &[&str] = &[
    "proto",
    "role",
    "session",
    "iter",
    "qpn",
    "psn",
    "lid",
    "gid",
    "gid_index",
    "mtu",
    "total_bytes",
    "slot_bytes",
    "num_slots",
    "raddr",
    "rkey",
    "mr_len",
    "sha256",
    "rdma_dev",
];

/// Compute/device backend descriptor mirroring Magnitude's `BackendName`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum BackendKind {
    Vulkan,
    Cuda,
    Metal,
    Cpu,
}

/// Wire transport kind selected explicitly by the caller (no silent fallback).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TransportKind {
    #[serde(rename = "rdma")]
    RoceV2Rdma,
    #[serde(rename = "tcp")]
    TcpFallback,
}

impl TransportKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::RoceV2Rdma => "rdma",
            Self::TcpFallback => "tcp",
        }
    }
}

/// Static participant metadata mirroring Magnitude's `HostStagedParticipantInfo`.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct HostStagedParticipantInfo {
    pub backend: BackendKind,
    pub device_id: String,
    pub transport: TransportKind,
    pub uses_timeline_semaphore: bool,
}

/// Errors returned by `HostStagedEndpoint`, `HostStagedBridge`, and transports.
#[derive(Debug, Error)]
pub enum EndpointError {
    #[error("codec verification error: {0}")]
    Codec(#[from] CodecError),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("JSON serialization error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("RDMA transport unavailable (no silent TCP fallback): {0}")]
    RdmaUnavailable(String),
    #[error("RDMA transfer error: {0}")]
    RdmaError(String),
    #[error("invalid OOB handshake: {0}")]
    InvalidHandshake(String),
    #[error("TCP framing error: {0}")]
    InvalidFrame(String),
    #[error("remote transfer failed: {0}")]
    RemoteFailure(String),
    #[error("SHA-256 mismatch: expected={expected}, got={actual}")]
    Sha256Mismatch { expected: String, actual: String },
    #[error("payload length mismatch: expected={expected}, got={got}")]
    LengthMismatch { expected: u64, got: u64 },
    #[error("bridge/staging error: {0}")]
    Bridge(String),
}

/// Device-local transfer endpoint mirroring Magnitude's
/// `seismic/collectives/src/vulkan.rs::HostStagedEndpoint`.
pub trait HostStagedEndpoint: Send {
    fn info(&self) -> &HostStagedParticipantInfo;

    fn gather_to_host(
        &mut self,
        slot: usize,
        sub: usize,
        epoch: u32,
        device_buffer: u64,
        host_dst: &mut [u8],
    ) -> Result<(), EndpointError>;

    fn scatter_from_host(
        &mut self,
        slot: usize,
        sub: usize,
        epoch: u32,
        host_src: &[u8],
        device_buffer: u64,
    ) -> Result<(), EndpointError>;

    fn drain_slot(&mut self, slot: usize, epoch: u32) -> Result<(), EndpointError>;
}

/// Device-local staging bridge mirroring Magnitude's `VulkanHostStagedBridge`.
pub trait HostStagedBridge: Send {
    fn device_id(&self) -> &str;

    fn stage_from_device(
        &mut self,
        slot: usize,
        sub: usize,
        device_buffer: u64,
        host_dst: &mut [u8],
        timeline_value: u64,
    ) -> Result<(), EndpointError>;

    fn scatter_to_device(
        &mut self,
        slot: usize,
        sub: usize,
        host_src: &[u8],
        device_buffer: u64,
        timeline_value: u64,
    ) -> Result<(), EndpointError>;

    fn wait_timeline(&mut self, slot: usize, timeline_value: u64) -> Result<(), EndpointError>;
}

/// Simple host-memory [`HostStagedBridge`] implementation for Phase-0 parity
/// bring-up and deterministic CI tests.
pub struct MemoryHostStagedBridge {
    device_id: String,
    device_buf: Vec<u8>,
    last_timeline: u64,
}

impl MemoryHostStagedBridge {
    pub fn new(device_id: impl Into<String>, initial_bytes: Vec<u8>) -> Self {
        Self {
            device_id: device_id.into(),
            device_buf: initial_bytes,
            last_timeline: 0,
        }
    }

    pub fn device_bytes(&self) -> &[u8] {
        &self.device_buf
    }
}

impl HostStagedBridge for MemoryHostStagedBridge {
    fn device_id(&self) -> &str {
        &self.device_id
    }

    fn stage_from_device(
        &mut self,
        _slot: usize,
        _sub: usize,
        device_buffer: u64,
        host_dst: &mut [u8],
        timeline_value: u64,
    ) -> Result<(), EndpointError> {
        let start = usize::try_from(device_buffer)
            .map_err(|_| EndpointError::Bridge("device_buffer offset overflow".into()))?;
        let end = start
            .checked_add(host_dst.len())
            .ok_or_else(|| EndpointError::Bridge("stage range overflow".into()))?;
        if end > self.device_buf.len() {
            return Err(EndpointError::Bridge(format!(
                "stage range {start}..{end} exceeds device buffer len {}",
                self.device_buf.len()
            )));
        }
        host_dst.copy_from_slice(&self.device_buf[start..end]);
        self.last_timeline = self.last_timeline.max(timeline_value);
        Ok(())
    }

    fn scatter_to_device(
        &mut self,
        _slot: usize,
        _sub: usize,
        host_src: &[u8],
        device_buffer: u64,
        timeline_value: u64,
    ) -> Result<(), EndpointError> {
        let start = usize::try_from(device_buffer)
            .map_err(|_| EndpointError::Bridge("device_buffer offset overflow".into()))?;
        let end = start
            .checked_add(host_src.len())
            .ok_or_else(|| EndpointError::Bridge("scatter range overflow".into()))?;
        if end > self.device_buf.len() {
            return Err(EndpointError::Bridge(format!(
                "scatter range {start}..{end} exceeds device buffer len {}",
                self.device_buf.len()
            )));
        }
        self.device_buf[start..end].copy_from_slice(host_src);
        self.last_timeline = self.last_timeline.max(timeline_value);
        Ok(())
    }

    fn wait_timeline(&mut self, _slot: usize, timeline_value: u64) -> Result<(), EndpointError> {
        if timeline_value > self.last_timeline {
            return Err(EndpointError::Bridge(format!(
                "timeline {timeline_value} has not been signalled (last={})",
                self.last_timeline
            )));
        }
        Ok(())
    }
}

/// Per-iteration transfer telemetry emitted by both transports.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TransferMetrics {
    pub iter: u32,
    pub transport: TransportKind,
    pub payload_bytes: u64,
    pub payload_mib: f64,
    pub wall_ms: f64,
    pub rdma_only_ms: f64,
    pub throughput_gbps: f64,
    pub rdma_only_gbps: f64,
    pub sha256_hex: String,
    pub header_sha256_hex: String,
    pub sha256_match: bool,
    pub dev_name: Option<String>,
    pub gid_index: Option<u32>,
    pub mtu: Option<u32>,
    pub mr_reused: bool,
}

/// Snapshot send/receive transport contract implemented by both native RoCEv2
/// RDMA and TCP fallback transports.
pub trait KvSnapshotTransport: Send {
    fn transport_kind(&self) -> TransportKind;
    fn send_snapshot(&mut self, iter: u32, frame: &[u8]) -> Result<TransferMetrics, EndpointError>;
    fn recv_snapshot(&mut self, iter: u32) -> Result<(Vec<u8>, TransferMetrics), EndpointError>;
}

/// Phase-0 endpoint combining a local `HostStagedBridge` with a pluggable
/// `KvSnapshotTransport` (`RdmaRoceV2Transport` or `TcpFallbackTransport`).
pub struct RoceV2HostStagedEndpoint<B: HostStagedBridge, T: KvSnapshotTransport> {
    info: HostStagedParticipantInfo,
    bridge: B,
    transport: T,
    slot_timelines: BTreeMap<usize, u64>,
    next_timeline: u64,
}

impl<B: HostStagedBridge, T: KvSnapshotTransport> RoceV2HostStagedEndpoint<B, T> {
    pub fn new(backend: BackendKind, bridge: B, transport: T) -> Self {
        let info = HostStagedParticipantInfo {
            backend,
            device_id: bridge.device_id().to_string(),
            transport: transport.transport_kind(),
            uses_timeline_semaphore: matches!(backend, BackendKind::Vulkan),
        };
        Self {
            info,
            bridge,
            transport,
            slot_timelines: BTreeMap::new(),
            next_timeline: 1,
        }
    }

    pub fn bridge(&self) -> &B {
        &self.bridge
    }

    pub fn bridge_mut(&mut self) -> &mut B {
        &mut self.bridge
    }

    pub fn transport(&self) -> &T {
        &self.transport
    }

    /// Validate a `MAGKV01\0` snapshot frame locally and transmit it over the
    /// configured transport with end-to-end SHA-256 receipt verification.
    pub fn push_kv_snapshot(
        &mut self,
        iter: u32,
        frame: &[u8],
    ) -> Result<TransferMetrics, EndpointError> {
        let _view = decode_view(frame)?;
        self.transport.send_snapshot(iter, frame)
    }

    /// Receive a `MAGKV01\0` snapshot frame over the configured transport and
    /// verify its wire framing and SHA-256 integrity.
    pub fn recv_kv_snapshot(
        &mut self,
        iter: u32,
    ) -> Result<(Vec<u8>, TransferMetrics), EndpointError> {
        let (frame, metrics) = self.transport.recv_snapshot(iter)?;
        let _view = decode_view(&frame)?;
        Ok((frame, metrics))
    }

    fn alloc_timeline(&mut self, slot: usize) -> u64 {
        let val = self.next_timeline;
        self.next_timeline = self.next_timeline.saturating_add(1);
        self.slot_timelines.insert(slot, val);
        val
    }
}

impl<B: HostStagedBridge, T: KvSnapshotTransport> HostStagedEndpoint
    for RoceV2HostStagedEndpoint<B, T>
{
    fn info(&self) -> &HostStagedParticipantInfo {
        &self.info
    }

    fn gather_to_host(
        &mut self,
        slot: usize,
        sub: usize,
        _epoch: u32,
        device_buffer: u64,
        host_dst: &mut [u8],
    ) -> Result<(), EndpointError> {
        let tv = self.alloc_timeline(slot);
        self.bridge
            .stage_from_device(slot, sub, device_buffer, host_dst, tv)
    }

    fn scatter_from_host(
        &mut self,
        slot: usize,
        sub: usize,
        _epoch: u32,
        host_src: &[u8],
        device_buffer: u64,
    ) -> Result<(), EndpointError> {
        let tv = self.alloc_timeline(slot);
        self.bridge
            .scatter_to_device(slot, sub, host_src, device_buffer, tv)
    }

    fn drain_slot(&mut self, slot: usize, _epoch: u32) -> Result<(), EndpointError> {
        if let Some(&tv) = self.slot_timelines.get(&slot) {
            self.bridge.wait_timeline(slot, tv)?;
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Strict MAGROCE1 OOB Handshake & Receipt Framing
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OobHandshake {
    pub role: String,
    pub session: String,
    pub iter: u32,
    pub qpn: u32,
    pub psn: u32,
    pub lid: u16,
    pub gid: [u8; 16],
    pub gid_index: u32,
    pub mtu: u32,
    pub total_bytes: u64,
    pub slot_bytes: u32,
    pub num_slots: u32,
    pub raddr: u64,
    pub rkey: u32,
    pub mr_len: u64,
    pub sha256: String,
    pub rdma_dev: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct TransferReceipt {
    status: String,
    iter: u32,
    bytes: u64,
    frame_sha256: String,
    header_sha256: String,
    wall_ms: f64,
    throughput_gbps: f64,
    error: Option<String>,
}

fn parse_transfer_receipt(raw: &[u8]) -> Result<TransferReceipt, EndpointError> {
    if raw.is_empty() || raw.len() > MAX_RECEIPT_BYTES {
        return Err(EndpointError::InvalidFrame(format!(
            "invalid receipt frame length {} (max {MAX_RECEIPT_BYTES})",
            raw.len()
        )));
    }
    let text = std::str::from_utf8(raw)
        .map_err(|err| EndpointError::InvalidFrame(format!("receipt is not valid UTF-8: {err}")))?;
    let receipt: TransferReceipt = serde_json::from_str(text)?;
    if receipt.status != "OK" && receipt.status != "FAIL" {
        return Err(EndpointError::InvalidFrame(format!(
            "unexpected receipt status: '{}'",
            receipt.status
        )));
    }
    if !receipt.frame_sha256.is_empty() {
        check_hex_lower(&receipt.frame_sha256, 64, "receipt frame_sha256")?;
    }
    if !receipt.header_sha256.is_empty() {
        check_hex_lower(&receipt.header_sha256, 64, "receipt header_sha256")?;
    }
    if !receipt.wall_ms.is_finite() || receipt.wall_ms < 0.0 {
        return Err(EndpointError::InvalidFrame("invalid receipt wall_ms".into()));
    }
    if !receipt.throughput_gbps.is_finite() || receipt.throughput_gbps < 0.0 {
        return Err(EndpointError::InvalidFrame(
            "invalid receipt throughput_gbps".into(),
        ));
    }
    if receipt.error.as_deref().is_some_and(|s| s.len() > 1024) {
        return Err(EndpointError::InvalidFrame(
            "receipt error message exceeds limit".into(),
        ));
    }
    Ok(receipt)
}

fn check_token(val: &str, label: &str, max_len: usize) -> Result<(), EndpointError> {
    if val.is_empty() || val.len() > max_len || val.starts_with('.') || val.contains("..") {
        return Err(EndpointError::InvalidHandshake(format!(
            "invalid {label}: '{val}'"
        )));
    }
    if !val
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
    {
        return Err(EndpointError::InvalidHandshake(format!(
            "invalid charset in {label}: '{val}'"
        )));
    }
    Ok(())
}

fn check_hex_lower(val: &str, exact_len: usize, label: &str) -> Result<(), EndpointError> {
    if val.len() != exact_len
        || !val
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
    {
        return Err(EndpointError::InvalidHandshake(format!(
            "invalid lowercase hex {label}"
        )));
    }
    Ok(())
}

fn parse_dec_u64(val: &str, label: &str) -> Result<u64, EndpointError> {
    if val.is_empty()
        || (val.len() > 1 && val.starts_with('0'))
        || !val.bytes().all(|b| b.is_ascii_digit())
    {
        return Err(EndpointError::InvalidHandshake(format!(
            "non-canonical decimal integer for {label}: '{val}'"
        )));
    }
    val.parse::<u64>()
        .map_err(|_| EndpointError::InvalidHandshake(format!("integer overflow for {label}")))
}

fn parse_hex_u64(val: &str, label: &str) -> Result<u64, EndpointError> {
    if val.is_empty()
        || val.len() > 16
        || !val
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
    {
        return Err(EndpointError::InvalidHandshake(format!(
            "non-canonical hex integer for {label}: '{val}'"
        )));
    }
    u64::from_str_radix(val, 16)
        .map_err(|_| EndpointError::InvalidHandshake(format!("hex overflow for {label}")))
}

fn decode_gid_hex(val: &str) -> Result<[u8; 16], EndpointError> {
    check_hex_lower(val, 32, "gid")?;
    let mut gid = [0u8; 16];
    for (i, slot) in gid.iter_mut().enumerate() {
        *slot = u8::from_str_radix(&val[i * 2..i * 2 + 2], 16)
            .map_err(|_| EndpointError::InvalidHandshake("invalid gid hex".into()))?;
    }
    if gid.iter().all(|&b| b == 0) {
        return Err(EndpointError::InvalidHandshake("zero GID rejected".into()));
    }
    Ok(gid)
}

pub fn validate_oob_handshake(
    msg: &OobHandshake,
    expected_role: Option<&str>,
    max_bytes: u64,
) -> Result<(), EndpointError> {
    if !matches!(msg.role.as_str(), "sender" | "ready") {
        return Err(EndpointError::InvalidHandshake(format!(
            "invalid role '{}'",
            msg.role
        )));
    }
    if let Some(exp) = expected_role {
        if msg.role != exp {
            return Err(EndpointError::InvalidHandshake(format!(
                "expected role '{exp}', got '{}'",
                msg.role
            )));
        }
    }
    check_token(&msg.session, "session", 64)?;
    check_token(&msg.rdma_dev, "rdma_dev", 32)?;
    if msg.qpn == 0 || msg.qpn > MAX_QPN_PSN {
        return Err(EndpointError::InvalidHandshake(format!(
            "qpn {} out of range [1, {MAX_QPN_PSN}]",
            msg.qpn
        )));
    }
    if msg.psn > MAX_QPN_PSN {
        return Err(EndpointError::InvalidHandshake(format!(
            "psn {} out of range [0, {MAX_QPN_PSN}]",
            msg.psn
        )));
    }
    if msg.gid.iter().all(|&b| b == 0) {
        return Err(EndpointError::InvalidHandshake("zero GID rejected".into()));
    }
    if msg.gid_index > 255 {
        return Err(EndpointError::InvalidHandshake(format!(
            "gid_index {} out of range [0, 255]",
            msg.gid_index
        )));
    }
    if !VALID_MTUS.contains(&msg.mtu) {
        return Err(EndpointError::InvalidHandshake(format!(
            "invalid mtu {}",
            msg.mtu
        )));
    }
    if msg.total_bytes > max_bytes {
        return Err(EndpointError::InvalidHandshake(format!(
            "total_bytes {} exceeds max {}",
            msg.total_bytes, max_bytes
        )));
    }
    if msg.slot_bytes < 4096
        || msg.slot_bytes > 64 * 1024 * 1024
        || !msg.slot_bytes.is_multiple_of(4096)
    {
        return Err(EndpointError::InvalidHandshake(format!(
            "invalid slot_bytes {}",
            msg.slot_bytes
        )));
    }
    if msg.num_slots == 0 || msg.num_slots > 64 {
        return Err(EndpointError::InvalidHandshake(format!(
            "invalid num_slots {}",
            msg.num_slots
        )));
    }
    let expected_mr_len = u64::from(msg.slot_bytes)
        .checked_mul(u64::from(msg.num_slots))
        .ok_or_else(|| EndpointError::InvalidHandshake("mr_len overflow".into()))?;
    if msg.role == "ready" {
        if msg.raddr == 0 || !msg.raddr.is_multiple_of(PAGE_BYTES) {
            return Err(EndpointError::InvalidHandshake(format!(
                "invalid ready raddr 0x{:x}",
                msg.raddr
            )));
        }
        if msg.rkey == 0 {
            return Err(EndpointError::InvalidHandshake(
                "ready rkey=0 rejected".into(),
            ));
        }
        if msg.mr_len != expected_mr_len {
            return Err(EndpointError::InvalidHandshake(format!(
                "ready mr_len {} != {}",
                msg.mr_len, expected_mr_len
            )));
        }
        if u64::MAX - msg.raddr < msg.mr_len {
            return Err(EndpointError::InvalidHandshake(
                "remote MR range overflows u64".into(),
            ));
        }
    } else if msg.raddr != 0 || msg.rkey != 0 || msg.mr_len != 0 {
        return Err(EndpointError::InvalidHandshake(
            "sender role must not advertise remote MR".into(),
        ));
    }
    check_hex_lower(&msg.sha256, 64, "sha256")?;
    Ok(())
}

pub fn format_oob_handshake(msg: &OobHandshake) -> Result<Vec<u8>, EndpointError> {
    validate_oob_handshake(msg, None, DEFAULT_MAX_SNAPSHOT_BYTES)?;
    let s = format!(
        "proto={OOB_PROTO}\nrole={}\nsession={}\niter={}\nqpn={}\npsn={}\nlid={}\ngid={}\ngid_index={}\nmtu={}\ntotal_bytes={}\nslot_bytes={}\nnum_slots={}\nraddr={:x}\nrkey={:x}\nmr_len={}\nsha256={}\nrdma_dev={}\n",
        msg.role,
        msg.session,
        msg.iter,
        msg.qpn,
        msg.psn,
        msg.lid,
        bytes_to_hex(&msg.gid),
        msg.gid_index,
        msg.mtu,
        msg.total_bytes,
        msg.slot_bytes,
        msg.num_slots,
        msg.raddr,
        msg.rkey,
        msg.mr_len,
        msg.sha256,
        msg.rdma_dev,
    );
    let raw = s.into_bytes();
    if raw.len() > MAX_OOB_FRAME_BYTES {
        return Err(EndpointError::InvalidHandshake(
            "OOB frame exceeds 4096 bytes".into(),
        ));
    }
    Ok(raw)
}

pub fn parse_oob_handshake(
    raw: &[u8],
    expected_role: Option<&str>,
    max_bytes: u64,
) -> Result<OobHandshake, EndpointError> {
    if raw.is_empty() || raw.len() > MAX_OOB_FRAME_BYTES || !raw.ends_with(b"\n") {
        return Err(EndpointError::InvalidHandshake(
            "malformed OOB frame bounds or terminator".into(),
        ));
    }
    for &b in raw {
        if b == 0 || b == b'\r' || (b < 0x20 && b != b'\n') || b > 0x7e {
            return Err(EndpointError::InvalidHandshake(format!(
                "forbidden control/non-ASCII byte 0x{b:02x}"
            )));
        }
    }
    let text = std::str::from_utf8(raw)
        .map_err(|_| EndpointError::InvalidHandshake("invalid UTF-8".into()))?;
    let mut map: BTreeMap<&str, &str> = BTreeMap::new();
    for line in text[..text.len() - 1].split('\n') {
        let Some((k, v)) = line.split_once('=') else {
            return Err(EndpointError::InvalidHandshake(format!(
                "malformed OOB line: '{line}'"
            )));
        };
        if k.is_empty() || v.is_empty() || !OOB_KEYS.contains(&k) {
            return Err(EndpointError::InvalidHandshake(format!(
                "unknown or empty OOB key: '{k}'"
            )));
        }
        if map.insert(k, v).is_some() {
            return Err(EndpointError::InvalidHandshake(format!(
                "duplicate OOB key: '{k}'"
            )));
        }
    }
    for &req in OOB_KEYS {
        if !map.contains_key(req) {
            return Err(EndpointError::InvalidHandshake(format!(
                "missing OOB key: '{req}'"
            )));
        }
    }
    if map["proto"] != OOB_PROTO {
        return Err(EndpointError::InvalidHandshake(format!(
            "unsupported proto '{}'",
            map["proto"]
        )));
    }
    let msg = OobHandshake {
        role: map["role"].to_string(),
        session: map["session"].to_string(),
        iter: u32::try_from(parse_dec_u64(map["iter"], "iter")?)
            .map_err(|_| EndpointError::InvalidHandshake("iter overflow".into()))?,
        qpn: u32::try_from(parse_dec_u64(map["qpn"], "qpn")?)
            .map_err(|_| EndpointError::InvalidHandshake("qpn overflow".into()))?,
        psn: u32::try_from(parse_dec_u64(map["psn"], "psn")?)
            .map_err(|_| EndpointError::InvalidHandshake("psn overflow".into()))?,
        lid: u16::try_from(parse_dec_u64(map["lid"], "lid")?)
            .map_err(|_| EndpointError::InvalidHandshake("lid overflow".into()))?,
        gid: decode_gid_hex(map["gid"])?,
        gid_index: u32::try_from(parse_dec_u64(map["gid_index"], "gid_index")?)
            .map_err(|_| EndpointError::InvalidHandshake("gid_index overflow".into()))?,
        mtu: u32::try_from(parse_dec_u64(map["mtu"], "mtu")?)
            .map_err(|_| EndpointError::InvalidHandshake("mtu overflow".into()))?,
        total_bytes: parse_dec_u64(map["total_bytes"], "total_bytes")?,
        slot_bytes: u32::try_from(parse_dec_u64(map["slot_bytes"], "slot_bytes")?)
            .map_err(|_| EndpointError::InvalidHandshake("slot_bytes overflow".into()))?,
        num_slots: u32::try_from(parse_dec_u64(map["num_slots"], "num_slots")?)
            .map_err(|_| EndpointError::InvalidHandshake("num_slots overflow".into()))?,
        raddr: parse_hex_u64(map["raddr"], "raddr")?,
        rkey: u32::try_from(parse_hex_u64(map["rkey"], "rkey")?)
            .map_err(|_| EndpointError::InvalidHandshake("rkey overflow".into()))?,
        mr_len: parse_dec_u64(map["mr_len"], "mr_len")?,
        sha256: map["sha256"].to_string(),
        rdma_dev: map["rdma_dev"].to_string(),
    };
    validate_oob_handshake(&msg, expected_role, max_bytes)?;
    Ok(msg)
}

fn send_len_prefixed(
    stream: &mut TcpStream,
    payload: &[u8],
    max_len: usize,
) -> Result<(), EndpointError> {
    if payload.len() > max_len {
        return Err(EndpointError::InvalidFrame(format!(
            "control frame too large ({} > {max_len})",
            payload.len()
        )));
    }
    let len_be = (payload.len() as u32).to_be_bytes();
    stream.write_all(&len_be)?;
    stream.write_all(payload)?;
    stream.flush()?;
    Ok(())
}

fn recv_len_prefixed(stream: &mut TcpStream, max_len: usize) -> Result<Vec<u8>, EndpointError> {
    let mut len_be = [0u8; 4];
    stream.read_exact(&mut len_be)?;
    let len = u32::from_be_bytes(len_be) as usize;
    if len == 0 || len > max_len {
        return Err(EndpointError::InvalidFrame(format!(
            "invalid control frame length {len} (max {max_len})"
        )));
    }
    let mut buf = vec![0u8; len];
    stream.read_exact(&mut buf)?;
    Ok(buf)
}

fn compute_gbps(bytes: u64, ms: f64) -> f64 {
    if ms <= 0.0 {
        0.0
    } else {
        (bytes as f64 * 8.0) / (ms * 1e6)
    }
}

// ---------------------------------------------------------------------------
// TCP Fallback Transport (`MAGTCP01` length-prefixed + SHA-256 + receipt)
// ---------------------------------------------------------------------------

pub struct TcpFallbackTransport {
    stream: TcpStream,
    max_frame_bytes: u64,
}

impl TcpFallbackTransport {
    pub fn new(stream: TcpStream) -> Result<Self, EndpointError> {
        stream.set_nodelay(true)?;
        Ok(Self {
            stream,
            max_frame_bytes: DEFAULT_MAX_SNAPSHOT_BYTES,
        })
    }

    pub fn with_max_frame_bytes(mut self, max_frame_bytes: u64) -> Self {
        self.max_frame_bytes = max_frame_bytes;
        self
    }

    pub fn into_inner(self) -> TcpStream {
        self.stream
    }
}

impl KvSnapshotTransport for TcpFallbackTransport {
    fn transport_kind(&self) -> TransportKind {
        TransportKind::TcpFallback
    }

    fn send_snapshot(&mut self, iter: u32, frame: &[u8]) -> Result<TransferMetrics, EndpointError> {
        let header_sha = decode_view(frame)?.checksum_hex();
        let frame_sha_bytes: [u8; 32] = Sha256::digest(frame).into();
        let frame_sha = bytes_to_hex(&frame_sha_bytes);

        let t0 = Instant::now();
        self.stream.write_all(&TCP_MAGIC)?;
        self.stream.write_all(&(frame.len() as u64).to_be_bytes())?;
        self.stream.write_all(&frame_sha_bytes)?;
        self.stream.write_all(frame)?;
        self.stream.flush()?;

        let receipt_raw = recv_len_prefixed(&mut self.stream, MAX_RECEIPT_BYTES)?;
        let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let receipt = parse_transfer_receipt(&receipt_raw)?;
        if receipt.status != "OK" {
            return Err(EndpointError::RemoteFailure(
                receipt
                    .error
                    .unwrap_or_else(|| "unknown remote error".into()),
            ));
        }
        if receipt.bytes != frame.len() as u64 {
            return Err(EndpointError::LengthMismatch {
                expected: frame.len() as u64,
                got: receipt.bytes,
            });
        }
        if receipt.frame_sha256 != frame_sha {
            return Err(EndpointError::Sha256Mismatch {
                expected: frame_sha,
                actual: receipt.frame_sha256,
            });
        }
        let gbps = compute_gbps(frame.len() as u64, wall_ms);
        Ok(TransferMetrics {
            iter,
            transport: TransportKind::TcpFallback,
            payload_bytes: frame.len() as u64,
            payload_mib: frame.len() as f64 / (1024.0 * 1024.0),
            wall_ms,
            rdma_only_ms: wall_ms,
            throughput_gbps: gbps,
            rdma_only_gbps: gbps,
            sha256_hex: frame_sha,
            header_sha256_hex: header_sha,
            sha256_match: true,
            dev_name: None,
            gid_index: None,
            mtu: None,
            mr_reused: false,
        })
    }

    fn recv_snapshot(&mut self, iter: u32) -> Result<(Vec<u8>, TransferMetrics), EndpointError> {
        let mut magic = [0u8; 8];
        self.stream.read_exact(&mut magic)?;
        if magic != TCP_MAGIC {
            return Err(EndpointError::InvalidFrame("bad MAGTCP01 magic".into()));
        }
        let mut len_be = [0u8; 8];
        self.stream.read_exact(&mut len_be)?;
        let total = u64::from_be_bytes(len_be);
        if total == 0 || total > self.max_frame_bytes {
            return Err(EndpointError::InvalidFrame(format!(
                "invalid TCP snapshot length {total}"
            )));
        }
        let mut expected_sha = [0u8; 32];
        self.stream.read_exact(&mut expected_sha)?;
        let expected_sha_hex = bytes_to_hex(&expected_sha);

        let t0 = Instant::now();
        let len_usize = usize::try_from(total)
            .map_err(|_| EndpointError::InvalidFrame("frame length exceeds usize".into()))?;
        let mut buf = vec![0u8; len_usize];
        self.stream.read_exact(&mut buf)?;
        let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let actual_sha = sha256_hex(&buf);
        if actual_sha != expected_sha_hex {
            let receipt = TransferReceipt {
                status: "FAIL".into(),
                iter,
                bytes: total,
                frame_sha256: actual_sha.clone(),
                header_sha256: String::new(),
                wall_ms,
                throughput_gbps: 0.0,
                error: Some("raw frame SHA-256 mismatch".into()),
            };
            let _ = send_len_prefixed(
                &mut self.stream,
                &serde_json::to_vec(&receipt)?,
                MAX_RECEIPT_BYTES,
            );
            return Err(EndpointError::Sha256Mismatch {
                expected: expected_sha_hex,
                actual: actual_sha,
            });
        }

        let header_sha = match decode_view(&buf) {
            Ok(view) => view.checksum_hex(),
            Err(err) => {
                let receipt = TransferReceipt {
                    status: "FAIL".into(),
                    iter,
                    bytes: total,
                    frame_sha256: actual_sha,
                    header_sha256: String::new(),
                    wall_ms,
                    throughput_gbps: 0.0,
                    error: Some(err.to_string()),
                };
                let _ = send_len_prefixed(
                    &mut self.stream,
                    &serde_json::to_vec(&receipt)?,
                    MAX_RECEIPT_BYTES,
                );
                return Err(EndpointError::Codec(err));
            }
        };

        let gbps = compute_gbps(total, wall_ms);
        let receipt = TransferReceipt {
            status: "OK".into(),
            iter,
            bytes: total,
            frame_sha256: actual_sha.clone(),
            header_sha256: header_sha.clone(),
            wall_ms,
            throughput_gbps: gbps,
            error: None,
        };
        send_len_prefixed(
            &mut self.stream,
            &serde_json::to_vec(&receipt)?,
            MAX_RECEIPT_BYTES,
        )?;

        Ok((
            buf,
            TransferMetrics {
                iter,
                transport: TransportKind::TcpFallback,
                payload_bytes: total,
                payload_mib: total as f64 / (1024.0 * 1024.0),
                wall_ms,
                rdma_only_ms: wall_ms,
                throughput_gbps: gbps,
                rdma_only_gbps: gbps,
                sha256_hex: actual_sha,
                header_sha256_hex: header_sha,
                sha256_match: true,
                dev_name: None,
                gid_index: None,
                mtu: None,
                mr_reused: false,
            },
        ))
    }
}

// ---------------------------------------------------------------------------
// Native RDMA RoCEv2 Transport (FFI to csrc/roce_rdma_xfer.c)
// ---------------------------------------------------------------------------

#[repr(C)]
struct RawRoceCtx {
    _private: [u8; 0],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct RawEndpointInfo {
    qpn: u32,
    psn: u32,
    lid: u16,
    reserved0: u16,
    gid_index: u32,
    mtu: u32,
    rkey: u32,
    reserved1: u32,
    raddr: u64,
    mr_len: u64,
    gid: [u8; 16],
    dev_name: [c_char; 32],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct RawRoceStats {
    bytes: u64,
    wall_ms: f64,
    rdma_only_ms: f64,
    throughput_gbps: f64,
    rdma_only_gbps: f64,
    negotiated_mtu: u32,
    mr_reused: u32,
}

extern "C" {
    fn mag_roce_probe(
        req_dev: *const c_char,
        req_gid_idx: c_int,
        preferred_ip: *const c_char,
        dev_out: *mut c_char,
        dev_cap: usize,
        gid_idx_out: *mut u32,
        mtu_out: *mut u32,
        err_out: *mut c_char,
        err_cap: usize,
    ) -> c_int;

    fn mag_roce_open(
        req_dev: *const c_char,
        req_gid_idx: c_int,
        preferred_ip: *const c_char,
        slot_bytes: u32,
        num_slots: u32,
        is_receiver: c_int,
        err_out: *mut c_char,
        err_cap: usize,
    ) -> *mut RawRoceCtx;

    fn mag_roce_reset_qp(ctx: *mut RawRoceCtx, err_out: *mut c_char, err_cap: usize) -> c_int;

    fn mag_roce_get_local_info(ctx: *const RawRoceCtx, out: *mut RawEndpointInfo) -> c_int;

    fn mag_roce_connect_qp(
        ctx: *mut RawRoceCtx,
        peer: *const RawEndpointInfo,
        neg_mtu_out: *mut u32,
        err_out: *mut c_char,
        err_cap: usize,
    ) -> c_int;

    fn mag_roce_post_initial_recvs(
        ctx: *mut RawRoceCtx,
        total_bytes: u64,
        err_out: *mut c_char,
        err_cap: usize,
    ) -> c_int;

    fn mag_roce_send_buf(
        ctx: *mut RawRoceCtx,
        src: *const u8,
        total_bytes: u64,
        peer: *const RawEndpointInfo,
        timeout_s: c_int,
        stats_out: *mut RawRoceStats,
        err_out: *mut c_char,
        err_cap: usize,
    ) -> c_int;

    fn mag_roce_recv_buf(
        ctx: *mut RawRoceCtx,
        dst: *mut u8,
        total_bytes: u64,
        timeout_s: c_int,
        stats_out: *mut RawRoceStats,
        err_out: *mut c_char,
        err_cap: usize,
    ) -> c_int;

    fn mag_roce_close(ctx: *mut RawRoceCtx);

    fn mag_roce_backend_mode() -> *const c_char;
}

fn c_buf_to_string(buf: &[c_char]) -> String {
    let bytes: Vec<u8> = buf
        .iter()
        .take_while(|&&c| c != 0)
        .map(|&c| c as u8)
        .collect();
    String::from_utf8_lossy(&bytes).into_owned()
}

/// Result of probing the local host for an active RoCEv2 RDMA device/GID.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RdmaProbeResult {
    pub backend_mode: String,
    pub dev_name: String,
    pub gid_index: u32,
    pub mtu: u32,
}

/// Probe whether `libibverbs.so.1` (dlopen'd or linked) exposes an active
/// Ethernet RoCEv2 device and valid RoCE v2 GID. Fails closed on error.
pub fn probe_roce_rdma(
    ib_dev: &str,
    gid_idx: Option<u32>,
    preferred_ip: Option<&str>,
) -> Result<RdmaProbeResult, EndpointError> {
    let c_dev = CString::new(ib_dev)
        .map_err(|_| EndpointError::RdmaUnavailable("ib_dev contains NUL".into()))?;
    let c_ip = match preferred_ip {
        Some(ip) => Some(
            CString::new(ip)
                .map_err(|_| EndpointError::RdmaUnavailable("preferred_ip contains NUL".into()))?,
        ),
        None => None,
    };
    let mut dev_out = [0 as c_char; 32];
    let mut err_out = [0 as c_char; 256];
    let mut out_gidx = 0u32;
    let mut out_mtu = 0u32;
    let req_gidx = gid_idx.map_or(-1, |g| g as c_int);
    let ip_ptr = c_ip.as_ref().map_or(ptr::null(), |s| s.as_ptr());

    let rc = unsafe {
        mag_roce_probe(
            c_dev.as_ptr(),
            req_gidx,
            ip_ptr,
            dev_out.as_mut_ptr(),
            dev_out.len(),
            &mut out_gidx,
            &mut out_mtu,
            err_out.as_mut_ptr(),
            err_out.len(),
        )
    };
    if rc != 0 {
        return Err(EndpointError::RdmaUnavailable(c_buf_to_string(&err_out)));
    }
    let mode = unsafe {
        CStr::from_ptr(mag_roce_backend_mode())
            .to_string_lossy()
            .into_owned()
    };
    Ok(RdmaProbeResult {
        backend_mode: mode,
        dev_name: c_buf_to_string(&dev_out),
        gid_index: out_gidx,
        mtu: out_mtu,
    })
}

/// Configuration for [`RdmaRoceV2Transport`].
#[derive(Clone, Debug)]
pub struct RoceConfig {
    pub ib_dev: String,
    pub gid_idx: Option<u32>,
    pub preferred_ip: Option<String>,
    pub slot_bytes: u32,
    pub num_slots: u32,
    pub timeout_s: i32,
    pub session: String,
    pub max_frame_bytes: u64,
}

impl Default for RoceConfig {
    fn default() -> Self {
        Self {
            ib_dev: "auto".into(),
            gid_idx: None,
            preferred_ip: None,
            slot_bytes: DEFAULT_SLOT_BYTES,
            num_slots: DEFAULT_NUM_SLOTS,
            timeout_s: DEFAULT_TIMEOUT_S,
            session: "mag-kv-p0".into(),
            max_frame_bytes: DEFAULT_MAX_SNAPSHOT_BYTES,
        }
    }
}

/// Native 25GbE RoCEv2 RC-QP `RDMA_WRITE_WITH_IMM` transport with strict
/// `MAGROCE1` TCP OOB handshake and persistent PD/MR reuse across iterations.
pub struct RdmaRoceV2Transport {
    oob: TcpStream,
    ctx: *mut RawRoceCtx,
    config: RoceConfig,
    is_receiver: bool,
    used_once: bool,
}

// SAFETY: RawRoceCtx is exclusively owned by one RdmaRoceV2Transport instance
// and never aliased across threads.
unsafe impl Send for RdmaRoceV2Transport {}

impl Drop for RdmaRoceV2Transport {
    fn drop(&mut self) {
        if !self.ctx.is_null() {
            unsafe {
                mag_roce_close(self.ctx);
            }
            self.ctx = ptr::null_mut();
        }
    }
}

impl RdmaRoceV2Transport {
    pub fn open(
        oob: TcpStream,
        config: RoceConfig,
        is_receiver: bool,
    ) -> Result<Self, EndpointError> {
        oob.set_nodelay(true)?;
        check_token(&config.session, "session", 64)?;
        let c_dev = CString::new(config.ib_dev.as_str())
            .map_err(|_| EndpointError::RdmaUnavailable("ib_dev contains NUL".into()))?;
        let preferred_ip = match config.preferred_ip.as_deref() {
            Some(s) if !s.is_empty() => Some(s.to_string()),
            _ => match oob.local_addr().ok().map(|a| a.ip()) {
                Some(IpAddr::V4(v4)) if !v4.is_unspecified() && !v4.is_loopback() => {
                    Some(v4.to_string())
                }
                _ => None,
            },
        };
        let c_ip =
            match preferred_ip.as_deref() {
                Some(ip) => Some(CString::new(ip).map_err(|_| {
                    EndpointError::RdmaUnavailable("preferred_ip contains NUL".into())
                })?),
                None => None,
            };
        let req_gidx = config.gid_idx.map_or(-1, |g| g as c_int);
        let ip_ptr = c_ip.as_ref().map_or(ptr::null(), |s| s.as_ptr());
        let mut err_out = [0 as c_char; 256];

        let ctx = unsafe {
            mag_roce_open(
                c_dev.as_ptr(),
                req_gidx,
                ip_ptr,
                config.slot_bytes,
                config.num_slots,
                if is_receiver { 1 } else { 0 },
                err_out.as_mut_ptr(),
                err_out.len(),
            )
        };
        if ctx.is_null() {
            return Err(EndpointError::RdmaUnavailable(c_buf_to_string(&err_out)));
        }
        Ok(Self {
            oob,
            ctx,
            config,
            is_receiver,
            used_once: false,
        })
    }

    fn prepare_qp(&mut self) -> Result<RawEndpointInfo, EndpointError> {
        let mut err_out = [0 as c_char; 256];
        if self.used_once {
            let rc = unsafe { mag_roce_reset_qp(self.ctx, err_out.as_mut_ptr(), err_out.len()) };
            if rc != 0 {
                return Err(EndpointError::RdmaError(c_buf_to_string(&err_out)));
            }
        }
        self.used_once = true;
        let mut info = RawEndpointInfo::default();
        let rc = unsafe { mag_roce_get_local_info(self.ctx, &mut info) };
        if rc != 0 {
            return Err(EndpointError::RdmaError(
                "mag_roce_get_local_info failed".into(),
            ));
        }
        Ok(info)
    }

    fn raw_to_peer_info(msg: &OobHandshake) -> RawEndpointInfo {
        let mut out = RawEndpointInfo {
            qpn: msg.qpn,
            psn: msg.psn,
            lid: msg.lid,
            gid_index: msg.gid_index,
            mtu: msg.mtu,
            rkey: msg.rkey,
            raddr: msg.raddr,
            mr_len: msg.mr_len,
            gid: msg.gid,
            ..Default::default()
        };
        for (dst, &src) in out.dev_name.iter_mut().zip(msg.rdma_dev.as_bytes().iter()) {
            *dst = src as c_char;
        }
        out
    }

    fn local_to_oob(
        &self,
        role: &str,
        iter: u32,
        total_bytes: u64,
        sha256: String,
        local: &RawEndpointInfo,
    ) -> OobHandshake {
        OobHandshake {
            role: role.into(),
            session: self.config.session.clone(),
            iter,
            qpn: local.qpn,
            psn: local.psn,
            lid: local.lid,
            gid: local.gid,
            gid_index: local.gid_index,
            mtu: local.mtu,
            total_bytes,
            slot_bytes: self.config.slot_bytes,
            num_slots: self.config.num_slots,
            raddr: local.raddr,
            rkey: local.rkey,
            mr_len: local.mr_len,
            sha256,
            rdma_dev: c_buf_to_string(&local.dev_name),
        }
    }
}

impl KvSnapshotTransport for RdmaRoceV2Transport {
    fn transport_kind(&self) -> TransportKind {
        TransportKind::RoceV2Rdma
    }

    fn send_snapshot(&mut self, iter: u32, frame: &[u8]) -> Result<TransferMetrics, EndpointError> {
        if self.is_receiver {
            return Err(EndpointError::RdmaError(
                "send_snapshot called on receiver context".into(),
            ));
        }
        let header_sha = decode_view(frame)?.checksum_hex();
        let frame_sha = sha256_hex(frame);
        let local = self.prepare_qp()?;
        let hello = self.local_to_oob(
            "sender",
            iter,
            frame.len() as u64,
            frame_sha.clone(),
            &local,
        );
        let hello_raw = format_oob_handshake(&hello)?;
        send_len_prefixed(&mut self.oob, &hello_raw, MAX_OOB_FRAME_BYTES)?;

        let ready_raw = recv_len_prefixed(&mut self.oob, MAX_OOB_FRAME_BYTES)?;
        let ready = parse_oob_handshake(&ready_raw, Some("ready"), self.config.max_frame_bytes)?;
        if ready.session != hello.session
            || ready.iter != hello.iter
            || ready.total_bytes != hello.total_bytes
            || ready.slot_bytes != hello.slot_bytes
            || ready.num_slots != hello.num_slots
        {
            return Err(EndpointError::InvalidHandshake(
                "READY geometry does not match sender HELLO".into(),
            ));
        }

        let peer = Self::raw_to_peer_info(&ready);
        let mut err_out = [0 as c_char; 256];
        let mut neg_mtu = 0u32;
        if unsafe {
            mag_roce_post_initial_recvs(
                self.ctx,
                frame.len() as u64,
                err_out.as_mut_ptr(),
                err_out.len(),
            )
        } != 0
        {
            return Err(EndpointError::RdmaError(c_buf_to_string(&err_out)));
        }
        if unsafe {
            mag_roce_connect_qp(
                self.ctx,
                &peer,
                &mut neg_mtu,
                err_out.as_mut_ptr(),
                err_out.len(),
            )
        } != 0
        {
            return Err(EndpointError::RdmaError(c_buf_to_string(&err_out)));
        }

        let mut stats = RawRoceStats::default();
        if unsafe {
            mag_roce_send_buf(
                self.ctx,
                frame.as_ptr(),
                frame.len() as u64,
                &peer,
                self.config.timeout_s,
                &mut stats,
                err_out.as_mut_ptr(),
                err_out.len(),
            )
        } != 0
        {
            return Err(EndpointError::RdmaError(c_buf_to_string(&err_out)));
        }

        let receipt_raw = recv_len_prefixed(&mut self.oob, MAX_RECEIPT_BYTES)?;
        let receipt = parse_transfer_receipt(&receipt_raw)?;
        if receipt.status != "OK" {
            return Err(EndpointError::RemoteFailure(
                receipt
                    .error
                    .unwrap_or_else(|| "unknown remote error".into()),
            ));
        }
        if receipt.bytes != frame.len() as u64 {
            return Err(EndpointError::LengthMismatch {
                expected: frame.len() as u64,
                got: receipt.bytes,
            });
        }
        if receipt.frame_sha256 != frame_sha {
            return Err(EndpointError::Sha256Mismatch {
                expected: frame_sha,
                actual: receipt.frame_sha256,
            });
        }

        Ok(TransferMetrics {
            iter,
            transport: TransportKind::RoceV2Rdma,
            payload_bytes: stats.bytes,
            payload_mib: stats.bytes as f64 / (1024.0 * 1024.0),
            wall_ms: stats.wall_ms,
            rdma_only_ms: stats.rdma_only_ms,
            throughput_gbps: stats.throughput_gbps,
            rdma_only_gbps: stats.rdma_only_gbps,
            sha256_hex: frame_sha,
            header_sha256_hex: header_sha,
            sha256_match: true,
            dev_name: Some(c_buf_to_string(&local.dev_name)),
            gid_index: Some(local.gid_index),
            mtu: Some(stats.negotiated_mtu),
            mr_reused: stats.mr_reused != 0,
        })
    }

    fn recv_snapshot(&mut self, iter: u32) -> Result<(Vec<u8>, TransferMetrics), EndpointError> {
        if !self.is_receiver {
            return Err(EndpointError::RdmaError(
                "recv_snapshot called on sender context".into(),
            ));
        }
        let hello_raw = recv_len_prefixed(&mut self.oob, MAX_OOB_FRAME_BYTES)?;
        let hello = parse_oob_handshake(&hello_raw, Some("sender"), self.config.max_frame_bytes)?;
        if hello.slot_bytes != self.config.slot_bytes || hello.num_slots != self.config.num_slots {
            return Err(EndpointError::InvalidHandshake(format!(
                "slot geometry mismatch (peer={}x{}, local={}x{})",
                hello.slot_bytes, hello.num_slots, self.config.slot_bytes, self.config.num_slots
            )));
        }

        let local = self.prepare_qp()?;
        let peer = Self::raw_to_peer_info(&hello);
        let mut err_out = [0 as c_char; 256];
        let mut neg_mtu = 0u32;
        if unsafe {
            mag_roce_post_initial_recvs(
                self.ctx,
                hello.total_bytes,
                err_out.as_mut_ptr(),
                err_out.len(),
            )
        } != 0
        {
            return Err(EndpointError::RdmaError(c_buf_to_string(&err_out)));
        }
        if unsafe {
            mag_roce_connect_qp(
                self.ctx,
                &peer,
                &mut neg_mtu,
                err_out.as_mut_ptr(),
                err_out.len(),
            )
        } != 0
        {
            return Err(EndpointError::RdmaError(c_buf_to_string(&err_out)));
        }

        let ready = self.local_to_oob(
            "ready",
            hello.iter,
            hello.total_bytes,
            hello.sha256.clone(),
            &local,
        );
        let ready_raw = format_oob_handshake(&ready)?;
        send_len_prefixed(&mut self.oob, &ready_raw, MAX_OOB_FRAME_BYTES)?;

        let len_usize = usize::try_from(hello.total_bytes)
            .map_err(|_| EndpointError::InvalidFrame("frame length exceeds usize".into()))?;
        let mut buf = vec![0u8; len_usize];
        let mut stats = RawRoceStats::default();
        if unsafe {
            mag_roce_recv_buf(
                self.ctx,
                buf.as_mut_ptr(),
                hello.total_bytes,
                self.config.timeout_s,
                &mut stats,
                err_out.as_mut_ptr(),
                err_out.len(),
            )
        } != 0
        {
            return Err(EndpointError::RdmaError(c_buf_to_string(&err_out)));
        }

        let actual_sha = sha256_hex(&buf);
        if actual_sha != hello.sha256 {
            let receipt = TransferReceipt {
                status: "FAIL".into(),
                iter,
                bytes: stats.bytes,
                frame_sha256: actual_sha.clone(),
                header_sha256: String::new(),
                wall_ms: stats.wall_ms,
                throughput_gbps: 0.0,
                error: Some("RDMA payload SHA-256 mismatch".into()),
            };
            let _ = send_len_prefixed(
                &mut self.oob,
                &serde_json::to_vec(&receipt)?,
                MAX_RECEIPT_BYTES,
            );
            return Err(EndpointError::Sha256Mismatch {
                expected: hello.sha256,
                actual: actual_sha,
            });
        }

        let header_sha = match decode_view(&buf) {
            Ok(view) => view.checksum_hex(),
            Err(err) => {
                let receipt = TransferReceipt {
                    status: "FAIL".into(),
                    iter,
                    bytes: stats.bytes,
                    frame_sha256: actual_sha,
                    header_sha256: String::new(),
                    wall_ms: stats.wall_ms,
                    throughput_gbps: 0.0,
                    error: Some(err.to_string()),
                };
                let _ = send_len_prefixed(
                    &mut self.oob,
                    &serde_json::to_vec(&receipt)?,
                    MAX_RECEIPT_BYTES,
                );
                return Err(EndpointError::Codec(err));
            }
        };

        let receipt = TransferReceipt {
            status: "OK".into(),
            iter,
            bytes: stats.bytes,
            frame_sha256: actual_sha.clone(),
            header_sha256: header_sha.clone(),
            wall_ms: stats.wall_ms,
            throughput_gbps: stats.throughput_gbps,
            error: None,
        };
        send_len_prefixed(
            &mut self.oob,
            &serde_json::to_vec(&receipt)?,
            MAX_RECEIPT_BYTES,
        )?;

        Ok((
            buf,
            TransferMetrics {
                iter,
                transport: TransportKind::RoceV2Rdma,
                payload_bytes: stats.bytes,
                payload_mib: stats.bytes as f64 / (1024.0 * 1024.0),
                wall_ms: stats.wall_ms,
                rdma_only_ms: stats.rdma_only_ms,
                throughput_gbps: stats.throughput_gbps,
                rdma_only_gbps: stats.rdma_only_gbps,
                sha256_hex: actual_sha,
                header_sha256_hex: header_sha,
                sha256_match: true,
                dev_name: Some(c_buf_to_string(&local.dev_name)),
                gid_index: Some(local.gid_index),
                mtu: Some(stats.negotiated_mtu),
                mr_reused: stats.mr_reused != 0,
            },
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn valid_hex(ch: char) -> String {
        std::iter::repeat_n(ch, 64).collect()
    }

    #[test]
    fn parse_transfer_receipt_accepts_valid_ok_and_fail() {
        let ok_receipt = TransferReceipt {
            status: "OK".into(),
            iter: 1,
            bytes: 1024,
            frame_sha256: valid_hex('a'),
            header_sha256: valid_hex('b'),
            wall_ms: 1.5,
            throughput_gbps: 5.4,
            error: None,
        };
        let ok_bytes = serde_json::to_vec(&ok_receipt).unwrap();
        let parsed = parse_transfer_receipt(&ok_bytes).unwrap();
        assert_eq!(parsed.status, "OK");
        assert_eq!(parsed.bytes, 1024);

        let fail_receipt = TransferReceipt {
            status: "FAIL".into(),
            iter: 0,
            bytes: 512,
            frame_sha256: valid_hex('c'),
            header_sha256: String::new(),
            wall_ms: 0.25,
            throughput_gbps: 0.0,
            error: Some("raw frame SHA-256 mismatch".into()),
        };
        let fail_bytes = serde_json::to_vec(&fail_receipt).unwrap();
        let parsed_fail = parse_transfer_receipt(&fail_bytes).unwrap();
        assert_eq!(parsed_fail.status, "FAIL");
        assert!(parsed_fail.header_sha256.is_empty());
    }

    #[test]
    fn parse_transfer_receipt_rejects_oversized_and_malformed_inputs() {
        assert!(matches!(
            parse_transfer_receipt(b""),
            Err(EndpointError::InvalidFrame(_))
        ));
        let oversized = vec![b' '; MAX_RECEIPT_BYTES + 1];
        assert!(matches!(
            parse_transfer_receipt(&oversized),
            Err(EndpointError::InvalidFrame(_))
        ));
        assert!(matches!(
            parse_transfer_receipt(&[0xff, 0xfe]),
            Err(EndpointError::InvalidFrame(_))
        ));

        let unknown_field = format!(
            r#"{{"status":"OK","iter":0,"bytes":1,"frame_sha256":"{}","header_sha256":"{}","wall_ms":1.0,"throughput_gbps":1.0,"error":null,"extra":1}}"#,
            valid_hex('a'),
            valid_hex('b')
        );
        assert!(matches!(
            parse_transfer_receipt(unknown_field.as_bytes()),
            Err(EndpointError::Json(_))
        ));

        let bad_status = format!(
            r#"{{"status":"MAYBE","iter":0,"bytes":1,"frame_sha256":"{}","header_sha256":"{}","wall_ms":1.0,"throughput_gbps":1.0,"error":null}}"#,
            valid_hex('a'),
            valid_hex('b')
        );
        assert!(matches!(
            parse_transfer_receipt(bad_status.as_bytes()),
            Err(EndpointError::InvalidFrame(_))
        ));

        let bad_hex = format!(
            r#"{{"status":"OK","iter":0,"bytes":1,"frame_sha256":"NOT_HEX","header_sha256":"{}","wall_ms":1.0,"throughput_gbps":1.0,"error":null}}"#,
            valid_hex('b')
        );
        assert!(matches!(
            parse_transfer_receipt(bad_hex.as_bytes()),
            Err(EndpointError::InvalidHandshake(_))
        ));

        let neg_wall = format!(
            r#"{{"status":"OK","iter":0,"bytes":1,"frame_sha256":"{}","header_sha256":"{}","wall_ms":-1.0,"throughput_gbps":1.0,"error":null}}"#,
            valid_hex('a'),
            valid_hex('b')
        );
        assert!(matches!(
            parse_transfer_receipt(neg_wall.as_bytes()),
            Err(EndpointError::InvalidFrame(_))
        ));

        let huge_error = format!(
            r#"{{"status":"FAIL","iter":0,"bytes":1,"frame_sha256":"{}","header_sha256":"","wall_ms":0.1,"throughput_gbps":0.0,"error":"{}"}}"#,
            valid_hex('a'),
            "x".repeat(1025)
        );
        assert!(matches!(
            parse_transfer_receipt(huge_error.as_bytes()),
            Err(EndpointError::InvalidFrame(_))
        ));
    }
}
