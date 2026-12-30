// SPDX-License-Identifier: Apache-2.0
//! Binary wire format (`MAGKV01\0`) for Magnitude KV-cache snapshot spill and
//! hydrate over 25GbE RoCEv2 or loopback TCP.
//!
//! Layout (all integers little-endian, header 192 bytes = 3 x 64-byte cache lines):
//! - `0..8`:     Magic bytes (`b"MAGKV01\0"`)
//! - `8..12`:    Schema version (`u32`, currently `1`)
//! - `12..16`:   KV encoding enum (`u32`: `0=DenseFp16`, `1=AffineK8V4`, `2=RotatedK4V4`, `3=RotatedK3V2`)
//! - `16..48`:   Model fingerprint SHA-256 (`[u8; 32]`)
//! - `48..52`:   Layer count (`u32`)
//! - `52..56`:   KV head count (`u32`)
//! - `56..60`:   Head dimension (`u32`)
//! - `60..64`:   Sequence length (`u32`)
//! - `64..72`:   Key slab byte offset (`u64`, 64-byte aligned)
//! - `72..80`:   Key slab byte length (`u64`)
//! - `80..88`:   Value slab byte offset (`u64`, 64-byte aligned)
//! - `88..96`:   Value slab byte length (`u64`)
//! - `96..104`:  Metadata slab byte offset (`u64`, 64-byte aligned)
//! - `104..112`: Metadata slab byte length (`u64`; `0` for `DenseFp16`)
//! - `112..120`: Total encoded frame length (`u64`)
//! - `120..124`: Quantization group size (`u32`: `0` dense, `32` affine K8V4, `head_dim` rotated K4V4/K3V2)
//! - `124..128`: Flags (`u32`, must be `0` in schema v1)
//! - `128..160`: Streaming SHA-256 over `header[0..128] || header[160..192] || frame[192..total_frame_len]`
//! - `160..192`: Reserved (`[u8; 32]`, must be all zeroes in schema v1)

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::fmt;
use std::str::FromStr;
use thiserror::Error;

/// Fixed 8-byte wire magic identifying a Magnitude KV snapshot frame.
pub const MAGIC: [u8; 8] = *b"MAGKV01\0";
/// Current wire schema version.
pub const SCHEMA_VERSION: u32 = 1;
/// Fixed header size (192 bytes, 64-byte aligned).
pub const HEADER_LEN: usize = 192;
/// Required byte alignment for every slab offset inside a snapshot frame.
pub const SLAB_ALIGN: usize = 64;
/// Group size used by Magnitude's affine K8/V4 KV policy (`AFFINE_GROUP`).
pub const AFFINE_GROUP_SIZE: usize = 32;

const OFF_MAGIC: usize = 0;
const OFF_VERSION: usize = 8;
const OFF_ENCODING: usize = 12;
const OFF_MODEL_HASH: usize = 16;
const OFF_NUM_LAYERS: usize = 48;
const OFF_NUM_KV_HEADS: usize = 52;
const OFF_HEAD_DIM: usize = 56;
const OFF_SEQ_LEN: usize = 60;
const OFF_KEY_OFFSET: usize = 64;
const OFF_KEY_LEN: usize = 72;
const OFF_VALUE_OFFSET: usize = 80;
const OFF_VALUE_LEN: usize = 88;
const OFF_META_OFFSET: usize = 96;
const OFF_META_LEN: usize = 104;
const OFF_TOTAL_LEN: usize = 112;
const OFF_GROUP_SIZE: usize = 120;
const OFF_FLAGS: usize = 124;
const OFF_SHA256: usize = 128;
const OFF_RESERVED: usize = 160;

/// KV-cache wire encoding mirroring Magnitude's `KvCodec` policy options.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u32)]
pub enum KvEncoding {
    DenseFp16 = 0,
    AffineK8V4 = 1,
    RotatedK4V4 = 2,
    /// 3-bit rotated keys, 2-bit values: 84 B per vector pair at `head_dim` 128.
    /// Decoders that predate this id reject it as `UnknownEncoding`.
    RotatedK3V2 = 3,
}

impl KvEncoding {
    pub const fn as_u32(self) -> u32 {
        self as u32
    }

    pub fn from_u32(raw: u32) -> Result<Self, CodecError> {
        match raw {
            0 => Ok(Self::DenseFp16),
            1 => Ok(Self::AffineK8V4),
            2 => Ok(Self::RotatedK4V4),
            3 => Ok(Self::RotatedK3V2),
            other => Err(CodecError::UnknownEncoding(other)),
        }
    }

    pub const fn cli_name(self) -> &'static str {
        match self {
            Self::DenseFp16 => "fp16",
            Self::AffineK8V4 => "k8v4",
            Self::RotatedK4V4 => "k4v4",
            Self::RotatedK3V2 => "k3v2",
        }
    }

    /// Canonical policy identity string matching Magnitude's `KvCodec::identity`.
    /// `RotatedK3V2` has no Magnitude counterpart; its identity is local.
    pub const fn magnitude_identity(self) -> &'static str {
        match self {
            Self::DenseFp16 => "dense",
            Self::AffineK8V4 => "affine_k8_uniform_v4",
            Self::RotatedK4V4 => "rotated_k4_uniform_v4",
            Self::RotatedK3V2 => "rotated_k3_uniform_v2",
        }
    }

    pub const fn key_bits(self) -> u8 {
        match self {
            Self::DenseFp16 => 16,
            Self::AffineK8V4 => 8,
            Self::RotatedK4V4 => 4,
            Self::RotatedK3V2 => 3,
        }
    }

    pub const fn value_bits(self) -> u8 {
        match self {
            Self::DenseFp16 => 16,
            Self::AffineK8V4 => 4,
            Self::RotatedK4V4 => 4,
            Self::RotatedK3V2 => 2,
        }
    }

    pub const fn group_size_for(self, head_dim: u32) -> u32 {
        match self {
            Self::DenseFp16 => 0,
            Self::AffineK8V4 => AFFINE_GROUP_SIZE as u32,
            Self::RotatedK4V4 | Self::RotatedK3V2 => head_dim,
        }
    }
}

impl fmt::Display for KvEncoding {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.cli_name())
    }
}

impl FromStr for KvEncoding {
    type Err = CodecError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "fp16" | "dense" | "dense-fp16" | "dense_fp16" => Ok(Self::DenseFp16),
            "k8v4" | "affine-k8v4" | "affine_k8v4" => Ok(Self::AffineK8V4),
            "k4v4" | "rotated-k4v4" | "rotated_k4v4" => Ok(Self::RotatedK4V4),
            "k3v2" | "rotated-k3v2" | "rotated_k3v2" => Ok(Self::RotatedK3V2),
            _ => Err(CodecError::InvalidEncodingName(s.to_string())),
        }
    }
}

/// Built-in model tensor geometry presets for benchmarking and sizing checks.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ModelProfile {
    Llama3_8B,
    Qwen4_32B,
    Gemma4_27B,
    Tiny,
}

impl ModelProfile {
    pub const fn cli_name(self) -> &'static str {
        match self {
            Self::Llama3_8B => "llama-8b",
            Self::Qwen4_32B => "qwen4-32b",
            Self::Gemma4_27B => "gemma4-27b",
            Self::Tiny => "tiny",
        }
    }

    pub const fn shape(self, seq_len: u32) -> KvShape {
        match self {
            // 32 layers, 8 KV heads, head_dim 128 (512 MiB FP16 @ 4K).
            Self::Llama3_8B => KvShape {
                num_layers: 32,
                num_kv_heads: 8,
                head_dim: 128,
                seq_len,
            },
            // 64 layers, 8 KV heads, head_dim 128 (1024 MiB FP16 / 268 MiB Q4 @ 4K).
            Self::Qwen4_32B => KvShape {
                num_layers: 64,
                num_kv_heads: 8,
                head_dim: 128,
                seq_len,
            },
            // 46 layers, 8 KV heads, head_dim 128 (736 MiB FP16 @ 4K).
            Self::Gemma4_27B => KvShape {
                num_layers: 46,
                num_kv_heads: 8,
                head_dim: 128,
                seq_len,
            },
            // Compact geometry for fast unit tests.
            Self::Tiny => KvShape {
                num_layers: 2,
                num_kv_heads: 2,
                head_dim: 64,
                seq_len,
            },
        }
    }

    /// Deterministic model hash derived from the profile name (SHA-256).
    pub fn model_hash(self) -> [u8; 32] {
        let mut h = Sha256::new();
        h.update(b"magnitude-kv-model-v1:");
        h.update(self.cli_name().as_bytes());
        h.finalize().into()
    }
}

impl FromStr for ModelProfile {
    type Err = CodecError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "llama-8b" | "llama3-8b" | "llama" => Ok(Self::Llama3_8B),
            "qwen4-32b" | "qwen-32b" | "qwen32b" => Ok(Self::Qwen4_32B),
            "gemma4-27b" | "gemma-27b" | "gemma27b" => Ok(Self::Gemma4_27B),
            "tiny" => Ok(Self::Tiny),
            _ => Err(CodecError::InvalidShape(format!("unknown profile '{s}'"))),
        }
    }
}

/// Dimensions describing a complete KV-cache snapshot.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct KvShape {
    pub num_layers: u32,
    pub num_kv_heads: u32,
    pub head_dim: u32,
    pub seq_len: u32,
}

/// Computed slab sizes and aligned offsets within a `MAGKV01\0` frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SlabLayout {
    pub key_offset: u64,
    pub key_len: u64,
    pub value_offset: u64,
    pub value_len: u64,
    pub meta_offset: u64,
    pub meta_len: u64,
    pub total_frame_len: u64,
}

#[derive(Debug, Error)]
pub enum CodecError {
    #[error("frame too short: got {got} bytes, need at least {min}")]
    TooShort { got: usize, min: usize },
    #[error("bad MAGKV01 magic bytes")]
    BadMagic,
    #[error("unsupported schema version: {0}")]
    UnsupportedVersion(u32),
    #[error("unknown KV encoding id: {0}")]
    UnknownEncoding(u32),
    #[error("invalid KV encoding name: '{0}' (expected fp16, k8v4, k4v4, or k3v2)")]
    InvalidEncodingName(String),
    #[error("invalid KV shape: {0}")]
    InvalidShape(String),
    #[error("invalid header flags: 0x{0:08x} (expected 0)")]
    InvalidFlags(u32),
    #[error("invalid group_size {got} for encoding {encoding} (expected {expected})")]
    InvalidGroupSize {
        encoding: KvEncoding,
        got: u32,
        expected: u32,
    },
    #[error("header reserved bytes are non-zero")]
    NonZeroReserved,
    #[error("frame length mismatch: header declares {declared} bytes, buffer has {actual}")]
    LengthMismatch { declared: u64, actual: usize },
    #[error("slab offset/layout invalid: {0}")]
    InvalidLayout(String),
    #[error("non-zero padding byte at frame offset {0}")]
    NonZeroPadding(usize),
    #[error("slab length mismatch for {slab}: expected {expected} bytes, got {got}")]
    SlabLengthMismatch {
        slab: &'static str,
        expected: u64,
        got: usize,
    },
    #[error("SHA-256 mismatch: header={expected}, computed={actual}")]
    ChecksumMismatch { expected: String, actual: String },
    #[error("byte size calculation overflow")]
    SizeOverflow,
}

fn align_up_u64(val: u64, align: u64) -> Result<u64, CodecError> {
    let rem = val % align;
    if rem == 0 {
        Ok(val)
    } else {
        val.checked_add(align - rem).ok_or(CodecError::SizeOverflow)
    }
}

impl KvShape {
    /// Validate tensor dimensions against `encoding`.
    pub fn validate(&self, encoding: KvEncoding) -> Result<(), CodecError> {
        if self.num_layers == 0 || self.num_kv_heads == 0 || self.head_dim == 0 || self.seq_len == 0
        {
            return Err(CodecError::InvalidShape(
                "layers, kv_heads, head_dim, and seq_len must all be > 0".into(),
            ));
        }
        match encoding {
            KvEncoding::DenseFp16 => Ok(()),
            KvEncoding::AffineK8V4 => {
                if !(self.head_dim as usize).is_multiple_of(AFFINE_GROUP_SIZE) {
                    return Err(CodecError::InvalidShape(format!(
                        "AffineK8V4 requires head_dim divisible by {AFFINE_GROUP_SIZE}, got {}",
                        self.head_dim
                    )));
                }
                Ok(())
            }
            KvEncoding::RotatedK4V4 => {
                if !self.head_dim.is_multiple_of(2) {
                    return Err(CodecError::InvalidShape(format!(
                        "RotatedK4V4 requires even head_dim for 4-bit packing, got {}",
                        self.head_dim
                    )));
                }
                Ok(())
            }
            KvEncoding::RotatedK3V2 => {
                if !self.head_dim.is_multiple_of(32) {
                    return Err(CodecError::InvalidShape(format!(
                        "RotatedK3V2 requires head_dim divisible by 32 for u32 bitplanes, got {}",
                        self.head_dim
                    )));
                }
                Ok(())
            }
        }
    }

    /// Exact `(key_len, value_len, meta_len)` bytes matching real KV plane layouts.
    pub fn slab_sizes(&self, encoding: KvEncoding) -> Result<(u64, u64, u64), CodecError> {
        self.validate(encoding)?;
        let vecs = u64::from(self.num_layers)
            .checked_mul(u64::from(self.num_kv_heads))
            .and_then(|v| v.checked_mul(u64::from(self.seq_len)))
            .ok_or(CodecError::SizeOverflow)?;
        let head_dim = u64::from(self.head_dim);

        match encoding {
            KvEncoding::DenseFp16 => {
                let bytes = vecs
                    .checked_mul(head_dim)
                    .and_then(|v| v.checked_mul(2))
                    .ok_or(CodecError::SizeOverflow)?;
                Ok((bytes, bytes, 0))
            }
            KvEncoding::AffineK8V4 => {
                let key_len = vecs.checked_mul(head_dim).ok_or(CodecError::SizeOverflow)?;
                let value_len = vecs
                    .checked_mul(head_dim / 2)
                    .ok_or(CodecError::SizeOverflow)?;
                let groups = head_dim / (AFFINE_GROUP_SIZE as u64);
                // (scale: f16, zero: f16) = 4 bytes per group, for both K and V.
                let meta_len = vecs
                    .checked_mul(groups)
                    .and_then(|v| v.checked_mul(8))
                    .ok_or(CodecError::SizeOverflow)?;
                Ok((key_len, value_len, meta_len))
            }
            KvEncoding::RotatedK4V4 => {
                let key_len = vecs
                    .checked_mul(head_dim / 2)
                    .ok_or(CodecError::SizeOverflow)?;
                let value_len = key_len;
                // K: f16 L2 norm (2 B/vec) + V: affine (scale, zero) f16 pair (4 B/vec).
                let meta_len = vecs.checked_mul(6).ok_or(CodecError::SizeOverflow)?;
                Ok((key_len, value_len, meta_len))
            }
            KvEncoding::RotatedK3V2 => {
                let key_len = vecs
                    .checked_mul(head_dim / 8 * 3)
                    .ok_or(CodecError::SizeOverflow)?;
                let value_len = vecs
                    .checked_mul(head_dim / 4)
                    .ok_or(CodecError::SizeOverflow)?;
                // One FP16 scale each for K and V (4 B/vec).
                let meta_len = vecs.checked_mul(4).ok_or(CodecError::SizeOverflow)?;
                Ok((key_len, value_len, meta_len))
            }
        }
    }

    /// Compute 64-byte aligned offsets for the full `MAGKV01\0` wire frame.
    pub fn layout(&self, encoding: KvEncoding) -> Result<SlabLayout, CodecError> {
        let (key_len, value_len, meta_len) = self.slab_sizes(encoding)?;
        let align = SLAB_ALIGN as u64;
        let key_offset = HEADER_LEN as u64;
        let value_offset = align_up_u64(
            key_offset
                .checked_add(key_len)
                .ok_or(CodecError::SizeOverflow)?,
            align,
        )?;
        let meta_offset = align_up_u64(
            value_offset
                .checked_add(value_len)
                .ok_or(CodecError::SizeOverflow)?,
            align,
        )?;
        let total_frame_len = align_up_u64(
            meta_offset
                .checked_add(meta_len)
                .ok_or(CodecError::SizeOverflow)?,
            align,
        )?;
        Ok(SlabLayout {
            key_offset,
            key_len,
            value_offset,
            value_len,
            meta_offset,
            meta_len,
            total_frame_len,
        })
    }
}

/// Decoded header metadata from a `MAGKV01\0` snapshot frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct KvSnapshotHeader {
    pub schema_version: u32,
    pub encoding: KvEncoding,
    pub model_hash: [u8; 32],
    pub shape: KvShape,
    pub key_offset: u64,
    pub key_len: u64,
    pub value_offset: u64,
    pub value_len: u64,
    pub meta_offset: u64,
    pub meta_len: u64,
    pub total_frame_len: u64,
    pub group_size: u32,
    pub flags: u32,
    pub sha256: [u8; 32],
}

impl KvSnapshotHeader {
    pub fn sha256_hex(&self) -> String {
        bytes_to_hex(&self.sha256)
    }

    pub fn model_hash_hex(&self) -> String {
        bytes_to_hex(&self.model_hash)
    }

    pub fn payload_len(&self) -> u64 {
        self.total_frame_len.saturating_sub(HEADER_LEN as u64)
    }
}

/// Zero-copy validated view borrowing directly from an encoded `MAGKV01\0` byte slice.
#[derive(Clone, Copy, Debug)]
pub struct KvSnapshotView<'a> {
    raw: &'a [u8],
    header: KvSnapshotHeader,
    key_range: (usize, usize),
    value_range: (usize, usize),
    meta_range: (usize, usize),
}

impl<'a> KvSnapshotView<'a> {
    pub fn header(&self) -> &KvSnapshotHeader {
        &self.header
    }

    pub fn raw_bytes(&self) -> &'a [u8] {
        self.raw
    }

    pub fn key_slab(&self) -> &'a [u8] {
        &self.raw[self.key_range.0..self.key_range.1]
    }

    pub fn value_slab(&self) -> &'a [u8] {
        &self.raw[self.value_range.0..self.value_range.1]
    }

    pub fn meta_slab(&self) -> &'a [u8] {
        &self.raw[self.meta_range.0..self.meta_range.1]
    }

    pub fn checksum_hex(&self) -> String {
        self.header.sha256_hex()
    }
}

/// Streaming SHA-256 over `header[0..128] || header[160..192] || payload[192..]`.
pub fn compute_frame_sha256(frame: &[u8]) -> Result<[u8; 32], CodecError> {
    if frame.len() < HEADER_LEN {
        return Err(CodecError::TooShort {
            got: frame.len(),
            min: HEADER_LEN,
        });
    }
    let mut hasher = Sha256::new();
    hasher.update(&frame[..OFF_SHA256]);
    hasher.update(&frame[OFF_RESERVED..HEADER_LEN]);
    hasher.update(&frame[HEADER_LEN..]);
    Ok(hasher.finalize().into())
}

/// Compute standalone SHA-256 digest of any byte slice, returned as lowercase hex.
pub fn sha256_hex(data: &[u8]) -> String {
    let digest: [u8; 32] = Sha256::digest(data).into();
    bytes_to_hex(&digest)
}

/// Lowercase hex encoder for fixed/variable byte slices.
pub fn bytes_to_hex(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

fn write_header(
    buf: &mut [u8],
    encoding: KvEncoding,
    model_hash: &[u8; 32],
    shape: KvShape,
    layout: &SlabLayout,
) {
    buf[OFF_MAGIC..OFF_MAGIC + 8].copy_from_slice(&MAGIC);
    buf[OFF_VERSION..OFF_VERSION + 4].copy_from_slice(&SCHEMA_VERSION.to_le_bytes());
    buf[OFF_ENCODING..OFF_ENCODING + 4].copy_from_slice(&encoding.as_u32().to_le_bytes());
    buf[OFF_MODEL_HASH..OFF_MODEL_HASH + 32].copy_from_slice(model_hash);
    buf[OFF_NUM_LAYERS..OFF_NUM_LAYERS + 4].copy_from_slice(&shape.num_layers.to_le_bytes());
    buf[OFF_NUM_KV_HEADS..OFF_NUM_KV_HEADS + 4].copy_from_slice(&shape.num_kv_heads.to_le_bytes());
    buf[OFF_HEAD_DIM..OFF_HEAD_DIM + 4].copy_from_slice(&shape.head_dim.to_le_bytes());
    buf[OFF_SEQ_LEN..OFF_SEQ_LEN + 4].copy_from_slice(&shape.seq_len.to_le_bytes());
    buf[OFF_KEY_OFFSET..OFF_KEY_OFFSET + 8].copy_from_slice(&layout.key_offset.to_le_bytes());
    buf[OFF_KEY_LEN..OFF_KEY_LEN + 8].copy_from_slice(&layout.key_len.to_le_bytes());
    buf[OFF_VALUE_OFFSET..OFF_VALUE_OFFSET + 8].copy_from_slice(&layout.value_offset.to_le_bytes());
    buf[OFF_VALUE_LEN..OFF_VALUE_LEN + 8].copy_from_slice(&layout.value_len.to_le_bytes());
    buf[OFF_META_OFFSET..OFF_META_OFFSET + 8].copy_from_slice(&layout.meta_offset.to_le_bytes());
    buf[OFF_META_LEN..OFF_META_LEN + 8].copy_from_slice(&layout.meta_len.to_le_bytes());
    buf[OFF_TOTAL_LEN..OFF_TOTAL_LEN + 8].copy_from_slice(&layout.total_frame_len.to_le_bytes());
    buf[OFF_GROUP_SIZE..OFF_GROUP_SIZE + 4]
        .copy_from_slice(&encoding.group_size_for(shape.head_dim).to_le_bytes());
    buf[OFF_FLAGS..OFF_FLAGS + 4].copy_from_slice(&0u32.to_le_bytes());
    buf[OFF_SHA256..OFF_SHA256 + 32].fill(0);
    buf[OFF_RESERVED..HEADER_LEN].fill(0);
}

/// Encode caller-supplied K/V/metadata slabs into a new `MAGKV01\0` wire frame.
pub fn encode_snapshot(
    encoding: KvEncoding,
    model_hash: [u8; 32],
    shape: KvShape,
    key_slab: &[u8],
    value_slab: &[u8],
    meta_slab: &[u8],
) -> Result<Vec<u8>, CodecError> {
    let layout = shape.layout(encoding)?;
    if key_slab.len() as u64 != layout.key_len {
        return Err(CodecError::SlabLengthMismatch {
            slab: "key",
            expected: layout.key_len,
            got: key_slab.len(),
        });
    }
    if value_slab.len() as u64 != layout.value_len {
        return Err(CodecError::SlabLengthMismatch {
            slab: "value",
            expected: layout.value_len,
            got: value_slab.len(),
        });
    }
    if meta_slab.len() as u64 != layout.meta_len {
        return Err(CodecError::SlabLengthMismatch {
            slab: "meta",
            expected: layout.meta_len,
            got: meta_slab.len(),
        });
    }

    let total = usize::try_from(layout.total_frame_len).map_err(|_| CodecError::SizeOverflow)?;
    let mut frame = vec![0u8; total];
    write_header(
        &mut frame[..HEADER_LEN],
        encoding,
        &model_hash,
        shape,
        &layout,
    );

    let k0 = layout.key_offset as usize;
    let v0 = layout.value_offset as usize;
    let m0 = layout.meta_offset as usize;
    frame[k0..k0 + key_slab.len()].copy_from_slice(key_slab);
    frame[v0..v0 + value_slab.len()].copy_from_slice(value_slab);
    if !meta_slab.is_empty() {
        frame[m0..m0 + meta_slab.len()].copy_from_slice(meta_slab);
    }

    let digest = compute_frame_sha256(&frame)?;
    frame[OFF_SHA256..OFF_SHA256 + 32].copy_from_slice(&digest);
    Ok(frame)
}

/// Fast deterministic PRNG (SplitMix64-seeded Xorshift64*) filling `dst` with
/// reproducible non-zero synthetic KV tensor patterns.
fn fill_synthetic(dst: &mut [u8], seed: u64) {
    let mut state = seed ^ 0x9e37_79b9_7f4a_7c15_u64;
    if state == 0 {
        state = 0xd1b5_4a32_d192_ed03_u64;
    }
    let mut chunks = dst.chunks_exact_mut(8);
    for chunk in &mut chunks {
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        let v = state.wrapping_mul(0x2545_f491_4f6c_dd1d_u64);
        chunk.copy_from_slice(&v.to_le_bytes());
    }
    let rem = chunks.into_remainder();
    if !rem.is_empty() {
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        let v = state.wrapping_mul(0x2545_f491_4f6c_dd1d_u64).to_le_bytes();
        rem.copy_from_slice(&v[..rem.len()]);
    }
}

/// Generate a complete, checksummed synthetic KV snapshot frame for benchmarking
/// or testing without allocating redundant intermediate K/V/meta buffers.
pub fn generate_synthetic_snapshot(
    shape: KvShape,
    encoding: KvEncoding,
    model_hash: [u8; 32],
    seed: u64,
) -> Result<Vec<u8>, CodecError> {
    let layout = shape.layout(encoding)?;
    let total = usize::try_from(layout.total_frame_len).map_err(|_| CodecError::SizeOverflow)?;
    let mut frame = vec![0u8; total];
    write_header(
        &mut frame[..HEADER_LEN],
        encoding,
        &model_hash,
        shape,
        &layout,
    );

    let k0 = layout.key_offset as usize;
    let k1 = k0 + layout.key_len as usize;
    let v0 = layout.value_offset as usize;
    let v1 = v0 + layout.value_len as usize;
    let m0 = layout.meta_offset as usize;
    let m1 = m0 + layout.meta_len as usize;

    fill_synthetic(&mut frame[k0..k1], seed ^ 0x1111_2222_3333_4444);
    fill_synthetic(&mut frame[v0..v1], seed ^ 0x5555_6666_7777_8888);
    if m1 > m0 {
        fill_synthetic(&mut frame[m0..m1], seed ^ 0x9999_aaaa_bbbb_cccc);
    }

    let digest = compute_frame_sha256(&frame)?;
    frame[OFF_SHA256..OFF_SHA256 + 32].copy_from_slice(&digest);
    Ok(frame)
}

fn read_u32_le(buf: &[u8], off: usize) -> Result<u32, CodecError> {
    let end = off.checked_add(4).ok_or(CodecError::SizeOverflow)?;
    let slice = buf.get(off..end).ok_or(CodecError::TooShort {
        got: buf.len(),
        min: end,
    })?;
    let bytes: [u8; 4] = slice.try_into().map_err(|_| CodecError::TooShort {
        got: buf.len(),
        min: end,
    })?;
    Ok(u32::from_le_bytes(bytes))
}

fn read_u64_le(buf: &[u8], off: usize) -> Result<u64, CodecError> {
    let end = off.checked_add(8).ok_or(CodecError::SizeOverflow)?;
    let slice = buf.get(off..end).ok_or(CodecError::TooShort {
        got: buf.len(),
        min: end,
    })?;
    let bytes: [u8; 8] = slice.try_into().map_err(|_| CodecError::TooShort {
        got: buf.len(),
        min: end,
    })?;
    Ok(u64::from_le_bytes(bytes))
}

fn check_zero_slice(buf: &[u8], start: usize, end: usize) -> Result<(), CodecError> {
    if let Some(rel) = buf[start..end].iter().position(|&b| b != 0) {
        return Err(CodecError::NonZeroPadding(start + rel));
    }
    Ok(())
}

/// Parse and fully verify a `MAGKV01\0` header without reading or hashing the payload.
pub fn parse_header(buf: &[u8]) -> Result<KvSnapshotHeader, CodecError> {
    if buf.len() < HEADER_LEN {
        return Err(CodecError::TooShort {
            got: buf.len(),
            min: HEADER_LEN,
        });
    }
    if buf[OFF_MAGIC..OFF_MAGIC + 8] != MAGIC {
        return Err(CodecError::BadMagic);
    }
    let schema_version = read_u32_le(buf, OFF_VERSION)?;
    if schema_version != SCHEMA_VERSION {
        return Err(CodecError::UnsupportedVersion(schema_version));
    }
    let encoding = KvEncoding::from_u32(read_u32_le(buf, OFF_ENCODING)?)?;
    let mut model_hash = [0u8; 32];
    model_hash.copy_from_slice(&buf[OFF_MODEL_HASH..OFF_MODEL_HASH + 32]);

    let shape = KvShape {
        num_layers: read_u32_le(buf, OFF_NUM_LAYERS)?,
        num_kv_heads: read_u32_le(buf, OFF_NUM_KV_HEADS)?,
        head_dim: read_u32_le(buf, OFF_HEAD_DIM)?,
        seq_len: read_u32_le(buf, OFF_SEQ_LEN)?,
    };
    let expected = shape.layout(encoding)?;

    let key_offset = read_u64_le(buf, OFF_KEY_OFFSET)?;
    let key_len = read_u64_le(buf, OFF_KEY_LEN)?;
    let value_offset = read_u64_le(buf, OFF_VALUE_OFFSET)?;
    let value_len = read_u64_le(buf, OFF_VALUE_LEN)?;
    let meta_offset = read_u64_le(buf, OFF_META_OFFSET)?;
    let meta_len = read_u64_le(buf, OFF_META_LEN)?;
    let total_frame_len = read_u64_le(buf, OFF_TOTAL_LEN)?;
    let group_size = read_u32_le(buf, OFF_GROUP_SIZE)?;
    let flags = read_u32_le(buf, OFF_FLAGS)?;

    if flags != 0 {
        return Err(CodecError::InvalidFlags(flags));
    }
    let expected_group = encoding.group_size_for(shape.head_dim);
    if group_size != expected_group {
        return Err(CodecError::InvalidGroupSize {
            encoding,
            got: group_size,
            expected: expected_group,
        });
    }
    if buf[OFF_RESERVED..HEADER_LEN].iter().any(|&b| b != 0) {
        return Err(CodecError::NonZeroReserved);
    }

    if key_offset != expected.key_offset
        || key_len != expected.key_len
        || value_offset != expected.value_offset
        || value_len != expected.value_len
        || meta_offset != expected.meta_offset
        || meta_len != expected.meta_len
        || total_frame_len != expected.total_frame_len
    {
        return Err(CodecError::InvalidLayout(format!(
            "header layout ({key_offset}+{key_len}, {value_offset}+{value_len}, {meta_offset}+{meta_len}, total={total_frame_len}) != canonical ({}+{}, {}+{}, {}+{}, total={})",
            expected.key_offset,
            expected.key_len,
            expected.value_offset,
            expected.value_len,
            expected.meta_offset,
            expected.meta_len,
            expected.total_frame_len
        )));
    }

    let mut sha256 = [0u8; 32];
    sha256.copy_from_slice(&buf[OFF_SHA256..OFF_SHA256 + 32]);

    Ok(KvSnapshotHeader {
        schema_version,
        encoding,
        model_hash,
        shape,
        key_offset,
        key_len,
        value_offset,
        value_len,
        meta_offset,
        meta_len,
        total_frame_len,
        group_size,
        flags,
        sha256,
    })
}

/// Zero-copy decode and full integrity verification of a `MAGKV01\0` wire frame.
pub fn decode_view(frame: &[u8]) -> Result<KvSnapshotView<'_>, CodecError> {
    let header = parse_header(frame)?;
    if frame.len() as u64 != header.total_frame_len {
        return Err(CodecError::LengthMismatch {
            declared: header.total_frame_len,
            actual: frame.len(),
        });
    }

    let k0 = header.key_offset as usize;
    let k1 = k0 + header.key_len as usize;
    let v0 = header.value_offset as usize;
    let v1 = v0 + header.value_len as usize;
    let m0 = header.meta_offset as usize;
    let m1 = m0 + header.meta_len as usize;

    // Padding bytes between slabs and at frame tail must be zero.
    check_zero_slice(frame, k1, v0)?;
    check_zero_slice(frame, v1, m0)?;
    check_zero_slice(frame, m1, frame.len())?;

    let computed = compute_frame_sha256(frame)?;
    if computed != header.sha256 {
        return Err(CodecError::ChecksumMismatch {
            expected: bytes_to_hex(&header.sha256),
            actual: bytes_to_hex(&computed),
        });
    }

    Ok(KvSnapshotView {
        raw: frame,
        header,
        key_range: (k0, k1),
        value_range: (v0, v1),
        meta_range: (m0, m1),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn read_le_helpers_propagate_errors_without_panicking() {
        assert!(matches!(
            read_u32_le(&[1, 2, 3], 0),
            Err(CodecError::TooShort { got: 3, min: 4 })
        ));
        assert!(matches!(
            read_u32_le(&[1, 2, 3, 4], usize::MAX),
            Err(CodecError::SizeOverflow)
        ));
        assert_eq!(read_u32_le(&[0x78, 0x56, 0x34, 0x12], 0).ok(), Some(0x1234_5678));

        assert!(matches!(
            read_u64_le(&[1, 2, 3, 4, 5, 6, 7], 0),
            Err(CodecError::TooShort { got: 7, min: 8 })
        ));
        assert!(matches!(
            read_u64_le(&[0; 8], usize::MAX),
            Err(CodecError::SizeOverflow)
        ));
        assert_eq!(
            read_u64_le(&[0x08, 0x07, 0x06, 0x05, 0x04, 0x03, 0x02, 0x01], 0).ok(),
            Some(0x0102_0304_0506_0708)
        );
    }
}
