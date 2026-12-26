// SPDX-License-Identifier: Apache-2.0
//! Bit-exact Turing (`sm_75`) heterogeneous KV bitplane records at `head_dim = 128`,
//! byte-identical to the Python reference codecs (`analyzers/sm75_unbiased_kv_codec.py`
//! and `analyzers/hetero_allocator.py`).
//!
//! Supported per-(layer, head, token) record layouts (all little-endian `u32` words):
//! - `K3V2`    (`84 B`, 21 words): `0..8` K lo2 + `8..12` K hi1 + `12..20` V 2-bit + word `20` `half2`
//! - `K2V2`    (`68 B`, 17 words): `0..8` K 2-bit + `8..16` V 2-bit + word `16` `half2`
//! - `K1V2_CN` (`52 B`, 13 words): `0..4` K 1-bit (`s_cn`) + `4..12` V 2-bit (L2-MMSE) + word `12` `half2`
//! - `K1V1_CN` (`36 B`,  9 words): `0..4` K 1-bit (`s_cn`) + `4..8` V 1-bit (L2-MMSE) + word `8` `half2`
//!
//! Scales are passed as raw IEEE-754 binary16 bits and must be finite and
//! strictly positive (`0x0001..0x7C00`).

use crate::k3v2_bitplane::{self, K3V2Error, K3V2Record};
use thiserror::Error;

/// Head dimension of all reference bitplane records.
pub const HEAD_DIM: usize = 128;

/// `K3V2` record size in words (`21`) and bytes (`84`).
pub const K3V2_RECORD_WORDS: usize = k3v2_bitplane::RECORD_WORDS;
pub const K3V2_RECORD_BYTES: usize = k3v2_bitplane::RECORD_BYTES;

/// `K2V2` layout constants: `8` K words + `8` V words + `1` header = `17` words (`68 B`).
pub const K2V2_KEY_WORDS: usize = 8;
pub const K2V2_VALUE_WORDS: usize = 8;
pub const K2V2_RECORD_WORDS: usize = K2V2_KEY_WORDS + K2V2_VALUE_WORDS + 1;
pub const K2V2_RECORD_BYTES: usize = K2V2_RECORD_WORDS * 4;

/// `K1V2-s_cn` layout constants: `4` K words (`16 B`) + `8` V words (`32 B`) + `1` header (`4 B`) = `13` words (`52 B`).
pub const K1V2_KEY_WORDS: usize = 4;
pub const K1V2_VALUE_WORDS: usize = 8;
pub const K1V2_RECORD_WORDS: usize = K1V2_KEY_WORDS + K1V2_VALUE_WORDS + 1;
pub const K1V2_RECORD_BYTES: usize = K1V2_RECORD_WORDS * 4;

/// `K1V1-s_cn` layout constants: `4` K words (`16 B`) + `4` V words (`16 B`) + `1` header (`4 B`) = `9` words (`36 B`).
pub const K1V1_KEY_WORDS: usize = 4;
pub const K1V1_VALUE_WORDS: usize = 4;
pub const K1V1_RECORD_WORDS: usize = K1V1_KEY_WORDS + K1V1_VALUE_WORDS + 1;
pub const K1V1_RECORD_BYTES: usize = K1V1_RECORD_WORDS * 4;

const F16_INFINITY_BITS: u16 = 0x7C00;

/// Supported per-layer heterogeneous KV bitplane formats at `D = 128`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum HeteroBitplaneFormat {
    /// 3-bit keys (lo2+hi1) + 2-bit values + `half2` header (`84 B/kv`).
    K3V2,
    /// 2-bit keys + 2-bit values + `half2` header (`68 B/kv`).
    K2V2,
    /// 1-bit `s_cn` keys + 2-bit L2-MMSE values + `half2` header (`52 B/kv`).
    K1V2Cn,
    /// 1-bit `s_cn` keys + 1-bit L2-MMSE values + `half2` header (`36 B/kv`).
    K1V1Cn,
}

impl HeteroBitplaneFormat {
    /// Exact record size in bytes at `D = 128`.
    pub const fn record_bytes(self) -> usize {
        match self {
            Self::K3V2 => K3V2_RECORD_BYTES,
            Self::K2V2 => K2V2_RECORD_BYTES,
            Self::K1V2Cn => K1V2_RECORD_BYTES,
            Self::K1V1Cn => K1V1_RECORD_BYTES,
        }
    }

    /// Exact record size in little-endian `u32` words at `D = 128`.
    pub const fn record_words(self) -> usize {
        match self {
            Self::K3V2 => K3V2_RECORD_WORDS,
            Self::K2V2 => K2V2_RECORD_WORDS,
            Self::K1V2Cn => K1V2_RECORD_WORDS,
            Self::K1V1Cn => K1V1_RECORD_WORDS,
        }
    }

    /// Key quantization bit-width.
    pub const fn key_bits(self) -> u8 {
        match self {
            Self::K3V2 => 3,
            Self::K2V2 => 2,
            Self::K1V2Cn | Self::K1V1Cn => 1,
        }
    }

    /// Value quantization bit-width.
    pub const fn value_bits(self) -> u8 {
        match self {
            Self::K3V2 | Self::K2V2 | Self::K1V2Cn => 2,
            Self::K1V1Cn => 1,
        }
    }

    /// Canonical format label matching Python `HeteroLayerFormat`.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::K3V2 => "k3v2",
            Self::K2V2 => "k2v2",
            Self::K1V2Cn => "k1v2_cn",
            Self::K1V1Cn => "k1v1_cn",
        }
    }
}

/// Fail-closed heterogeneous bitplane codec and scale errors.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum HeteroBitplaneError {
    #[error("{format} record must be {expected} bytes, got {got}")]
    BadLength {
        format: &'static str,
        expected: usize,
        got: usize,
    },
    #[error("{format} {plane} code at index {index} is out of range (max {max}): {code}")]
    CodeOutOfRange {
        format: &'static str,
        plane: &'static str,
        index: usize,
        code: u8,
        max: u8,
    },
    #[error("{format} {name} FP16 bits 0x{bits:04x} are not a finite positive value")]
    BadScale {
        format: &'static str,
        name: &'static str,
        bits: u16,
    },
    #[error("invalid input: {0}")]
    InvalidInput(&'static str),
    #[error("non-finite, zero, or subnormal scale computation: {0}")]
    NonFiniteOrSubnormal(&'static str),
    #[error("cold KV byte-size calculation overflow")]
    SizeOverflow,
}

impl From<K3V2Error> for HeteroBitplaneError {
    fn from(err: K3V2Error) -> Self {
        match err {
            K3V2Error::BadLength(got) => Self::BadLength {
                format: "k3v2",
                expected: K3V2_RECORD_BYTES,
                got,
            },
            K3V2Error::CodeOutOfRange { plane, index, code } => Self::CodeOutOfRange {
                format: "k3v2",
                plane,
                index,
                code,
                max: if plane == "key" { 7 } else { 3 },
            },
            K3V2Error::BadScale { name, bits } => Self::BadScale {
                format: "k3v2",
                name,
                bits,
            },
        }
    }
}

/// Decoded `K1V2-s_cn` record (`52 B` packed: 1-bit keys, 2-bit values, `half2` scales).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct K1V2Record {
    pub key_codes: [u8; HEAD_DIM],
    pub value_codes: [u8; HEAD_DIM],
    pub key_scale_bits: u16,
    pub value_scale_bits: u16,
}

/// Decoded `K2V2` record (`68 B` packed: 2-bit keys, 2-bit values, `half2` scales).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct K2V2Record {
    pub key_codes: [u8; HEAD_DIM],
    pub value_codes: [u8; HEAD_DIM],
    pub key_scale_bits: u16,
    pub value_scale_bits: u16,
}

/// Decoded `K1V1-s_cn` record (`36 B` packed: 1-bit keys, 1-bit values, `half2` scales).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct K1V1Record {
    pub key_codes: [u8; HEAD_DIM],
    pub value_codes: [u8; HEAD_DIM],
    pub key_scale_bits: u16,
    pub value_scale_bits: u16,
}

/// Unified decoded heterogeneous KV record for any of the four layer formats.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HeteroRecord {
    pub format: HeteroBitplaneFormat,
    pub key_codes: [u8; HEAD_DIM],
    pub value_codes: [u8; HEAD_DIM],
    pub key_scale_bits: u16,
    pub value_scale_bits: u16,
}

fn check_scale(
    format: &'static str,
    name: &'static str,
    bits: u16,
) -> Result<(), HeteroBitplaneError> {
    if bits == 0 || bits >= F16_INFINITY_BITS {
        return Err(HeteroBitplaneError::BadScale { format, name, bits });
    }
    Ok(())
}

fn check_codes(
    format: &'static str,
    plane: &'static str,
    codes: &[u8; HEAD_DIM],
    max: u8,
) -> Result<(), HeteroBitplaneError> {
    match codes.iter().enumerate().find(|(_, &c)| c > max) {
        Some((index, &code)) => Err(HeteroBitplaneError::CodeOutOfRange {
            format,
            plane,
            index,
            code,
            max,
        }),
        None => Ok(()),
    }
}

fn pack_plane(words: &mut [u32], codes: &[u8; HEAD_DIM], width: u32) {
    let per_word = (32 / width) as usize;
    let mask = (1u32 << width) - 1;
    for (i, &code) in codes.iter().enumerate() {
        let field = u32::from(code) & mask;
        words[i / per_word] |= field << ((i % per_word) as u32 * width);
    }
}

fn unpack_plane(words: &[u32], codes: &mut [u8; HEAD_DIM], width: u32) {
    let per_word = (32 / width) as usize;
    let mask = (1u32 << width) - 1;
    for (i, code) in codes.iter_mut().enumerate() {
        let field = (words[i / per_word] >> ((i % per_word) as u32 * width)) & mask;
        *code = field as u8;
    }
}

/// Pack 1-bit key codes, 2-bit value codes, and two FP16 scales into exact 52 bytes (`K1V2-s_cn`).
pub fn pack_k1v2_record(
    record: &K1V2Record,
) -> Result<[u8; K1V2_RECORD_BYTES], HeteroBitplaneError> {
    check_codes("k1v2_cn", "key", &record.key_codes, 1)?;
    check_codes("k1v2_cn", "value", &record.value_codes, 3)?;
    check_scale("k1v2_cn", "key_scale", record.key_scale_bits)?;
    check_scale("k1v2_cn", "value_scale", record.value_scale_bits)?;

    let mut words = [0u32; K1V2_RECORD_WORDS];
    pack_plane(&mut words[..K1V2_KEY_WORDS], &record.key_codes, 1);
    pack_plane(
        &mut words[K1V2_KEY_WORDS..K1V2_KEY_WORDS + K1V2_VALUE_WORDS],
        &record.value_codes,
        2,
    );
    words[K1V2_RECORD_WORDS - 1] =
        u32::from(record.key_scale_bits) | (u32::from(record.value_scale_bits) << 16);

    let mut out = [0u8; K1V2_RECORD_BYTES];
    for (chunk, word) in out.chunks_exact_mut(4).zip(words) {
        chunk.copy_from_slice(&word.to_le_bytes());
    }
    Ok(out)
}

/// Unpack a 52-byte `K1V2-s_cn` record, failing closed on wrong length or invalid scales.
pub fn unpack_k1v2_record(bytes: &[u8]) -> Result<K1V2Record, HeteroBitplaneError> {
    if bytes.len() != K1V2_RECORD_BYTES {
        return Err(HeteroBitplaneError::BadLength {
            format: "k1v2_cn",
            expected: K1V2_RECORD_BYTES,
            got: bytes.len(),
        });
    }
    let mut words = [0u32; K1V2_RECORD_WORDS];
    for (word, chunk) in words.iter_mut().zip(bytes.chunks_exact(4)) {
        *word = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
    }
    let scales = words[K1V2_RECORD_WORDS - 1];
    let key_scale_bits = (scales & 0xFFFF) as u16;
    let value_scale_bits = (scales >> 16) as u16;
    check_scale("k1v2_cn", "key_scale", key_scale_bits)?;
    check_scale("k1v2_cn", "value_scale", value_scale_bits)?;

    let mut key_codes = [0u8; HEAD_DIM];
    let mut value_codes = [0u8; HEAD_DIM];
    unpack_plane(&words[..K1V2_KEY_WORDS], &mut key_codes, 1);
    unpack_plane(
        &words[K1V2_KEY_WORDS..K1V2_KEY_WORDS + K1V2_VALUE_WORDS],
        &mut value_codes,
        2,
    );
    Ok(K1V2Record {
        key_codes,
        value_codes,
        key_scale_bits,
        value_scale_bits,
    })
}

/// Pack 2-bit key codes, 2-bit value codes, and two FP16 scales into exact 68 bytes (`K2V2`).
pub fn pack_k2v2_record(
    record: &K2V2Record,
) -> Result<[u8; K2V2_RECORD_BYTES], HeteroBitplaneError> {
    check_codes("k2v2", "key", &record.key_codes, 3)?;
    check_codes("k2v2", "value", &record.value_codes, 3)?;
    check_scale("k2v2", "key_scale", record.key_scale_bits)?;
    check_scale("k2v2", "value_scale", record.value_scale_bits)?;

    let mut words = [0u32; K2V2_RECORD_WORDS];
    pack_plane(&mut words[..K2V2_KEY_WORDS], &record.key_codes, 2);
    pack_plane(
        &mut words[K2V2_KEY_WORDS..K2V2_KEY_WORDS + K2V2_VALUE_WORDS],
        &record.value_codes,
        2,
    );
    words[K2V2_RECORD_WORDS - 1] =
        u32::from(record.key_scale_bits) | (u32::from(record.value_scale_bits) << 16);

    let mut out = [0u8; K2V2_RECORD_BYTES];
    for (chunk, word) in out.chunks_exact_mut(4).zip(words) {
        chunk.copy_from_slice(&word.to_le_bytes());
    }
    Ok(out)
}

/// Unpack a 68-byte `K2V2` record, failing closed on wrong length or invalid scales.
pub fn unpack_k2v2_record(bytes: &[u8]) -> Result<K2V2Record, HeteroBitplaneError> {
    if bytes.len() != K2V2_RECORD_BYTES {
        return Err(HeteroBitplaneError::BadLength {
            format: "k2v2",
            expected: K2V2_RECORD_BYTES,
            got: bytes.len(),
        });
    }
    let mut words = [0u32; K2V2_RECORD_WORDS];
    for (word, chunk) in words.iter_mut().zip(bytes.chunks_exact(4)) {
        *word = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
    }
    let scales = words[K2V2_RECORD_WORDS - 1];
    let key_scale_bits = (scales & 0xFFFF) as u16;
    let value_scale_bits = (scales >> 16) as u16;
    check_scale("k2v2", "key_scale", key_scale_bits)?;
    check_scale("k2v2", "value_scale", value_scale_bits)?;

    let mut key_codes = [0u8; HEAD_DIM];
    let mut value_codes = [0u8; HEAD_DIM];
    unpack_plane(&words[..K2V2_KEY_WORDS], &mut key_codes, 2);
    unpack_plane(
        &words[K2V2_KEY_WORDS..K2V2_KEY_WORDS + K2V2_VALUE_WORDS],
        &mut value_codes,
        2,
    );
    Ok(K2V2Record {
        key_codes,
        value_codes,
        key_scale_bits,
        value_scale_bits,
    })
}

/// Pack 1-bit key codes, 1-bit value codes, and two FP16 scales into exact 36 bytes (`K1V1-s_cn`).
pub fn pack_k1v1_record(
    record: &K1V1Record,
) -> Result<[u8; K1V1_RECORD_BYTES], HeteroBitplaneError> {
    check_codes("k1v1_cn", "key", &record.key_codes, 1)?;
    check_codes("k1v1_cn", "value", &record.value_codes, 1)?;
    check_scale("k1v1_cn", "key_scale", record.key_scale_bits)?;
    check_scale("k1v1_cn", "value_scale", record.value_scale_bits)?;

    let mut words = [0u32; K1V1_RECORD_WORDS];
    pack_plane(&mut words[..K1V1_KEY_WORDS], &record.key_codes, 1);
    pack_plane(
        &mut words[K1V1_KEY_WORDS..K1V1_KEY_WORDS + K1V1_VALUE_WORDS],
        &record.value_codes,
        1,
    );
    words[K1V1_RECORD_WORDS - 1] =
        u32::from(record.key_scale_bits) | (u32::from(record.value_scale_bits) << 16);

    let mut out = [0u8; K1V1_RECORD_BYTES];
    for (chunk, word) in out.chunks_exact_mut(4).zip(words) {
        chunk.copy_from_slice(&word.to_le_bytes());
    }
    Ok(out)
}

/// Unpack a 36-byte `K1V1-s_cn` record, failing closed on wrong length or invalid scales.
pub fn unpack_k1v1_record(bytes: &[u8]) -> Result<K1V1Record, HeteroBitplaneError> {
    if bytes.len() != K1V1_RECORD_BYTES {
        return Err(HeteroBitplaneError::BadLength {
            format: "k1v1_cn",
            expected: K1V1_RECORD_BYTES,
            got: bytes.len(),
        });
    }
    let mut words = [0u32; K1V1_RECORD_WORDS];
    for (word, chunk) in words.iter_mut().zip(bytes.chunks_exact(4)) {
        *word = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
    }
    let scales = words[K1V1_RECORD_WORDS - 1];
    let key_scale_bits = (scales & 0xFFFF) as u16;
    let value_scale_bits = (scales >> 16) as u16;
    check_scale("k1v1_cn", "key_scale", key_scale_bits)?;
    check_scale("k1v1_cn", "value_scale", value_scale_bits)?;

    let mut key_codes = [0u8; HEAD_DIM];
    let mut value_codes = [0u8; HEAD_DIM];
    unpack_plane(&words[..K1V1_KEY_WORDS], &mut key_codes, 1);
    unpack_plane(
        &words[K1V1_KEY_WORDS..K1V1_KEY_WORDS + K1V1_VALUE_WORDS],
        &mut value_codes,
        1,
    );
    Ok(K1V1Record {
        key_codes,
        value_codes,
        key_scale_bits,
        value_scale_bits,
    })
}

/// Pack any of the four heterogeneous layer formats (`K3V2`, `K2V2`, `K1V2_CN`, `K1V1_CN`).
pub fn pack_hetero_record(record: &HeteroRecord) -> Result<Vec<u8>, HeteroBitplaneError> {
    match record.format {
        HeteroBitplaneFormat::K3V2 => {
            let packed = k3v2_bitplane::pack_record(&K3V2Record {
                key_codes: record.key_codes,
                value_codes: record.value_codes,
                key_scale_bits: record.key_scale_bits,
                value_scale_bits: record.value_scale_bits,
            })?;
            Ok(packed.to_vec())
        }
        HeteroBitplaneFormat::K2V2 => {
            let packed = pack_k2v2_record(&K2V2Record {
                key_codes: record.key_codes,
                value_codes: record.value_codes,
                key_scale_bits: record.key_scale_bits,
                value_scale_bits: record.value_scale_bits,
            })?;
            Ok(packed.to_vec())
        }
        HeteroBitplaneFormat::K1V2Cn => {
            let packed = pack_k1v2_record(&K1V2Record {
                key_codes: record.key_codes,
                value_codes: record.value_codes,
                key_scale_bits: record.key_scale_bits,
                value_scale_bits: record.value_scale_bits,
            })?;
            Ok(packed.to_vec())
        }
        HeteroBitplaneFormat::K1V1Cn => {
            let packed = pack_k1v1_record(&K1V1Record {
                key_codes: record.key_codes,
                value_codes: record.value_codes,
                key_scale_bits: record.key_scale_bits,
                value_scale_bits: record.value_scale_bits,
            })?;
            Ok(packed.to_vec())
        }
    }
}

/// Unpack any of the four heterogeneous layer formats (`K3V2`, `K2V2`, `K1V2_CN`, `K1V1_CN`).
pub fn unpack_hetero_record(
    format: HeteroBitplaneFormat,
    bytes: &[u8],
) -> Result<HeteroRecord, HeteroBitplaneError> {
    match format {
        HeteroBitplaneFormat::K3V2 => {
            let rec = k3v2_bitplane::unpack_record(bytes)?;
            Ok(HeteroRecord {
                format,
                key_codes: rec.key_codes,
                value_codes: rec.value_codes,
                key_scale_bits: rec.key_scale_bits,
                value_scale_bits: rec.value_scale_bits,
            })
        }
        HeteroBitplaneFormat::K2V2 => {
            let rec = unpack_k2v2_record(bytes)?;
            Ok(HeteroRecord {
                format,
                key_codes: rec.key_codes,
                value_codes: rec.value_codes,
                key_scale_bits: rec.key_scale_bits,
                value_scale_bits: rec.value_scale_bits,
            })
        }
        HeteroBitplaneFormat::K1V2Cn => {
            let rec = unpack_k1v2_record(bytes)?;
            Ok(HeteroRecord {
                format,
                key_codes: rec.key_codes,
                value_codes: rec.value_codes,
                key_scale_bits: rec.key_scale_bits,
                value_scale_bits: rec.value_scale_bits,
            })
        }
        HeteroBitplaneFormat::K1V1Cn => {
            let rec = unpack_k1v1_record(bytes)?;
            Ok(HeteroRecord {
                format,
                key_codes: rec.key_codes,
                value_codes: rec.value_codes,
                key_scale_bits: rec.key_scale_bits,
                value_scale_bits: rec.value_scale_bits,
            })
        }
    }
}

/// Overflow-safe, zero-division damped single-L2-norm 1-bit key scale `s_cn`:
/// `s_cn = gamma * sqrt(pi / 2) * ||k_mc||_2 / sqrt(D)`.
///
/// Matches Python `analyzers.hetero_allocator.scale_k1_cn`. Fails closed on
/// empty slices, non-finite inputs, `gamma` outside `(0, 1]`, zero vectors,
/// overflow, or binary64 subnormal results.
pub fn scale_k1_cn_f64(k_mc: &[f64], gamma: f64) -> Result<f64, HeteroBitplaneError> {
    if k_mc.is_empty() {
        return Err(HeteroBitplaneError::InvalidInput("k_mc must be non-empty"));
    }
    if !gamma.is_finite() || !(f64::MIN_POSITIVE..=1.0).contains(&gamma) {
        return Err(HeteroBitplaneError::InvalidInput(
            "gamma must be finite normal in (0, 1]",
        ));
    }

    let mut max_abs = 0.0_f64;
    for &x in k_mc {
        if !x.is_finite() {
            return Err(HeteroBitplaneError::InvalidInput(
                "k_mc contains non-finite element",
            ));
        }
        let ax = x.abs();
        if ax > max_abs {
            max_abs = ax;
        }
    }
    if max_abs == 0.0 {
        return Err(HeteroBitplaneError::NonFiniteOrSubnormal(
            "k_mc is all-zero",
        ));
    }

    // Scaled Euclidean norm prevents intermediate x*x overflow/underflow.
    let mut sum_sq = 0.0_f64;
    for &x in k_mc {
        let r = x / max_abs;
        sum_sq += r * r;
    }
    let norm_factor = sum_sq.sqrt();
    let sqrt_half_pi = std::f64::consts::FRAC_PI_2.sqrt();
    let factor = gamma * sqrt_half_pi;

    let dim = k_mc.len();
    let scale = if dim >= 2 {
        // Group (norm_factor / sqrt(D)) <= 1.0 before multiplying by max_abs
        // so near-f64::MAX inputs stay finite without intermediate overflow.
        let scaled_norm = max_abs * (norm_factor / (dim as f64).sqrt());
        scaled_norm * factor
    } else {
        (max_abs * norm_factor) * factor
    };
    if !scale.is_finite() || scale < f64::MIN_POSITIVE {
        return Err(HeteroBitplaneError::NonFiniteOrSubnormal(
            "s_cn overflowed or underflowed binary64",
        ));
    }
    Ok(scale)
}

/// Compute exact overflow-checked heterogeneous cold KV byte count at `D = 128`:
/// `sum_l(record_bytes(layer_formats[l])) * num_kv_heads * seq_len`.
pub fn hetero_cold_kv_bytes(
    layer_formats: &[HeteroBitplaneFormat],
    num_kv_heads: u64,
    seq_len: u64,
) -> Result<u64, HeteroBitplaneError> {
    if layer_formats.is_empty() || num_kv_heads == 0 || seq_len == 0 {
        return Err(HeteroBitplaneError::InvalidInput(
            "layer_formats, num_kv_heads, and seq_len must be non-zero",
        ));
    }
    let mut per_head_sum = 0u64;
    for &fmt in layer_formats {
        per_head_sum = per_head_sum
            .checked_add(fmt.record_bytes() as u64)
            .ok_or(HeteroBitplaneError::SizeOverflow)?;
    }
    per_head_sum
        .checked_mul(num_kv_heads)
        .and_then(|v| v.checked_mul(seq_len))
        .ok_or(HeteroBitplaneError::SizeOverflow)
}
