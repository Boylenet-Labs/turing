// SPDX-License-Identifier: Apache-2.0
//! Bit-exact `K3V2` per-(layer, head, token) record at `head_dim = 128`,
//! byte-identical to the Python reference codec
//! (`analyzers/sm75_unbiased_kv_codec.py`).
//!
//! Record layout (21 little-endian `u32` words, 84 bytes):
//! - words `0..8`:   key code low 2 bits, 16 elements per word
//! - words `8..12`:  key code high bit, 32 elements per word
//! - words `12..20`: value code (2 bits), 16 elements per word
//! - word `20`:      `key_scale_f16 | (value_scale_f16 << 16)`
//!
//! Scales are passed as raw IEEE-754 binary16 bits and must be finite and
//! strictly positive.

use thiserror::Error;

/// Head dimension of the reference record.
pub const HEAD_DIM: usize = 128;
/// Words holding the key planes (`8` low-2 + `4` high-1).
pub const KEY_WORDS: usize = 12;
/// Words holding the value plane.
pub const VALUE_WORDS: usize = 8;
/// Total record words including the packed scale word.
pub const RECORD_WORDS: usize = KEY_WORDS + VALUE_WORDS + 1;
/// Exact record size in bytes.
pub const RECORD_BYTES: usize = RECORD_WORDS * 4;

const LOW_WORDS: usize = 8;
const F16_INFINITY_BITS: u16 = 0x7C00;

/// Fail-closed `K3V2` record errors.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum K3V2Error {
    #[error("K3V2 record must be {RECORD_BYTES} bytes, got {0}")]
    BadLength(usize),
    #[error("{plane} code at index {index} is out of range: {code}")]
    CodeOutOfRange {
        plane: &'static str,
        index: usize,
        code: u8,
    },
    #[error("{name} FP16 bits 0x{bits:04x} are not a finite positive value")]
    BadScale { name: &'static str, bits: u16 },
}

/// Decoded `K3V2` record.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct K3V2Record {
    pub key_codes: [u8; HEAD_DIM],
    pub value_codes: [u8; HEAD_DIM],
    pub key_scale_bits: u16,
    pub value_scale_bits: u16,
}

fn check_scale(name: &'static str, bits: u16) -> Result<(), K3V2Error> {
    // Positive finite binary16 values are exactly 0x0001..0x7C00 (exclusive).
    if bits == 0 || bits >= F16_INFINITY_BITS {
        return Err(K3V2Error::BadScale { name, bits });
    }
    Ok(())
}

fn check_codes(plane: &'static str, codes: &[u8; HEAD_DIM], max: u8) -> Result<(), K3V2Error> {
    match codes.iter().enumerate().find(|(_, &c)| c > max) {
        Some((index, &code)) => Err(K3V2Error::CodeOutOfRange { plane, index, code }),
        None => Ok(()),
    }
}

/// OR `width`-bit fields taken from `codes >> shift` into `words`.
fn pack_plane(words: &mut [u32], codes: &[u8; HEAD_DIM], shift: u32, width: u32) {
    let per_word = (32 / width) as usize;
    let mask = (1u32 << width) - 1;
    for (i, &code) in codes.iter().enumerate() {
        let field = (u32::from(code) >> shift) & mask;
        words[i / per_word] |= field << ((i % per_word) as u32 * width);
    }
}

/// Inverse of [`pack_plane`], ORing each field back at bit `shift`.
fn unpack_plane(words: &[u32], codes: &mut [u8; HEAD_DIM], shift: u32, width: u32) {
    let per_word = (32 / width) as usize;
    let mask = (1u32 << width) - 1;
    for (i, code) in codes.iter_mut().enumerate() {
        let field = (words[i / per_word] >> ((i % per_word) as u32 * width)) & mask;
        *code |= (field as u8) << shift;
    }
}

/// Pack 3-bit key codes, 2-bit value codes, and two FP16 scales into 84 bytes.
pub fn pack_record(record: &K3V2Record) -> Result<[u8; RECORD_BYTES], K3V2Error> {
    check_codes("key", &record.key_codes, 7)?;
    check_codes("value", &record.value_codes, 3)?;
    check_scale("key_scale", record.key_scale_bits)?;
    check_scale("value_scale", record.value_scale_bits)?;

    let mut words = [0u32; RECORD_WORDS];
    pack_plane(&mut words[..LOW_WORDS], &record.key_codes, 0, 2);
    pack_plane(&mut words[LOW_WORDS..KEY_WORDS], &record.key_codes, 2, 1);
    pack_plane(
        &mut words[KEY_WORDS..KEY_WORDS + VALUE_WORDS],
        &record.value_codes,
        0,
        2,
    );
    words[RECORD_WORDS - 1] =
        u32::from(record.key_scale_bits) | (u32::from(record.value_scale_bits) << 16);

    let mut out = [0u8; RECORD_BYTES];
    for (chunk, word) in out.chunks_exact_mut(4).zip(words) {
        chunk.copy_from_slice(&word.to_le_bytes());
    }
    Ok(out)
}

/// Decode an 84-byte record, rejecting wrong lengths and invalid scales.
pub fn unpack_record(bytes: &[u8]) -> Result<K3V2Record, K3V2Error> {
    if bytes.len() != RECORD_BYTES {
        return Err(K3V2Error::BadLength(bytes.len()));
    }
    let mut words = [0u32; RECORD_WORDS];
    for (word, chunk) in words.iter_mut().zip(bytes.chunks_exact(4)) {
        *word = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
    }
    let scales = words[RECORD_WORDS - 1];
    let key_scale_bits = (scales & 0xFFFF) as u16;
    let value_scale_bits = (scales >> 16) as u16;
    check_scale("key_scale", key_scale_bits)?;
    check_scale("value_scale", value_scale_bits)?;

    let mut key_codes = [0u8; HEAD_DIM];
    let mut value_codes = [0u8; HEAD_DIM];
    unpack_plane(&words[..LOW_WORDS], &mut key_codes, 0, 2);
    unpack_plane(&words[LOW_WORDS..KEY_WORDS], &mut key_codes, 2, 1);
    unpack_plane(
        &words[KEY_WORDS..KEY_WORDS + VALUE_WORDS],
        &mut value_codes,
        0,
        2,
    );
    Ok(K3V2Record {
        key_codes,
        value_codes,
        key_scale_bits,
        value_scale_bits,
    })
}
