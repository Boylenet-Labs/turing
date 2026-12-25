// SPDX-License-Identifier: Apache-2.0

use mag_roce_kv::k3v2_bitplane::{
    pack_record, unpack_record, K3V2Error, K3V2Record, HEAD_DIM, RECORD_BYTES,
};
use mag_roce_kv::kv_snapshot_codec::{
    decode_view, generate_synthetic_snapshot, CodecError, KvEncoding, KvShape, ModelProfile,
};

/// Same vector as the Python reference test: `k = (7i + 3) & 7`,
/// `v = (11i + 5) & 3`, scales 0.375 (0x3600) and 1.625 (0x3e80).
const GOLDEN_HEX: &str = "1b1b1b1b1b1b1b1b1b1b1b1b1b1b1b1b1b1b1b1b1b1b1b1b1b1b1b1b1b1b1b1bf0f0f0f0f0f0f0f0f0f0f0f0f0f0f0f0b1b1b1b1b1b1b1b1b1b1b1b1b1b1b1b1b1b1b1b1b1b1b1b1b1b1b1b1b1b1b1b10036803e";

fn golden_record() -> K3V2Record {
    let mut key_codes = [0u8; HEAD_DIM];
    let mut value_codes = [0u8; HEAD_DIM];
    for i in 0..HEAD_DIM {
        key_codes[i] = ((i * 7 + 3) & 7) as u8;
        value_codes[i] = ((i * 11 + 5) & 3) as u8;
    }
    K3V2Record {
        key_codes,
        value_codes,
        key_scale_bits: 0x3600,
        value_scale_bits: 0x3e80,
    }
}

#[test]
fn record_matches_python_golden_vector_and_roundtrips() {
    let packed = pack_record(&golden_record()).expect("pack");
    let hex: String = packed.iter().map(|b| format!("{b:02x}")).collect();
    assert_eq!(packed.len(), 84);
    assert_eq!(hex, GOLDEN_HEX);
    assert_eq!(unpack_record(&packed), Ok(golden_record()));
}

#[test]
fn record_fails_closed_on_bad_codes_scales_and_lengths() {
    let mut bad = golden_record();
    bad.key_codes[5] = 8;
    assert!(matches!(
        pack_record(&bad),
        Err(K3V2Error::CodeOutOfRange {
            plane: "key",
            index: 5,
            code: 8
        })
    ));
    let mut bad = golden_record();
    bad.value_codes[127] = 4;
    assert!(matches!(
        pack_record(&bad),
        Err(K3V2Error::CodeOutOfRange {
            plane: "value",
            index: 127,
            code: 4
        })
    ));
    // Zero, +inf, NaN, and negative FP16 bit patterns.
    for bits in [0x0000u16, 0x7c00, 0x7e00, 0xbc00] {
        let mut bad = golden_record();
        bad.key_scale_bits = bits;
        assert!(matches!(pack_record(&bad), Err(K3V2Error::BadScale { .. })));
        let mut raw = pack_record(&golden_record()).expect("pack");
        raw[82..84].copy_from_slice(&bits.to_le_bytes());
        assert!(matches!(
            unpack_record(&raw),
            Err(K3V2Error::BadScale { .. })
        ));
    }
    for len in [0, RECORD_BYTES - 1, RECORD_BYTES + 1] {
        assert_eq!(
            unpack_record(&vec![0u8; len]),
            Err(K3V2Error::BadLength(len))
        );
    }
}

#[test]
fn snapshot_slabs_are_84_bytes_per_vector_and_roundtrip() {
    let shape = ModelProfile::Llama3_8B.shape(16);
    let vecs = 32 * 8 * 16u64;
    let (k, v, m) = shape.slab_sizes(KvEncoding::RotatedK3V2).expect("sizes");
    assert_eq!((k, v, m), (vecs * 48, vecs * 32, vecs * 4));
    assert_eq!(k + v + m, vecs * RECORD_BYTES as u64);

    let frame = generate_synthetic_snapshot(
        shape,
        KvEncoding::RotatedK3V2,
        ModelProfile::Llama3_8B.model_hash(),
        3,
    )
    .expect("frame");
    let view = decode_view(&frame).expect("decode");
    assert_eq!(view.header().encoding, KvEncoding::RotatedK3V2);
    assert_eq!(view.header().group_size, 128);
    assert_eq!(view.key_slab().len() as u64, k);
}

#[test]
fn encoding_id_name_and_head_dim_rules() {
    assert_eq!(
        KvEncoding::from_u32(3).expect("id"),
        KvEncoding::RotatedK3V2
    );
    assert!(matches!(
        KvEncoding::from_u32(4),
        Err(CodecError::UnknownEncoding(4))
    ));
    assert_eq!(
        "k3v2".parse::<KvEncoding>().expect("name"),
        KvEncoding::RotatedK3V2
    );
    assert_eq!(KvEncoding::RotatedK3V2.key_bits(), 3);
    assert_eq!(KvEncoding::RotatedK3V2.value_bits(), 2);
    let odd = KvShape {
        num_layers: 1,
        num_kv_heads: 1,
        head_dim: 80,
        seq_len: 1,
    };
    assert!(matches!(
        odd.validate(KvEncoding::RotatedK3V2),
        Err(CodecError::InvalidShape(_))
    ));
}
