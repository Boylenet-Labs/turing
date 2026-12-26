// SPDX-License-Identifier: Apache-2.0

use mag_roce_kv::hetero_bitplane::{
    hetero_cold_kv_bytes, pack_hetero_record, pack_k1v1_record, pack_k1v2_record, pack_k2v2_record,
    scale_k1_cn_f64, unpack_hetero_record, unpack_k1v1_record, unpack_k1v2_record,
    unpack_k2v2_record, HeteroBitplaneError, HeteroBitplaneFormat, HeteroRecord, K1V1Record,
    K1V2Record, K2V2Record, HEAD_DIM, K1V1_RECORD_BYTES, K1V2_RECORD_BYTES, K2V2_RECORD_BYTES,
    K3V2_RECORD_BYTES,
};

/// SplitMix64 golden hex vectors matching Python `pack_kv_bytes` across all four
/// heterogeneous formats (`K3V2` 84 B, `K2V2` 68 B, `K1V2_CN` 52 B, `K1V1_CN` 36 B)
/// with scales `0.375` (`0x3600`) and `1.625` (`0x3e80`).
const GOLDEN_K3V2_HEX: &str = "105e98f04eed145ebca0db10be7a6919a1fba350d64b5e21a07899e39e42695dd679b70339743542b0ff0efa198aae1b43508346ad7e3d444b1d7e29d67c079319a2c9a207705b4f3fbf381add8d8ddc0036803e";
const GOLDEN_K2V2_HEX: &str = "105e98f04eed145ebca0db10be7a6919a1fba350d64b5e21a07899e39e42695d43508346ad7e3d444b1d7e29d67c079319a2c9a207705b4f3fbf381add8d8ddc0036803e";
const GOLDEN_K1V2_CN_HEX: &str = "e4c4bae6064dc659d1c19e1ec09586f943508346ad7e3d444b1d7e29d67c079319a2c9a207705b4f3fbf381add8d8ddc0036803e";
const GOLDEN_K1V1_CN_HEX: &str =
    "e4c4bae6064dc659d1c19e1ec09586f9c9a1e3a7791eee530509c3bd77443fe30036803e";

fn sm64(seed: u64) -> u64 {
    let mut z = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn gen_codes(seed_base: u64, mask: u8) -> [u8; HEAD_DIM] {
    let mut out = [0u8; HEAD_DIM];
    for (i, slot) in out.iter_mut().enumerate() {
        *slot = (sm64(seed_base + i as u64) as u8) & mask;
    }
    out
}

fn to_hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

#[test]
fn all_four_formats_match_python_splitmix64_golden_vectors() {
    let cases = [
        (
            HeteroBitplaneFormat::K3V2,
            7u8,
            3u8,
            K3V2_RECORD_BYTES,
            GOLDEN_K3V2_HEX,
        ),
        (
            HeteroBitplaneFormat::K2V2,
            3u8,
            3u8,
            K2V2_RECORD_BYTES,
            GOLDEN_K2V2_HEX,
        ),
        (
            HeteroBitplaneFormat::K1V2Cn,
            1u8,
            3u8,
            K1V2_RECORD_BYTES,
            GOLDEN_K1V2_CN_HEX,
        ),
        (
            HeteroBitplaneFormat::K1V1Cn,
            1u8,
            1u8,
            K1V1_RECORD_BYTES,
            GOLDEN_K1V1_CN_HEX,
        ),
    ];

    for (fmt, kmask, vmask, expected_len, expected_hex) in cases {
        let rec = HeteroRecord {
            format: fmt,
            key_codes: gen_codes(1000, kmask),
            value_codes: gen_codes(2000, vmask),
            key_scale_bits: 0x3600,
            value_scale_bits: 0x3e80,
        };
        assert_eq!(fmt.record_bytes(), expected_len);
        assert_eq!(fmt.record_words() * 4, expected_len);
        let packed = pack_hetero_record(&rec).expect("pack");
        assert_eq!(packed.len(), expected_len);
        assert_eq!(
            to_hex(&packed),
            expected_hex,
            "hex mismatch for {}",
            fmt.as_str()
        );
        assert_eq!(unpack_hetero_record(fmt, &packed), Ok(rec));
    }
}

#[test]
fn direct_k1v2_k2v2_k1v1_packers_roundtrip_boundary_patterns() {
    let k1 = gen_codes(1000, 1);
    let k2 = gen_codes(1000, 3);
    let v2 = gen_codes(2000, 3);
    let v1 = gen_codes(2000, 1);

    let r_k1v2 = K1V2Record {
        key_codes: k1,
        value_codes: v2,
        key_scale_bits: 0x3600,
        value_scale_bits: 0x3e80,
    };
    let p_k1v2 = pack_k1v2_record(&r_k1v2).expect("pack k1v2");
    assert_eq!(p_k1v2.len(), 52);
    assert_eq!(to_hex(&p_k1v2), GOLDEN_K1V2_CN_HEX);
    assert_eq!(unpack_k1v2_record(&p_k1v2), Ok(r_k1v2));

    let r_k2v2 = K2V2Record {
        key_codes: k2,
        value_codes: v2,
        key_scale_bits: 0x3600,
        value_scale_bits: 0x3e80,
    };
    let p_k2v2 = pack_k2v2_record(&r_k2v2).expect("pack k2v2");
    assert_eq!(p_k2v2.len(), 68);
    assert_eq!(to_hex(&p_k2v2), GOLDEN_K2V2_HEX);
    assert_eq!(unpack_k2v2_record(&p_k2v2), Ok(r_k2v2));

    let r_k1v1 = K1V1Record {
        key_codes: k1,
        value_codes: v1,
        key_scale_bits: 0x3600,
        value_scale_bits: 0x3e80,
    };
    let p_k1v1 = pack_k1v1_record(&r_k1v1).expect("pack k1v1");
    assert_eq!(p_k1v1.len(), 36);
    assert_eq!(to_hex(&p_k1v1), GOLDEN_K1V1_CN_HEX);
    assert_eq!(unpack_k1v1_record(&p_k1v1), Ok(r_k1v1));

    // All-zeros and all-max patterns for K1V2_CN
    for (k_val, v_val) in [(0u8, 0u8), (1u8, 3u8)] {
        let edge = K1V2Record {
            key_codes: [k_val; HEAD_DIM],
            value_codes: [v_val; HEAD_DIM],
            key_scale_bits: 0x0001,   // smallest positive FP16 subnormal
            value_scale_bits: 0x7BFF, // largest finite FP16 (65504)
        };
        let bytes = pack_k1v2_record(&edge).expect("edge pack");
        assert_eq!(unpack_k1v2_record(&bytes), Ok(edge));
    }
}

#[test]
fn hetero_bitplanes_fail_closed_on_bad_codes_scales_and_lengths() {
    let mut bad_k1v2 = K1V2Record {
        key_codes: [0; HEAD_DIM],
        value_codes: [0; HEAD_DIM],
        key_scale_bits: 0x3c00,
        value_scale_bits: 0x3c00,
    };
    bad_k1v2.key_codes[17] = 2;
    assert!(matches!(
        pack_k1v2_record(&bad_k1v2),
        Err(HeteroBitplaneError::CodeOutOfRange {
            format: "k1v2_cn",
            plane: "key",
            index: 17,
            code: 2,
            max: 1
        })
    ));
    bad_k1v2.key_codes[17] = 1;
    bad_k1v2.value_codes[127] = 4;
    assert!(matches!(
        pack_k1v2_record(&bad_k1v2),
        Err(HeteroBitplaneError::CodeOutOfRange {
            format: "k1v2_cn",
            plane: "value",
            index: 127,
            code: 4,
            max: 3
        })
    ));

    let mut bad_k2v2 = K2V2Record {
        key_codes: [0; HEAD_DIM],
        value_codes: [0; HEAD_DIM],
        key_scale_bits: 0x3c00,
        value_scale_bits: 0x3c00,
    };
    bad_k2v2.key_codes[0] = 4;
    assert!(matches!(
        pack_k2v2_record(&bad_k2v2),
        Err(HeteroBitplaneError::CodeOutOfRange {
            format: "k2v2",
            plane: "key",
            index: 0,
            code: 4,
            max: 3
        })
    ));

    let mut bad_k1v1 = K1V1Record {
        key_codes: [0; HEAD_DIM],
        value_codes: [0; HEAD_DIM],
        key_scale_bits: 0x3c00,
        value_scale_bits: 0x3c00,
    };
    bad_k1v1.value_codes[63] = 2;
    assert!(matches!(
        pack_k1v1_record(&bad_k1v1),
        Err(HeteroBitplaneError::CodeOutOfRange {
            format: "k1v1_cn",
            plane: "value",
            index: 63,
            code: 2,
            max: 1
        })
    ));

    // Zero, +inf, NaN, and negative FP16 scale patterns fail closed across pack & unpack.
    for bits in [0x0000u16, 0x7c00, 0x7e00, 0xbc00] {
        let mut r = K1V2Record {
            key_codes: [1; HEAD_DIM],
            value_codes: [2; HEAD_DIM],
            key_scale_bits: bits,
            value_scale_bits: 0x3c00,
        };
        assert!(matches!(
            pack_k1v2_record(&r),
            Err(HeteroBitplaneError::BadScale { .. })
        ));
        r.key_scale_bits = 0x3c00;
        let mut raw = pack_k1v2_record(&r).expect("valid pack");
        raw[50..52].copy_from_slice(&bits.to_le_bytes());
        assert!(matches!(
            unpack_k1v2_record(&raw),
            Err(HeteroBitplaneError::BadScale { .. })
        ));
    }

    // Wrong buffer lengths rejected across all four formats.
    for fmt in [
        HeteroBitplaneFormat::K3V2,
        HeteroBitplaneFormat::K2V2,
        HeteroBitplaneFormat::K1V2Cn,
        HeteroBitplaneFormat::K1V1Cn,
    ] {
        let expected = fmt.record_bytes();
        for bad_len in [0, expected - 1, expected + 1] {
            assert_eq!(
                unpack_hetero_record(fmt, &vec![0u8; bad_len]),
                Err(HeteroBitplaneError::BadLength {
                    format: fmt.as_str(),
                    expected,
                    got: bad_len
                })
            );
        }
    }
}

#[test]
fn scale_k1_cn_f64_is_overflow_safe_and_fails_closed() {
    // Exact identity: s_cn = gamma * sqrt(pi/2) * ||k_mc||_2 / sqrt(D)
    let mut unit_128 = [0.0_f64; HEAD_DIM];
    for (i, slot) in unit_128.iter_mut().enumerate() {
        *slot = if i % 2 == 0 { 1.0 } else { -1.0 };
    }
    let s1 = scale_k1_cn_f64(&unit_128, 1.0).expect("s1");
    let expected = std::f64::consts::FRAC_PI_2.sqrt();
    assert!((s1 - expected).abs() < 1e-14);

    let s_damped = scale_k1_cn_f64(&unit_128, 0.75).expect("damped");
    assert!((s_damped - 0.75 * expected).abs() < 1e-14);

    // Overflow-safe near f64::MAX (zero x*x squaring overflow)
    let mut near_max = [0.0_f64; HEAD_DIM];
    near_max[0] = 1.5e308;
    near_max[1] = -0.5e308;
    let s_huge = scale_k1_cn_f64(&near_max, 1.0).expect("overflow-safe");
    assert!(s_huge.is_finite() && s_huge > 0.0);

    // Exact IEEE-754 binary64 bit-parity with Python scale_k1_cn on near-DBL_MAX
    // and borderline subnormal-to-normal boundary vectors.
    let s_1e308 = scale_k1_cn_f64(&[1.0e308; HEAD_DIM], 1.0).expect("1e308*128 g=1");
    assert_eq!(s_1e308.to_bits(), 0x7fe6_4f4a_9bcf_db1e);

    let s_1p7e308 = scale_k1_cn_f64(&[1.7e308; HEAD_DIM], 0.5).expect("1.7e308*128 g=0.5");
    assert_eq!(s_1p7e308.to_bits(), 0x7fe2_f699_0470_ad73);

    let s_sub_to_norm = scale_k1_cn_f64(&[1.8e-308], 1.0).expect("1.8e-308 1D g=1");
    assert!(s_sub_to_norm >= f64::MIN_POSITIVE);
    assert_eq!(s_sub_to_norm.to_bits(), 0x0010_38dd_cc99_60a0);

    // Fail-closed controls (including final overflow and final subnormal result)
    assert!(scale_k1_cn_f64(&[], 1.0).is_err());
    assert!(scale_k1_cn_f64(&[0.0; HEAD_DIM], 1.0).is_err());
    assert!(scale_k1_cn_f64(&[f64::NAN, 1.0], 1.0).is_err());
    assert!(scale_k1_cn_f64(&[f64::INFINITY, 1.0], 1.0).is_err());
    assert!(scale_k1_cn_f64(&[1.797e308; HEAD_DIM], 1.0).is_err());
    assert!(scale_k1_cn_f64(&[1.7e308], 1.0).is_err());
    assert!(scale_k1_cn_f64(&[1.5e-308], 1.0).is_err());
    assert!(scale_k1_cn_f64(&[1.0, 2.0], 0.0).is_err());
    assert!(scale_k1_cn_f64(&[1.0, 2.0], 1.01).is_err());
    assert!(scale_k1_cn_f64(&[1.0, 2.0], f64::NAN).is_err());
    assert!(scale_k1_cn_f64(&[f64::from_bits(1); HEAD_DIM], 1.0).is_err());
}

#[test]
fn hetero_cold_kv_bytes_exact_768k_48b_and_52b_residency() {
    // 48 B/kv = 8 layers K3V2 (84 B) + 24 layers K1V1_CN (36 B) on Llama-3-8B @ 768K
    let mut sched_48 = vec![HeteroBitplaneFormat::K3V2; 8];
    sched_48.extend(std::iter::repeat_n(HeteroBitplaneFormat::K1V1Cn, 24));
    let bytes_48_768k = hetero_cold_kv_bytes(&sched_48, 8, 786_432).expect("48B @ 768K");
    assert_eq!(bytes_48_768k, 9 * 1024 * 1024 * 1024); // Exact 9.000 GiB

    // 52 B/kv = 32 layers K1V2_CN (52 B) on Llama-3-8B @ 768K
    let sched_52 = vec![HeteroBitplaneFormat::K1V2Cn; 32];
    let bytes_52_768k = hetero_cold_kv_bytes(&sched_52, 8, 786_432).expect("52B @ 768K");
    assert_eq!(bytes_52_768k, 9_984 * 1024 * 1024); // Exact 9.750 GiB (9,984 MiB)

    // Fail closed on empty / zero / overflow
    assert!(hetero_cold_kv_bytes(&[], 8, 1).is_err());
    assert!(hetero_cold_kv_bytes(&sched_52, 0, 1).is_err());
    assert!(matches!(
        hetero_cold_kv_bytes(&sched_52, u64::MAX, 2),
        Err(HeteroBitplaneError::SizeOverflow)
    ));
}
