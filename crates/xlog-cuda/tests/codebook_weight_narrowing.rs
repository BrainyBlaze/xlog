use sha2::{Digest, Sha256};
use xlog_cuda::{validate_action_codebook_frame, SemanticActionCatalogue, SemanticPolicyLayout};

const HEADER_WORDS: usize = 74;
const HEADER_VERSION: u64 = 2;
const FRAME_MAGIC: u64 = 0x584c4f474d4f444c;
const FRAME_VERSION: u64 = 6;
const FRAME_MEMBER_WORDS: usize = 33;
const UNIT_COEFF_CODE: u64 = 32_769;
const ROW_WIDTHS: [usize; 4] = [10, 6, 3, 18];

fn template_count(table: usize, extents: &[u64; 5]) -> u64 {
    match table {
        0 => extents[0] + extents[1],
        1 => extents[2] + extents[3],
        2 => 0,
        3 => extents[4],
        _ => unreachable!(),
    }
}

fn template_row(table: usize, mut ordinal: u64, extents: &[u64; 5]) -> [u64; 18] {
    let mut row = [0; 18];
    match table {
        0 => {
            if ordinal < extents[0] {
                row[1] = u64::MAX - 1;
            } else {
                ordinal -= extents[0];
                row[1] = u64::MAX - 2;
            }
            row[0] = ordinal;
        }
        1 => {
            if ordinal < extents[2] {
                row[3] = 3;
            } else {
                ordinal -= extents[2];
                row[3] = 4;
            }
            row[4] = ordinal;
        }
        3 => {
            row[0] = u64::MAX;
            row[1] = ordinal;
        }
        _ => unreachable!(),
    }
    row
}

fn coeff_code(ordinal: u64, count: u64) -> u64 {
    if count == 2 {
        if ordinal == 0 {
            1
        } else {
            UNIT_COEFF_CODE
        }
    } else {
        ordinal + 1
    }
}

fn identity_words(bytes: [u8; 32]) -> [u64; 4] {
    std::array::from_fn(|i| u64::from_le_bytes(bytes[i * 8..i * 8 + 8].try_into().unwrap()))
}

fn build_single_context_recipe(
    member_tag: u64,
    has_program: bool,
    local_coeff_count: u64,
    extents: [u64; 5],
    predicate_count: u64,
) -> Vec<u64> {
    let mut words = vec![0u64; HEADER_WORDS];
    // Table 0: 1 NULL + 1 ordinary + templates + predicates
    words[0] = words.len() as u64;
    let t0_templates = template_count(0, &extents);
    let t0_count = 1 + 1 + t0_templates + if has_program { predicate_count } else { 0 };
    words[1] = t0_count;
    words.extend([0; 10]); // NULL
    words.extend([member_tag, 1, 0, 0, 0, 0, 0, 0, 0, 0]); // ordinary target
    words[52] = 2;
    for ord in 0..t0_templates {
        words.extend_from_slice(&template_row(0, ord, &extents)[..10]);
    }
    words[53] = 2 + t0_templates;
    if has_program {
        for p in 0..predicate_count {
            words.extend([p, u64::MAX, 2, 0, 0, 0, 0, 0, 0, 0]);
        }
    }

    // Table 1: 1 NULL + 1 ordinary + templates + RulePredicate + 4 RuleVariable + RuleCoefficient
    words[2] = words.len() as u64;
    let t1_templates = template_count(1, &extents);
    let t1_rule_rows = if has_program { predicate_count + 4 } else { 0 };
    let coeff_begin = 1 + 1 + t1_templates + t1_rule_rows;
    let t1_count = coeff_begin + local_coeff_count;
    words[3] = t1_count;
    words.extend([0; 6]); // NULL
    words.extend([0, 8, 1, member_tag + 1, 0, 0]); // ordinary statement operand (payload offset 0, len 8, ty=1)
    words[54] = 2;
    for ord in 0..t1_templates {
        words.extend_from_slice(&template_row(1, ord, &extents)[..6]);
    }
    words[55] = 2 + t1_templates;
    if has_program {
        for p in 0..predicate_count {
            words.extend([0, 0, 0, 1, p, 2]);
        }
        for v in 0..4u64 {
            words.extend([0, 0, 0, 2, v, 0]);
        }
        for ord in 0..local_coeff_count {
            words.extend([0, 0, 0, 5, coeff_code(ord, local_coeff_count), 0]);
        }
    }

    // Table 2: 1 NULL
    words[4] = words.len() as u64;
    words[5] = 1;
    words.extend([0; 3]);
    words[56] = 1;
    words[57] = 1;

    // Table 3: 1 NULL + leaf templates
    words[6] = words.len() as u64;
    let t3_templates = template_count(3, &extents);
    words[7] = 1 + t3_templates;
    words.extend([0; 18]);
    words[58] = 1;
    for ord in 0..t3_templates {
        words.extend_from_slice(&template_row(3, ord, &extents)[..18]);
    }
    words[59] = 1 + t3_templates;

    words[60..65].copy_from_slice(&extents);
    words[65..70].copy_from_slice(&extents);
    words[70] = HEADER_VERSION;
    words[71] = coeff_begin;
    words[72] = local_coeff_count;
    words[73] = 0;

    // 8-byte payload for the single ordinary operand
    words[8] = (words.len() * 8) as u64;
    words[9] = 8;
    words.push(0x1122_3344_5566_7788u64 ^ member_tag);

    for (range, count_idx) in [1usize, 3, 5, 7].into_iter().enumerate() {
        words[29 + 2 * range] = 1;
        words[30 + 2 * range] = if range == 1 {
            words[71]
        } else {
            words[count_idx]
        };
    }
    words[38] = u64::from(has_program);
    words[39] = u64::from(has_program);
    words
}

fn project_catalogue(members: &[Vec<u64>], selected: usize) -> Vec<u64> {
    let mut max_extents = [0u64; 5];
    let mut shared_coeff_count = 0u64;
    for m in members {
        for role in 0..5 {
            max_extents[role] = max_extents[role].max(m[60 + role]);
        }
        shared_coeff_count = shared_coeff_count.max(m[72]);
    }
    let statement_bytes = 64u64;
    let mut frame = Vec::new();
    frame.extend([
        FRAME_MAGIC,
        FRAME_VERSION,
        statement_bytes,
        members.len() as u64,
    ]);
    frame.extend(max_extents);
    for m in members {
        let mut meta = [0u64; FRAME_MEMBER_WORDS];
        meta[12] = m[39];
        meta[17] = m.len() as u64;
        let mut h = Sha256::new();
        for &w in m {
            h.update(w.to_le_bytes());
        }
        let d = identity_words(h.finalize().into());
        meta[29..33].copy_from_slice(&d);
        frame.extend_from_slice(&meta);
        frame.extend_from_slice(&m[..HEADER_WORDS]);
    }
    let mut cat_hash = Sha256::new();
    cat_hash.update(b"xlog.semantic.immutable-model-catalogue.v6\0");
    cat_hash.update(
        SemanticActionCatalogue::current()
            .binding()
            .digest
            .as_bytes(),
    );
    for &w in &frame {
        cat_hash.update(w.to_le_bytes());
    }
    let binding = identity_words(cat_hash.finalize().into());

    let sel = &members[selected];
    let mut words = vec![0u64; HEADER_WORDS];
    words[..25].copy_from_slice(&sel[..25]);
    words[52..71].copy_from_slice(&sel[52..71]);
    words[72] = sel[72];
    words[73] = 0;
    words[25..29].copy_from_slice(&binding);
    words[37] = statement_bytes;
    words[38] = u64::from(members.iter().any(|m| m[39] != 0));
    words[39] = sel[39];
    words[42] = selected as u64 + 1;
    words[43] = members.len() as u64;

    for (table, width) in ROW_WIDTHS.into_iter().enumerate() {
        let count_word = 2 * table + 1;
        let mut total = 1u64;
        let mut begin = 1u64;
        let mut end = 1u64;
        for (ord, m) in members.iter().enumerate() {
            if ord == selected {
                begin = total;
            }
            let templates = m[53 + 2 * table] - m[52 + 2 * table];
            let coeffs = if table == 1 { m[72] } else { 0 };
            total += m[count_word] - (1 + templates + coeffs);
            if ord == selected {
                end = total;
            }
        }
        let shared_templates = template_count(table, &max_extents);
        let shared_coeffs = if table == 1 { shared_coeff_count } else { 0 };
        let template_end = total + shared_templates;
        let count = template_end + shared_coeffs;
        words[2 * table] = words.len() as u64;
        words[count_word] = count;
        words[29 + 2 * table] = begin;
        words[30 + 2 * table] = end;
        words[44 + 2 * table] = total;
        words[45 + 2 * table] = template_end;
        if table == 1 {
            words[71] = template_end;
        }
        words.extend(std::iter::repeat_n(0, width));
        let mut payload_offset = 0u64;
        for m in members {
            let start = m[2 * table] as usize;
            let limit = if table == 1 {
                m[71] as usize
            } else {
                m[count_word] as usize
            };
            for cat in 1..limit {
                if (m[52 + 2 * table]..m[53 + 2 * table]).contains(&(cat as u64)) {
                    continue;
                }
                let row = words.len();
                words.extend_from_slice(&m[start + width * cat..start + width * (cat + 1)]);
                if table == 2 || (table == 1 && words[row + 2] != 0) {
                    words[row] += payload_offset;
                }
            }
            payload_offset += (m.len() as u64) * 8 - m[8];
        }
        for ord in 0..shared_templates {
            words.extend_from_slice(&template_row(table, ord, &max_extents)[..width]);
        }
        if table == 1 {
            for ord in 0..shared_coeffs {
                words.extend([0, 0, 0, 5, coeff_code(ord, shared_coeffs), 0]);
            }
        }
    }
    words[8] = (words.len() * 8) as u64;
    for m in members {
        words.extend_from_slice(&m[m[8] as usize / 8..]);
    }
    words[40] = (words.len() * 8) as u64;
    words[41] = (frame.len() * 8) as u64;
    words.extend_from_slice(&frame);
    words[9] = (words.len() * 8) as u64 - words[8];
    words
}

#[test]
fn single_context_and_narrowed_policy_layout() {
    let single = build_single_context_recipe(1, true, UNIT_COEFF_CODE, [4, 2, 3, 4, 2], 12);
    validate_action_codebook_frame(&single).expect("single linked-rule recipe must validate");

    // Owned range of table 1 ends strictly before the RuleCoefficient tail band.
    assert_eq!(single[31], 1);
    assert_eq!(single[32], single[71]);
    assert_eq!(single[3] - single[71], UNIT_COEFF_CODE);

    let layout = SemanticPolicyLayout::from_codebook_header(&single, true)
        .expect("narrowed policy layout must derive cleanly");
    assert_eq!(layout.fields[3].cardinality as u64, single[3]);
    for field in [4usize, 5, 6, 7, 8, 9, 10, 12, 13, 14, 15, 16] {
        assert_eq!(
            layout.fields[field].cardinality as u64, single[71],
            "non-weight field {field} must use narrowed cardinality words[71]"
        );
    }
    // Parameter cells drop from ~55M to ~4.3M (>12x reduction).
    assert!(
        layout.parameter_cells < 4_600_000,
        "expected <4.6M parameter cells after narrowing, got {}",
        layout.parameter_cells
    );

    #[cfg(feature = "semantic-policy")]
    {
        let mask_cells = 1_100_000;
        let prop_gib = layout.direct_proposal_buffer_bytes(mask_cells).unwrap() as f64
            / (1024.0 * 1024.0 * 1024.0);
        let standalone_gib = layout
            .direct_standalone_backward_buffer_bytes(mask_cells)
            .unwrap() as f64
            / (1024.0 * 1024.0 * 1024.0);
        assert!(
            prop_gib < 1.68,
            "narrowed direct proposal buffer must fit under 1.68 GiB, got {prop_gib:.3} GiB"
        );
        assert!(
            standalone_gib < 1.73,
            "narrowed direct standalone backward buffer must fit under 1.73 GiB, got {standalone_gib:.3} GiB"
        );
    }

    // Fail-closed checks against stale header version and corrupted tail rows.
    let mut stale = single.clone();
    stale[70] = 1;
    assert!(validate_action_codebook_frame(&stale).is_err());

    let mut bad_owned = single.clone();
    bad_owned[32] = bad_owned[3];
    assert!(validate_action_codebook_frame(&bad_owned).is_err());

    let mut bad_count = single.clone();
    bad_count[72] = 7;
    assert!(validate_action_codebook_frame(&bad_count).is_err());
}

#[test]
fn twelve_member_linked_catalogue_deduplicates_coefficients_without_overflow() {
    // Previously 12 * 32,769 = 393,228 > SEMANTIC_CATEGORY_CAPACITY (262,144) overflowed!
    let members: Vec<Vec<u64>> = (0..12u64)
        .map(|i| build_single_context_recipe(100 + i, true, UNIT_COEFF_CODE, [4, 2, 3, 4, 2], 8))
        .collect();
    for m in &members {
        validate_action_codebook_frame(m).unwrap();
    }
    let projected = project_catalogue(&members, 5);
    validate_action_codebook_frame(&projected)
        .expect("12-member linked-rule catalogue must validate with deduplicated coefficients");

    // Table 1 has only ONE shared tail band of 32,769 RuleCoefficient rows.
    assert_eq!(projected[3] - projected[71], UNIT_COEFF_CODE);
    assert_eq!(projected[71], projected[47]);
    assert!(
        projected[3] < 35_000,
        "deduplicated table 1 count should stay tiny (~33k), got {}",
        projected[3]
    );

    let layout = SemanticPolicyLayout::from_codebook_header(&projected, true).unwrap();
    assert_eq!(layout.fields[3].cardinality as u64, projected[3]);
    for field in [4usize, 5, 6, 7, 8, 9, 10, 12, 13, 14, 15, 16] {
        assert_eq!(layout.fields[field].cardinality as u64, projected[71]);
    }
    assert!(layout.parameter_cells < 5_000_000);

    // Corrupting a shared tail coefficient row must fail validation.
    let mut corrupt = projected.clone();
    let tail_row_word = corrupt[2] as usize + (corrupt[71] as usize) * 6 + 4;
    corrupt[tail_row_word] = 999;
    assert!(validate_action_codebook_frame(&corrupt).is_err());
}

#[test]
fn mixed_catalogue_with_zero_two_and_full_coefficients_validates_every_member() {
    let members = vec![
        build_single_context_recipe(1, false, 0, [0; 5], 0),
        build_single_context_recipe(2, true, 2, [2, 1, 2, 2, 1], 6),
        build_single_context_recipe(3, true, UNIT_COEFF_CODE, [4, 2, 3, 4, 2], 10),
    ];
    for (idx, m) in members.iter().enumerate() {
        validate_action_codebook_frame(m).unwrap();
        let projected = project_catalogue(&members, idx);
        validate_action_codebook_frame(&projected)
            .expect("mixed-coefficient catalogue projection must validate for every member");
        assert_eq!(projected[72], m[72]);
        assert_eq!(projected[3] - projected[71], UNIT_COEFF_CODE);
        let layout = SemanticPolicyLayout::from_codebook_header(&projected, m[39] != 0).unwrap();
        assert_eq!(layout.fields[3].cardinality as u64, projected[3]);
        for field in [4usize, 5, 6, 7, 8, 9, 10, 12, 13, 14, 15, 16] {
            assert_eq!(layout.fields[field].cardinality as u64, projected[71]);
        }
    }
}
