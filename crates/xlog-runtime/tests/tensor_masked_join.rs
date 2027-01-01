//! Learned joins install the projected head once and keep per-rule evidence.
use std::sync::Arc;
use xlog_core::{MemoryBudget, RuntimeConfig, XlogError};
use xlog_cuda::{CudaBuffer, CudaKernelProvider, CudaProviderBuilder};
use xlog_ir::{CompiledRule, ExecutionPlan, RirNode};
use xlog_logic::{parse_program, Compiler};
use xlog_runtime::Executor;

fn setup() -> Option<Arc<CudaKernelProvider>> {
    match CudaProviderBuilder::new(0, MemoryBudget::with_limit(512 * 1024 * 1024)).build() {
        Ok(provider) => Some(Arc::new(provider)),
        Err(error) if std::env::var("XLOG_REQUIRE_CUDA").as_deref() != Ok("1") => {
            eprintln!("CUDA unavailable, skipping learned join test ({error})");
            None
        }
        Err(error) => panic!("CUDA required for learned join test ({error})"),
    }
}

fn plan_with_edges(provider: &Arc<CudaKernelProvider>, rules: &str) -> (Executor, ExecutionPlan) {
    let source = format!("pred edge(u32, u32).\n{rules}");
    let mut compiler = Compiler::new();
    let plan = compiler
        .compile_program(&parse_program(&source).unwrap())
        .unwrap();
    let mut executor = Executor::new(provider.clone());
    for (name, id) in compiler.rel_ids() {
        executor.register_relation(*id, name);
    }
    for (name, schema) in compiler.schemas() {
        let buffer = if name == "edge" {
            provider
                .create_buffer_from_u32_columns(&[&[1, 2, 3], &[2, 3, 4]], schema.clone())
                .unwrap()
        } else {
            provider.create_empty_buffer(schema.clone()).unwrap()
        };
        executor.store_mut().put(name, buffer);
    }
    (executor, plan)
}

fn select_edges(executor: &mut Executor, rule: &CompiledRule) -> u32 {
    let RirNode::TensorMaskedJoin {
        rel_index,
        mask_name,
        schema_size,
        ..
    } = &rule.body
    else {
        unreachable!()
    };
    let index = |name| rel_index.iter().position(|(_, n)| n == name).unwrap() as u32;
    let entry = (index("edge"), index("edge"), index(&rule.head));
    executor
        .ilp_registry_mut()
        .insert_selected_mask(mask_name.clone(), *schema_size, &[entry]);
    entry.2
}

fn program(provider: &Arc<CudaKernelProvider>, head: &str) -> (Executor, CompiledRule) {
    let rules = format!("learnable(W) :: {head} :- b1(X, Z), b2(Z, Y).");
    let (mut executor, plan) = plan_with_edges(provider, &rules);
    let rule = plan
        .rules_by_scc
        .into_iter()
        .flatten()
        .find(|r| matches!(r.body, RirNode::TensorMaskedJoin { .. }))
        .unwrap();
    select_edges(&mut executor, &rule);
    (executor, rule)
}

fn rows(provider: &CudaKernelProvider, buffer: &CudaBuffer) -> Vec<Vec<u32>> {
    let count = provider.validated_logical_row_count(buffer).unwrap();
    let mut result = vec![Vec::new(); count];
    for column in 0..buffer.arity() {
        let values = provider.download_column::<u32>(buffer, column).unwrap();
        assert_eq!(values.len(), count);
        for (row, value) in result.iter_mut().zip(values) {
            row.push(value);
        }
    }
    result.sort();
    result
}

#[test]
fn plans_publish_all_masked_heads_only_after_success() {
    let Some(provider) = setup() else { return };
    let (mut executor, plan) = plan_with_edges(
        &provider,
        "learnable(A) :: first(X, Y) :- b1(X, Z), b2(Z, Y).
         learnable(B) :: second(Y, X) :- b1(X, Z), b2(Z, Y).",
    );
    let rules: Vec<_> = plan
        .strata
        .iter()
        .flat_map(|stratum| &stratum.sccs)
        .flat_map(|id| &plan.rules_by_scc[*id as usize])
        .filter(|rule| matches!(rule.body, RirNode::TensorMaskedJoin { .. }))
        .collect();
    let [first, second] = rules.as_slice() else {
        panic!("expected two masked joins")
    };
    let heads = |executor: &Executor| {
        executor
            .ilp_last_result()
            .unwrap()
            .entries
            .iter()
            .map(|tag| tag.k)
            .collect::<Vec<_>>()
    };
    let last = select_edges(&mut executor, second);
    executor.execute_plan(&plan).unwrap();
    assert_eq!(heads(&executor), [last]);

    // The first join completes before the invalid second mask is discovered.
    let early = select_edges(&mut executor, first);
    let RirNode::TensorMaskedJoin { mask_name, .. } = &second.body else {
        unreachable!()
    };
    executor
        .ilp_registry_mut()
        .insert_selected_mask(mask_name.clone(), 0, &[]);
    assert!(matches!(executor.execute_plan(&plan),
        Err(XlogError::Execution(message)) if message.contains(mask_name.as_str())));
    assert_eq!(
        rows(&provider, executor.store().get(&first.head).unwrap()).len(),
        2
    );
    assert_eq!(heads(&executor), [last]);

    select_edges(&mut executor, second);
    executor.execute_plan_preserving_caches(&plan).unwrap();
    assert_eq!(heads(&executor), [early, last]);
    executor.ilp_registry_mut().clear();
    select_edges(&mut executor, first);
    executor.execute_plan(&plan).unwrap();
    assert_eq!(heads(&executor), [early]);

    // Standalone calls replace the previous evidence, including with no tags.
    executor
        .execute_non_recursive_scc(std::slice::from_ref(*second))
        .unwrap();
    assert!(heads(&executor).is_empty());
}

#[test]
fn repeated_candidates_merge_projections_without_duplicate_credit() {
    let Some(provider) = setup() else { return };
    let (mut executor, plan) = plan_with_edges(
        &provider,
        "learnable(A) :: reach(X, Y) :- b1(X, Z), b2(Z, Y).
         learnable(B) :: reach(Y, X) :- b1(X, Z), b2(Z, Y).
         learnable(C) :: reach(X, Y) :- b1(X, Z), b2(Z, Y).",
    );
    for rule in plan.rules_by_scc.iter().flatten() {
        if matches!(rule.body, RirNode::TensorMaskedJoin { .. }) {
            select_edges(&mut executor, rule);
        }
    }
    let expected = vec![vec![1, 3], vec![2, 4], vec![3, 1], vec![4, 2]];
    let before = executor.store().version("reach").unwrap();
    for replay in [false, true] {
        if replay {
            executor.execute_plan_preserving_caches(&plan).unwrap();
        } else {
            executor.execute_plan(&plan).unwrap();
        }
        // Only the forward and reverse projections contribute new rows.
        assert_eq!(executor.store().version("reach"), Some(before + 2));
        let tags = &executor.ilp_last_result().unwrap().entries;
        assert_eq!(tags.len(), 1);
        assert_eq!(tags[0].num_rows, 4);
        assert_eq!(rows(&provider, tags[0].buffer.as_ref().unwrap()), expected);
        assert_eq!(
            rows(&provider, executor.store().get("reach").unwrap()),
            expected
        );
    }
}

#[test]
fn full_plan_preserves_only_canonical_heads_across_empty_contributions() {
    let Some(provider) = setup() else { return };
    let (mut executor, plan) = plan_with_edges(
        &provider,
        "pred reach(u32, u32). reach(X, Y) :- edge(X, Y).",
    );
    let schema = executor.store().get("edge").unwrap().schema().clone();
    let raw = provider
        .create_buffer_from_u32_columns(&[&[1, 1], &[3, 3]], schema.clone())
        .unwrap();
    executor.store_mut().put("reach", raw);
    let empty = provider.create_empty_buffer(schema.clone()).unwrap();
    executor.store_mut().put("edge", empty);
    let before = executor.store().version("reach").unwrap();
    executor.execute_plan(&plan).unwrap();
    let head = executor.store().get("reach").unwrap();
    assert_eq!(rows(&provider, head), vec![vec![1, 3]]);
    assert!(head.canonical_full_row_set_certified());
    assert_eq!(executor.store().version("reach"), Some(before + 1));

    // Allocated rows beyond a cold logical count must not invalidate the head.
    let mut padded = provider
        .create_buffer_from_u32_columns(&[&[4, 5], &[7, 8]], schema)
        .unwrap();
    provider
        .device()
        .inner()
        .htod_sync_copy_into(&[0_u32], padded.num_rows_device_mut())
        .unwrap();
    assert_eq!(padded.cached_row_count(), None);
    executor.store_mut().put("edge", padded);
    executor.execute_plan_preserving_caches(&plan).unwrap();
    assert_eq!(executor.store().version("reach"), Some(before + 1));

    let incompatible = xlog_core::Schema::new(vec![
        ("a".into(), xlog_core::ScalarType::U64),
        ("b".into(), xlog_core::ScalarType::U32),
    ]);
    let invalid = provider.create_empty_buffer(incompatible).unwrap();
    executor.store_mut().put("edge", invalid);
    assert!(matches!(executor.execute_plan(&plan),
        Err(XlogError::Kernel(message)) if message.contains("Union requires compatible schemas")));
    assert_eq!(executor.store().version("reach"), Some(before + 1));
    assert_eq!(
        rows(&provider, executor.store().get("reach").unwrap()),
        vec![vec![1, 3]]
    );
}

#[test]
fn masked_heads_preserve_projection_and_replay_without_reinstalling() {
    let Some(provider) = setup() else { return };
    for (head, expected) in [
        ("reach(X,Y)", vec![vec![1, 3], vec![2, 4]]),
        ("reach(Y,X,X,Y)", vec![vec![3, 1, 1, 3], vec![4, 2, 2, 4]]),
        (
            "reach(Y,X,X,Y,Z)",
            vec![vec![3, 1, 1, 3, 2], vec![4, 2, 2, 4, 3]],
        ),
        ("reach()", vec![vec![]]),
    ] {
        let (mut executor, rule) = program(&provider, head);
        let before = executor.store().version("reach").unwrap();
        for _ in 0..2 {
            executor
                .execute_non_recursive_scc(std::slice::from_ref(&rule))
                .unwrap();
            let stored = executor.store().get("reach").unwrap();
            assert_eq!(rows(&provider, stored), expected, "{head}");
            assert_eq!(
                executor.store().version("reach"),
                Some(before + 1),
                "{head}"
            );
            let tags = &executor.ilp_last_result().unwrap().entries;
            assert_eq!(tags.len(), 1);
            let projected = tags[0].buffer.as_ref().unwrap();
            assert_eq!(tags[0].num_rows, 2);
            let evidence = if head == "reach()" {
                vec![vec![], vec![]]
            } else {
                expected.clone()
            };
            assert_eq!(rows(&provider, projected), evidence, "{head}");
        }
    }
}

#[test]
fn masked_head_checks_the_merged_relation_before_install() {
    let Some(provider) = setup() else { return };
    let (mut executor, rule) = program(&provider, "reach(X,Y)");
    let schema = executor.store().get("reach").unwrap().schema().clone();
    let prior = provider
        .create_buffer_from_u32_columns(&[&[1], &[3]], schema)
        .unwrap();
    executor.store_mut().put("reach", prior);
    let version = executor.store().version("reach");
    let rules = std::slice::from_ref(&rule);
    for config in [
        RuntimeConfig::default().with_max_tuples_per_relation(Some(1)),
        RuntimeConfig::default().with_max_total_tuples(Some(4)),
    ] {
        executor.set_config(config);
        let error = executor.execute_non_recursive_scc(rules).unwrap_err();
        assert!(
            matches!(error, XlogError::CapacityExceeded { .. }),
            "{error}"
        );
        assert!(error.to_string().contains("reach"), "{error}");
        assert_eq!(executor.store().version("reach"), version);
        assert_eq!(
            rows(&provider, executor.store().get("reach").unwrap()),
            vec![vec![1, 3]]
        );
    }
    executor.set_config(RuntimeConfig::default().with_max_total_tuples(Some(5)));
    executor.execute_non_recursive_scc(rules).unwrap();
    assert_eq!(
        rows(&provider, executor.store().get("reach").unwrap()),
        vec![vec![1, 3], vec![2, 4]]
    );
}

fn device_vector(provider: &CudaKernelProvider, values: &[u32], live: u32) -> CudaBuffer {
    let schema = xlog_core::Schema::new(vec![("value".into(), xlog_core::ScalarType::U32)]);
    let mut buffer = provider
        .create_buffer_from_u32_columns(&[values], schema)
        .unwrap();
    provider
        .device()
        .inner()
        .htod_sync_copy_into(&[live], buffer.num_rows_device_mut())
        .unwrap();
    buffer
}

#[test]
fn device_selection_preserves_id_priority_without_using_padding() {
    let Some(provider) = setup() else { return };
    let (mut executor, mut rule) = program(&provider, "reach(X,Y)");
    let RirNode::TensorMaskedJoin {
        schema_size,
        mask_name,
        rel_index,
        max_active_rules,
        ..
    } = &mut rule.body
    else {
        unreachable!()
    };
    *max_active_rules = 1;
    let index = |name| rel_index.iter().position(|(_, n)| n == name).unwrap() as u32;
    let edge = index("edge");
    let reach = index("reach");
    let candidates = vec![
        (edge, reach, reach),
        (reach, edge, reach),
        (edge, edge, reach),
    ];
    // The padding includes both an unselected ID and a duplicate.
    let ids = device_vector(&provider, &[2, 1, 0, 2], 2);
    provider
        .validate_selected_ids(&ids, candidates.len())
        .unwrap();
    let flags = provider
        .build_selected_id_mask(&ids, candidates.len())
        .unwrap();
    assert_eq!(
        provider.download_column::<u32>(&flags, 0).unwrap(),
        [0, 1, 1]
    );
    let limited = provider
        .build_selected_id_mask_prefix(&ids, candidates.len(), *max_active_rules)
        .unwrap();
    assert_eq!(
        provider.download_column::<u32>(&limited, 0).unwrap(),
        [0, 0, 1]
    );
    executor.ilp_registry_mut().insert_selected_mask_device(
        mask_name.clone(),
        *schema_size,
        candidates,
        limited,
        1,
    );
    executor
        .execute_non_recursive_scc(std::slice::from_ref(&rule))
        .unwrap();
    assert_eq!(
        rows(&provider, executor.store().get("reach").unwrap()),
        vec![vec![1, 3], vec![2, 4]]
    );
    let tags = &executor.ilp_last_result().unwrap().entries;
    assert_eq!(tags.len(), 1);
    assert_eq!((tags[0].i, tags[0].j, tags[0].k), (edge, edge, reach));
}

#[test]
fn masked_join_rejects_mismatched_body_arities_before_install() {
    let Some(provider) = setup() else { return };
    let (mut executor, rule) = program(&provider, "reach(X,Y,Z)");
    let RirNode::TensorMaskedJoin {
        schema_size,
        mask_name,
        rel_index,
        ..
    } = &rule.body
    else {
        unreachable!()
    };
    let index = |name| rel_index.iter().position(|(_, n)| n == name).unwrap() as u32;
    let edge = index("edge");
    let reach = index("reach");
    let schema = executor.store().get("reach").unwrap().schema().clone();
    let prior = provider
        .create_buffer_from_u32_columns(&[&[1], &[2], &[99]], schema)
        .unwrap();
    executor.store_mut().put("reach", prior);
    let version = executor.store().version("reach");
    for (slot, invalid) in [(0, (reach, edge, reach)), (1, (edge, reach, reach))] {
        // A valid earlier entry must not partially install the head.
        executor.ilp_registry_mut().insert_selected_mask(
            mask_name.clone(),
            *schema_size,
            &[(edge, edge, reach), invalid],
        );
        let error = executor
            .execute_non_recursive_scc(std::slice::from_ref(&rule))
            .unwrap_err();
        assert!(
            error.to_string().contains(&format!(
                "body[{slot}] relation 'reach' has arity 3, expected 2"
            )),
            "{error}"
        );
        assert_eq!(executor.store().version("reach"), version);
        assert_eq!(
            rows(&provider, executor.store().get("reach").unwrap()),
            vec![vec![1, 2, 99]]
        );
    }
}

#[test]
fn rejects_masks_from_a_different_relation_catalog_without_installing() {
    let Some(provider) = setup() else { return };
    let (mut executor, rule) = program(&provider, "reach(X,Y)");
    let RirNode::TensorMaskedJoin {
        schema_size,
        mask_name,
        rel_index,
        ..
    } = &rule.body
    else {
        unreachable!()
    };
    let head = rel_index.iter().position(|(_, n)| n == "reach").unwrap() as u32;
    let version = executor.store().version("reach");
    for (size, entry) in [
        (schema_size + 1, (0, 0, head)),
        (*schema_size, (*schema_size as u32, 0, head)),
        (*schema_size, (0, *schema_size as u32, head)),
        (*schema_size, (0, 0, *schema_size as u32)),
    ] {
        executor
            .ilp_registry_mut()
            .insert_selected_mask(mask_name.clone(), size, &[entry]);
        let error = executor
            .execute_non_recursive_scc(std::slice::from_ref(&rule))
            .unwrap_err();
        assert!(matches!(error, XlogError::Execution(_)), "{error}");
        assert_eq!(executor.store().version("reach"), version);
        assert!(rows(&provider, executor.store().get("reach").unwrap()).is_empty());
    }

    let edge = rel_index.iter().position(|(_, n)| n == "edge").unwrap() as u32;
    let flags = device_vector(&provider, &[0, 0, 1], 2);
    for name in ["edge", "reach"] {
        let input = executor.store().get(name).unwrap();
        let result = provider.filter_buffer_by_candidate_flag(input, &flags, 2);
        assert!(matches!(
            result,
            Err(XlogError::Kernel(detail)) if detail.contains("candidate flag index 2 out of range")
        ));
    }
    executor.ilp_registry_mut().insert_selected_mask_device(
        mask_name.clone(),
        *schema_size,
        vec![(head, edge, head), (edge, head, head), (edge, edge, head)],
        flags,
        1,
    );
    let error = executor
        .execute_non_recursive_scc(std::slice::from_ref(&rule))
        .unwrap_err();
    assert!(matches!(
        error,
        XlogError::Execution(detail) if detail.contains("2 flags for 3 candidates")
    ));
    assert_eq!(executor.store().version("reach"), version);
    assert!(rows(&provider, executor.store().get("reach").unwrap()).is_empty());
}
