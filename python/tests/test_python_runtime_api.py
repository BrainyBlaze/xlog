import inspect

import pytest
import pyxlog
import pyxlog._native as native


def test_runtime_methods_are_native_descriptors() -> None:
    evaluators = (
        native.CompiledLogicProgram,
        native.LogicRelationSession,
        native.CompiledProgram,
    )
    for cls in (*evaluators, native.LogicQueryResult, native.LogicEvalResult):
        assert getattr(pyxlog, cls.__name__) is cls
        assert not inspect.getmembers(cls, inspect.isfunction)

    for cls in evaluators:
        for name in ("evaluate", "memory_stats", "rule_provenance", "proof_traces"):
            method = vars(cls)[name]
            assert inspect.ismethoddescriptor(method)
            assert method.__objclass__ is cls

    for name in ("register_network", "network_metadata", "neural_hot_loop_diagnostics"):
        method = vars(native.CompiledProgram)[name]
        assert inspect.ismethoddescriptor(method)
        assert method.__objclass__ is native.CompiledProgram

    assert callable(pyxlog.JointConstraintCarrier.note_producer_stream)
    assert callable(pyxlog.JointConstraintCarrier.note_consumer_stream)

    for method_name in (
        "deterministic_topk",
        "neural_cache_stats",
        "belnap_loss",
        "semantic_loss_tensor",
        "mse_loss_tensor",
        "infoloss_tensor",
    ):
        assert callable(getattr(pyxlog.CompiledProgram, method_name))

    assert pyxlog.ConstraintViolation is native.ConstraintViolation
    assert pyxlog.ConstraintViolationError is native.ConstraintViolationError
    assert issubclass(pyxlog.ConstraintViolationError, RuntimeError)
    for name in (
        "ConstraintKeys",
        "DeviceColumn",
        "DeviceRelation",
        "DeviceMusResult",
        "GpuSatSession",
        "DeviceBounds",
        "ProvenanceAtom",
        "PremiseRef",
        "DerivationStep",
        "ProvenanceNode",
        "WhyProvenanceDag",
    ):
        assert getattr(pyxlog, name) is getattr(native, name)
    assert pyxlog.DEFAULT_MAX_DERIVATIONS_PER_ATOM == native.DEFAULT_MAX_DERIVATIONS_PER_ATOM
    for name in (
        "explain",
        "explain_many",
        "fork_cow",
        "take_device_bounds",
        "untracked_metadata_dtoh_count",
    ):
        method = vars(native.LogicRelationSession)[name]
        assert inspect.ismethoddescriptor(method)
        assert method.__objclass__ is native.LogicRelationSession

    for method_name in (
        "undefined_tuples",
        "insert_relation",
        "delete_relation",
        "apply_relation_delta",
        "apply_relation_delta_batch",
        "apply_relation_delta_debug",
        "delta_stats",
        "join_index_cache_stats",
        "register_relation_callback",
        "unregister_relation_callback",
    ):
        assert callable(getattr(pyxlog.LogicRelationSession, method_name))


def test_runtime_api_signatures_keep_public_controls() -> None:
    device_mus = inspect.signature(pyxlog.GpuSatSession.extract_mus_device)
    assert list(device_mus.parameters) == ["self", "assumptions", "max_conflicts"]
    assert device_mus.parameters["max_conflicts"].kind is inspect.Parameter.KEYWORD_ONLY
    assert device_mus.parameters["max_conflicts"].default == 0

    assert list(inspect.signature(pyxlog.LogicRelationSession.fork_cow).parameters) == ["self"]
    bounds = inspect.signature(pyxlog.LogicRelationSession.take_device_bounds)
    assert list(bounds.parameters) == ["self", "predicates", "copy_shared"]
    assert bounds.parameters["copy_shared"].kind is inspect.Parameter.KEYWORD_ONLY
    assert bounds.parameters["copy_shared"].default is False
    batch = inspect.signature(pyxlog.LogicRelationSession.apply_relation_delta_batch)
    for name in ("constraint_key", "constraint_tensors"):
        assert batch.parameters[name].kind is inspect.Parameter.KEYWORD_ONLY
    assert batch.parameters["constraint_key"].default is None
    assert batch.parameters["constraint_tensors"].default is False
    export = inspect.signature(pyxlog.DeviceColumn.__dlpack__)
    for name in ("stream", "max_version", "dl_device", "copy"):
        assert export.parameters[name].kind is inspect.Parameter.KEYWORD_ONLY
        assert export.parameters[name].default is None

    for method in (pyxlog.LogicRelationSession.explain, pyxlog.LogicRelationSession.explain_many):
        params = inspect.signature(method).parameters
        assert params["max_depth"].default == 16
        assert params["max_derivations_per_atom"].default == pyxlog.DEFAULT_MAX_DERIVATIONS_PER_ATOM
        assert params["max_nodes"].default is None

    for cls in (pyxlog.CompiledLogicProgram, pyxlog.LogicRelationSession):
        params = inspect.signature(cls.evaluate).parameters
        for name in (
            "memory_mb",
            "max_iterations",
            "max_tuples_per_relation",
            "max_total_tuples",
            "max_eval_ms",
        ):
            assert params[name].default is None

    evaluation = inspect.signature(pyxlog.CompiledProgram.evaluate).parameters
    assert evaluation["return_grads"].default is False
    assert evaluation["allow_cpu_oracle"].default is False
    for name in ("samples", "seed", "confidence", "max_nonmonotone_iterations"):
        assert evaluation[name].default is None

    registration = inspect.signature(pyxlog.CompiledProgram.register_network).parameters
    for name in ("arity", "arg_sorts", "artifact_hash"):
        assert registration[name].kind is inspect.Parameter.KEYWORD_ONLY
        assert registration[name].default is None


def test_logic_evaluation_rejects_a_limit_below_live_allocations() -> None:
    import torch
    from conftest import skip_unless_pyxlog_cuda

    skip_unless_pyxlog_cuda()
    program = pyxlog.LogicProgram.compile(
        """
        pred edge(i64, i64).
        pred reach(i64, i64).
        reach(X, Y) :- edge(X, Y).
        ?- reach(X, Y).
        """,
        device=0,
        memory_mb=512,
    )
    left = torch.arange(200_000, device="cuda", dtype=torch.int64)
    inputs = {"edge": [left, left + 1]}
    result = program.evaluate(inputs, memory_mb=512)
    assert result.queries[0].num_rows == left.numel()
    assert program.memory_stats()["allocated_bytes"] > 1024 * 1024
    with pytest.raises(MemoryError, match="per-call memory limit exceeded"):
        program.evaluate(inputs, memory_mb=1)
    with pytest.raises(ValueError, match="memory_mb must be > 0"):
        program.evaluate(inputs, memory_mb=0)
