import inspect

import pytest
import pyxlog
import pyxlog._native as native


def test_replacing_a_learnable_rule_preserves_surrounding_source() -> None:
    replace = pyxlog.IlpProgramFactory.replace_learnable_rule
    before = "// π learnable(W) is just a comment\r\nedge(1,2)."
    template = "learnable ( W ) :: reach(X,Y) :- bL(X,Z),\r\n bR(Z,Y)."
    after = " edge(2,3). learnable(W2) :: out(X,Y) :- p(X,Z), q(Z,Y)."
    rule = "reach(X,Y) :- edge(X,Z), edge(Z,Y)."
    source = before + template + after
    assert replace(source, "W", rule) == before + rule + after
    with pytest.raises(ValueError, match="No learnable declaration"):
        replace(source, "absent", rule)
    with pytest.raises(ValueError, match="Multiple learnable declarations"):
        replace(source + template, "W", rule)
    with pytest.raises(ValueError):
        replace(source + " unexpected(", "W", rule)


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
        "GpuContext",
        "GpuSatSession",
        "DeviceBounds",
        "ProvenanceAtom",
        "PremiseRef",
        "DerivationStep",
        "ProvenanceNode",
        "WhyProvenanceDag",
    ):
        assert getattr(pyxlog, name) is getattr(native, name)
    for name in (
        "compile_logic",
        "compile_logic_file",
        "sat_session",
        "host_transfer_stats",
        "memory_stats",
    ):
        method = vars(native.GpuContext)[name]
        assert inspect.ismethoddescriptor(method)
        assert method.__objclass__ is native.GpuContext
    assert pyxlog.DEFAULT_MAX_DERIVATIONS_PER_ATOM == native.DEFAULT_MAX_DERIVATIONS_PER_ATOM
    for name in (
        "explain",
        "explain_many",
        "fork_cow",
        "undefined_buffer",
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
    context = inspect.signature(pyxlog.GpuContext)
    assert list(context.parameters) == ["device", "memory_mb"]
    assert context.parameters["device"].default == 0
    assert context.parameters["memory_mb"].default == 32768
    compiler = inspect.signature(pyxlog.GpuContext.compile_logic_file)
    assert list(compiler.parameters) == ["self", "entrypoint", "module_paths"]
    assert compiler.parameters["module_paths"].default == ()
    session = inspect.signature(pyxlog.GpuContext.sat_session)
    assert list(session.parameters) == ["self", "clauses", "num_vars"]
    assert session.parameters["num_vars"].kind is inspect.Parameter.KEYWORD_ONLY
    assert session.parameters["num_vars"].default is None

    device_mus = inspect.signature(pyxlog.GpuSatSession.extract_mus_device)
    assert list(device_mus.parameters) == ["self", "assumptions", "max_conflicts"]
    assert device_mus.parameters["max_conflicts"].kind is inspect.Parameter.KEYWORD_ONLY
    assert device_mus.parameters["max_conflicts"].default == 0

    assert list(inspect.signature(pyxlog.LogicRelationSession.fork_cow).parameters) == ["self"]
    undefined = inspect.signature(pyxlog.LogicRelationSession.undefined_buffer)
    assert list(undefined.parameters) == ["self", "predicate"]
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


@pytest.mark.parametrize(
    ("memory_mb", "reason"),
    [(0, "memory_mb must be > 0"), (1 << 44, "memory_mb overflows byte count")],
)
def test_gpu_budgets_are_validated_before_device_initialization(memory_mb, reason) -> None:
    with pytest.raises(ValueError, match=reason):
        pyxlog.GpuContext(memory_mb=memory_mb)
    with pytest.raises(ValueError, match=reason):
        pyxlog.LogicProgram.compile("", memory_mb=memory_mb)
    with pytest.raises(ValueError, match=reason):
        pyxlog.LogicProgram.compile_file("unused.xlog", memory_mb=memory_mb)
    with pytest.raises(ValueError, match=reason):
        pyxlog.GpuSatSession([], memory_mb=memory_mb)
    with pytest.raises(ValueError, match=reason):
        pyxlog.Program.compile("", memory_mb=memory_mb)


def test_context_shares_provider_settings_within_one_owner(tmp_path) -> None:
    from conftest import skip_unless_pyxlog_cuda

    skip_unless_pyxlog_cuda()
    source = """
    pred edge(i64, i64).
    pred reach(i64, i64).
    reach(X, Y) :- edge(X, Y).
    ?- reach(X, Y).
    """
    entrypoint = tmp_path / "reach.xlog"
    entrypoint.write_text(source)
    context = pyxlog.GpuContext(memory_mb=512)
    other = pyxlog.GpuContext(memory_mb=512)
    a = context.compile_logic(source).session()
    b = context.compile_logic_file(entrypoint, module_paths=[tmp_path]).session()
    independent = other.compile_logic(source).session()
    standalone = pyxlog.LogicProgram.compile(source, memory_mb=512).session()
    a.set_strict_deterministic_d2h(True)
    try:
        assert b.strict_deterministic_d2h_enabled()
        assert not independent.strict_deterministic_d2h_enabled()
        assert not standalone.strict_deterministic_d2h_enabled()
    finally:
        a.set_strict_deterministic_d2h(False)
    assert not b.strict_deterministic_d2h_enabled()

    a.put_relation_rows("edge", [["2", "3"]])
    b.put_relation_rows("edge", [["5", "6"]])
    a.evaluate()
    b.evaluate()
    assert a.export_relation_rows("reach") == [["2", "3"]]
    assert b.export_relation_rows("reach") == [["5", "6"]]
    assert context.memory_stats()["memory_limit_bytes"] == 512 * 1024 * 1024
    assert a.memory_stats() == b.memory_stats() == context.memory_stats()
    independent.reset_host_transfer_stats()
    a.reset_host_transfer_stats()
    before = other.host_transfer_stats()
    a.export_relation_rows("reach")
    assert b.host_transfer_stats()["dtoh_bytes"] > 0
    assert context.host_transfer_stats()["dtoh_bytes"] == b.host_transfer_stats()["dtoh_bytes"]
    assert other.host_transfer_stats() == before
    assert independent.host_transfer_stats()["dtoh_bytes"] == 0


def test_context_sat_uses_the_same_budget_and_owns_results_beyond_context() -> None:
    import torch
    from conftest import skip_unless_pyxlog_cuda

    skip_unless_pyxlog_cuda()
    context = pyxlog.GpuContext(memory_mb=512)
    program = context.compile_logic("pred p(i64). p(2). ?- p(X).")
    before = program.memory_stats()["allocated_bytes"]
    sat = context.sat_session([[1], [-2, -3]], num_vars=4)
    assert program.memory_stats()["allocated_bytes"] > before
    assert program.memory_stats() == context.memory_stats()
    assert sat.host_transfer_stats() == context.host_transfer_stats()
    assert len(context.host_transfer_stats()) == 9
    with pytest.raises(MemoryError, match="per-call memory limit exceeded"):
        program.evaluate(memory_mb=1)
    del context
    literals = torch.tensor([2, 4, 3], device="cuda", dtype=torch.int32)
    result = sat.extract_mus_device(literals)
    assert program.evaluate().queries[0].num_rows == 1
    del sat, program, literals
    assert torch.from_dlpack(result.status).item() == pyxlog.DeviceMusResult.MINIMAL
    assert torch.from_dlpack(result.core_len).item() == 2
    assert sorted(torch.from_dlpack(result.core)[:2].tolist()) == [2, 3]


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
