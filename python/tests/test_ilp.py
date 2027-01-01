"""Integration test for tensorized ILP via pyxlog."""

import pytest

torch = pytest.importorskip("torch")
pyxlog = pytest.importorskip("pyxlog")
F = pytest.importorskip("torch.nn.functional")

from conftest import skip_unless_pyxlog_cuda
skip_unless_pyxlog_cuda()


def test_ilp_compile_and_schema():
    """Test basic ILP compilation returns correct schema."""
    source = """
        edge(1, 2).
        edge(2, 3).
        edge(3, 4).
        learnable(W) :: reach(X, Y) :- b1(X, Z), b2(Z, Y).
    """
    prog = pyxlog.IlpProgramFactory.compile(source, device=0, memory_mb=512)
    n = prog.ilp_schema_size()
    assert n > 0
    names = prog.ilp_relation_names()
    assert "edge" in names
    assert "reach" in names


def test_ilp_set_mask_and_evaluate():
    """Test mask injection and evaluation."""
    source = """
        edge(1, 2).
        edge(2, 3).
        learnable(W) :: reach(X, Y) :- b1(X, Z), b2(Z, Y).
    """
    prog = pyxlog.IlpProgramFactory.compile(source, device=0, memory_mb=512)
    n = prog.ilp_schema_size()

    # Create mask: all zeros (no active rules)
    W = torch.zeros((n, n, n), device='cuda')
    M_hard = W.contiguous().view(-1)
    M_soft = W.contiguous().view(-1)

    prog.set_rule_mask("W", M_hard, M_soft, n)
    prog.evaluate()

    results = prog.get_tagged_results()
    assert len(results) == 0  # No active rules, no results


@pytest.mark.parametrize("hard_dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("soft_dtype", [torch.float32, torch.float64])
def test_dense_rule_mask_preserves_precision_and_rejects_invalid_replacements(
    hard_dtype, soft_dtype,
):
    source = """
        edge(1, 2). edge(2, 3).
        learnable(W) :: reach(X, Y) :- b1(X, Z), b2(Z, Y).
    """
    prog = pyxlog.IlpProgramFactory.compile(source, device=0, memory_mb=512)
    names = prog.ilp_relation_names()
    n = len(names)
    edge, reach = names.index("edge"), names.index("reach")
    active = (edge * n + edge) * n + reach
    hard = torch.zeros(n ** 3, device="cuda", dtype=hard_dtype)
    hard[active] = 0.5 + torch.finfo(hard_dtype).eps
    soft = hard.to(soft_dtype)
    prog.set_rule_mask("W", hard, soft, n)

    zeros = torch.zeros_like(hard)
    for left, right, reason in [
        (zeros[:-1], soft, "hard mask has"),
        (zeros, torch.cat([soft, soft[:1]]), "soft mask has"),
        (zeros.int(), soft, "hard mask requires"),
        (zeros, soft.long(), "soft mask requires"),
    ]:
        with pytest.raises(ValueError, match=reason):
            prog.set_rule_mask("W", left, right, n)

    prog.evaluate()
    assert prog.relation_facts("reach") == [[1, 3]]
    assert prog.get_tagged_results() == [(edge, edge, reach, 1)]


def test_ilp_gradient_flow():
    """Test that gradients flow through the ILP mask (RFC T4.1).

    Uses the RFC's per-fact surrogate credit architecture:
    - 3D Gumbel-Softmax with dim=-1 (not flattened)
    - Per-fact credit via tagged_entries_containing_fact (RD-24)
    - Differentiable missed-positive penalty (RD-21)
    """
    import torch.nn.functional as F

    source = """
        edge(1, 2).
        edge(2, 3).
        edge(3, 4).
        learnable(W_mask) :: reach(X, Y) :- body1(X, Z), body2(Z, Y).
    """
    prog = pyxlog.IlpProgramFactory.compile(source, device=0, memory_mb=512)
    n = prog.ilp_schema_size()
    rel_names = prog.ilp_relation_names()

    W = torch.randn((n, n, n), requires_grad=True, device='cuda')

    # RFC: Per-(i,j) Gumbel-Softmax with dim=-1 on 3D tensor
    M_soft = F.gumbel_softmax(W, tau=0.5, hard=False, dim=-1)
    index = M_soft.max(dim=-1, keepdim=True)[1]
    M_hard = torch.zeros_like(M_soft).scatter_(-1, index, 1.0)
    # Straight-through estimator: (M_hard - M_soft).detach() + M_soft

    # RD-16: Flatten to 1D for DLPack ndim==1 compliance
    # DLPack requires .detach() since it cannot export grad-tracking tensors.
    # Gradient flow happens entirely on the Python side through M_soft indexing.
    prog.set_rule_mask(
        "W_mask",
        M_hard.detach().contiguous().view(-1),
        M_soft.detach().contiguous().view(-1),
        n,
    )
    prog.evaluate()

    # Per-fact surrogate credit assignment
    positive_examples = [("reach", [1, 3])]  # edge(1,2) join edge(2,3) should derive this
    loss = torch.tensor(0.0, device='cuda')

    for rel_name, values in positive_examples:
        contributing = prog.tagged_entries_containing_fact(rel_name, values)
        if contributing:
            # Per-fact credit: sum M_soft for all (i,j,k) that derived this fact
            credit = sum(M_soft[i, j, k] for (i, j, k) in contributing)
            loss = loss + (-torch.log(credit.clamp(min=1e-8)))
        else:
            # RD-21: Differentiable missed-positive penalty
            k_idx = rel_names.index(rel_name)
            penalty = -M_soft[:, :, k_idx].sum() / (n * n)
            loss = loss + penalty

    loss.backward()
    assert W.grad is not None, "Gradients must flow through ST-Gumbel-Softmax"
    assert W.grad.abs().sum().item() > 0, "Non-zero gradient expected (T4.1)"


def test_ilp_missed_positive_penalty():
    """T4.5: Missed-positive penalty produces non-zero gradient (RD-21)."""
    source = """
        edge(1, 2).
        edge(2, 3).
        learnable(W_mask) :: reach(X, Y) :- body1(X, Z), body2(Z, Y).
    """
    prog = pyxlog.IlpProgramFactory.compile(source, device=0, memory_mb=512)
    n = prog.ilp_schema_size()
    rel_names = prog.ilp_relation_names()

    W = torch.randn((n, n, n), requires_grad=True, device='cuda')

    M_soft = F.gumbel_softmax(W, tau=0.5, hard=False, dim=-1)
    index = M_soft.max(dim=-1, keepdim=True)[1]
    M_hard = torch.zeros_like(M_soft).scatter_(-1, index, 1.0)

    prog.set_rule_mask("W_mask",
                        M_hard.detach().contiguous().view(-1),
                        M_soft.detach().contiguous().view(-1), n)
    prog.evaluate()

    # Ask for a fact that almost certainly won't be derived
    contributing = prog.tagged_entries_containing_fact("reach", [99, 99])
    assert len(contributing) == 0, "Sanity: this fact shouldn't be derived"

    # RD-21: Differentiable missed-positive penalty
    k_idx = rel_names.index("reach")
    penalty = -M_soft[:, :, k_idx].sum() / (n * n)
    penalty.backward()
    assert W.grad is not None, "Missed-positive penalty must produce gradients"
    assert W.grad.abs().sum().item() > 0, "Non-zero gradient from penalty (T4.5)"


def test_ilp_temperature_annealing():
    """T4.4: Temperature annealing produces increasingly discrete M."""
    n = 4
    W = torch.randn((n, n, n), device='cuda')

    discreteness = []
    for tau in [2.0, 1.0, 0.5, 0.1]:
        M_soft = F.gumbel_softmax(W, tau=tau, hard=False, dim=-1)
        max_vals = M_soft.max(dim=-1)[0]
        discreteness.append(max_vals.mean().item())

    for i in range(len(discreteness) - 1):
        assert discreteness[i] <= discreteness[i + 1] + 0.05, \
            "Temperature annealing: tau decrease should increase discreteness"


def test_ilp_predecessor_benchmark_smoke():
    """T5.1 smoke: Predecessor benchmark setup compiles and runs 5 steps."""
    source = """
        edge(0, 1). edge(1, 2). edge(2, 3). edge(3, 4).
        base(0, 1). base(1, 2). base(2, 3).
        learnable(W_mask) :: pred(X, Y) :- body1(X, Z), body2(Z, Y).
    """
    prog = pyxlog.IlpProgramFactory.compile(source, device=0, memory_mb=512)
    n = prog.ilp_schema_size()

    W = torch.randn((n, n, n), requires_grad=True, device='cuda')
    optimizer = torch.optim.Adam([W], lr=0.1)

    for step in range(5):
        optimizer.zero_grad()
        M_soft = F.gumbel_softmax(W, tau=0.5, hard=False, dim=-1)
        index = M_soft.max(dim=-1, keepdim=True)[1]
        M_hard = torch.zeros_like(M_soft).scatter_(-1, index, 1.0)

        prog.set_rule_mask("W_mask",
                            M_hard.detach().contiguous().view(-1),
                            M_soft.detach().contiguous().view(-1), n)
        prog.evaluate()

        results = prog.get_tagged_results()
        loss = torch.tensor(0.0, device='cuda')
        for (i, j, k, nr) in results:
            if nr > 0:
                loss = loss + M_soft[i, j, k]
        if loss.requires_grad:
            loss.backward()
            optimizer.step()

    assert True  # Smoke: completed without crash


def test_ilp_commit_rule():
    """T5.5 + T5.6: Rule commit removes learnable, post-commit matches."""
    source = """
        edge(1, 2). edge(2, 3).
        learnable(W_mask) :: reach(X, Y) :- body1(X, Z), body2(Z, Y).
    """
    prog = pyxlog.IlpProgramFactory.compile(source, device=0, memory_mb=512)

    # commit_induced_rule recompiles with a concrete rule (using actual
    # predicates like 'edge', not the learnable template names b1/b2).
    prog.commit_induced_rule("reach(X, Y) :- edge(X, Z), edge(Z, Y).")

    prog.evaluate()

    assert prog.fact_exists("reach", [1, 3]), "reach(1,3) should be derived post-commit"


def test_ilp_schema_size_mismatch_rejected():
    """schema_size passed to set_rule_mask must match compiled schema_size."""
    source = """
        edge(1, 2). edge(2, 3).
        learnable(W) :: reach(X, Y) :- b1(X, Z), b2(Z, Y).
    """
    prog = pyxlog.IlpProgramFactory.compile(source, device=0, memory_mb=512)
    n = prog.ilp_schema_size()

    W = torch.zeros((n, n, n), device='cuda')
    flat = W.contiguous().view(-1)

    # Correct size should work
    prog.set_rule_mask("W", flat, flat, n)

    # Wrong size should raise
    with pytest.raises(ValueError, match="schema_size mismatch"):
        prog.set_rule_mask("W", flat, flat, n + 1)


@pytest.mark.parametrize(
    ("head", "expected"),
    [
        ("X, Y", [[1, 3], [2, 4]]),
        ("Y, X, X, Y", [[3, 1, 1, 3], [4, 2, 2, 4]]),
        ("Y, X, X, Y, Z", [[3, 1, 1, 3, 2], [4, 2, 2, 4, 3]]),
        ("", [[]]),
    ],
)
def test_ilp_projected_credit_path(head, expected):
    source = f"""
        edge(1, 2). edge(2, 3). edge(3, 4).
        learnable(W_mask) :: reach({head}) :- body1(X, Z), body2(Z, Y).
    """
    prog = pyxlog.IlpProgramFactory.compile(source, device=0, memory_mb=512)
    n = prog.ilp_schema_size()
    names = prog.ilp_relation_names()
    edge = names.index("edge")
    entry = (edge, edge, names.index("reach"))
    mask = torch.zeros((n, n, n), device="cuda")
    mask[entry] = 1.0
    prog.set_rule_mask("W_mask", mask.view(-1), mask.view(-1), n)
    prog.evaluate()

    assert sorted(prog.relation_facts("reach")) == expected
    # Two join rows can project to one nullary fact.
    assert prog.get_tagged_results() == [(*entry, 2)]
    for fact in expected:
        assert prog.tagged_entries_containing_fact("reach", fact) == [entry]
    assert prog.tagged_entries_containing_fact("reach", [1, 2, 2, 3]) == []

    queries = expected + expected[:1]
    assert prog.batch_fact_membership("reach", queries) == [True] * len(queries)
    assert prog.batch_tagged_credit("reach", queries) == [[entry]] * len(queries)
    prog.reset_host_transfer_stats()
    mask = prog.batch_fact_membership_device("reach", queries)
    credit = prog.batch_tagged_credit_device("reach", queries)
    assert prog.host_transfer_stats()["dtoh_calls"] == 0
    assert torch.from_dlpack(mask).tolist() == [True] * len(queries)
    assert torch.from_dlpack(credit.fact_row_offsets).tolist() == list(range(len(queries) + 1))
    assert torch.from_dlpack(credit.entry_indices).tolist() == [0] * len(queries)
    for field, index in zip((credit.entry_i, credit.entry_j, credit.entry_k), entry):
        assert torch.from_dlpack(field).tolist() == [index]
