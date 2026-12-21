"""End-to-end behavior tests for the pure-CPU `pyxlog_cpu` Python bindings."""

from __future__ import annotations

import json
import subprocess
import unittest
from pathlib import Path

import pyxlog_cpu


class TestPyxlogCpu(unittest.TestCase):
    def test_native_build_identity(self) -> None:
        self.assertIsNone(pyxlog_cpu.__cuda_arch__)
        self.assertIn("extension-module", pyxlog_cpu.__features__)
        self.assertEqual(pyxlog_cpu.__features__, sorted(set(pyxlog_cpu.__features__)))
        self.assertLessEqual(set(pyxlog_cpu.__features__), {"default", "extension-module"})
        root = Path(__file__).resolve().parents[3]
        if (root / ".git").exists():
            head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
            self.assertIn(pyxlog_cpu.__git_sha__, (head, f"{head}-dirty"))
        elif pyxlog_cpu.__git_sha__ is not None:
            self.assertRegex(pyxlog_cpu.__git_sha__, r"^[0-9a-f]{40}(?:[0-9a-f]{24})?(-dirty)?$")

    def test_compile_schemas_evaluate_and_incremental_deltas(self) -> None:
        source = """
        pred edge(u: symbol, v: symbol).
        pred reach(u: symbol, v: symbol).
        edge("a", "b").
        edge("b", "c").
        reach(X, Y) :- edge(X, Y).
        reach(X, Z) :- reach(X, Y), edge(Y, Z).
        ?- reach(X, Y).
        """
        program = pyxlog_cpu.CpuProgram.compile(source)
        schemas = program.schemas()
        self.assertEqual(schemas["edge"], [("u", "symbol"), ("v", "symbol")])
        self.assertEqual(schemas["reach"], [("u", "symbol"), ("v", "symbol")])
        self.assertEqual(program.schema("reach"), [("u", "symbol"), ("v", "symbol")])
        self.assertIsNone(program.schema("missing"))
        self.assertFalse(program.is_three_valued("reach"))
        self.assertFalse(program.has_epistemic_modals())
        self.assertGreaterEqual(program.stratum_count(), 1)
        self.assertEqual(program.query_count(), 1)
        self.assertEqual(program.constraint_count(), 0)

        session = pyxlog_cpu.CpuSession(program)
        stats = session.evaluate()
        self.assertGreaterEqual(stats.strata_evaluated, 1)
        self.assertEqual(
            session.relation("reach"),
            [("a", "b"), ("a", "c"), ("b", "c")],
        )
        self.assertEqual(session.possible_relation("reach"), session.relation("reach"))
        self.assertEqual(session.edb_relation("edge"), [("a", "b"), ("b", "c")])
        self.assertEqual(session.query_results(0), [("a", "b"), ("a", "c"), ("b", "c")])
        self.assertIsNone(session.query_results(1))
        self.assertEqual(session.truth_value("reach", ("a", "c")), "true")
        self.assertEqual(session.truth_value("reach", ("c", "a")), "false")
        self.assertEqual(session.truth_value("unknown_pred", ("a",)), "false")

        # Incremental delta with net changes
        delta_stats, changes = session.apply_delta_with_changes(
            inserts={"edge": [("c", "d")]},
            deletes={"edge": [("a", "b")]},
        )
        self.assertGreaterEqual(delta_stats.dred_strata, 1)
        self.assertEqual(changes["edge"].added, [("c", "d")])
        self.assertEqual(changes["edge"].removed, [("a", "b")])
        self.assertEqual(changes["reach"].added, [("b", "d"), ("c", "d")])
        self.assertEqual(changes["reach"].removed, [("a", "b"), ("a", "c")])
        self.assertEqual(
            session.relation("reach"),
            [("b", "c"), ("b", "d"), ("c", "d")],
        )

    def test_wfs_faeel_and_epistemic_constraint_witnesses(self) -> None:
        source = """
        #pragma epistemic_mode = faeel
        pred node(x: symbol).
        pred active(x: symbol).
        pred cyc(x: symbol).
        pred certain(x: symbol).
        pred maybe(x: symbol).
        node("n1").
        active("n1").
        cyc(X) :- node(X), not cyc(X).
        certain(X) :- know cyc(X).
        maybe(X) :- possible cyc(X).
        :- possible cyc(X), active(X).
        """
        program = pyxlog_cpu.CpuProgram.compile(source)
        self.assertTrue(program.is_three_valued("cyc"))
        self.assertTrue(program.has_epistemic_modals())
        self.assertEqual(program.constraint_count(), 1)

        # Default enforce_constraints=True fails closed with ConstraintViolationError
        strict_session = pyxlog_cpu.CpuSession(program)
        with self.assertRaises(pyxlog_cpu.ConstraintViolationError):
            strict_session.evaluate()

        # Diagnostic mode (enforce_constraints=False) exposes exact witness tuples
        diag_cfg = pyxlog_cpu.CpuConfig(enforce_constraints=False)
        session = pyxlog_cpu.CpuSession(program, diag_cfg)
        stats = session.evaluate()
        self.assertGreaterEqual(stats.wfs_iterations, 1)
        self.assertEqual(session.truth_value("cyc", ("n1",)), "undefined")
        self.assertEqual(session.undefined_tuples("cyc"), [("n1",)])
        self.assertEqual(session.relation("certain"), [])
        self.assertEqual(session.relation("maybe"), [("n1",)])
        self.assertEqual(session.possible_relation("cyc"), [("n1",)])

        violations = session.constraint_violations()
        self.assertEqual(len(violations), 1)
        self.assertEqual(violations[0].index, 0)
        self.assertEqual(violations[0].witness_columns, ["X"])
        self.assertEqual(violations[0].witnesses, [("n1",)])
        self.assertEqual(session.constraint_witnesses(0), [("n1",)])
        self.assertIsNone(session.constraint_witnesses(99))

        # Transactional rollback on constraint violation during apply_delta
        session.set_config(pyxlog_cpu.CpuConfig(enforce_constraints=True))
        session.apply_delta(deletes={"active": [("n1",)]})
        self.assertEqual(session.constraint_violations(), [])
        with self.assertRaises(pyxlog_cpu.ConstraintViolationError):
            session.apply_delta(inserts={"active": [("n1",)]})
        # Session rolled back cleanly to pre-delta state
        self.assertEqual(session.edb_relation("active"), [])

    def test_fork_cow_isolation(self) -> None:
        source = """
        pred edge(u: symbol, v: symbol).
        pred reach(u: symbol, v: symbol).
        edge("a", "b").
        reach(X, Y) :- edge(X, Y).
        reach(X, Z) :- reach(X, Y), edge(Y, Z).
        """
        program = pyxlog_cpu.CpuProgram.compile(source)
        base = pyxlog_cpu.CpuSession(program)
        base.evaluate()

        fork_a = base.fork_cow()
        fork_b = base.fork_cow()

        fork_a.apply_delta(inserts={"edge": [("b", "c")]})
        fork_b.apply_delta(inserts={"edge": [("b", "d")]})

        self.assertEqual(base.relation("reach"), [("a", "b")])
        self.assertEqual(fork_a.relation("reach"), [("a", "b"), ("a", "c"), ("b", "c")])
        self.assertEqual(fork_b.relation("reach"), [("a", "b"), ("a", "d"), ("b", "d")])

    def test_why_provenance_dag_and_node_limit_flags(self) -> None:
        source = """
        pred edge(u: symbol, v: symbol).
        pred reach(u: symbol, v: symbol).
        edge("a", "b").
        edge("b", "c").
        edge("c", "d").
        reach(X, Y) :- edge(X, Y).
        reach(X, Z) :- reach(X, Y), edge(Y, Z).
        """
        program = pyxlog_cpu.CpuProgram.compile(source)
        session = pyxlog_cpu.CpuSession(program)
        session.evaluate()

        dag = session.explain("reach", ("a", "d"), max_depth=8)
        self.assertTrue(dag.is_explained())
        self.assertFalse(dag.is_truncated())
        self.assertEqual(dag.target.predicate, "reach")
        self.assertEqual(dag.target.tuple, ("a", "d"))
        self.assertEqual(dag.target.truth, "true")
        self.assertEqual(dag.root().id, dag.root_id)
        self.assertGreaterEqual(len(dag.root().derivations), 1)
        # Ensure JSON serializability of structured DAG
        payload = json.dumps(dag.to_dict())
        self.assertIn("reach", payload)

        # Tight max_nodes triggers exact truncation flags
        limited = session.explain("reach", ("a", "d"), max_depth=8, max_nodes=2)
        self.assertTrue(limited.truncated_by_node_limit)
        self.assertTrue(limited.is_truncated())
        self.assertLessEqual(len(limited.nodes), 2)

        with self.assertRaises(ValueError):
            session.explain("reach", ("a", "d"), max_nodes=0)
        with self.assertRaises(ValueError):
            session.explain("reach", ("a", "d"), max_derivations_per_atom=0)

    def test_read_only_symbol_lookup_never_interns(self) -> None:
        source = """
        pred node(x: symbol).
        node("known_node_only").
        """
        program = pyxlog_cpu.CpuProgram.compile(source)
        session = pyxlog_cpu.CpuSession(program)
        session.evaluate()

        probe_truth = "__pyxlog_cpu_uninterned_probe_truth_987654__"
        probe_explain = "__pyxlog_cpu_uninterned_probe_explain_987654__"
        probe_delete = "__pyxlog_cpu_uninterned_probe_delete_987654__"

        self.assertIsNone(pyxlog_cpu.lookup_symbol(probe_truth))
        self.assertEqual(session.truth_value("node", (probe_truth,)), "false")
        self.assertIsNone(pyxlog_cpu.lookup_symbol(probe_truth))

        self.assertIsNone(pyxlog_cpu.lookup_symbol(probe_explain))
        dag = session.explain("node", (probe_explain,))
        self.assertFalse(dag.is_explained())
        self.assertEqual(dag.target.truth, "false")
        self.assertEqual(dag.target.tuple, (probe_explain,))
        self.assertIsNone(pyxlog_cpu.lookup_symbol(probe_explain))

        self.assertIsNone(pyxlog_cpu.lookup_symbol(probe_delete))
        session.apply_delta(deletes={"node": [(probe_delete,)]})
        self.assertFalse(session.delete_edb("node", (probe_delete,)))
        self.assertIsNone(pyxlog_cpu.lookup_symbol(probe_delete))

        known_id = pyxlog_cpu.lookup_symbol("known_node_only")
        self.assertIsNotNone(known_id)
        self.assertEqual(pyxlog_cpu.resolve_symbol(known_id), "known_node_only")

    def test_all_scalar_types_and_strict_validation(self) -> None:
        source = """
        pred rec(b: bool, u32v: u32, i32v: i32, u64v: u64, i64v: i64, f32v: f32, f64v: f64, s: symbol).
        """
        program = pyxlog_cpu.CpuProgram.compile(source)
        session = pyxlog_cpu.CpuSession(program)
        row = (True, 7, -12, 1 << 40, -(1 << 40), 1.5, 2.25, "ok")
        self.assertTrue(session.insert_edb("rec", row))
        session.evaluate()
        rows = session.relation("rec")
        self.assertEqual(rows, [row])

        # Reject bool in int column and str as tuple sequence
        with self.assertRaises(ValueError):
            session.insert_edb("rec", (True, True, -12, 1, -1, 1.5, 2.25, "bad"))
        with self.assertRaises(TypeError):
            session.truth_value("rec", "not_a_tuple")
        with self.assertRaises(ValueError):
            session.insert_edb("rec", (True,))

    def test_quotas_and_config_validation(self) -> None:
        with self.assertRaises(ValueError):
            pyxlog_cpu.CpuConfig(max_iterations=0)
        with self.assertRaises(pyxlog_cpu.QuotaExceededError):
            pyxlog_cpu.CpuConfig(max_memory_bytes=0)

        source = """
        pred edge(u: i64, v: i64).
        pred reach(u: i64, v: i64).
        edge(1, 2).
        edge(2, 3).
        edge(3, 4).
        reach(X, Y) :- edge(X, Y).
        reach(X, Z) :- reach(X, Y), edge(Y, Z).
        """
        program = pyxlog_cpu.CpuProgram.compile(source)
        cfg = pyxlog_cpu.CpuConfig(max_tuples_per_relation=3)
        session = pyxlog_cpu.CpuSession(program, cfg)
        with self.assertRaises(pyxlog_cpu.QuotaExceededError):
            session.evaluate()

    def test_unmaterialized_delta_empty_delta_and_concurrent_forks(self) -> None:
        from concurrent.futures import ThreadPoolExecutor

        source = """
        pred edge(u: symbol, v: symbol).
        pred reach(u: symbol, v: symbol).
        edge("a", "b").
        reach(X, Y) :- edge(X, Y).
        reach(X, Z) :- reach(X, Y), edge(Y, Z).
        """
        program = pyxlog_cpu.CpuProgram.compile(source)
        session = pyxlog_cpu.CpuSession(program)

        # Calling apply_delta_with_changes before evaluate materializes and reports all live tuples
        stats0, changes0 = session.apply_delta_with_changes(
            inserts={"edge": [("b", "c")]},
        )
        self.assertGreaterEqual(stats0.strata_evaluated, 1)
        self.assertEqual(changes0["edge"].added, [("a", "b"), ("b", "c")])
        self.assertEqual(changes0["reach"].added, [("a", "b"), ("a", "c"), ("b", "c")])

        # Empty delta skips all strata
        stats_empty, changes_empty = session.apply_delta_with_changes()
        self.assertEqual(stats_empty.strata_evaluated, 0)
        self.assertEqual(changes_empty, {})

        # Concurrent CoW forks exercising GIL release and Arc<CpuProgram> sharing
        def run_worker(idx: int) -> tuple[list[tuple[str, str]], bool]:
            fork = session.fork_cow()
            target = f"n{idx}"
            fork.apply_delta(inserts={"edge": [("c", target)]})
            dag = fork.explain("reach", ("a", target))
            return fork.relation("reach") or [], dag.is_explained()

        with ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(run_worker, range(8)))

        for idx, (reach_rows, explained) in enumerate(results):
            self.assertTrue(explained)
            self.assertIn(("a", f"n{idx}"), reach_rows)
        # Base session remains untouched
        self.assertEqual(session.relation("reach"), [("a", "b"), ("a", "c"), ("b", "c")])

    def test_compilation_errors(self) -> None:
        with self.assertRaises(pyxlog_cpu.CompilationError):
            pyxlog_cpu.CpuProgram.compile("invalid ::: syntax")
        with self.assertRaises(pyxlog_cpu.CompilationError):
            pyxlog_cpu.CpuProgram.compile("#pragma epistemic_mode = g91\npred p(x: symbol).\n")


if __name__ == "__main__":
    unittest.main()
