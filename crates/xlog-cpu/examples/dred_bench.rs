//! Reproducible pure-CPU DRed + WFS + FAEEL incremental latency benchmark
//! on a realistic 1,025-node dependency graph.
//!
//! Run with:
//! `cargo run --release -p xlog-cpu --example dred_bench`

use std::time::Instant;

use xlog_cpu::{CpuProgram, CpuSession, EdbDelta, ScalarValue, Tuple};

const NODE_COUNT: usize = 1025;
const DELTA_ROUNDS: usize = 200;

const BENCH_PROGRAM: &str = r#"
#pragma epistemic_mode = faeel

pred node(symbol).
pred root(symbol).
pred supersedes(symbol, symbol).
pred blocks(symbol, symbol).
pred depends_on(symbol, symbol).
pred grounds(symbol, symbol).
pred serves(symbol, symbol).
pred authority_ok(symbol).
pred pinned(symbol).

pred eff_superseded(symbol).
pred definitely_superseded(symbol).
pred contested(symbol).
pred strictly_active(symbol).
pred trans_blocked(symbol, symbol).
pred trans_depends(symbol, symbol).
pred grounded(symbol).
pred unfounded(symbol).
pred authority_violation(symbol).
pred prune_candidate(symbol).
pred unblock_candidate(symbol, symbol).

// 3-valued WFS over supersession chains and cycles
eff_superseded(T) :- supersedes(S, T), not eff_superseded(S).

// Founded single-agent FAEEL modal projections
definitely_superseded(N) :- know eff_superseded(N).
contested(N) :- possible eff_superseded(N), not know eff_superseded(N).
strictly_active(N) :- node(N), not possible eff_superseded(N).

// Recursive transitive blocking & dependency closures (monotone DRed strata)
trans_blocked(A, B) :- blocks(A, B), strictly_active(A).
trans_blocked(A, C) :- trans_blocked(A, B), blocks(B, C), strictly_active(B).

trans_depends(A, B) :- depends_on(A, B), strictly_active(A).
trans_depends(A, C) :- trans_depends(A, B), depends_on(B, C), strictly_active(B).

// Founded grounding & authority checks
grounded(N) :- root(N), strictly_active(N).
grounded(N) :- grounds(G, N), grounded(G), strictly_active(N).
unfounded(N) :- strictly_active(N), not grounded(N).
authority_violation(N) :- strictly_active(N), serves(N, _), not authority_ok(N).

// DPO+NAC rewrite candidate rules
prune_candidate(N) :- unfounded(N), not pinned(N).
unblock_candidate(A, B) :- blocks(A, B), definitely_superseded(A), not pinned(B).
"#;

fn sym(s: &str) -> ScalarValue {
    ScalarValue::symbol(s)
}

fn sym1(a: &str) -> Tuple {
    Tuple::new(vec![sym(a)])
}

fn sym2(a: &str, b: &str) -> Tuple {
    Tuple::new(vec![sym(a), sym(b)])
}

fn percentile_us(sorted_us: &[u64], pct: f64) -> f64 {
    if sorted_us.is_empty() {
        return 0.0;
    }
    let idx = (((sorted_us.len() - 1) as f64) * pct).ceil() as usize;
    sorted_us[idx.min(sorted_us.len() - 1)] as f64 / 1000.0
}

fn main() {
    let compile_t0 = Instant::now();
    let program = CpuProgram::compile(BENCH_PROGRAM).expect("compile benchmark program");
    let compile_ms = compile_t0.elapsed().as_secs_f64() * 1000.0;

    let mut session = CpuSession::new(program.clone()).expect("create session");

    let node_names: Vec<String> = (0..NODE_COUNT).map(|i| format!("n{i:04}")).collect();
    for (i, name) in node_names.iter().enumerate() {
        session.insert_edb("node", sym1(name)).expect("node");
        if i < 32 {
            session.insert_edb("root", sym1(name)).expect("root");
            session.insert_edb("pinned", sym1(name)).expect("pinned");
        }
        if i % 10 != 9 {
            session
                .insert_edb("authority_ok", sym1(name))
                .expect("authority_ok");
        }
    }

    // Build realistic sparse hierarchical graph (average degree ~3-4, bounded depth ~6):
    // - grounding DAG from roots down to descendants
    // - blocking edges across local clusters (depth <= 5)
    // - depends_on edges across modules
    // - serves edges
    // - supersedes chains + 12 genuine 2-cycles and 6 genuine 3-cycles for WFS
    let mut blocks_edges: Vec<(usize, usize)> = Vec::new();
    let mut depends_edges: Vec<(usize, usize)> = Vec::new();
    let mut grounds_edges: Vec<(usize, usize)> = Vec::new();
    let mut supersedes_edges: Vec<(usize, usize)> = Vec::new();

    for i in 32..NODE_COUNT {
        // Grounding tree (depth <= 4)
        let parent = if i < 160 {
            i % 32
        } else if i < 512 {
            32 + (i % 128)
        } else {
            160 + (i % 352)
        };
        if i % 17 != 0 {
            grounds_edges.push((parent, i));
            session
                .insert_edb("grounds", sym2(&node_names[parent], &node_names[i]))
                .expect("grounds");
        }
        // Local blocking DAG within 32-node clusters (realistic work-graph chains)
        let cluster = i / 32;
        let offset = i % 32;
        if offset >= 2 && offset % 3 == 0 {
            let src = cluster * 32 + (offset - 2);
            blocks_edges.push((src, i));
            session
                .insert_edb("blocks", sym2(&node_names[src], &node_names[i]))
                .expect("blocks");
        }
        if offset >= 5 && offset % 7 == 0 {
            let src = cluster * 32 + (offset - 5);
            blocks_edges.push((src, i));
            session
                .insert_edb("blocks", sym2(&node_names[src], &node_names[i]))
                .expect("blocks");
        }
        // Depends-on chains (depth <= 4)
        if offset >= 1 && offset % 2 == 1 {
            let src = cluster * 32 + (offset / 2);
            depends_edges.push((src, i));
            session
                .insert_edb("depends_on", sym2(&node_names[src], &node_names[i]))
                .expect("depends_on");
        }
        // Serves edges
        if i % 4 == 0 {
            let target = i % 32;
            session
                .insert_edb("serves", sym2(&node_names[i], &node_names[target]))
                .expect("serves");
        }
    }

    // Add 40 grounded supersession chains + 12 WFS 2-cycles + 6 WFS 3-cycles.
    for k in 0..40 {
        let s = 32 + k * 2;
        let t = 900 + k;
        supersedes_edges.push((s, t));
        session
            .insert_edb("supersedes", sym2(&node_names[s], &node_names[t]))
            .expect("supersedes chain");
    }
    for k in 0..12 {
        let a = 940 + k * 2;
        let b = a + 1;
        supersedes_edges.push((a, b));
        supersedes_edges.push((b, a));
        session
            .insert_edb("supersedes", sym2(&node_names[a], &node_names[b]))
            .expect("wfs 2-cycle a->b");
        session
            .insert_edb("supersedes", sym2(&node_names[b], &node_names[a]))
            .expect("wfs 2-cycle b->a");
    }
    for k in 0..6 {
        let a = 964 + k * 3;
        let b = a + 1;
        let c = a + 2;
        for (u, v) in [(a, b), (b, c), (c, a)] {
            supersedes_edges.push((u, v));
            session
                .insert_edb("supersedes", sym2(&node_names[u], &node_names[v]))
                .expect("wfs 3-cycle");
        }
    }

    let init_stats = session.evaluate().expect("initial evaluate");

    let mut all_us: Vec<u64> = Vec::with_capacity(DELTA_ROUNDS);
    let mut monotone_us: Vec<u64> = Vec::new();
    let mut wfs_us: Vec<u64> = Vec::new();

    let mut seed: u64 = 0x1025_BEEF_CAFE_BABEu64;
    let mut next_u64 = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };

    // 200 mixed incremental delta rounds:
    // - 80% monotone/stratified mutations (blocks, depends_on, grounds, pinned) -> pure DRed IVM
    // - 20% WFS-touching mutations (supersedes insert/delete) -> WFS + downstream DRed
    for round in 0..DELTA_ROUNDS {
        let mut delta = EdbDelta::new();
        let is_wfs_round = round % 5 == 0;

        if is_wfs_round {
            if round % 10 == 0 && !supersedes_edges.is_empty() {
                let idx = (next_u64() as usize) % supersedes_edges.len();
                let (u, v) = supersedes_edges.swap_remove(idx);
                delta.push_delete("supersedes", sym2(&node_names[u], &node_names[v]));
            } else {
                let u = 32 + ((next_u64() as usize) % 200);
                let v = 800 + ((next_u64() as usize) % 200);
                if u != v && !supersedes_edges.contains(&(u, v)) {
                    supersedes_edges.push((u, v));
                    delta.push_insert("supersedes", sym2(&node_names[u], &node_names[v]));
                }
            }
        } else {
            match round % 4 {
                1 => {
                    // Delete one blocking edge and insert another in same cluster
                    if !blocks_edges.is_empty() {
                        let idx = (next_u64() as usize) % blocks_edges.len();
                        let (u, v) = blocks_edges.swap_remove(idx);
                        delta.push_delete("blocks", sym2(&node_names[u], &node_names[v]));
                    }
                    let cluster = 1 + ((next_u64() as usize) % 30);
                    let a = cluster * 32 + ((next_u64() as usize) % 15);
                    let b = cluster * 32 + 16 + ((next_u64() as usize) % 15);
                    if !blocks_edges.contains(&(a, b)) {
                        blocks_edges.push((a, b));
                        delta.push_insert("blocks", sym2(&node_names[a], &node_names[b]));
                    }
                }
                2 => {
                    // Delete + insert depends_on edge
                    if !depends_edges.is_empty() {
                        let idx = (next_u64() as usize) % depends_edges.len();
                        let (u, v) = depends_edges.swap_remove(idx);
                        delta.push_delete("depends_on", sym2(&node_names[u], &node_names[v]));
                    }
                    let cluster = 1 + ((next_u64() as usize) % 30);
                    let a = cluster * 32 + ((next_u64() as usize) % 15);
                    let b = cluster * 32 + 16 + ((next_u64() as usize) % 15);
                    if !depends_edges.contains(&(a, b)) {
                        depends_edges.push((a, b));
                        delta.push_insert("depends_on", sym2(&node_names[a], &node_names[b]));
                    }
                }
                3 => {
                    // Delete + insert grounds edge
                    if !grounds_edges.is_empty() {
                        let idx = (next_u64() as usize) % grounds_edges.len();
                        let (u, v) = grounds_edges.swap_remove(idx);
                        delta.push_delete("grounds", sym2(&node_names[u], &node_names[v]));
                    }
                    let parent = (next_u64() as usize) % 160;
                    let child = 512 + ((next_u64() as usize) % 450);
                    if !grounds_edges.contains(&(parent, child)) {
                        grounds_edges.push((parent, child));
                        delta.push_insert("grounds", sym2(&node_names[parent], &node_names[child]));
                    }
                }
                _ => {
                    // Insert single blocks edge (fast insert-only DRed path)
                    let cluster = 1 + ((next_u64() as usize) % 30);
                    let a = cluster * 32 + ((next_u64() as usize) % 15);
                    let b = cluster * 32 + 16 + ((next_u64() as usize) % 15);
                    if !blocks_edges.contains(&(a, b)) {
                        blocks_edges.push((a, b));
                        delta.push_insert("blocks", sym2(&node_names[a], &node_names[b]));
                    }
                }
            }
        }

        let t0 = Instant::now();
        let _stats = session.apply_delta(&delta).expect("apply delta");
        let elapsed_us = t0.elapsed().as_micros() as u64;
        all_us.push(elapsed_us);
        if is_wfs_round {
            wfs_us.push(elapsed_us);
        } else {
            monotone_us.push(elapsed_us);
        }
    }

    // Verify final incremental state matches a fresh from-scratch evaluation bit-for-bit!
    let mut fresh = CpuSession::new(program.clone()).expect("fresh");
    for pred in [
        "node",
        "root",
        "supersedes",
        "blocks",
        "depends_on",
        "grounds",
        "serves",
        "authority_ok",
        "pinned",
    ] {
        for row in session.edb_relation(pred).unwrap().iter() {
            fresh.insert_edb(pred, row.clone()).expect("insert edb");
        }
    }
    let fresh_stats = fresh.evaluate().expect("fresh evaluate");
    for pred in [
        "eff_superseded",
        "definitely_superseded",
        "contested",
        "strictly_active",
        "trans_blocked",
        "trans_depends",
        "grounded",
        "unfounded",
        "authority_violation",
        "prune_candidate",
        "unblock_candidate",
    ] {
        assert!(
            session
                .relation(pred)
                .unwrap()
                .set_eq(fresh.relation(pred).unwrap()),
            "L mismatch on {pred} after {DELTA_ROUNDS} incremental rounds"
        );
        assert!(
            session
                .possible_relation(pred)
                .unwrap()
                .set_eq(fresh.possible_relation(pred).unwrap()),
            "U mismatch on {pred} after {DELTA_ROUNDS} incremental rounds"
        );
    }

    // Benchmark on-demand Why-Provenance explain on a derived node.
    let sample_tuple = session
        .relation("trans_blocked")
        .unwrap()
        .iter()
        .next()
        .cloned();
    let explain_us = if let Some(t) = sample_tuple {
        let t0 = Instant::now();
        let dag = session.explain("trans_blocked", &t, 6).expect("explain");
        let us = t0.elapsed().as_micros() as u64;
        assert!(dag.is_explained());
        us
    } else {
        0
    };

    all_us.sort_unstable();
    monotone_us.sort_unstable();
    wfs_us.sort_unstable();

    println!("=== xlog-cpu 1,025-node DRed + WFS + FAEEL Benchmark ===");
    println!("Nodes:                 {NODE_COUNT}");
    println!("Strata:                {}", program.stratum_count());
    println!("Compile time:          {compile_ms:.2} ms");
    println!(
        "Initial full evaluate: {:.2} ms ({} live tuples, {:.2} MiB est)",
        init_stats.elapsed_us as f64 / 1000.0,
        init_stats.total_live_tuples,
        init_stats.estimated_memory_bytes as f64 / (1024.0 * 1024.0),
    );
    println!(
        "Final oracle evaluate: {:.2} ms ({} live tuples, exact L/U parity VERIFIED)",
        fresh_stats.elapsed_us as f64 / 1000.0,
        fresh_stats.total_live_tuples,
    );
    println!(
        "All deltas (n={}):     p50={:.3} ms  p95={:.3} ms  p99={:.3} ms  max={:.3} ms",
        all_us.len(),
        percentile_us(&all_us, 0.50),
        percentile_us(&all_us, 0.95),
        percentile_us(&all_us, 0.99),
        percentile_us(&all_us, 1.00),
    );
    println!(
        "DRed-only (n={}):      p50={:.3} ms  p95={:.3} ms  p99={:.3} ms  max={:.3} ms",
        monotone_us.len(),
        percentile_us(&monotone_us, 0.50),
        percentile_us(&monotone_us, 0.95),
        percentile_us(&monotone_us, 0.99),
        percentile_us(&monotone_us, 1.00),
    );
    println!(
        "WFS+DRed (n={}):       p50={:.3} ms  p95={:.3} ms  p99={:.3} ms  max={:.3} ms",
        wfs_us.len(),
        percentile_us(&wfs_us, 0.50),
        percentile_us(&wfs_us, 0.95),
        percentile_us(&wfs_us, 0.99),
        percentile_us(&wfs_us, 1.00),
    );
    println!(
        "On-demand explain():   {:.3} ms",
        explain_us as f64 / 1000.0
    );
    println!(
        "Counts: contested={} trans_blocked={} trans_depends={} unfounded={} prune_candidate={} unblock_candidate={}",
        session.relation("contested").unwrap().len(),
        session.relation("trans_blocked").unwrap().len(),
        session.relation("trans_depends").unwrap().len(),
        session.relation("unfounded").unwrap().len(),
        session.relation("prune_candidate").unwrap().len(),
        session.relation("unblock_candidate").unwrap().len(),
    );
}
