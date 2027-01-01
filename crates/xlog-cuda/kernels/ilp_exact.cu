#include <math.h>
#include <stdint.h>

// ilp_exact — native bounded exact-induction scoring kernel.
//
// For a single `induce_exact` call, score every (topology, L, R) triple in
// one launch. Each block owns one triple (topology=blockIdx.z, L=blockIdx.x,
// R=blockIdx.y) and cooperatively evaluates the topology's membership
// predicate against every positive and negative query fact.
//
// Design note: docs/plans/2026-04-17-m8-ilp-exact-kernel-design.md.

#define ILP_EXACT_BLOCK_SIZE 256u
#define ILP_CHAIN_HT_SIZE 1024u
#define ILP_CHAIN_HT_MASK (ILP_CHAIN_HT_SIZE - 1u)
#define ILP_CHAIN_HT_MAX_PROBE 64u
#define ILP_CHAIN_BLOOM_WORDS 512u
#define ILP_CHAIN_BLOOM_BITS (ILP_CHAIN_BLOOM_WORDS * 32u)
#define ILP_CHAIN_BLOOM_MASK (ILP_CHAIN_BLOOM_BITS - 1u)
#define ILP_CHAIN_SCAN_CHUNK 4096u
#define ILP_CHAIN_FALLBACK_TILE 256u
#define ILP_CHAIN_SERIAL_R_CACHE 32u

// Topology IDs — 0..3 match `xlog_induce::Topology::ALL` (chain, star, fanout, fanin);
// 4 is unary/diagonal existential projection `H(X, X) :- L(X, Y)` used by Soft-ILP.
#define ILP_EXACT_TOPO_CHAIN     0u
#define ILP_EXACT_TOPO_STAR      1u
#define ILP_EXACT_TOPO_FANOUT    2u
#define ILP_EXACT_TOPO_FANIN     3u
#define ILP_EXACT_TOPO_DIAG_PROJ 4u

__device__ inline uint64_t ilp_mix64(uint64_t x) {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ULL;
    x ^= x >> 33;
    return x;
}

__device__ inline uint32_t ilp_mix32(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352dU;
    x ^= x >> 15;
    x *= 0x846ca68bU;
    x ^= x >> 16;
    return x;
}

__device__ inline uint32_t ilp_hash_low(uint64_t key) {
    return static_cast<uint32_t>(ilp_mix64(key));
}

__device__ inline uint32_t ilp_hash_low(uint32_t key) {
    return ilp_mix32(key);
}

__device__ inline void ilp_bloom_bits(uint64_t key, uint32_t* b1, uint32_t* b2) {
    uint64_t h = ilp_mix64(key);
    *b1 = static_cast<uint32_t>(h) & ILP_CHAIN_BLOOM_MASK;
    *b2 = static_cast<uint32_t>(h >> 32) & ILP_CHAIN_BLOOM_MASK;
}

__device__ inline void ilp_bloom_bits(uint32_t key, uint32_t* b1, uint32_t* b2) {
    uint32_t h = ilp_mix32(key);
    *b1 = h & ILP_CHAIN_BLOOM_MASK;
    *b2 = (h >> 14) & ILP_CHAIN_BLOOM_MASK;
}

template <typename PairT>
__device__ inline void ilp_bloom_insert(uint32_t* bloom, PairT key) {
    uint32_t b1, b2;
    ilp_bloom_bits(key, &b1, &b2);
    atomicOr(&bloom[b1 >> 5], 1u << (b1 & 31u));
    atomicOr(&bloom[b2 >> 5], 1u << (b2 & 31u));
}

template <typename PairT>
__device__ inline uint32_t ilp_bloom_may_contain(const uint32_t* bloom, PairT key) {
    uint32_t b1, b2;
    ilp_bloom_bits(key, &b1, &b2);
    uint32_t ok1 = (bloom[b1 >> 5] >> (b1 & 31u)) & 1u;
    uint32_t ok2 = (bloom[b2 >> 5] >> (b2 & 31u)) & 1u;
    return ok1 & ok2;
}

// Convergent across all threads in the launch block.
template <typename PairT>
__device__ inline void ilp_bloom_build_pair(
    const PairT* L_arg0, uint32_t L_rows,
    const PairT* R_arg1, uint32_t R_rows,
    uint32_t* bloom_L0, uint32_t* bloom_R1
) {
    uint32_t tid = threadIdx.x;
    for (uint32_t w = tid; w < ILP_CHAIN_BLOOM_WORDS; w += blockDim.x) {
        bloom_L0[w] = 0u;
        bloom_R1[w] = 0u;
    }
    __syncthreads();
    for (uint32_t i = tid; i < L_rows; i += blockDim.x) {
        ilp_bloom_insert<PairT>(bloom_L0, L_arg0[i]);
    }
    for (uint32_t j = tid; j < R_rows; j += blockDim.x) {
        ilp_bloom_insert<PairT>(bloom_R1, R_arg1[j]);
    }
    __syncthreads();
}

__device__ inline uint32_t ilp_atomic_cas_shared(uint32_t* addr, uint32_t expected, uint32_t desired) {
    return static_cast<uint32_t>(
        atomicCAS(
            reinterpret_cast<unsigned int*>(addr),
            static_cast<unsigned int>(expected),
            static_cast<unsigned int>(desired)));
}

__device__ inline uint64_t ilp_atomic_cas_shared(uint64_t* addr, uint64_t expected, uint64_t desired) {
    return static_cast<uint64_t>(
        atomicCAS(
            reinterpret_cast<unsigned long long*>(addr),
            static_cast<unsigned long long>(expected),
            static_cast<unsigned long long>(desired)));
}

// Lock-free open-addressing insertion into shared_ht[ILP_CHAIN_HT_SIZE].
// Returns 1u on table probe overflow, 0u otherwise. Handles EMPTY_KEY (~0) via
// a dedicated flag so the entire PairT domain is representable without loss.
template <typename PairT>
__device__ inline uint32_t ilp_ht_insert(
    PairT* ht,
    uint32_t* s_has_empty_key,
    uint32_t* s_overflow,
    PairT key
) {
    const PairT empty_key = ~static_cast<PairT>(0);
    if (key == empty_key) {
        atomicOr(s_has_empty_key, 1u);
        return 0u;
    }
    uint32_t slot = ilp_hash_low(key) & ILP_CHAIN_HT_MASK;
    for (uint32_t probe = 0u; probe < ILP_CHAIN_HT_MAX_PROBE; ++probe) {
        PairT prev = ilp_atomic_cas_shared(&ht[slot], empty_key, key);
        if (prev == empty_key || prev == key) return 0u;
        slot = (slot + 1u) & ILP_CHAIN_HT_MASK;
    }
    atomicOr(s_overflow, 1u);
    return 1u;
}

template <typename PairT>
__device__ inline uint32_t ilp_ht_contains(
    const PairT* ht,
    uint32_t has_empty_key,
    PairT key
) {
    const PairT empty_key = ~static_cast<PairT>(0);
    if (key == empty_key) return has_empty_key;
    uint32_t slot = ilp_hash_low(key) & ILP_CHAIN_HT_MASK;
    for (uint32_t probe = 0u; probe < ILP_CHAIN_HT_MAX_PROBE; ++probe) {
        PairT cur = ht[slot];
        if (cur == key) return 1u;
        if (cur == empty_key) return 0u;
        slot = (slot + 1u) & ILP_CHAIN_HT_MASK;
    }
    return 0u;
}

// Coverage predicate for a single (topology, query_pair) against a
// left/right candidate relation. Returns 1u if the head rule covers the
// query pair, 0u otherwise.
//
// Topology templates (docs/plans/2026-04-17-m8-ilp-exact-kernel-design.md):
//   chain:  H(X,Y) :- L(X,Z), R(Z,Y)   ∃ z . (qx, z) ∈ L ∧ (z, qy) ∈ R
//   star:   H(X,Y) :- L(X,Y), R(X,Y)   (qx, qy) ∈ L ∧ (qx, qy) ∈ R
//   fanout: H(X,Y) :- L(X,Z), R(X,Y)   ∃ _ . (qx, _) ∈ L ∧ (qx, qy) ∈ R
//   fanin:  H(X,Y) :- L(X,Y), R(Z,Y)   (qx, qy) ∈ L ∧ ∃ _ . (_, qy) ∈ R
template <typename PairT>
__device__ inline uint32_t ilp_exact_matches_t(
    uint32_t topology,
    const PairT* L_arg0, const PairT* L_arg1, uint32_t L_rows,
    const PairT* R_arg0, const PairT* R_arg1, uint32_t R_rows,
    PairT qx, PairT qy
) {
    if (L_rows == 0u || R_rows == 0u) return 0u;
    if (topology == ILP_EXACT_TOPO_CHAIN) {
        // Early-exit scan of R for qy: skip L entirely if no R row ends at qy,
        // cache up to ILP_CHAIN_SERIAL_R_CACHE join keys in registers/local mem,
        // and restrict fallback scans to [r_first, r_last].
        PairT r_z[ILP_CHAIN_SERIAL_R_CACHE];
        uint32_t r_count = 0u;
        uint32_t r_first = R_rows;
        uint32_t r_last = 0u;
        for (uint32_t j = 0u; j < R_rows; j++) {
            if (R_arg1[j] != qy) continue;
            if (r_count == 0u) r_first = j;
            r_last = j;
            if (r_count < ILP_CHAIN_SERIAL_R_CACHE) r_z[r_count] = R_arg0[j];
            r_count++;
        }
        if (r_count == 0u) return 0u;
        if (r_count <= ILP_CHAIN_SERIAL_R_CACHE) {
            for (uint32_t i = 0u; i < L_rows; i++) {
                if (L_arg0[i] != qx) continue;
                PairT z = L_arg1[i];
                for (uint32_t k = 0u; k < r_count; k++) {
                    if (r_z[k] == z) return 1u;
                }
            }
            return 0u;
        }
        for (uint32_t i = 0u; i < L_rows; i++) {
            if (L_arg0[i] != qx) continue;
            PairT z = L_arg1[i];
            for (uint32_t j = r_first; j <= r_last; j++) {
                if (R_arg1[j] == qy && R_arg0[j] == z) return 1u;
            }
        }
        return 0u;
    }
    if (topology == ILP_EXACT_TOPO_STAR) {
        uint32_t in_L = 0u;
        for (uint32_t i = 0; i < L_rows; i++) {
            if (L_arg0[i] == qx && L_arg1[i] == qy) { in_L = 1u; break; }
        }
        if (!in_L) return 0u;
        for (uint32_t j = 0; j < R_rows; j++) {
            if (R_arg0[j] == qx && R_arg1[j] == qy) return 1u;
        }
        return 0u;
    }
    if (topology == ILP_EXACT_TOPO_FANOUT) {
        uint32_t qx_in_L_arg0 = 0u;
        for (uint32_t i = 0; i < L_rows; i++) {
            if (L_arg0[i] == qx) { qx_in_L_arg0 = 1u; break; }
        }
        if (!qx_in_L_arg0) return 0u;
        for (uint32_t j = 0; j < R_rows; j++) {
            if (R_arg0[j] == qx && R_arg1[j] == qy) return 1u;
        }
        return 0u;
    }
    // ILP_EXACT_TOPO_FANIN
    uint32_t qxqy_in_L = 0u;
    for (uint32_t i = 0; i < L_rows; i++) {
        if (L_arg0[i] == qx && L_arg1[i] == qy) { qxqy_in_L = 1u; break; }
    }
    if (!qxqy_in_L) return 0u;
    for (uint32_t j = 0; j < R_rows; j++) {
        if (R_arg1[j] == qy) return 1u;
    }
    return 0u;
}

// Convergent block-cooperative exact CHAIN counter.
//
// Every __syncthreads() is reached uniformly by all threads in the launch block.
// Four-tier bit-exact pipeline per query (qx, qy):
//   0. O(1) shared Bloom filter precheck on L_arg0(qx) and R_arg1(qy) (0 false negatives).
//   1. Coalesced scan of R building shared open-addressing hash set Z_R(qy);
//      if Z_R(qy) is empty, skip L completely; otherwise probe L in coalesced
//      chunks with O(1) shared lookup and block-wide early exit.
//   2. If Z_R(qy) overflows the 1024-slot hash set, symmetrically build Z_L(qx)
//      and probe R in coalesced chunks with O(1) lookup.
//   3. If both Z_R(qy) and Z_L(qx) overflow, fall back to a coalesced tiled
//      exact join with empty-tile skipping and block-wide early exit.
template <typename PairT>
__device__ inline uint32_t ilp_exact_count_chain_smem(
    const PairT* L_arg0, const PairT* L_arg1, uint32_t L_rows,
    const PairT* R_arg0, const PairT* R_arg1, uint32_t R_rows,
    const PairT* query_arg0, const PairT* query_arg1, uint32_t num_queries,
    PairT* shared_ht,
    const uint32_t* bloom_L0,
    const uint32_t* bloom_R1
) {
    if (L_rows == 0u || R_rows == 0u || num_queries == 0u) return 0u;

    uint32_t tid = threadIdx.x;
    uint32_t local_count = 0u;
    const PairT empty_key = ~static_cast<PairT>(0);

    __shared__ uint32_t s_r_has_empty;
    __shared__ uint32_t s_r_overflow;
    __shared__ uint32_t s_l_has_empty;
    __shared__ uint32_t s_l_overflow;
    __shared__ uint32_t s_tile_count;

    for (uint32_t q = 0u; q < num_queries; q++) {
        PairT qx = query_arg0[q];
        PairT qy = query_arg1[q];

        // Tier 0: uniform O(1) Bloom precheck (zero global reads and zero barriers on miss).
        if (!ilp_bloom_may_contain<PairT>(bloom_R1, qy) ||
            !ilp_bloom_may_contain<PairT>(bloom_L0, qx)) {
            continue;
        }

        uint32_t matched = 0u;

        // Tier 1: build deduplicated Z_R(qy) hash set in shared memory.
        for (uint32_t k = tid; k < ILP_CHAIN_HT_SIZE; k += blockDim.x) {
            shared_ht[k] = empty_key;
        }
        if (tid == 0u) {
            s_r_has_empty = 0u;
            s_r_overflow = 0u;
            s_l_has_empty = 0u;
            s_l_overflow = 0u;
            s_tile_count = 0u;
        }
        __syncthreads();

        uint32_t found_local = 0u;
        for (uint32_t j = tid; j < R_rows; j += blockDim.x) {
            if (R_arg1[j] != qy) continue;
            found_local = 1u;
            if (ilp_ht_insert<PairT>(shared_ht, &s_r_has_empty, &s_r_overflow, R_arg0[j])) {
                break;
            }
        }
        const int r_found = __syncthreads_or(found_local != 0u);

        if (r_found) {
            if (!s_r_overflow) {
                // Coalesced scan of L with O(1) shared lookup and race-free
                // single-barrier block-wide early exit via __syncthreads_or.
                const uint32_t has_empty = s_r_has_empty;
                for (uint32_t base = 0u; base < L_rows; base += ILP_CHAIN_SCAN_CHUNK) {
                    uint32_t end = base + ILP_CHAIN_SCAN_CHUNK;
                    if (end > L_rows) end = L_rows;
                    uint32_t local_match = 0u;
                    for (uint32_t i = base + tid; i < end; i += blockDim.x) {
                        if (L_arg0[i] == qx && ilp_ht_contains<PairT>(shared_ht, has_empty, L_arg1[i])) {
                            local_match = 1u;
                            break;
                        }
                    }
                    if (__syncthreads_or(local_match != 0u)) {
                        matched = 1u;
                        break;
                    }
                }
            } else {
                // Tier 2: Z_R(qy) overflowed -> symmetrically build Z_L(qx) in shared memory.
                for (uint32_t k = tid; k < ILP_CHAIN_HT_SIZE; k += blockDim.x) {
                    shared_ht[k] = empty_key;
                }
                __syncthreads();

                found_local = 0u;
                for (uint32_t i = tid; i < L_rows; i += blockDim.x) {
                    if (L_arg0[i] != qx) continue;
                    found_local = 1u;
                    if (ilp_ht_insert<PairT>(shared_ht, &s_l_has_empty, &s_l_overflow, L_arg1[i])) {
                        break;
                    }
                }
                const int l_found = __syncthreads_or(found_local != 0u);

                if (l_found) {
                    if (!s_l_overflow) {
                        const uint32_t has_empty = s_l_has_empty;
                        for (uint32_t base = 0u; base < R_rows; base += ILP_CHAIN_SCAN_CHUNK) {
                            uint32_t end = base + ILP_CHAIN_SCAN_CHUNK;
                            if (end > R_rows) end = R_rows;
                            uint32_t local_match = 0u;
                            for (uint32_t j = base + tid; j < end; j += blockDim.x) {
                                if (R_arg1[j] == qy && ilp_ht_contains<PairT>(shared_ht, has_empty, R_arg0[j])) {
                                    local_match = 1u;
                                    break;
                                }
                            }
                            if (__syncthreads_or(local_match != 0u)) {
                                matched = 1u;
                                break;
                            }
                        }
                    } else {
                        // Tier 3: both Z_R(qy) and Z_L(qx) overflowed -> coalesced exact tile fallback.
                        for (uint32_t tile = 0u; tile < L_rows; tile += ILP_CHAIN_FALLBACK_TILE) {
                            if (tid == 0u) s_tile_count = 0u;
                            __syncthreads();
                            uint32_t tile_end = tile + ILP_CHAIN_FALLBACK_TILE;
                            if (tile_end > L_rows) tile_end = L_rows;
                            for (uint32_t i = tile + tid; i < tile_end; i += blockDim.x) {
                                if (L_arg0[i] == qx) {
                                    uint32_t pos = atomicAdd(&s_tile_count, 1u);
                                    shared_ht[pos] = L_arg1[i];
                                }
                            }
                            __syncthreads();
                            uint32_t tile_count = s_tile_count;
                            uint32_t local_match = 0u;
                            if (tile_count > 0u) {
                                for (uint32_t j = tid; j < R_rows && !local_match; j += blockDim.x) {
                                    if (R_arg1[j] != qy) continue;
                                    PairT rz = R_arg0[j];
                                    for (uint32_t k = 0u; k < tile_count; ++k) {
                                        if (shared_ht[k] == rz) {
                                            local_match = 1u;
                                            break;
                                        }
                                    }
                                }
                            }
                            if (__syncthreads_or(local_match != 0u)) {
                                matched = 1u;
                                break;
                            }
                        }
                    }
                }
            }
        }

        if (tid == 0u) local_count += matched;
        // Convergent end-of-query barrier before next query resets shared state.
        __syncthreads();
    }

    return local_count;
}

// Batched scoring kernel.
//
// Launch geometry:
//   grid  = (C, C, 4)          — (L, R, topology)
//   block = (ILP_EXACT_BLOCK_SIZE, 1, 1)
//
// Each block writes exactly one slot each in `pos_covered` and `neg_covered`:
//   slot = topology * (C * C) + L * C + R
//
// Host-side invariants (validated in xlog-induce):
//   cand_arg0 / cand_arg1 : concatenated u64 columns, total `cand_offsets[C]` rows.
//   cand_offsets          : exclusive prefix sum; cand_offsets[0] = 0, cand_offsets[C] = total_rows.
//   pos_arg0 / pos_arg1   : u64 columns, num_pos rows.
//   neg_arg0 / neg_arg1   : u64 columns, num_neg rows (may be 0).
//   pos_covered / neg_covered : u32 arrays of length 4 * C * C, caller-zeroed not required
//                              (kernel writes every slot exactly once).
extern "C" __global__ void ilp_exact_score(
    const uint64_t* cand_arg0,
    const uint64_t* cand_arg1,
    const uint32_t* cand_offsets,
    uint32_t C,
    const uint64_t* pos_arg0,
    const uint64_t* pos_arg1,
    uint32_t num_pos,
    const uint64_t* neg_arg0,
    const uint64_t* neg_arg1,
    uint32_t num_neg,
    uint32_t* pos_covered,
    uint32_t* neg_covered
) {
    uint32_t L = blockIdx.x;
    uint32_t R = blockIdx.y;
    uint32_t topology = blockIdx.z;
    uint32_t tid = threadIdx.x;

    // Relation row slices.
    uint32_t L_off = cand_offsets[L];
    uint32_t L_rows = cand_offsets[L + 1] - L_off;
    uint32_t R_off = cand_offsets[R];
    uint32_t R_rows = cand_offsets[R + 1] - R_off;

    const uint64_t* L_a0 = cand_arg0 + L_off;
    const uint64_t* L_a1 = cand_arg1 + L_off;
    const uint64_t* R_a0 = cand_arg0 + R_off;
    const uint64_t* R_a1 = cand_arg1 + R_off;

    __shared__ uint32_t bloom_L0[ILP_CHAIN_BLOOM_WORDS];
    __shared__ uint32_t bloom_R1[ILP_CHAIN_BLOOM_WORDS];
    const bool use_chain_bloom = (topology == ILP_EXACT_TOPO_CHAIN) &&
        (L_rows > 0u) && (R_rows > 0u) && ((num_pos > 0u) || (num_neg > 0u));
    if (use_chain_bloom) {
        ilp_bloom_build_pair<uint64_t>(L_a0, L_rows, R_a1, R_rows, bloom_L0, bloom_R1);
    }

    // Per-thread stripe over queries (positives then negatives).
    uint32_t local_pos = 0u;
    uint32_t local_neg = 0u;
    if (L_rows > 0u && R_rows > 0u) {
        for (uint32_t q = tid; q < num_pos; q += blockDim.x) {
            uint64_t qx = pos_arg0[q];
            uint64_t qy = pos_arg1[q];
            if (use_chain_bloom &&
                (!ilp_bloom_may_contain<uint64_t>(bloom_R1, qy) ||
                 !ilp_bloom_may_contain<uint64_t>(bloom_L0, qx))) {
                continue;
            }
            local_pos += ilp_exact_matches_t<uint64_t>(
                topology, L_a0, L_a1, L_rows, R_a0, R_a1, R_rows, qx, qy);
        }
        for (uint32_t q = tid; q < num_neg; q += blockDim.x) {
            uint64_t qx = neg_arg0[q];
            uint64_t qy = neg_arg1[q];
            if (use_chain_bloom &&
                (!ilp_bloom_may_contain<uint64_t>(bloom_R1, qy) ||
                 !ilp_bloom_may_contain<uint64_t>(bloom_L0, qx))) {
                continue;
            }
            local_neg += ilp_exact_matches_t<uint64_t>(
                topology, L_a0, L_a1, L_rows, R_a0, R_a1, R_rows, qx, qy);
        }
    }

    // Block reduction (pair-halving, sequential — deterministic by
    // construction).
    __shared__ uint32_t pos_scratch[ILP_EXACT_BLOCK_SIZE];
    __shared__ uint32_t neg_scratch[ILP_EXACT_BLOCK_SIZE];
    pos_scratch[tid] = local_pos;
    neg_scratch[tid] = local_neg;
    __syncthreads();

    for (uint32_t s = blockDim.x / 2u; s > 0u; s >>= 1u) {
        if (tid < s) {
            pos_scratch[tid] += pos_scratch[tid + s];
            neg_scratch[tid] += neg_scratch[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0u) {
        uint32_t slot = topology * (C * C) + L * C + R;
        pos_covered[slot] = pos_scratch[0];
        neg_covered[slot] = neg_scratch[0];
    }
}

extern "C" __global__ void ilp_exact_score_u32(
    const uint32_t* cand_arg0,
    const uint32_t* cand_arg1,
    const uint32_t* cand_offsets,
    uint32_t C,
    const uint32_t* pos_arg0,
    const uint32_t* pos_arg1,
    uint32_t num_pos,
    const uint32_t* neg_arg0,
    const uint32_t* neg_arg1,
    uint32_t num_neg,
    uint32_t* pos_covered,
    uint32_t* neg_covered
) {
    uint32_t L = blockIdx.x;
    uint32_t R = blockIdx.y;
    uint32_t topology = blockIdx.z;
    uint32_t tid = threadIdx.x;

    uint32_t L_off = cand_offsets[L];
    uint32_t L_rows = cand_offsets[L + 1] - L_off;
    uint32_t R_off = cand_offsets[R];
    uint32_t R_rows = cand_offsets[R + 1] - R_off;

    const uint32_t* L_a0 = cand_arg0 + L_off;
    const uint32_t* L_a1 = cand_arg1 + L_off;
    const uint32_t* R_a0 = cand_arg0 + R_off;
    const uint32_t* R_a1 = cand_arg1 + R_off;

    __shared__ uint32_t bloom_L0[ILP_CHAIN_BLOOM_WORDS];
    __shared__ uint32_t bloom_R1[ILP_CHAIN_BLOOM_WORDS];
    const bool use_chain_bloom = (topology == ILP_EXACT_TOPO_CHAIN) &&
        (L_rows > 0u) && (R_rows > 0u) && ((num_pos > 0u) || (num_neg > 0u));
    if (use_chain_bloom) {
        ilp_bloom_build_pair<uint32_t>(L_a0, L_rows, R_a1, R_rows, bloom_L0, bloom_R1);
    }

    uint32_t local_pos = 0u;
    uint32_t local_neg = 0u;
    if (L_rows > 0u && R_rows > 0u) {
        for (uint32_t q = tid; q < num_pos; q += blockDim.x) {
            uint32_t qx = pos_arg0[q];
            uint32_t qy = pos_arg1[q];
            if (use_chain_bloom &&
                (!ilp_bloom_may_contain<uint32_t>(bloom_R1, qy) ||
                 !ilp_bloom_may_contain<uint32_t>(bloom_L0, qx))) {
                continue;
            }
            local_pos += ilp_exact_matches_t<uint32_t>(
                topology, L_a0, L_a1, L_rows, R_a0, R_a1, R_rows, qx, qy);
        }
        for (uint32_t q = tid; q < num_neg; q += blockDim.x) {
            uint32_t qx = neg_arg0[q];
            uint32_t qy = neg_arg1[q];
            if (use_chain_bloom &&
                (!ilp_bloom_may_contain<uint32_t>(bloom_R1, qy) ||
                 !ilp_bloom_may_contain<uint32_t>(bloom_L0, qx))) {
                continue;
            }
            local_neg += ilp_exact_matches_t<uint32_t>(
                topology, L_a0, L_a1, L_rows, R_a0, R_a1, R_rows, qx, qy);
        }
    }

    __shared__ uint32_t pos_scratch[ILP_EXACT_BLOCK_SIZE];
    __shared__ uint32_t neg_scratch[ILP_EXACT_BLOCK_SIZE];
    pos_scratch[tid] = local_pos;
    neg_scratch[tid] = local_neg;
    __syncthreads();

    for (uint32_t s = blockDim.x / 2u; s > 0u; s >>= 1u) {
        if (tid < s) {
            pos_scratch[tid] += pos_scratch[tid + s];
            neg_scratch[tid] += neg_scratch[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0u) {
        uint32_t slot = topology * (C * C) + L * C + R;
        pos_covered[slot] = pos_scratch[0];
        neg_covered[slot] = neg_scratch[0];
    }
}

extern "C" __global__ void ilp_exact_score_chain_smem(
    const uint64_t* cand_arg0,
    const uint64_t* cand_arg1,
    const uint32_t* cand_offsets,
    uint32_t C,
    const uint64_t* pos_arg0,
    const uint64_t* pos_arg1,
    uint32_t num_pos,
    const uint64_t* neg_arg0,
    const uint64_t* neg_arg1,
    uint32_t num_neg,
    uint32_t* pos_covered,
    uint32_t* neg_covered
) {
    uint32_t L = blockIdx.x;
    uint32_t R = blockIdx.y;
    uint32_t topology = blockIdx.z;
    uint32_t tid = threadIdx.x;

    uint32_t L_off = cand_offsets[L];
    uint32_t L_rows = cand_offsets[L + 1] - L_off;
    uint32_t R_off = cand_offsets[R];
    uint32_t R_rows = cand_offsets[R + 1] - R_off;

    const uint64_t* L_a0 = cand_arg0 + L_off;
    const uint64_t* L_a1 = cand_arg1 + L_off;
    const uint64_t* R_a0 = cand_arg0 + R_off;
    const uint64_t* R_a1 = cand_arg1 + R_off;

    extern __shared__ unsigned char ilp_exact_chain_smem_bytes[];
    uint64_t* shared_ht = reinterpret_cast<uint64_t*>(ilp_exact_chain_smem_bytes);
    uint32_t* bloom_L0 = reinterpret_cast<uint32_t*>(shared_ht + ILP_CHAIN_HT_SIZE);
    uint32_t* bloom_R1 = bloom_L0 + ILP_CHAIN_BLOOM_WORDS;

    uint32_t local_pos = 0u;
    uint32_t local_neg = 0u;
    if (L_rows > 0u && R_rows > 0u) {
        if (topology == ILP_EXACT_TOPO_DIAG_PROJ) {
            if (q_ctx.qx == q_ctx.qy && L.rows > 0u) {
                ilp_soft_disj_filtered_backward_f64(
                    L, 1u, q_ctx, grad_a, out_grad_fact_probs + l_off);
            }
            continue;
        }
        if (topology == ILP_EXACT_TOPO_CHAIN) {
            if (num_pos > 0u || num_neg > 0u) {
                ilp_bloom_build_pair<uint64_t>(L_a0, L_rows, R_a1, R_rows, bloom_L0, bloom_R1);
            }
            local_pos = ilp_exact_count_chain_smem<uint64_t>(
                L_a0, L_a1, L_rows, R_a0, R_a1, R_rows,
                pos_arg0, pos_arg1, num_pos, shared_ht, bloom_L0, bloom_R1);
            local_neg = ilp_exact_count_chain_smem<uint64_t>(
                L_a0, L_a1, L_rows, R_a0, R_a1, R_rows,
                neg_arg0, neg_arg1, num_neg, shared_ht, bloom_L0, bloom_R1);
        } else {
            for (uint32_t q = tid; q < num_pos; q += blockDim.x) {
                local_pos += ilp_exact_matches_t<uint64_t>(
                    topology, L_a0, L_a1, L_rows, R_a0, R_a1, R_rows,
                    pos_arg0[q], pos_arg1[q]);
            }
            for (uint32_t q = tid; q < num_neg; q += blockDim.x) {
                local_neg += ilp_exact_matches_t<uint64_t>(
                    topology, L_a0, L_a1, L_rows, R_a0, R_a1, R_rows,
                    neg_arg0[q], neg_arg1[q]);
            }
        }
    }

    __shared__ uint32_t pos_scratch[ILP_EXACT_BLOCK_SIZE];
    __shared__ uint32_t neg_scratch[ILP_EXACT_BLOCK_SIZE];
    pos_scratch[tid] = local_pos;
    neg_scratch[tid] = local_neg;
    __syncthreads();

    for (uint32_t s = blockDim.x / 2u; s > 0u; s >>= 1u) {
        if (tid < s) {
            pos_scratch[tid] += pos_scratch[tid + s];
            neg_scratch[tid] += neg_scratch[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0u) {
        uint32_t slot = topology * (C * C) + L * C + R;
        pos_covered[slot] = pos_scratch[0];
        neg_covered[slot] = neg_scratch[0];
    }
}

extern "C" __global__ void ilp_exact_score_chain_smem_u32(
    const uint32_t* cand_arg0,
    const uint32_t* cand_arg1,
    const uint32_t* cand_offsets,
    uint32_t C,
    const uint32_t* pos_arg0,
    const uint32_t* pos_arg1,
    uint32_t num_pos,
    const uint32_t* neg_arg0,
    const uint32_t* neg_arg1,
    uint32_t num_neg,
    uint32_t* pos_covered,
    uint32_t* neg_covered
) {
    uint32_t L = blockIdx.x;
    uint32_t R = blockIdx.y;
    uint32_t topology = blockIdx.z;
    uint32_t tid = threadIdx.x;

    uint32_t L_off = cand_offsets[L];
    uint32_t L_rows = cand_offsets[L + 1] - L_off;
    uint32_t R_off = cand_offsets[R];
    uint32_t R_rows = cand_offsets[R + 1] - R_off;

    const uint32_t* L_a0 = cand_arg0 + L_off;
    const uint32_t* L_a1 = cand_arg1 + L_off;
    const uint32_t* R_a0 = cand_arg0 + R_off;
    const uint32_t* R_a1 = cand_arg1 + R_off;

    extern __shared__ unsigned char ilp_exact_chain_smem_bytes[];
    uint32_t* shared_ht = reinterpret_cast<uint32_t*>(ilp_exact_chain_smem_bytes);
    uint32_t* bloom_L0 = shared_ht + ILP_CHAIN_HT_SIZE;
    uint32_t* bloom_R1 = bloom_L0 + ILP_CHAIN_BLOOM_WORDS;

    uint32_t local_pos = 0u;
    uint32_t local_neg = 0u;
    if (L_rows > 0u && R_rows > 0u) {
        if (topology == ILP_EXACT_TOPO_DIAG_PROJ) {
            if (q_ctx.qx == q_ctx.qy && L.rows > 0u) {
                ilp_soft_disj_filtered_backward_f64(
                    L, 1u, q_ctx, grad_a, out_grad_fact_probs + l_off);
            }
            continue;
        }
        if (topology == ILP_EXACT_TOPO_CHAIN) {
            if (num_pos > 0u || num_neg > 0u) {
                ilp_bloom_build_pair<uint32_t>(L_a0, L_rows, R_a1, R_rows, bloom_L0, bloom_R1);
            }
            local_pos = ilp_exact_count_chain_smem<uint32_t>(
                L_a0, L_a1, L_rows, R_a0, R_a1, R_rows,
                pos_arg0, pos_arg1, num_pos, shared_ht, bloom_L0, bloom_R1);
            local_neg = ilp_exact_count_chain_smem<uint32_t>(
                L_a0, L_a1, L_rows, R_a0, R_a1, R_rows,
                neg_arg0, neg_arg1, num_neg, shared_ht, bloom_L0, bloom_R1);
        } else {
            for (uint32_t q = tid; q < num_pos; q += blockDim.x) {
                local_pos += ilp_exact_matches_t<uint32_t>(
                    topology, L_a0, L_a1, L_rows, R_a0, R_a1, R_rows,
                    pos_arg0[q], pos_arg1[q]);
            }
            for (uint32_t q = tid; q < num_neg; q += blockDim.x) {
                local_neg += ilp_exact_matches_t<uint32_t>(
                    topology, L_a0, L_a1, L_rows, R_a0, R_a1, R_rows,
                    neg_arg0[q], neg_arg1[q]);
            }
        }
    }

    __shared__ uint32_t pos_scratch[ILP_EXACT_BLOCK_SIZE];
    __shared__ uint32_t neg_scratch[ILP_EXACT_BLOCK_SIZE];
    pos_scratch[tid] = local_pos;
    neg_scratch[tid] = local_neg;
    __syncthreads();

    for (uint32_t s = blockDim.x / 2u; s > 0u; s >>= 1u) {
        if (tid < s) {
            pos_scratch[tid] += pos_scratch[tid + s];
            neg_scratch[tid] += neg_scratch[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0u) {
        uint32_t slot = topology * (C * C) + L * C + R;
        pos_covered[slot] = pos_scratch[0];
        neg_covered[slot] = neg_scratch[0];
    }
}

#define ILP_EXACT_TOPK_FIELDS 9u

struct IlpExactRankedCandidate {
    uint32_t valid;
    uint32_t left;
    uint32_t right;
    uint32_t pos;
    uint32_t neg;
};

__device__ inline uint32_t ilp_exact_key_before(
    uint32_t a_pos,
    uint32_t a_neg,
    uint32_t a_left,
    uint32_t a_right,
    uint32_t b_pos,
    uint32_t b_neg,
    uint32_t b_left,
    uint32_t b_right
) {
    if (a_pos != b_pos) return a_pos > b_pos;
    if (a_neg != b_neg) return a_neg < b_neg;
    if (a_left != b_left) return a_left < b_left;
    return a_right < b_right;
}

__device__ inline IlpExactRankedCandidate ilp_exact_find_ranked_candidate(
    const uint32_t* pos_covered,
    const uint32_t* neg_covered,
    uint32_t C,
    uint32_t topology,
    uint32_t target_rank
) {
    IlpExactRankedCandidate previous;
    previous.valid = 0u;
    previous.left = 0u;
    previous.right = 0u;
    previous.pos = 0u;
    previous.neg = 0u;

    IlpExactRankedCandidate best;
    best.valid = 0u;
    best.left = 0u;
    best.right = 0u;
    best.pos = 0u;
    best.neg = 0u;

    for (uint32_t rank = 0u; rank <= target_rank; rank++) {
        best.valid = 0u;
        for (uint32_t left = 0u; left < C; left++) {
            for (uint32_t right = 0u; right < C; right++) {
                uint32_t slot = topology * (C * C) + left * C + right;
                uint32_t pos = pos_covered[slot];
                uint32_t neg = neg_covered[slot];
                if (pos == 0u) continue;
                if (previous.valid &&
                    !ilp_exact_key_before(
                        previous.pos, previous.neg, previous.left, previous.right,
                        pos, neg, left, right)) {
                    continue;
                }
                if (!best.valid ||
                    ilp_exact_key_before(
                        pos, neg, left, right,
                        best.pos, best.neg, best.left, best.right)) {
                    best.valid = 1u;
                    best.left = left;
                    best.right = right;
                    best.pos = pos;
                    best.neg = neg;
                }
            }
        }
        if (!best.valid) return best;
        previous = best;
    }

    return best;
}

extern "C" __global__ void ilp_exact_select_topk(
    const uint32_t* pos_covered,
    const uint32_t* neg_covered,
    uint32_t C,
    uint32_t k_per_topology,
    uint32_t* selected
) {
    uint32_t topology = blockIdx.x;
    if (topology >= 4u) return;

    for (uint32_t rank = 0u; rank < k_per_topology; rank++) {
        uint32_t out = (topology * k_per_topology + rank) * ILP_EXACT_TOPK_FIELDS;
        for (uint32_t field = 0u; field < ILP_EXACT_TOPK_FIELDS; field++) {
            selected[out + field] = 0u;
        }

        IlpExactRankedCandidate current =
            ilp_exact_find_ranked_candidate(pos_covered, neg_covered, C, topology, rank);
        if (!current.valid) continue;

        IlpExactRankedCandidate next =
            ilp_exact_find_ranked_candidate(pos_covered, neg_covered, C, topology, rank + 1u);
        uint32_t tie_count = 0u;
        for (uint32_t left = 0u; left < C; left++) {
            for (uint32_t right = 0u; right < C; right++) {
                uint32_t slot = topology * (C * C) + left * C + right;
                if (pos_covered[slot] == current.pos && neg_covered[slot] == current.neg) {
                    tie_count++;
                }
            }
        }

        selected[out + 0u] = topology;
        selected[out + 1u] = current.left;
        selected[out + 2u] = current.right;
        selected[out + 3u] = current.pos;
        selected[out + 4u] = current.neg;
        selected[out + 5u] = rank;
        selected[out + 6u] = next.valid ? next.pos : 0u;
        selected[out + 7u] = next.valid ? next.neg : 0u;
        selected[out + 8u] = tie_count;
    }
}

// ── Differentiable soft-ILP candidate scoring ────────────────────────────────
//
// Semantics tags must match `xlog_cuda::IlpSoftSemantics::tag()`.
#define ILP_SOFT_SEMANTICS_NOISY_OR           0u
#define ILP_SOFT_SEMANTICS_GODEL_MAX_MIN      1u
#define ILP_SOFT_SEMANTICS_SMOOTH_MAX_PRODUCT 2u
#define ILP_SOFT_METRIC_FIELDS                3u
#define ILP_SOFT_BCE_EPS                      1e-12

__device__ inline double ilp_soft_conj_f64(uint32_t semantics, double a, double b) {
    if (semantics == ILP_SOFT_SEMANTICS_GODEL_MAX_MIN) {
        return fmin(a, b);
    }
    return a * b;
}

__device__ inline double ilp_soft_disj_filtered_f64(
    const uint64_t* a0,
    const uint64_t* a1,
    const double* probs,
    uint32_t rows,
    uint32_t match_mode,
    uint64_t qx,
    uint64_t qy,
    uint32_t semantics,
    double beta
) {
    if (semantics == ILP_SOFT_SEMANTICS_NOISY_OR) {
        double prod_not = 1.0;
        for (uint32_t i = 0; i < rows; i++) {
            bool matched = (match_mode == 0u) ? (a0[i] == qx && a1[i] == qy)
                         : (match_mode == 1u) ? (a0[i] == qx)
                                              : (a1[i] == qy);
            if (matched) {
                prod_not *= (1.0 - probs[i]);
            }
        }
        return 1.0 - prod_not;
    }
    if (semantics == ILP_SOFT_SEMANTICS_GODEL_MAX_MIN) {
        double best = 0.0;
        for (uint32_t i = 0; i < rows; i++) {
            bool matched = (match_mode == 0u) ? (a0[i] == qx && a1[i] == qy)
                         : (match_mode == 1u) ? (a0[i] == qx)
                                              : (a1[i] == qy);
            if (matched) {
                best = fmax(best, probs[i]);
            }
        }
        return best;
    }
    // Bounded Boltzmann weighted average (always in [0, 1], overflow-safe for any beta > 0).
    double max_p = -1.0;
    uint32_t has_any = 0u;
    for (uint32_t i = 0; i < rows; i++) {
        bool matched = (match_mode == 0u) ? (a0[i] == qx && a1[i] == qy)
                     : (match_mode == 1u) ? (a0[i] == qx)
                                          : (a1[i] == qy);
        if (matched) {
            double p = probs[i];
            if (!has_any || p > max_p) {
                max_p = p;
                has_any = 1u;
            }
        }
    }
    if (!has_any) {
        return 0.0;
    }
    double z = 0.0;
    double num = 0.0;
    for (uint32_t i = 0; i < rows; i++) {
        bool matched = (match_mode == 0u) ? (a0[i] == qx && a1[i] == qy)
                     : (match_mode == 1u) ? (a0[i] == qx)
                                          : (a1[i] == qy);
        if (matched) {
            double p = probs[i];
            double w = exp(beta * (p - max_p));
            z += w;
            num += w * p;
        }
    }
    return (z > 0.0) ? (num / z) : 0.0;
}

__device__ inline double ilp_soft_eval_diag_proj_f64(
    const uint64_t* L_a0,
    const uint64_t* L_a1,
    const double* L_p,
    uint32_t L_rows,
    uint64_t qx,
    uint64_t qy,
    uint32_t semantics,
    double beta
) {
    if (L_rows == 0u || qx != qy) {
        return 0.0;
    }
    return ilp_soft_disj_filtered_f64(
        L_a0, L_a1, L_p, L_rows, 1u, qx, qy, semantics, beta);
}

__device__ inline double ilp_soft_eval_query_f64(
    uint32_t topology,
    const uint64_t* L_a0,
    const uint64_t* L_a1,
    const double* L_p,
    uint32_t L_rows,
    const uint64_t* R_a0,
    const uint64_t* R_a1,
    const double* R_p,
    uint32_t R_rows,
    uint64_t qx,
    uint64_t qy,
    uint32_t semantics,
    double beta
) {
    if (topology == ILP_EXACT_TOPO_DIAG_PROJ) {
        return ilp_soft_eval_diag_proj_f64(L_a0, L_a1, L_p, L_rows, qx, qy, semantics, beta);
    }
    if (L_rows == 0u || R_rows == 0u) {
        return 0.0;
    }
    if (topology == ILP_EXACT_TOPO_CHAIN) {
        // Early-exit scan of R for qy preserving exact ascending j order
        // (0-ULP IEEE-754 parity across all three soft semantics).
        uint32_t r_idx[ILP_CHAIN_SERIAL_R_CACHE];
        uint32_t r_count = 0u;
        uint32_t r_first = R_rows;
        uint32_t r_last = 0u;
        for (uint32_t j = 0u; j < R_rows; j++) {
            if (R_a1[j] != qy) continue;
            if (r_count == 0u) r_first = j;
            r_last = j;
            if (r_count < ILP_CHAIN_SERIAL_R_CACHE) r_idx[r_count] = j;
            r_count++;
        }
        if (r_count == 0u) {
            return 0.0;
        }
        if (semantics == ILP_SOFT_SEMANTICS_NOISY_OR) {
            double prod_not = 1.0;
            if (r_count <= ILP_CHAIN_SERIAL_R_CACHE) {
                for (uint32_t i = 0u; i < L_rows; i++) {
                    if (L_a0[i] != qx) continue;
                    uint64_t z = L_a1[i];
                    double pl = L_p[i];
                    for (uint32_t k = 0u; k < r_count; k++) {
                        uint32_t j = r_idx[k];
                        if (R_a0[j] == z) {
                            prod_not *= (1.0 - (pl * R_p[j]));
                        }
                    }
                }
            } else {
                for (uint32_t i = 0u; i < L_rows; i++) {
                    if (L_a0[i] != qx) continue;
                    uint64_t z = L_a1[i];
                    double pl = L_p[i];
                    for (uint32_t j = r_first; j <= r_last; j++) {
                        if (R_a1[j] == qy && R_a0[j] == z) {
                            prod_not *= (1.0 - (pl * R_p[j]));
                        }
                    }
                }
            }
            return 1.0 - prod_not;
        }
        if (semantics == ILP_SOFT_SEMANTICS_GODEL_MAX_MIN) {
            double best = 0.0;
            if (r_count <= ILP_CHAIN_SERIAL_R_CACHE) {
                for (uint32_t i = 0u; i < L_rows; i++) {
                    if (L_a0[i] != qx) continue;
                    uint64_t z = L_a1[i];
                    double pl = L_p[i];
                    for (uint32_t k = 0u; k < r_count; k++) {
                        uint32_t j = r_idx[k];
                        if (R_a0[j] == z) {
                            best = fmax(best, fmin(pl, R_p[j]));
                        }
                    }
                }
            } else {
                for (uint32_t i = 0u; i < L_rows; i++) {
                    if (L_a0[i] != qx) continue;
                    uint64_t z = L_a1[i];
                    double pl = L_p[i];
                    for (uint32_t j = r_first; j <= r_last; j++) {
                        if (R_a1[j] == qy && R_a0[j] == z) {
                            best = fmax(best, fmin(pl, R_p[j]));
                        }
                    }
                }
            }
            return best;
        }
        // SmoothMaxProduct over join witnesses.
        double max_s = -1.0;
        uint32_t has_any = 0u;
        if (r_count <= ILP_CHAIN_SERIAL_R_CACHE) {
            for (uint32_t i = 0u; i < L_rows; i++) {
                if (L_a0[i] != qx) continue;
                uint64_t z = L_a1[i];
                double pl = L_p[i];
                for (uint32_t k = 0u; k < r_count; k++) {
                    uint32_t j = r_idx[k];
                    if (R_a0[j] == z) {
                        double s = pl * R_p[j];
                        if (!has_any || s > max_s) {
                            max_s = s;
                            has_any = 1u;
                        }
                    }
                }
            }
        } else {
            for (uint32_t i = 0u; i < L_rows; i++) {
                if (L_a0[i] != qx) continue;
                uint64_t z = L_a1[i];
                double pl = L_p[i];
                for (uint32_t j = r_first; j <= r_last; j++) {
                    if (R_a1[j] == qy && R_a0[j] == z) {
                        double s = pl * R_p[j];
                        if (!has_any || s > max_s) {
                            max_s = s;
                            has_any = 1u;
                        }
                    }
                }
            }
        }
        if (!has_any) {
            return 0.0;
        }
        double z_sum = 0.0;
        double num = 0.0;
        if (r_count <= ILP_CHAIN_SERIAL_R_CACHE) {
            for (uint32_t i = 0u; i < L_rows; i++) {
                if (L_a0[i] != qx) continue;
                uint64_t z = L_a1[i];
                double pl = L_p[i];
                for (uint32_t k = 0u; k < r_count; k++) {
                    uint32_t j = r_idx[k];
                    if (R_a0[j] == z) {
                        double s = pl * R_p[j];
                        double w = exp(beta * (s - max_s));
                        z_sum += w;
                        num += w * s;
                    }
                }
            }
        } else {
            for (uint32_t i = 0u; i < L_rows; i++) {
                if (L_a0[i] != qx) continue;
                uint64_t z = L_a1[i];
                double pl = L_p[i];
                for (uint32_t j = r_first; j <= r_last; j++) {
                    if (R_a1[j] == qy && R_a0[j] == z) {
                        double s = pl * R_p[j];
                        double w = exp(beta * (s - max_s));
                        z_sum += w;
                        num += w * s;
                    }
                }
            }
        }
        return (z_sum > 0.0) ? (num / z_sum) : 0.0;
    }

    // Factorized existential + conjunction for Star, Fanout, and Fanin.
    uint32_t left_mode = (topology == ILP_EXACT_TOPO_FANOUT) ? 1u : 0u;
    uint32_t right_mode = (topology == ILP_EXACT_TOPO_FANIN) ? 2u : 0u;
    double pl = ilp_soft_disj_filtered_f64(
        L_a0, L_a1, L_p, L_rows, left_mode, qx, qy, semantics, beta);
    if (pl == 0.0) {
        return 0.0;
    }
    double pr = ilp_soft_disj_filtered_f64(
        R_a0, R_a1, R_p, R_rows, right_mode, qx, qy, semantics, beta);
    return ilp_soft_conj_f64(semantics, pl, pr);
}

__device__ inline double ilp_soft_bce_term_f64(double p, double label) {
    double p_clamped = fmin(fmax(p, 0.0), 1.0);
    double p_eff = (1.0 - 2.0 * ILP_SOFT_BCE_EPS) * p_clamped + ILP_SOFT_BCE_EPS;
    return -(label * log(p_eff) + (1.0 - label) * log(1.0 - p_eff));
}

__device__ inline double ilp_soft_bce_grad_f64(double p, double label) {
    double p_clamped = fmin(fmax(p, 0.0), 1.0);
    double scale = 1.0 - 2.0 * ILP_SOFT_BCE_EPS;
    double p_eff = scale * p_clamped + ILP_SOFT_BCE_EPS;
    return scale * ((1.0 - label) / (1.0 - p_eff) - label / p_eff);
}

// Batched differentiable soft-ILP candidate scoring kernel.
//
// Launch geometry:
//   grid  = (C, C, 4)          — (L, R, topology)
//   block = (ILP_EXACT_BLOCK_SIZE, 1, 1)
//
// Writes three f64 metrics per slot `slot = topology * (C * C) + L * C + R`
// into `out_metrics`:
//   out_metrics[slot * 3 + 0] = expected positive coverage
//   out_metrics[slot * 3 + 1] = expected negative coverage
//   out_metrics[slot * 3 + 2] = mean smoothed binary cross-entropy loss
extern "C" __global__ void ilp_soft_score_f64(
    const uint64_t* cand_arg0,
    const uint64_t* cand_arg1,
    const double* cand_probs,
    const uint32_t* cand_offsets,
    uint32_t C,
    const uint64_t* pos_arg0,
    const uint64_t* pos_arg1,
    uint32_t num_pos,
    const uint64_t* neg_arg0,
    const uint64_t* neg_arg1,
    uint32_t num_neg,
    uint32_t semantics,
    double beta,
    double* out_metrics
) {
    uint32_t L = blockIdx.x;
    uint32_t R = blockIdx.y;
    uint32_t topology = blockIdx.z;
    uint32_t tid = threadIdx.x;

    uint32_t L_off = cand_offsets[L];
    uint32_t L_rows = cand_offsets[L + 1] - L_off;
    uint32_t R_off = cand_offsets[R];
    uint32_t R_rows = cand_offsets[R + 1] - R_off;

    const uint64_t* L_a0 = cand_arg0 + L_off;
    const uint64_t* L_a1 = cand_arg1 + L_off;
    const double* L_p = cand_probs + L_off;
    const uint64_t* R_a0 = cand_arg0 + R_off;
    const uint64_t* R_a1 = cand_arg1 + R_off;
    const double* R_p = cand_probs + R_off;

    __shared__ uint32_t bloom_L0[ILP_CHAIN_BLOOM_WORDS];
    __shared__ uint32_t bloom_R1[ILP_CHAIN_BLOOM_WORDS];
    const bool use_chain_bloom = (topology == ILP_EXACT_TOPO_CHAIN) &&
        (L_rows > 0u) && (R_rows > 0u) && ((num_pos > 0u) || (num_neg > 0u));
    if (use_chain_bloom) {
        ilp_bloom_build_pair<uint64_t>(L_a0, L_rows, R_a1, R_rows, bloom_L0, bloom_R1);
    }

    double local_pos = 0.0;
    double local_neg = 0.0;
    double local_bce = 0.0;

    for (uint32_t q = tid; q < num_pos; q += blockDim.x) {
        uint64_t qx = pos_arg0[q];
        uint64_t qy = pos_arg1[q];
        double p = 0.0;
        if (L_rows > 0u && R_rows > 0u &&
            (!use_chain_bloom ||
             (ilp_bloom_may_contain<uint64_t>(bloom_R1, qy) &&
              ilp_bloom_may_contain<uint64_t>(bloom_L0, qx)))) {
            p = ilp_soft_eval_query_f64(
                topology, L_a0, L_a1, L_p, L_rows, R_a0, R_a1, R_p, R_rows,
                qx, qy, semantics, beta);
        }
        local_pos += p;
        local_bce += ilp_soft_bce_term_f64(p, 1.0);
    }
    for (uint32_t q = tid; q < num_neg; q += blockDim.x) {
        uint64_t qx = neg_arg0[q];
        uint64_t qy = neg_arg1[q];
        double p = 0.0;
        if (L_rows > 0u && R_rows > 0u &&
            (!use_chain_bloom ||
             (ilp_bloom_may_contain<uint64_t>(bloom_R1, qy) &&
              ilp_bloom_may_contain<uint64_t>(bloom_L0, qx)))) {
            p = ilp_soft_eval_query_f64(
                topology, L_a0, L_a1, L_p, L_rows, R_a0, R_a1, R_p, R_rows,
                qx, qy, semantics, beta);
        }
        local_neg += p;
        local_bce += ilp_soft_bce_term_f64(p, 0.0);
    }

    __shared__ double pos_scratch[ILP_EXACT_BLOCK_SIZE];
    __shared__ double neg_scratch[ILP_EXACT_BLOCK_SIZE];
    __shared__ double bce_scratch[ILP_EXACT_BLOCK_SIZE];
    pos_scratch[tid] = local_pos;
    neg_scratch[tid] = local_neg;
    bce_scratch[tid] = local_bce;
    __syncthreads();

    for (uint32_t s = blockDim.x / 2u; s > 0u; s >>= 1u) {
        if (tid < s) {
            pos_scratch[tid] += pos_scratch[tid + s];
            neg_scratch[tid] += neg_scratch[tid + s];
            bce_scratch[tid] += bce_scratch[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0u) {
        uint32_t slot = topology * (C * C) + L * C + R;
        uint32_t base = slot * ILP_SOFT_METRIC_FIELDS;
        uint32_t total_queries = num_pos + num_neg;
        out_metrics[base + 0u] = pos_scratch[0];
        out_metrics[base + 1u] = neg_scratch[0];
        out_metrics[base + 2u] =
            (total_queries > 0u) ? (bce_scratch[0] / static_cast<double>(total_queries)) : 0.0;
    }
}

// ── GPU-native batched reverse-mode VJP for differentiable soft-ILP ensembles ──

struct IlpSoftRelView {
    const uint64_t* a0;
    const uint64_t* a1;
    const double* probs;
    uint32_t rows;
};

struct IlpSoftQueryCtx {
    uint64_t qx;
    uint64_t qy;
    uint32_t semantics;
    double beta;
};

struct IlpChainRScan {
    uint32_t idx[ILP_CHAIN_SERIAL_R_CACHE];
    uint32_t count;
    uint32_t first;
    uint32_t last;
    bool use_cache;
};

struct IlpSoftEnsembleParams {
    uint64_t cand_arg0;
    uint64_t cand_arg1;
    uint64_t cand_probs;
    uint64_t cand_offsets;
    uint64_t rule_topologies;
    uint64_t rule_left_idx;
    uint64_t rule_right_idx;
    uint64_t query_arg0;
    uint64_t query_arg1;
    double beta;
    uint32_t num_rules;
    uint32_t num_queries;
    uint32_t semantics;
    uint32_t _pad0;
};

static_assert(sizeof(IlpSoftEnsembleParams) == 96, "IlpSoftEnsembleParams ABI size mismatch");

__device__ inline IlpSoftRelView ilp_soft_rel_view(
    const IlpSoftEnsembleParams& p,
    uint32_t rel_idx,
    uint32_t* out_off
) {
    const uint32_t* offsets = reinterpret_cast<const uint32_t*>(p.cand_offsets);
    uint32_t off = offsets[rel_idx];
    uint32_t rows = offsets[rel_idx + 1u] - off;
    *out_off = off;
    IlpSoftRelView view;
    view.a0 = reinterpret_cast<const uint64_t*>(p.cand_arg0) + off;
    view.a1 = reinterpret_cast<const uint64_t*>(p.cand_arg1) + off;
    view.probs = reinterpret_cast<const double*>(p.cand_probs) + off;
    view.rows = rows;
    return view;
}

__device__ inline double ilp_sigmoid_f64(double z) {
    if (z >= 0.0) {
        return 1.0 / (1.0 + exp(-z));
    }
    double e = exp(z);
    return e / (1.0 + e);
}

__device__ inline void ilp_atomic_add_f64(double* addr, double val) {
    if (val == 0.0) {
        return;
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 600
    atomicAdd(addr, val);
#else
    unsigned long long int* addr_as_ull = reinterpret_cast<unsigned long long int*>(addr);
    unsigned long long int old = *addr_as_ull;
    unsigned long long int assumed;
    do {
        assumed = old;
        old = atomicCAS(
            addr_as_ull,
            assumed,
            __double_as_longlong(val + __longlong_as_double(assumed))
        );
    } while (assumed != old);
#endif
}

__device__ inline void ilp_soft_conj_backward_f64(
    uint32_t semantics,
    double a,
    double b,
    double grad_out,
    double* out_da,
    double* out_db
) {
    if (semantics == ILP_SOFT_SEMANTICS_GODEL_MAX_MIN) {
        if (a < b) {
            *out_da = grad_out;
            *out_db = 0.0;
        } else if (b < a) {
            *out_da = 0.0;
            *out_db = grad_out;
        } else {
            *out_da = 0.5 * grad_out;
            *out_db = 0.5 * grad_out;
        }
        return;
    }
    *out_da = grad_out * b;
    *out_db = grad_out * a;
}

__device__ inline double ilp_soft_noisy_or_grad_term_f64(
    uint32_t zero_count,
    double sum_log,
    double v,
    double grad_out
) {
    double one_minus = 1.0 - v;
    if (zero_count == 0u) {
        return grad_out * exp(sum_log - log(one_minus));
    }
    if (zero_count == 1u) {
        return (one_minus == 0.0) ? (grad_out * exp(sum_log)) : 0.0;
    }
    return 0.0;
}

__device__ inline bool ilp_soft_match_row(
    uint32_t match_mode,
    uint64_t a0,
    uint64_t a1,
    uint64_t qx,
    uint64_t qy
) {
    if (match_mode == 0u) {
        return a0 == qx && a1 == qy;
    }
    if (match_mode == 1u) {
        return a0 == qx;
    }
    return a1 == qy;
}

__device__ inline void ilp_soft_disj_bwd_noisy_or(
    IlpSoftRelView rel,
    uint32_t match_mode,
    IlpSoftQueryCtx q,
    double grad_out,
    double* out_grad
) {
    uint32_t zero_count = 0u;
    double sum_log = 0.0;
    uint32_t matched = 0u;
    for (uint32_t i = 0u; i < rel.rows; i++) {
        if (!ilp_soft_match_row(match_mode, rel.a0[i], rel.a1[i], q.qx, q.qy)) continue;
        matched++;
        double one_minus = 1.0 - rel.probs[i];
        if (one_minus == 0.0) {
            zero_count++;
        } else {
            sum_log += log(one_minus);
        }
    }
    if (matched == 0u || zero_count >= 2u) {
        return;
    }
    for (uint32_t i = 0u; i < rel.rows; i++) {
        if (!ilp_soft_match_row(match_mode, rel.a0[i], rel.a1[i], q.qx, q.qy)) continue;
        double g = ilp_soft_noisy_or_grad_term_f64(zero_count, sum_log, rel.probs[i], grad_out);
        ilp_atomic_add_f64(out_grad + i, g);
    }
}

__device__ inline void ilp_soft_disj_bwd_godel(
    IlpSoftRelView rel,
    uint32_t match_mode,
    IlpSoftQueryCtx q,
    double grad_out,
    double* out_grad
) {
    double max_p = -1.0;
    uint32_t tie_count = 0u;
    for (uint32_t i = 0u; i < rel.rows; i++) {
        if (!ilp_soft_match_row(match_mode, rel.a0[i], rel.a1[i], q.qx, q.qy)) continue;
        double p = rel.probs[i];
        if (tie_count == 0u || p > max_p) {
            max_p = p;
            tie_count = 1u;
        } else if (p == max_p) {
            tie_count++;
        }
    }
    if (tie_count == 0u) {
        return;
    }
    double share = grad_out / static_cast<double>(tie_count);
    for (uint32_t i = 0u; i < rel.rows; i++) {
        if (ilp_soft_match_row(match_mode, rel.a0[i], rel.a1[i], q.qx, q.qy) &&
            rel.probs[i] == max_p) {
            ilp_atomic_add_f64(out_grad + i, share);
        }
    }
}

__device__ inline void ilp_soft_disj_bwd_smooth_max(
    IlpSoftRelView rel,
    uint32_t match_mode,
    IlpSoftQueryCtx q,
    double grad_out,
    double* out_grad
) {
    double max_p = -1.0;
    uint32_t has_any = 0u;
    for (uint32_t i = 0u; i < rel.rows; i++) {
        if (!ilp_soft_match_row(match_mode, rel.a0[i], rel.a1[i], q.qx, q.qy)) continue;
        double p = rel.probs[i];
        if (!has_any || p > max_p) {
            max_p = p;
            has_any = 1u;
        }
    }
    if (!has_any) {
        return;
    }
    double z = 0.0;
    double num = 0.0;
    for (uint32_t i = 0u; i < rel.rows; i++) {
        if (!ilp_soft_match_row(match_mode, rel.a0[i], rel.a1[i], q.qx, q.qy)) continue;
        double p = rel.probs[i];
        double u = exp(q.beta * (p - max_p));
        z += u;
        num += u * p;
    }
    if (!(z > 0.0) || !isfinite(z)) {
        return;
    }
    double mean = num / z;
    for (uint32_t i = 0u; i < rel.rows; i++) {
        if (!ilp_soft_match_row(match_mode, rel.a0[i], rel.a1[i], q.qx, q.qy)) continue;
        double p = rel.probs[i];
        double w = exp(q.beta * (p - max_p)) / z;
        if (w != 0.0) {
            ilp_atomic_add_f64(out_grad + i, grad_out * w * (1.0 + q.beta * (p - mean)));
        }
    }
}

__device__ inline void ilp_soft_disj_filtered_backward_f64(
    IlpSoftRelView rel,
    uint32_t match_mode,
    IlpSoftQueryCtx q,
    double grad_out,
    double* out_grad
) {
    if (rel.rows == 0u || grad_out == 0.0) {
        return;
    }
    if (q.semantics == ILP_SOFT_SEMANTICS_NOISY_OR) {
        ilp_soft_disj_bwd_noisy_or(rel, match_mode, q, grad_out, out_grad);
    } else if (q.semantics == ILP_SOFT_SEMANTICS_GODEL_MAX_MIN) {
        ilp_soft_disj_bwd_godel(rel, match_mode, q, grad_out, out_grad);
    } else {
        ilp_soft_disj_bwd_smooth_max(rel, match_mode, q, grad_out, out_grad);
    }
}

__device__ inline void ilp_chain_scan_r(IlpSoftRelView R, uint64_t qy, IlpChainRScan* scan) {
    scan->count = 0u;
    scan->first = R.rows;
    scan->last = 0u;
    for (uint32_t j = 0u; j < R.rows; j++) {
        if (R.a1[j] != qy) continue;
        if (scan->count == 0u) scan->first = j;
        scan->last = j;
        if (scan->count < ILP_CHAIN_SERIAL_R_CACHE) scan->idx[scan->count] = j;
        scan->count++;
    }
    scan->use_cache = (scan->count <= ILP_CHAIN_SERIAL_R_CACHE);
}

__device__ inline void ilp_chain_emit_pair_grad(
    uint32_t semantics,
    double pl,
    double pr,
    double g_s,
    double* out_l,
    double* out_r
) {
    if (g_s == 0.0) {
        return;
    }
    double d_l = 0.0;
    double d_r = 0.0;
    ilp_soft_conj_backward_f64(semantics, pl, pr, g_s, &d_l, &d_r);
    ilp_atomic_add_f64(out_l, d_l);
    ilp_atomic_add_f64(out_r, d_r);
}

__device__ inline bool ilp_chain_match_r(
    IlpSoftRelView R,
    const IlpChainRScan* scan,
    uint32_t k,
    uint64_t z,
    uint64_t qy,
    uint32_t* out_j
) {
    uint32_t j = scan->use_cache ? scan->idx[k] : k;
    *out_j = j;
    return (scan->use_cache || R.a1[j] == qy) && R.a0[j] == z;
}

__device__ inline void ilp_chain_k_bounds(
    const IlpChainRScan* scan,
    uint32_t* k_start,
    uint32_t* k_end
) {
    *k_start = scan->use_cache ? 0u : scan->first;
    *k_end = scan->use_cache ? scan->count : (scan->last + 1u);
}

__device__ inline void ilp_soft_chain_bwd_noisy_or(
    IlpSoftRelView L,
    IlpSoftRelView R,
    const IlpChainRScan* scan,
    IlpSoftQueryCtx q,
    double grad_out,
    double* out_grad_L,
    double* out_grad_R
) {
    uint32_t zero_count = 0u;
    double sum_log = 0.0;
    uint32_t witness_count = 0u;
    uint32_t k_start = 0u;
    uint32_t k_end = 0u;
    ilp_chain_k_bounds(scan, &k_start, &k_end);
    for (uint32_t i = 0u; i < L.rows; i++) {
        if (L.a0[i] != q.qx) continue;
        uint64_t z = L.a1[i];
        double pl = L.probs[i];
        for (uint32_t k = k_start; k < k_end; k++) {
            uint32_t j = 0u;
            if (!ilp_chain_match_r(R, scan, k, z, q.qy, &j)) continue;
            witness_count++;
            double one_minus = 1.0 - (pl * R.probs[j]);
            if (one_minus == 0.0) {
                zero_count++;
            } else {
                sum_log += log(one_minus);
            }
        }
    }
    if (witness_count == 0u || zero_count >= 2u) {
        return;
    }
    for (uint32_t i = 0u; i < L.rows; i++) {
        if (L.a0[i] != q.qx) continue;
        uint64_t z = L.a1[i];
        double pl = L.probs[i];
        for (uint32_t k = k_start; k < k_end; k++) {
            uint32_t j = 0u;
            if (!ilp_chain_match_r(R, scan, k, z, q.qy, &j)) continue;
            double pr = R.probs[j];
            double g_s = ilp_soft_noisy_or_grad_term_f64(zero_count, sum_log, pl * pr, grad_out);
            ilp_chain_emit_pair_grad(q.semantics, pl, pr, g_s, out_grad_L + i, out_grad_R + j);
        }
    }
}

__device__ inline void ilp_soft_chain_bwd_godel(
    IlpSoftRelView L,
    IlpSoftRelView R,
    const IlpChainRScan* scan,
    IlpSoftQueryCtx q,
    double grad_out,
    double* out_grad_L,
    double* out_grad_R
) {
    double max_s = -1.0;
    uint32_t tie_count = 0u;
    uint32_t k_start = 0u;
    uint32_t k_end = 0u;
    ilp_chain_k_bounds(scan, &k_start, &k_end);
    for (uint32_t i = 0u; i < L.rows; i++) {
        if (L.a0[i] != q.qx) continue;
        uint64_t z = L.a1[i];
        double pl = L.probs[i];
        for (uint32_t k = k_start; k < k_end; k++) {
            uint32_t j = 0u;
            if (!ilp_chain_match_r(R, scan, k, z, q.qy, &j)) continue;
            double s = fmin(pl, R.probs[j]);
            if (tie_count == 0u || s > max_s) {
                max_s = s;
                tie_count = 1u;
            } else if (s == max_s) {
                tie_count++;
            }
        }
    }
    if (tie_count == 0u) {
        return;
    }
    double share = grad_out / static_cast<double>(tie_count);
    for (uint32_t i = 0u; i < L.rows; i++) {
        if (L.a0[i] != q.qx) continue;
        uint64_t z = L.a1[i];
        double pl = L.probs[i];
        for (uint32_t k = k_start; k < k_end; k++) {
            uint32_t j = 0u;
            if (!ilp_chain_match_r(R, scan, k, z, q.qy, &j)) continue;
            double pr = R.probs[j];
            if (fmin(pl, pr) == max_s) {
                ilp_chain_emit_pair_grad(
                    q.semantics, pl, pr, share, out_grad_L + i, out_grad_R + j);
            }
        }
    }
}

__device__ inline bool ilp_chain_smooth_max_stats(
    IlpSoftRelView L,
    IlpSoftRelView R,
    const IlpChainRScan* scan,
    IlpSoftQueryCtx q,
    double* out_max_s,
    double* out_z_sum,
    double* out_mean
) {
    double max_s = -1.0;
    uint32_t has_any = 0u;
    uint32_t k_start = 0u;
    uint32_t k_end = 0u;
    ilp_chain_k_bounds(scan, &k_start, &k_end);
    for (uint32_t i = 0u; i < L.rows; i++) {
        if (L.a0[i] != q.qx) continue;
        uint64_t z = L.a1[i];
        double pl = L.probs[i];
        for (uint32_t k = k_start; k < k_end; k++) {
            uint32_t j = 0u;
            if (!ilp_chain_match_r(R, scan, k, z, q.qy, &j)) continue;
            double s = pl * R.probs[j];
            if (!has_any || s > max_s) {
                max_s = s;
                has_any = 1u;
            }
        }
    }
    if (!has_any) {
        return false;
    }
    double z_sum = 0.0;
    double num = 0.0;
    for (uint32_t i = 0u; i < L.rows; i++) {
        if (L.a0[i] != q.qx) continue;
        uint64_t z = L.a1[i];
        double pl = L.probs[i];
        for (uint32_t k = k_start; k < k_end; k++) {
            uint32_t j = 0u;
            if (!ilp_chain_match_r(R, scan, k, z, q.qy, &j)) continue;
            double s = pl * R.probs[j];
            double u = exp(q.beta * (s - max_s));
            z_sum += u;
            num += u * s;
        }
    }
    if (!(z_sum > 0.0) || !isfinite(z_sum)) {
        return false;
    }
    *out_max_s = max_s;
    *out_z_sum = z_sum;
    *out_mean = num / z_sum;
    return true;
}

__device__ inline void ilp_soft_chain_bwd_smooth_max(
    IlpSoftRelView L,
    IlpSoftRelView R,
    const IlpChainRScan* scan,
    IlpSoftQueryCtx q,
    double grad_out,
    double* out_grad_L,
    double* out_grad_R
) {
    double max_s = 0.0;
    double z_sum = 0.0;
    double mean = 0.0;
    if (!ilp_chain_smooth_max_stats(L, R, scan, q, &max_s, &z_sum, &mean)) {
        return;
    }
    uint32_t k_start = 0u;
    uint32_t k_end = 0u;
    ilp_chain_k_bounds(scan, &k_start, &k_end);
    for (uint32_t i = 0u; i < L.rows; i++) {
        if (L.a0[i] != q.qx) continue;
        uint64_t z = L.a1[i];
        double pl = L.probs[i];
        for (uint32_t k = k_start; k < k_end; k++) {
            uint32_t j = 0u;
            if (!ilp_chain_match_r(R, scan, k, z, q.qy, &j)) continue;
            double pr = R.probs[j];
            double s = pl * pr;
            double w = exp(q.beta * (s - max_s)) / z_sum;
            double g_s = (w != 0.0) ? (grad_out * w * (1.0 + q.beta * (s - mean))) : 0.0;
            ilp_chain_emit_pair_grad(q.semantics, pl, pr, g_s, out_grad_L + i, out_grad_R + j);
        }
    }
}

__device__ inline void ilp_soft_chain_backward_f64(
    IlpSoftRelView L,
    IlpSoftRelView R,
    IlpSoftQueryCtx q,
    double grad_out,
    double* out_grad_L,
    double* out_grad_R
) {
    if (L.rows == 0u || R.rows == 0u || grad_out == 0.0) {
        return;
    }
    IlpChainRScan scan;
    ilp_chain_scan_r(R, q.qy, &scan);
    if (scan.count == 0u) {
        return;
    }
    if (q.semantics == ILP_SOFT_SEMANTICS_NOISY_OR) {
        ilp_soft_chain_bwd_noisy_or(L, R, &scan, q, grad_out, out_grad_L, out_grad_R);
    } else if (q.semantics == ILP_SOFT_SEMANTICS_GODEL_MAX_MIN) {
        ilp_soft_chain_bwd_godel(L, R, &scan, q, grad_out, out_grad_L, out_grad_R);
    } else {
        ilp_soft_chain_bwd_smooth_max(L, R, &scan, q, grad_out, out_grad_L, out_grad_R);
    }
}

// Stage 1: Compute per-(query, rule) activations `a[q * M + r]`.
extern "C" __global__ void ilp_soft_ensemble_forward_activations_f64(
    IlpSoftEnsembleParams p,
    double* out_activations
) {
    const uint32_t* rule_topologies = reinterpret_cast<const uint32_t*>(p.rule_topologies);
    const uint32_t* rule_left_idx = reinterpret_cast<const uint32_t*>(p.rule_left_idx);
    const uint32_t* rule_right_idx = reinterpret_cast<const uint32_t*>(p.rule_right_idx);
    const uint64_t* query_arg0 = reinterpret_cast<const uint64_t*>(p.query_arg0);
    const uint64_t* query_arg1 = reinterpret_cast<const uint64_t*>(p.query_arg1);

    uint64_t total = static_cast<uint64_t>(p.num_queries) * static_cast<uint64_t>(p.num_rules);
    uint64_t stride = static_cast<uint64_t>(gridDim.x) * static_cast<uint64_t>(blockDim.x);
    for (uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total;
         idx += stride) {
        uint32_t q = static_cast<uint32_t>(idx / p.num_rules);
        uint32_t r = static_cast<uint32_t>(idx % p.num_rules);
        uint32_t l_off = 0u;
        uint32_t r_off = 0u;
        IlpSoftRelView L = ilp_soft_rel_view(p, rule_left_idx[r], &l_off);
        IlpSoftRelView R = ilp_soft_rel_view(p, rule_right_idx[r], &r_off);
        out_activations[idx] = ilp_soft_eval_query_f64(
            rule_topologies[r],
            L.a0, L.a1, L.probs, L.rows,
            R.a0, R.a1, R.probs, R.rows,
            query_arg0[q],
            query_arg1[q],
            p.semantics,
            p.beta
        );
    }
}

// Stage 2: Combine rule activations via Noisy-OR per query, accumulate
// `grad_rule_weights[r]`, and emit per-(query, rule) activation cotangents.
extern "C" __global__ void ilp_soft_ensemble_combine_vjp_f64(
    const double* activations,
    const double* rule_logits,
    const double* upstream_grad_pred,
    uint32_t num_queries,
    uint32_t num_rules,
    double* out_predictions,
    double* out_grad_rule_weights,
    double* out_grad_activations
) {
    uint64_t stride = static_cast<uint64_t>(gridDim.x) * static_cast<uint64_t>(blockDim.x);
    for (uint64_t q = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         q < static_cast<uint64_t>(num_queries);
         q += stride) {
        uint64_t base = q * static_cast<uint64_t>(num_rules);
        double prod_not = 1.0;
        uint32_t zero_count = 0u;
        double sum_log = 0.0;
        for (uint32_t r = 0u; r < num_rules; r++) {
            double w = ilp_sigmoid_f64(rule_logits[r]);
            double c = w * activations[base + r];
            double one_minus = 1.0 - c;
            prod_not *= one_minus;
            if (one_minus == 0.0) {
                zero_count++;
            } else {
                sum_log += log(one_minus);
            }
        }
        out_predictions[q] = 1.0 - prod_not;

        double grad_pred = upstream_grad_pred[q];
        if (grad_pred == 0.0 || zero_count >= 2u) {
            for (uint32_t r = 0u; r < num_rules; r++) {
                out_grad_activations[base + r] = 0.0;
            }
            continue;
        }
        for (uint32_t r = 0u; r < num_rules; r++) {
            double w = ilp_sigmoid_f64(rule_logits[r]);
            double a = activations[base + r];
            double c = w * a;
            double g_c = ilp_soft_noisy_or_grad_term_f64(zero_count, sum_log, c, grad_pred);
            ilp_atomic_add_f64(out_grad_rule_weights + r, g_c * a);
            out_grad_activations[base + r] = g_c * w;
        }
    }
}

// Stage 3: Backpropagate per-(query, rule) activation cotangents into
// input fact probabilities `out_grad_fact_probs` across all four topologies.
extern "C" __global__ void ilp_soft_ensemble_backprop_facts_f64(
    IlpSoftEnsembleParams p,
    const double* grad_activations,
    double* out_grad_fact_probs
) {
    const uint32_t* rule_topologies = reinterpret_cast<const uint32_t*>(p.rule_topologies);
    const uint32_t* rule_left_idx = reinterpret_cast<const uint32_t*>(p.rule_left_idx);
    const uint32_t* rule_right_idx = reinterpret_cast<const uint32_t*>(p.rule_right_idx);
    const uint64_t* query_arg0 = reinterpret_cast<const uint64_t*>(p.query_arg0);
    const uint64_t* query_arg1 = reinterpret_cast<const uint64_t*>(p.query_arg1);

    uint64_t total = static_cast<uint64_t>(p.num_queries) * static_cast<uint64_t>(p.num_rules);
    uint64_t stride = static_cast<uint64_t>(gridDim.x) * static_cast<uint64_t>(blockDim.x);
    for (uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total;
         idx += stride) {
        double grad_a = grad_activations[idx];
        if (grad_a == 0.0) {
            continue;
        }
        uint32_t q_idx = static_cast<uint32_t>(idx / p.num_rules);
        uint32_t r = static_cast<uint32_t>(idx % p.num_rules);
        uint32_t topology = rule_topologies[r];
        uint32_t l_off = 0u;
        uint32_t r_off = 0u;
        IlpSoftRelView L = ilp_soft_rel_view(p, rule_left_idx[r], &l_off);
        IlpSoftRelView R = ilp_soft_rel_view(p, rule_right_idx[r], &r_off);
        IlpSoftQueryCtx q_ctx;
        q_ctx.qx = query_arg0[q_idx];
        q_ctx.qy = query_arg1[q_idx];
        q_ctx.semantics = p.semantics;
        q_ctx.beta = p.beta;

        if (topology == ILP_EXACT_TOPO_DIAG_PROJ) {
            if (q_ctx.qx == q_ctx.qy && L.rows > 0u) {
                ilp_soft_disj_filtered_backward_f64(
                    L, 1u, q_ctx, grad_a, out_grad_fact_probs + l_off);
            }
            continue;
        }
        if (topology == ILP_EXACT_TOPO_CHAIN) {
            ilp_soft_chain_backward_f64(
                L, R, q_ctx, grad_a, out_grad_fact_probs + l_off, out_grad_fact_probs + r_off);
            continue;
        }

        uint32_t left_mode = (topology == ILP_EXACT_TOPO_FANOUT) ? 1u : 0u;
        uint32_t right_mode = (topology == ILP_EXACT_TOPO_FANIN) ? 2u : 0u;
        double p_l = ilp_soft_disj_filtered_f64(
            L.a0, L.a1, L.probs, L.rows, left_mode, q_ctx.qx, q_ctx.qy, p.semantics, p.beta);
        double p_r = ilp_soft_disj_filtered_f64(
            R.a0, R.a1, R.probs, R.rows, right_mode, q_ctx.qx, q_ctx.qy, p.semantics, p.beta);
        double g_l = 0.0;
        double g_r = 0.0;
        ilp_soft_conj_backward_f64(p.semantics, p_l, p_r, grad_a, &g_l, &g_r);
        if (g_l != 0.0) {
            ilp_soft_disj_filtered_backward_f64(
                L, left_mode, q_ctx, g_l, out_grad_fact_probs + l_off);
        }
        if (g_r != 0.0) {
            ilp_soft_disj_filtered_backward_f64(
                R, right_mode, q_ctx, g_r, out_grad_fact_probs + r_off);
        }
    }
}

// Stage 4: Finalize rule weights, L1 penalty term, and sigmoid logit gradients.
extern "C" __global__ void ilp_soft_ensemble_finalize_rule_grads_f64(
    const double* rule_logits,
    uint32_t num_rules,
    double l1_penalty,
    double* out_rule_weights,
    double* out_grad_rule_weights,
    double* out_grad_rule_logits
) {
    uint64_t stride = static_cast<uint64_t>(gridDim.x) * static_cast<uint64_t>(blockDim.x);
    for (uint64_t r = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         r < static_cast<uint64_t>(num_rules);
         r += stride) {
        double w = ilp_sigmoid_f64(rule_logits[r]);
        double g_w = out_grad_rule_weights[r] + l1_penalty;
        out_rule_weights[r] = w;
        out_grad_rule_weights[r] = g_w;
        out_grad_rule_logits[r] = g_w * w * (1.0 - w);
    }
}

#define ILP_SOFT_BCE_FLAG_COMPUTE_GRAD    1u
#define ILP_SOFT_BCE_FLAG_ACCUMULATE_LOSS 2u

// Device-only BCE loss & rule-weight gradient step over precomputed activations[Q * M].
// Caller zeroes out_loss[0] (when FLAG_ACCUMULATE_LOSS is set) and
// out_grad_rule_weights[0..M) (when FLAG_COMPUTE_GRAD is set) before launch.
extern "C" __global__ void ilp_soft_ensemble_bce_step_f64(
    const double* activations,
    const double* rule_logits,
    const double* query_labels,
    uint32_t num_queries,
    uint32_t num_rules,
    uint32_t flags,
    double* out_loss,
    double* out_grad_rule_weights
) {
    if (num_queries == 0u) return;
    const double inv_q = 1.0 / static_cast<double>(num_queries);
    const bool compute_grad = (flags & ILP_SOFT_BCE_FLAG_COMPUTE_GRAD) != 0u;
    const bool accumulate_loss = (flags & ILP_SOFT_BCE_FLAG_ACCUMULATE_LOSS) != 0u;
    uint64_t stride = static_cast<uint64_t>(gridDim.x) * static_cast<uint64_t>(blockDim.x);

    for (uint64_t q = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         q < static_cast<uint64_t>(num_queries);
         q += stride) {
        uint64_t base = q * static_cast<uint64_t>(num_rules);
        double prod_not = 1.0;
        uint32_t zero_count = 0u;
        double sum_log = 0.0;
        for (uint32_t r = 0u; r < num_rules; r++) {
            double c = ilp_sigmoid_f64(rule_logits[r]) * activations[base + r];
            double one_minus = 1.0 - c;
            prod_not *= one_minus;
            if (one_minus == 0.0) {
                zero_count++;
            } else {
                sum_log += log(one_minus);
            }
        }
        double pred = 1.0 - prod_not;
        double label = query_labels[q];
        if (accumulate_loss) {
            ilp_atomic_add_f64(out_loss, inv_q * ilp_soft_bce_term_f64(pred, label));
        }
        if (!compute_grad || zero_count >= 2u || num_rules == 0u) {
            continue;
        }
        double grad_pred = inv_q * ilp_soft_bce_grad_f64(pred, label);
        if (grad_pred == 0.0) {
            continue;
        }
        for (uint32_t r = 0u; r < num_rules; r++) {
            double a = activations[base + r];
            double c = ilp_sigmoid_f64(rule_logits[r]) * a;
            double g_c = ilp_soft_noisy_or_grad_term_f64(zero_count, sum_log, c, grad_pred);
            ilp_atomic_add_f64(out_grad_rule_weights + r, g_c * a);
        }
    }
}

// Packed parameter block for ilp_soft_ensemble_adam_step_f64.
// Keep ABI layout strictly synchronized with IlpSoftAdamKernelParams in ilp_exact.rs.
struct IlpSoftAdamParams {
    double learning_rate;
    double l1_penalty;
    double beta1;
    double beta2;
    double adam_eps;
    double b1_corr;
    double b2_corr;
    uint32_t num_rules;
    uint32_t mode; // 0 = Adam parameter update; 1 = write sigmoid weights & add L1 term to out_loss[0]
};

extern "C" __global__ void ilp_soft_ensemble_adam_step_f64(
    IlpSoftAdamParams p,
    const double* grad_rule_weights,
    double* rule_logits,
    double* adam_m,
    double* adam_v,
    double* out_rule_weights,
    double* out_loss
) {
    uint64_t stride = static_cast<uint64_t>(gridDim.x) * static_cast<uint64_t>(blockDim.x);
    for (uint64_t r = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         r < static_cast<uint64_t>(p.num_rules);
         r += stride) {
        double w = ilp_sigmoid_f64(rule_logits[r]);
        if (p.mode != 0u) {
            out_rule_weights[r] = w;
            if (p.l1_penalty > 0.0) {
                ilp_atomic_add_f64(out_loss, p.l1_penalty * w);
            }
            continue;
        }
        double g = (grad_rule_weights[r] + p.l1_penalty) * w * (1.0 - w);
        double m_new = p.beta1 * adam_m[r] + (1.0 - p.beta1) * g;
        double v_new = p.beta2 * adam_v[r] + (1.0 - p.beta2) * g * g;
        adam_m[r] = m_new;
        adam_v[r] = v_new;
        double m_hat = m_new / p.b1_corr;
        double v_hat = v_new / p.b2_corr;
        rule_logits[r] -= p.learning_rate * m_hat / (sqrt(v_hat) + p.adam_eps);
    }
}
