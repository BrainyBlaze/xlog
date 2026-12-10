// Host execution of the production GPU retention anchor barrier inside
// `semantic_publication_prepare_model_update_admissibility`,
// `publication_write_update_work`, and `semantic_training_canary_refusal_valid`.
#include <algorithm>
#include <array>
#include <cerrno>
#include <cfenv>
#include <csignal>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>

#define __device__
#define __host__
#define __global__
#define __shared__
#define __constant__
#define __forceinline__ inline
struct HostIndex { unsigned x = 0, y = 0; };
static HostIndex blockIdx, threadIdx, blockDim{1};
static void __syncthreads() {}
static unsigned __clzll(uint64_t value) { return __builtin_clzll(value); }
static uint64_t __umul64hi(uint64_t a, uint64_t b) {
    return uint64_t((static_cast<unsigned __int128>(a) * b) >> 64);
}
static uint32_t __float_as_uint(float value) {
    uint32_t bits; std::memcpy(&bits, &value, sizeof(bits)); return bits;
}
static float __uint_as_float(uint32_t bits) {
    float value; std::memcpy(&value, &bits, sizeof(value)); return value;
}
static double __longlong_as_double(long long bits) {
    double value; std::memcpy(&value, &bits, sizeof(value)); return value;
}
static long long __double_as_longlong(double value) {
    long long bits; std::memcpy(&bits, &value, sizeof(bits)); return bits;
}
static double __dadd_rn(double a, double b) { return a + b; }
static double __dsub_rn(double a, double b) { return a - b; }
static double __ddiv_rn(double a, double b) { return a / b; }
static double __dmul_rn(double a, double b) { return a * b; }
static float __fadd_rn(float a, float b) { return a + b; }
static float __fmul_rn(float a, float b) { return a * b; }
template<typename Result, typename Operation>
static Result host_rounded(int rounding, Operation operation) {
    const int original = std::fegetround();
    if (original == -1 || std::fesetround(rounding) != 0) std::abort();
    volatile Result result = operation();
    if (std::fesetround(original) != 0) std::abort();
    return result;
}
static double __dmul_ru(double a, double b) {
    return host_rounded<double>(FE_UPWARD, [&] { return a * b; });
}
static double __ull2double_rn(uint64_t value) { return static_cast<double>(value); }
static double __dadd_ru(double a, double b) { return host_rounded<double>(FE_UPWARD, [&] { return a + b; }); }
static double __dadd_rd(double a, double b) { return host_rounded<double>(FE_DOWNWARD, [&] { return a + b; }); }
static double __dmul_rd(double a, double b) { return host_rounded<double>(FE_DOWNWARD, [&] { return a * b; }); }
static double __ddiv_ru(double a, double b) { return host_rounded<double>(FE_UPWARD, [&] { return a / b; }); }
static double __ddiv_rd(double a, double b) { return host_rounded<double>(FE_DOWNWARD, [&] { return a / b; }); }
static double __ull2double_ru(uint64_t value) { return host_rounded<double>(FE_UPWARD, [&] { return double(value); }); }
static double __ull2double_rd(uint64_t value) { return host_rounded<double>(FE_DOWNWARD, [&] { return double(value); }); }
static float __double2float_rn(double value) { return static_cast<float>(value); }
template<typename T, typename Value> T atomicAdd(T* target, Value value) { T old = *target; *target += T(value); return old; }
template<typename T> T atomicOr(T* target, T value) { T old = *target; *target |= value; return old; }
template<typename T> T atomicExch(T* target, T value) { T old = *target; *target = value; return old; }
using cudaGraphConditionalHandle = uint64_t;
static void cudaGraphSetConditional(cudaGraphConditionalHandle handle, unsigned value) {
    *reinterpret_cast<uint64_t*>(handle) = value;
}

#include "../kernels/semantic_transition_publication.cu"

static void require(bool condition, const char* message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << '\n';
        std::exit(1);
    }
}

template<typename Operation>
static void require_content_trap(Operation operation, const char* message) {
    const pid_t child = fork();
    require(child >= 0, "content integrity child could not start");
    if (child == 0) {
        const rlimit no_core{0, 0};
        if (setrlimit(RLIMIT_CORE, &no_core) != 0) _exit(91);
        operation();
        _exit(0);
    }
    int status = 0;
    pid_t waited;
    do { waited = waitpid(child, &status, 0); } while (waited < 0 && errno == EINTR);
    require(waited == child, "content integrity child could not be reaped");
    require(WIFSIGNALED(status) && WTERMSIG(status) == SIGILL, message);
}

static void dual_retention_anchor_barrier_seals_enforces_and_traps() {
    struct AnchorHarness {
        PublicationBank banks[2]{};
        PublicationControl control{};
        PublicationLease lease{};
        SemanticTrainingViewSelection selection{};
        SemanticTrainingRosterRow rows[5]{};
        SemanticTrainingObjectiveRecord objective{};
        SemanticTrainingCanaryRecord canaries[5]{};
        uint64_t task[62]{};
        int64_t retention_labels[5 * 4]{};
        int64_t kinds[5 * 4]{};
        uint64_t baseline_row_seals[5 * 4]{};
        uint64_t candidate_row_seals[5 * 4]{};
        ModelForwardStreamState baseline_state{};
        ModelForwardStreamState candidate_state{};
        ModelForwardReceipt forward_receipts[2]{};
        ModelCanaryStreamState comparison_state{};
        ModelCanaryStreamReceipt comparison_receipt{};
        uint64_t invocation_counter[3]{2, 0, 1};
        uint8_t admissibility_source{1};
        SemanticTrainingCanaryResultRecord results[5]{};
        uint8_t admissibility_destination{0};
        SemanticTrainingCanaryRefusalRecord refusal_destination{};
        semantic_graph::NativeWorkTally native_work{};
        SemanticRetentionAnchorRecord anchor{};

        void setup(uint64_t model_gen, uint64_t base_correct, uint64_t cand_correct,
                   uint64_t denom, uint64_t protected_lost) {
            std::memset(&banks, 0, sizeof(banks));
            std::memset(&control, 0, sizeof(control));
            std::memset(&lease, 0, sizeof(lease));
            std::memset(&selection, 0, sizeof(selection));
            std::memset(&rows, 0, sizeof(rows));
            std::memset(&objective, 0, sizeof(objective));
            std::memset(&canaries, 0, sizeof(canaries));
            std::memset(&task, 0, sizeof(task));
            baseline_state = ModelForwardStreamState{};
            candidate_state = ModelForwardStreamState{};
            std::memset(&forward_receipts, 0, sizeof(forward_receipts));
            comparison_state = ModelCanaryStreamState{};
            std::memset(&comparison_receipt, 0, sizeof(comparison_receipt));
            std::memset(&results, 0, sizeof(results));
            std::memset(&refusal_destination, 0, sizeof(refusal_destination));
            native_work = semantic_graph::NativeWorkTally{};
            admissibility_source = 1;
            admissibility_destination = 0;
            invocation_counter[0] = 2;
            invocation_counter[1] = 0;
            invocation_counter[2] = 1;

            const uint64_t inst[4]{0x1111, 0x2222, 0x3333, 0x4444};
            const uint64_t orig_inst[4]{0xaaaa, 0xbbbb, 0xcccc, 0xdddd};
            const uint64_t task_id[4]{0x101, 0x202, 0x303, 0x404};
            const uint64_t sel_id[4]{0x501, 0x502, 0x503, 0x504};
            const uint64_t geom_id[4]{0x601, 0x602, 0x603, 0x604};

            control.abi = 1;
            control.word = 0;
            control.reader_counts[0] = 1;
            std::copy(inst, inst + 4, control.instance);
            control.banks[0] = reinterpret_cast<uint64_t>(&banks[0]);
            control.banks[1] = reinterpret_cast<uint64_t>(&banks[1]);

            auto& bank = banks[0];
            bank.header.abi = 1;
            bank.header.publication_word = 0;
            bank.header.model_generation = model_gen;
            std::copy(inst, inst + 4, bank.header.instance);
            std::copy(orig_inst, orig_inst + 4, bank.header.original_instance);
            std::copy(geom_id, geom_id + 4, bank.header.model_geometry_digest);

            lease.abi = 1;
            lease.status = 0;
            lease.word = 0;
            lease.bank = 0;
            lease.active = 1;
            std::copy(inst, inst + 4, lease.instance);

            // Minimal valid task[0]==13 bank (queries=1, coding=0, editable=0, 62 words).
            task[0] = 13;
            task[1] = 1;
            std::copy(task_id, task_id + 4, task + 2);
            task[6] = 1;
            task[38 + 0] = 1; // non-zero query identity
            task[38 + 5] = 0;
            task[38 + 6] = 1; // truth mask contains bit 0
            task[46] = semantic_task_ground::kRuleControlMagic;
            task[47] = 1;
            task[48] = semantic_task_ground::kStructuralRules;
            task[49] = 0;
            task[61] = UINT64_MAX; // clean_conditioning absent

            selection.status = 0;
            selection.row_count = 5;
            selection.capacity = 4;
            std::copy(sel_id, sel_id + 4, selection.identity);

            objective.evaluator_abi = 3;
            std::copy(task_id, task_id + 4, objective.task_identity);
            objective.row_count = 5;
            objective.capacity = 4;
            objective.canary_count = 5;
            objective.protected_member_count = 0;
            objective.evaluator_min_bits = uint64_t(__double_as_longlong(-10.0));
            objective.evaluator_max_bits = uint64_t(__double_as_longlong(10.0));
            objective.truth_tokens[0] = 1;
            objective.truth_tokens[1] = 2;
            objective.truth_tokens[2] = 3;
            objective.truth_tokens[3] = 4;

            for (uint64_t i = 0; i < 5; ++i) {
                rows[i].ordinal = i;
                rows[i].window = 4;
                rows[i].identity[0] = 0x700 + i;
                rows[i].content_identity[0] = 0x800 + i;
                rows[i].content_identity[1] = 0x900 + i;
                baseline_row_seals[i * 4 + 0] = 0xa00 + i;
                candidate_row_seals[i * 4 + 0] = 0xb00 + i;

                canaries[i].evaluator_abi = 3;
                canaries[i].kind = i + 1;
                canaries[i].row_ordinal = i;
                canaries[i].memory_limit = 1ULL << 40;
                canaries[i].work_limit = 1ULL << 40;
                std::copy(rows[i].identity, rows[i].identity + 4, canaries[i].row_identity);
                std::copy(rows[i].content_identity, rows[i].content_identity + 4, canaries[i].row_content_identity);
                std::copy(task_id, task_id + 4, canaries[i].task_identity);
                canaries[i].identity[0] = 0xc00 + i;
                if (i == 0) {
                    canaries[i].obligation_member_count = 1;
                    canaries[i].lower_bound_bits = uint64_t(__double_as_longlong(-1.0));
                    canaries[i].upper_bound_bits = uint64_t(__double_as_longlong(1.0));
                } else if (i == 1) {
                    // kind == 2: step jitter lower bound = -0.002, upper = 1.0
                    canaries[i].lower_bound_bits = uint64_t(__double_as_longlong(-0.002));
                    canaries[i].upper_bound_bits = uint64_t(__double_as_longlong(1.0));
                } else if (i == 2) {
                    canaries[i].lower_bound_bits = uint64_t(__double_as_longlong(0.0));
                    canaries[i].upper_bound_bits = uint64_t(__double_as_longlong(16.0));
                } else if (i == 3) {
                    canaries[i].obligation_member_count = 1;
                    canaries[i].lower_bound_bits = uint64_t(__double_as_longlong(0.0));
                    canaries[i].upper_bound_bits = uint64_t(__double_as_longlong(0.0));
                } else {
                    canaries[i].lower_bound_bits = uint64_t(__double_as_longlong(0.0));
                    canaries[i].upper_bound_bits = uint64_t(__double_as_longlong(1.0));
                }
            }

            auto fill_forward = [&](ModelForwardStreamState& st, ModelForwardReceipt& rc,
                                    uint64_t role, uint64_t row_seals_ptr, uint64_t seq) {
                st.abi = 1;
                st.phase = 2;
                st.row = 5;
                st.position = 0;
                st.row_count = 5;
                st.capacity = 4;
                st.vocabulary = 16;
                st.scalar_type = 6;
                st.block_positions = 4;
                st.role = role;
                st.generation = model_gen + (role == 1 ? 1 : 0);
                st.publication_word = 0;
                st.finite = 1;
                st.logits_digest[0] = 0xd00 + role;
                std::copy(sel_id, sel_id + 4, st.selection_identity);

                rc.abi = 2;
                rc.availability = 2;
                rc.role = role;
                rc.generation = st.generation;
                rc.work_sequence = seq;
                rc.stream_state = reinterpret_cast<uint64_t>(&st);
                rc.scalar_type = 6;
                rc.row_count = 5;
                rc.capacity = 4;
                rc.vocabulary = 16;
                rc.block_positions = 4;
                rc.row_seals = row_seals_ptr;
                rc.finite = 1;
                std::copy(geom_id, geom_id + 4, rc.model_geometry_digest);
                std::copy(st.logits_digest, st.logits_digest + 4, rc.logits_digest);
                semantic_graph::sha256(reinterpret_cast<const uint8_t*>(&rc),
                    sizeof(rc) - sizeof(rc.identity), rc.identity, nullptr);
            };
            fill_forward(baseline_state, forward_receipts[0], 0,
                         reinterpret_cast<uint64_t>(baseline_row_seals), 1);
            fill_forward(candidate_state, forward_receipts[1], 1,
                         reinterpret_cast<uint64_t>(candidate_row_seals), 2);

            comparison_state.abi = 1;
            comparison_state.phase = 2;
            comparison_state.canary_index = 5;
            comparison_state.position = 0;
            comparison_state.row_count = 5;
            comparison_state.capacity = 4;
            comparison_state.vocabulary = 16;
            comparison_state.scalar_type = 6;
            comparison_state.block_positions = 4;
            comparison_state.publication_word = 0;
            std::copy(sel_id, sel_id + 4, comparison_state.selection_identity);
            for (uint64_t i = 0; i < 5; ++i) {
                auto& cr = comparison_state.rows[i];
                cr.row_ordinal = i;
                cr.kind = i + 1;
                cr.reason = 0;
                std::copy(baseline_row_seals + i * 4, baseline_row_seals + i * 4 + 4, cr.baseline_digest);
                std::copy(candidate_row_seals + i * 4, candidate_row_seals + i * 4 + 4, cr.candidate_digest);
                std::copy(canaries[i].identity, canaries[i].identity + 4, cr.identity);
                if (i == 0 || i == 3) {
                    cr.obligations = 1;
                    cr.baseline_correct = 1;
                    cr.candidate_correct = 1;
                    cr.lost = 0;
                } else if (i == 1) {
                    cr.baseline_correct = base_correct;
                    cr.candidate_correct = cand_correct;
                    cr.retention_denominator = denom;
                    cr.protected_seen = 0;
                    cr.protected_lost = protected_lost;
                } else if (i == 2) {
                    cr.positions = 4;
                    cr.maximum_bits = uint64_t(__double_as_longlong(1.0));
                }
            }
            comparison_receipt.abi = 1;
            comparison_receipt.availability = 2;
            comparison_receipt.row_count = 5;
            comparison_receipt.capacity = 4;
            comparison_receipt.vocabulary = 16;
            std::copy(forward_receipts[0].identity, forward_receipts[0].identity + 4, comparison_receipt.baseline_identity);
            std::copy(forward_receipts[1].identity, forward_receipts[1].identity + 4, comparison_receipt.candidate_identity);
            std::copy(sel_id, sel_id + 4, comparison_receipt.selection_identity);
            semantic_graph::sha256(reinterpret_cast<const uint8_t*>(comparison_state.rows),
                sizeof(comparison_state.rows), comparison_receipt.summary_digest, nullptr);
            semantic_graph::sha256(reinterpret_cast<const uint8_t*>(&comparison_receipt),
                sizeof(comparison_receipt) - sizeof(comparison_receipt.identity), comparison_receipt.identity, nullptr);
        }

        ModelUpdateCanaryInputs build_inputs(bool use_anchor, double anchor_lower) {
            ModelUpdateCanaryInputs in{};
            in.control = reinterpret_cast<uint64_t>(&control);
            in.lease = reinterpret_cast<uint64_t>(&lease);
            in.selection = reinterpret_cast<uint64_t>(&selection);
            in.roster_rows = reinterpret_cast<uint64_t>(rows);
            in.objective = reinterpret_cast<uint64_t>(&objective);
            in.canaries = reinterpret_cast<uint64_t>(canaries);
            in.canary_count = 5;
            in.protected_members = 0;
            in.protected_member_count = 0;
            in.task = reinterpret_cast<uint64_t>(task);
            in.task_words = 62;
            in.evidence = 0;
            in.evidence_count = 0;
            in.forward_receipts = reinterpret_cast<uint64_t>(forward_receipts);
            in.retention_labels = reinterpret_cast<uint64_t>(retention_labels);
            in.kinds = reinterpret_cast<uint64_t>(kinds);
            in.baseline_state = reinterpret_cast<uint64_t>(&baseline_state);
            in.candidate_state = reinterpret_cast<uint64_t>(&candidate_state);
            in.baseline_row_seals = reinterpret_cast<uint64_t>(baseline_row_seals);
            in.candidate_row_seals = reinterpret_cast<uint64_t>(candidate_row_seals);
            in.comparison_state = reinterpret_cast<uint64_t>(&comparison_state);
            in.comparison_receipt = reinterpret_cast<uint64_t>(&comparison_receipt);
            in.scalar_type = 6;
            in.row_count = 5;
            in.capacity = 4;
            in.vocabulary = 16;
            in.block_positions = 4;
            in.model_work = {0, 2, 0, reinterpret_cast<uint64_t>(invocation_counter)};
            in.accounted_reserved_bytes = 1024;
            in.copy_bytes = 0;
            in.admissibility_source = reinterpret_cast<uint64_t>(&admissibility_source);
            in.results = reinterpret_cast<uint64_t>(results);
            in.admissibility_destination = reinterpret_cast<uint64_t>(&admissibility_destination);
            in.refusal_destination = reinterpret_cast<uint64_t>(&refusal_destination);
            in.native_work = reinterpret_cast<uint64_t>(&native_work);
            in.retention_anchor = use_anchor ? reinterpret_cast<uint64_t>(&anchor) : 0;
            in.retention_anchor_lower_bits = use_anchor ? uint64_t(__double_as_longlong(anchor_lower)) : 0;
            return in;
        }
    };

    AnchorHarness h;
    const uint64_t orig_inst[4]{0xaaaa, 0xbbbb, 0xcccc, 0xdddd};

    // 1. Disabled anchor (retention_anchor == 0): -1/1941 passes step_lower=-0.002 as before.
    h.setup(1, 1500, 1499, 1941, 0);
    semantic_publication_prepare_model_update_admissibility(h.build_inputs(false, 0.0));
    require(h.admissibility_destination == 1 && h.refusal_destination.reason == 0 &&
            h.results[1].reason == 0,
            "disabled retention anchor changed existing step-only admissibility");

    // 2. Step 1 auto-seal at phase_start_generation=1: -1/1941 passes step_lower=-0.002
    //    but violates anchor_lower=0.0 -> seals anchor and refuses with reason=10.
    std::memset(&h.anchor, 0, sizeof(h.anchor));
    h.anchor.abi = 0;
    h.anchor.phase_start_generation = 1;
    std::copy(orig_inst, orig_inst + 4, h.anchor.phase_instance);
    h.setup(1, 1500, 1499, 1941, 0);
    semantic_publication_prepare_model_update_admissibility(h.build_inputs(true, 0.0));
    require(h.anchor.abi == 1 && h.anchor.anchor_correct == 1500 &&
            h.anchor.anchor_denominator == 1941 && h.anchor.anchor_model_generation == 1,
            "step 1 did not seal GPU retention anchor with exact phase-start count");
    require(h.admissibility_destination == 0 && h.results[1].reason == 10 &&
            h.refusal_destination.reason == 10 && h.refusal_destination.kind == 2 &&
            h.refusal_destination.lower_bound_bits == h.canaries[1].lower_bound_bits,
            "step 1 regression below anchor did not produce reason=10 refusal");
    require(__longlong_as_double((long long)h.refusal_destination.measurement_bits) == (-1.0 / 1941.0),
            "reason=10 refusal did not record exact anchor delta");
    // Verify publication_write_update_work preserves reason=10 and stays valid under semantic_training_canary_refusal_valid.
    {
        PendingContinuation pending{};
        pending.transition_kind = 5;
        pending.training_selection = reinterpret_cast<uint64_t>(&h.selection);
        pending.model_update_canaries = reinterpret_cast<uint64_t>(h.canaries);
        pending.model_update_canary_results = reinterpret_cast<uint64_t>(h.results);
        pending.model_update_refusal = reinterpret_cast<uint64_t>(&h.refusal_destination);
        pending.model_update_admissibility = reinterpret_cast<uint64_t>(&h.admissibility_destination);
        ExecutionWork whole{};
        whole.raw = h.results[0].work_used + 100;
        semantic_graph::NativeWorkTally post_work{};
        publication_write_update_work(pending, whole, &post_work);
        require(h.admissibility_destination == 0 && h.refusal_destination.reason == 10 &&
                semantic_training_canary_refusal_valid(h.refusal_destination, h.results, &post_work),
                "publication_write_update_work broke reason=10 refusal validity");
    }

    // 3. Step 1 retry (sealed anchor reused, candidate improves +10/1941): admitted.
    h.setup(1, 1500, 1510, 1941, 0);
    semantic_publication_prepare_model_update_admissibility(h.build_inputs(true, 0.0));
    require(h.admissibility_destination == 1 && h.refusal_destination.reason == 0 &&
            h.results[1].reason == 0 &&
            __longlong_as_double((long long)h.results[1].measurement_bits) == (10.0 / 1941.0),
            "step 1 retry above anchor was not admitted");

    // 4. Step 5 small negative step jitter (-2/1941 >= -0.002) while +8/1941 above anchor: admitted.
    h.setup(5, 1510, 1508, 1941, 0);
    semantic_publication_prepare_model_update_admissibility(h.build_inputs(true, 0.0));
    require(h.admissibility_destination == 1 && h.refusal_destination.reason == 0 &&
            h.results[1].reason == 0,
            "allowed step jitter above anchor floor was erroneously refused");

    // 5. Step 5 single-step crash (-15/1941 < -0.002 AND -1/1941 < 0.0): reason=2 beats reason=10.
    h.setup(5, 1514, 1499, 1941, 0);
    semantic_publication_prepare_model_update_admissibility(h.build_inputs(true, 0.0));
    require(h.admissibility_destination == 0 && h.results[1].reason == 2 &&
            h.refusal_destination.reason == 2 &&
            __longlong_as_double((long long)h.refusal_destination.measurement_bits) == (-15.0 / 1941.0),
            "step jitter reason=2 did not take deterministic precedence over anchor reason=10");

    // 6. Step 5 slow cumulative erosion below anchor (1500 -> 1499): reason=10 refuses.
    h.setup(5, 1500, 1499, 1941, 0);
    semantic_publication_prepare_model_update_admissibility(h.build_inputs(true, 0.0));
    require(h.admissibility_destination == 0 && h.results[1].reason == 10 &&
            h.refusal_destination.reason == 10,
            "cumulative erosion below anchor floor was not refused with reason=10");

    // 7. Protected token lost + anchor below floor: reason=6 wins deterministically over reason=10.
    h.setup(5, 1500, 1499, 1941, 1);
    semantic_publication_prepare_model_update_admissibility(h.build_inputs(true, 0.0));
    require(h.admissibility_destination == 0 && h.results[1].reason == 6 &&
            h.refusal_destination.reason == 6,
            "protected_lost reason=6 did not take precedence over anchor reason=10");

    // 7b. Rebound anchor after DirectSemanticSession::handoff_model_context (new target
    //     original_instance + recomputed SHA-256 seal) is accepted on target session and
    //     continues enforcing cumulative anchor floor against original phase-start count.
    {
        const uint64_t next_orig[4]{0x5555, 0x6666, 0x7777, 0x8888};
        SemanticRetentionAnchorRecord rebound = h.anchor;
        std::copy(next_orig, next_orig + 4, rebound.phase_instance);
        semantic_graph::sha256(reinterpret_cast<const uint8_t*>(&rebound),
            offsetof(SemanticRetentionAnchorRecord, seal), rebound.seal, nullptr);
        SemanticRetentionAnchorRecord saved = h.anchor;
        h.anchor = rebound;
        h.setup(12, 1500, 1499, 1941, 0);
        std::copy(next_orig, next_orig + 4, h.banks[0].header.original_instance);
        semantic_publication_prepare_model_update_admissibility(h.build_inputs(true, 0.0));
        require(h.admissibility_destination == 0 && h.results[1].reason == 10 &&
                h.refusal_destination.reason == 10 &&
                __longlong_as_double((long long)h.refusal_destination.measurement_bits) == (-1.0 / 1941.0),
                "rebound anchor on handoff target did not enforce reason=10");
        h.setup(12, 1508, 1506, 1941, 0);
        std::copy(next_orig, next_orig + 4, h.banks[0].header.original_instance);
        semantic_publication_prepare_model_update_admissibility(h.build_inputs(true, 0.0));
        require(h.admissibility_destination == 1 && h.refusal_destination.reason == 0 &&
                h.results[1].reason == 0,
                "rebound anchor on handoff target erroneously refused allowed jitter above anchor");
        h.anchor = saved;
    }

    // 8. Fail-closed integrity traps on tampering / phase mismatch / mid-phase reset / bad config.
    const SemanticRetentionAnchorRecord good_anchor = h.anchor;

    require_content_trap([&] {
        h.anchor = good_anchor;
        h.anchor.seal[0] ^= 1ULL;
        h.setup(5, 1510, 1510, 1941, 0);
        semantic_publication_prepare_model_update_admissibility(h.build_inputs(true, 0.0));
    }, "tampered anchor SHA-256 seal did not trap");

    require_content_trap([&] {
        h.anchor = good_anchor;
        h.setup(5, 1510, 1510, 1941, 0);
        h.rows[1].content_identity[0] ^= 1ULL;
        h.canaries[1].row_content_identity[0] ^= 1ULL;
        semantic_publication_prepare_model_update_admissibility(h.build_inputs(true, 0.0));
    }, "mismatched retention row content_identity did not trap");

    require_content_trap([&] {
        h.anchor = good_anchor;
        h.setup(5, 1510, 1510, 1942, 0);
        semantic_publication_prepare_model_update_admissibility(h.build_inputs(true, 0.0));
    }, "mismatched retention_denominator did not trap");

    require_content_trap([&] {
        h.anchor = good_anchor;
        h.setup(5, 1510, 1510, 1941, 0);
        h.banks[0].header.original_instance[0] ^= 1ULL;
        semantic_publication_prepare_model_update_admissibility(h.build_inputs(true, 0.0));
    }, "stale anchor from prior phase original_instance did not trap");

    require_content_trap([&] {
        std::memset(&h.anchor, 0, sizeof(h.anchor));
        h.anchor.abi = 0;
        h.anchor.phase_start_generation = 1;
        std::copy(orig_inst, orig_inst + 4, h.anchor.phase_instance);
        h.setup(5, 1510, 1510, 1941, 0);
        semantic_publication_prepare_model_update_admissibility(h.build_inputs(true, 0.0));
    }, "mid-phase unsealed anchor reset (model_generation > phase_start_generation) did not trap");

    require_content_trap([&] {
        h.anchor = good_anchor;
        h.setup(5, 1510, 1510, 1941, 0);
        auto in = h.build_inputs(false, 0.0);
        in.retention_anchor_lower_bits = uint64_t(__double_as_longlong(0.25));
        semantic_publication_prepare_model_update_admissibility(in);
    }, "stray nonzero retention_anchor_lower_bits without anchor pointer did not trap");

    require_content_trap([&] {
        h.anchor = good_anchor;
        h.setup(5, 1510, 1510, 1941, 0);
        semantic_publication_prepare_model_update_admissibility(h.build_inputs(true, 2.0));
    }, "anchor_lower > canary.upper_bound did not trap");
}

int main() {
    dual_retention_anchor_barrier_seals_enforces_and_traps();
    std::cout << "semantic retention anchor barrier checks passed\n";
    return 0;
}
