#include "semantic_transition_device.cuh"

// Recorded at the original model-call site. CUDA graph recording alone never
// writes a call: only execution of the selected branch reaches this node.
extern "C" __global__ void semantic_model_invocation(uint64_t actual,uint64_t native_work,uint64_t count_only) {
    if(blockIdx.x || threadIdx.x)return;
    auto* work=reinterpret_cast<semantic_graph::NativeWorkTally*>(native_work);
    semantic_graph::charge_native(work,semantic_graph::NativeWorkEvent::Command,1);
    auto* values=reinterpret_cast<uint64_t*>(actual);
    uint64_t count=1,overflow=0;
    if(count_only) {
        const uint64_t previous=values[0];
        overflow=values[1] || previous==UINT64_MAX;
        count=previous+uint64_t(!overflow);
        semantic_graph::charge_native(work,semantic_graph::NativeWorkEvent::TableSlot,2);
    }
    values[0]=semantic_graph::written_word(count,work);
    values[1]=semantic_graph::written_word(overflow,work);
    values[2]=semantic_graph::written_word(1,work);
}

// This is the original NativeWorkTally, never an ExecutionWork reinterpretation.
// Parallel writers reduce only their reached stores; capacity is not a charge.
extern "C" __global__ void semantic_model_work_reset(uint64_t actual,uint64_t words,
        uint64_t native_work) {
    if(blockIdx.x)return;
    auto* values=reinterpret_cast<uint64_t*>(actual);
    semantic_graph::NativeWorkTally local{};
    if(threadIdx.x==0)
        semantic_graph::charge_native(&local,semantic_graph::NativeWorkEvent::Command,1);
    for(uint64_t i=threadIdx.x;i<words;i+=blockDim.x)
        values[i]=semantic_graph::written_word(0,&local);
    const auto reached=native_work_reduce_parallel(local);
    if(threadIdx.x==0 && native_work) {
        auto* target=reinterpret_cast<semantic_graph::NativeWorkTally*>(native_work);
        for(uint32_t i=0;i<9;++i)
            semantic_graph::charge_native(target,static_cast<semantic_graph::NativeWorkEvent>(i),reached.events[i]);
        if(reached.overflow)target->overflow=1;
    }
}

// The original cold operation joins model work and its actually reached semantic
// commands. CPU codec is not CUDA model work; no old resident attempt is charged.
// Empty model input requires the original recorder to have explicitly closed.
extern "C" __global__ void semantic_cold_model_work_result(
    uint64_t events,uint64_t count,uint64_t bound,uint64_t semantic_work,uint64_t result) {
    if(blockIdx.x || threadIdx.x)return;
    ExecutionWork work{};
    uint64_t calls=0;
    execution_work_merge_native(work,
        *reinterpret_cast<const semantic_graph::NativeWorkTally*>(semantic_work));
    consume_model_work(ModelWorkInput{events,count,bound},work,&calls);
    auto* output=reinterpret_cast<uint64_t*>(result);
    output[0]=work.overflow || work.model_events!=count || work.model_bound!=bound ? 1 : 0;
    output[1]=work.model_once;output[2]=work.model_events;
    output[3]=work.model_bound;output[4]=calls;
    output[5]=work.native_attempt;
    for(uint32_t i=0;i<9;++i)output[6+i]=work.native_events[i];
}

// Cold observation only: no Update, RNG, optimizer or publication side effect.
extern "C" __global__ void semantic_model_evaluation_result(
    uint64_t events,uint64_t count,uint64_t bound,uint64_t selection,
    uint64_t losses,uint64_t admissible,uint64_t retained_bytes,uint64_t result) {
    if(blockIdx.x || threadIdx.x)return;
    auto* output=reinterpret_cast<uint64_t*>(result);
    ExecutionWork work{};
    uint64_t model_calls=0;
    consume_model_work(ModelWorkInput{events,count,bound},work,&model_calls);
    const auto* values=reinterpret_cast<const float*>(losses);
    const auto* selected=reinterpret_cast<const uint64_t*>(selection);
    uint64_t status=selected[0] || !*reinterpret_cast<const uint8_t*>(admissible) ? 1 : 0;
    if(work.overflow || work.model_events!=count || work.model_bound!=bound)status=2;
    for(uint32_t i=0;i<6;++i) {
        const float value=values[i];
        // Numerical refusal must not hide an incomplete work certificate.
        if(!isfinite(value) && status==0)status=1;
        output[i+1]=__float_as_uint(value);
    }
    output[0]=status;output[7]=work.model_once;output[8]=work.model_events;
    output[9]=work.model_bound;output[10]=retained_bytes;output[11]=model_calls;
}

// Cancellation observes only the actual original work roster. It emits no
// losses, selection status or successful model observation.
extern "C" __global__ void semantic_model_cancellation_work_result(
    uint64_t events,uint64_t count,uint64_t bound,uint64_t result) {
    if(blockIdx.x || threadIdx.x)return;
    ExecutionWork work{};
    uint64_t calls=0;
    consume_model_work(ModelWorkInput{events,count,bound},work,&calls);
    auto* output=reinterpret_cast<uint64_t*>(result);
    output[0]=work.overflow || work.model_events!=count || work.model_bound!=bound ? 1 : 0;
    output[1]=work.model_once;output[2]=work.model_events;
    output[3]=work.model_bound;output[4]=calls;
}

extern "C" __global__ void semantic_model_forward_stream_begin(ModelForwardStreamInputs inputs) {
    if(blockIdx.x || threadIdx.x)return;
    if(!inputs.control || !inputs.lease || !inputs.selection || !inputs.state ||
       !inputs.row_seals || !inputs.receipt || inputs.role>2 || !inputs.row_count ||
       !inputs.capacity || !inputs.vocabulary || !inputs.block_positions ||
       (inputs.scalar_type!=4 && inputs.scalar_type!=5 && inputs.scalar_type!=6)) {
        semantic_content_integrity_trap();return;
    }
    auto& state=*reinterpret_cast<ModelForwardStreamState*>(inputs.state);
    // This device reset, not the host capture cursor, owns EVERY graph replay.
    state=ModelForwardStreamState{};
    semantic_graph::charge_native(&state.work,semantic_graph::NativeWorkEvent::Command,1);
    semantic_graph::charge_native(&state.work,semantic_graph::NativeWorkEvent::CanonicalByte,sizeof(state));
    const auto& control=*reinterpret_cast<const PublicationControl*>(inputs.control);
    const auto& lease=*reinterpret_cast<const PublicationLease*>(inputs.lease);
    const auto* base=publication_acquired_bank(control,lease,&state.work);
    const auto& selection=*reinterpret_cast<const SemanticTrainingViewSelection*>(inputs.selection);
    if(!base || publication_validate_selected_model(control,*base,&state.work) ||
       (inputs.role!=2 && base->header.model_generation>=UINT32_MAX) || selection.status ||
       !selection.row_count || selection.row_count>inputs.row_count ||
       selection.capacity!=inputs.capacity) { semantic_content_integrity_trap();return; }
    state.abi=1;state.phase=1;state.finite=1;state.row_count=inputs.row_count;
    state.capacity=inputs.capacity;state.vocabulary=inputs.vocabulary;
    state.scalar_type=inputs.scalar_type;state.block_positions=inputs.block_positions;
    state.role=inputs.role;state.generation=base->header.model_generation+(inputs.role==1 ? 1 : 0);
    state.publication_word=base->header.publication_word;
    semantic_stream_copy_identity(state.selection_identity,selection.identity,&state.work);
    semantic_stream_seed(0,inputs.role,inputs.row_count,inputs.capacity,
        inputs.vocabulary,inputs.scalar_type,state.row_digest,&state.work);
    semantic_stream_seed(UINT64_MAX,inputs.role,inputs.row_count,inputs.capacity,
        inputs.vocabulary,inputs.scalar_type,state.logits_digest,&state.work);
    auto* rows=reinterpret_cast<uint64_t*>(inputs.row_seals);
    for(uint64_t word=0;word<inputs.row_count*4;++word)
        rows[word]=semantic_graph::written_word(0,&state.work);
    *reinterpret_cast<ModelForwardReceipt*>(inputs.receipt)=ModelForwardReceipt{};
    semantic_graph::charge_native(&state.work,semantic_graph::NativeWorkEvent::CanonicalByte,sizeof(ModelForwardReceipt));
}

extern "C" __global__ void semantic_model_forward_stream_block_leaves(ModelForwardStreamInputs inputs) {
    const uint64_t index=uint64_t(blockIdx.x)*blockDim.x+threadIdx.x;
    const auto& state=*reinterpret_cast<const ModelForwardStreamState*>(inputs.state);
    uint64_t bytes=0;
    if(state.abi!=1 || state.phase!=1 || inputs.row!=state.row ||
       inputs.position_begin!=state.position || state.row>=state.row_count ||
       !semantic_stream_block_geometry(state.capacity,state.vocabulary,state.scalar_type,
           state.block_positions,inputs.position_begin,inputs.count,inputs.logits,
           inputs.position_stride_bytes,&bytes)) { semantic_content_integrity_trap();return; }
    const uint64_t leaves=(bytes+MODEL_STREAM_LEAF_BYTES-1)/MODEL_STREAM_LEAF_BYTES;
    if(!inputs.leaf_scratch || leaves>inputs.leaf_capacity) { semantic_content_integrity_trap();return; }
    if(index>=leaves)return;
    semantic_stream_leaf(inputs.logits,bytes,state.row,inputs.position_begin,inputs.count,
        state.role,state.scalar_type,index,reinterpret_cast<ModelStreamLeaf*>(inputs.leaf_scratch),true);
}

extern "C" __global__ void semantic_model_forward_stream_block(ModelForwardStreamInputs inputs) {
    if(blockIdx.x)return;
    __shared__ uint64_t s_bytes,s_leaf_count;
    __shared__ uint32_t s_valid;
    __shared__ uint64_t s_events[256][9];
    __shared__ uint32_t s_flags[256]; // bit 0 = overflow, bit 1 = nonfinite
    auto& state=*reinterpret_cast<ModelForwardStreamState*>(inputs.state);
    if(threadIdx.x==0) {
        s_valid=0;s_bytes=0;s_leaf_count=0;
        semantic_graph::charge_native(&state.work,semantic_graph::NativeWorkEvent::Command,1);
        uint64_t bytes=0;
        if(state.abi!=1 || state.phase!=1 || inputs.row!=state.row ||
           inputs.position_begin!=state.position || state.row>=state.row_count ||
           !semantic_stream_block_geometry(state.capacity,state.vocabulary,state.scalar_type,
               state.block_positions,inputs.position_begin,inputs.count,inputs.logits,
               inputs.position_stride_bytes,&bytes)) {
            semantic_content_integrity_trap();
        } else {
            const uint64_t leaf_count=(bytes+MODEL_STREAM_LEAF_BYTES-1)/MODEL_STREAM_LEAF_BYTES;
            if(!inputs.leaf_scratch || leaf_count>inputs.leaf_capacity) {
                semantic_content_integrity_trap();
            } else {
                s_bytes=bytes;s_leaf_count=leaf_count;s_valid=1;
            }
        }
    }
    __syncthreads();
    if(!s_valid)return;
    const uint64_t leaf_count=s_leaf_count;
    const auto* leaves=reinterpret_cast<const ModelStreamLeaf*>(inputs.leaf_scratch);
    uint64_t local_events[9]={};
    uint32_t local_flags=0;
    for(uint64_t leaf=threadIdx.x;leaf<leaf_count;leaf+=blockDim.x) {
        const auto& src=leaves[leaf].work;
        uint64_t sum=0;
        bool bad=src.overflow!=0;
        for(uint32_t ev=0;ev<9;++ev) {
            if(src.events[ev]>UINT64_MAX-sum)bad=true;
            else sum+=src.events[ev];
        }
        if(bad || sum!=src.units) {
            local_flags|=1u;
        } else {
            for(uint32_t ev=0;ev<9;++ev) {
                if(src.events[ev]>UINT64_MAX-local_events[ev])local_flags|=1u;
                else local_events[ev]+=src.events[ev];
            }
        }
        if(!leaves[leaf].finite)local_flags|=2u;
    }
    if(threadIdx.x<256) {
        for(uint32_t ev=0;ev<9;++ev)s_events[threadIdx.x][ev]=local_events[ev];
        s_flags[threadIdx.x]=local_flags;
    }
    __syncthreads();
    if(threadIdx.x!=0)return;
    auto* work=&state.work;
    const uint32_t threads=blockDim.x<256 ? blockDim.x : 256;
    uint32_t total_flags=0;
    for(uint32_t t=0;t<threads;++t) {
        total_flags|=s_flags[t];
        for(uint32_t ev=0;ev<9;++ev) {
            semantic_graph::charge_native(work,static_cast<semantic_graph::NativeWorkEvent>(ev),s_events[t][ev]);
        }
    }
    if(total_flags&1u)work->overflow=1;
    if(total_flags&2u)state.finite=0;
    semantic_graph::charge_native(work,semantic_graph::NativeWorkEvent::TableSlot,19ULL*leaf_count);
    semantic_stream_fold_block(leaves,leaf_count,s_bytes,state.row,inputs.position_begin,
        inputs.count,state.row_digest,work);
    state.position+=inputs.count;++state.blocks;
    if(state.position==state.capacity) {
        auto* rows=reinterpret_cast<uint64_t*>(inputs.row_seals);
        semantic_stream_copy_identity(rows+state.row*4,state.row_digest,work);
        publication_fold(state.logits_digest,state.row,state.capacity,state.row_digest,work);
        state.position=0;++state.row;
        if(state.row<state.row_count)
            semantic_stream_seed(state.row,state.role,state.row_count,state.capacity,
                state.vocabulary,state.scalar_type,state.row_digest,work);
    }
    semantic_graph::charge_native(work,semantic_graph::NativeWorkEvent::CanonicalByte,4*sizeof(uint64_t));
}

extern "C" __global__ void semantic_model_forward_stream_finish(ModelForwardStreamInputs inputs) {
    if(blockIdx.x || threadIdx.x)return;
    auto& state=*reinterpret_cast<ModelForwardStreamState*>(inputs.state);
    auto* work=&state.work;
    semantic_graph::charge_native(work,semantic_graph::NativeWorkEvent::Command,1);
    const auto& control=*reinterpret_cast<const PublicationControl*>(inputs.control);
    const auto& lease=*reinterpret_cast<const PublicationLease*>(inputs.lease);
    const auto* base=publication_acquired_bank(control,lease,work);
    if(!base || state.abi!=1 || state.phase!=1 || state.row!=state.row_count ||
       state.position || state.publication_word!=base->header.publication_word ||
       state.generation!=base->header.model_generation+(state.role==1 ? 1 : 0) || !inputs.work_sequence ||
       inputs.role!=state.role) { semantic_content_integrity_trap();return; }
    ModelForwardReceipt receipt{};
    receipt.abi=2;receipt.availability=2;receipt.role=state.role;
    receipt.generation=state.generation;receipt.work_sequence=inputs.work_sequence;
    // Stream identity replaces a fictitious dense pointer. The owner is retained
    // until the original graph's known terminal retirement, including failures.
    receipt.stream_state=inputs.state;receipt.scalar_type=state.scalar_type;
    receipt.row_count=state.row_count;receipt.capacity=state.capacity;receipt.vocabulary=state.vocabulary;
    receipt.block_positions=state.block_positions;
    receipt.row_seals=inputs.row_seals;receipt.finite=state.finite;
    semantic_stream_copy_identity(receipt.model_geometry_digest,base->header.model_geometry_digest,work);
    semantic_stream_copy_identity(receipt.logits_digest,state.logits_digest,work);
    semantic_graph::sha256(reinterpret_cast<const uint8_t*>(&receipt),
        sizeof(receipt)-sizeof(receipt.identity),receipt.identity,work);
    *reinterpret_cast<ModelForwardReceipt*>(inputs.receipt)=receipt;state.phase=2;
    semantic_graph::charge_native(work,semantic_graph::NativeWorkEvent::CanonicalByte,
        sizeof(receipt)+sizeof(state.phase));
}

extern "C" __global__ void semantic_model_evaluation_stream_binding(
        ModelEvaluationStreamInputs inputs) {
    if(blockIdx.x || threadIdx.x)return;
    auto* target=reinterpret_cast<semantic_graph::NativeWorkTally*>(inputs.native_work);
    semantic_graph::NativeWorkTally work{};
    semantic_graph::charge_native(&work,semantic_graph::NativeWorkEvent::Command,1);
    const auto& state=*reinterpret_cast<const ModelForwardStreamState*>(inputs.state);
    const uint8_t admissible=*reinterpret_cast<const uint8_t*>(inputs.admissible);
    semantic_graph::charge_native(&work,semantic_graph::NativeWorkEvent::CanonicalByte,1);
    *reinterpret_cast<uint64_t*>(inputs.gate)=semantic_graph::written_word(
        admissible && state.finite,&work);
    semantic_stream_merge_native(&work,state.work);
    semantic_stream_merge_native(target,work);
    if(work.overflow || target->overflow) {
        target->overflow=1;semantic_content_integrity_trap();
    }
}

extern "C" __global__ void semantic_model_canary_stream_begin(ModelCanaryStreamInputs inputs) {
    if(blockIdx.x || threadIdx.x)return;
    auto& state=*reinterpret_cast<ModelCanaryStreamState*>(inputs.state);
    state=ModelCanaryStreamState{};
    semantic_graph::charge_native(&state.work,semantic_graph::NativeWorkEvent::Command,1);
    semantic_graph::charge_native(&state.work,semantic_graph::NativeWorkEvent::CanonicalByte,sizeof(state));
    const auto& control=*reinterpret_cast<const PublicationControl*>(inputs.control);
    const auto& lease=*reinterpret_cast<const PublicationLease*>(inputs.lease);
    const auto* base=publication_acquired_bank(control,lease,&state.work);
    const auto& selection=*reinterpret_cast<const SemanticTrainingViewSelection*>(inputs.selection);
    const auto& baseline=*reinterpret_cast<const ModelForwardStreamState*>(inputs.baseline_state);
    const auto& candidate=*reinterpret_cast<const ModelForwardStreamState*>(inputs.candidate_state);
    const auto* receipts=reinterpret_cast<const ModelForwardReceipt*>(inputs.forward_receipts);
    if(!base || selection.status ||
       !semantic_stream_forward_valid(baseline,receipts[0],inputs.baseline_state,
           inputs.baseline_row_seals,0,base->header,&state.work) ||
       !semantic_stream_forward_valid(candidate,receipts[1],inputs.candidate_state,
           inputs.candidate_row_seals,1,base->header,&state.work) ||
       receipts[0].work_sequence>=receipts[1].work_sequence ||
       baseline.row_count!=candidate.row_count || baseline.capacity!=candidate.capacity ||
       baseline.vocabulary!=candidate.vocabulary || baseline.scalar_type!=candidate.scalar_type ||
       baseline.block_positions!=candidate.block_positions ||
       !publication_identity_equal(baseline.selection_identity,selection.identity,&state.work) ||
       !publication_identity_equal(candidate.selection_identity,selection.identity,&state.work)) {
        semantic_content_integrity_trap();return;
    }
    state.abi=1;state.phase=1;state.row_count=baseline.row_count;
    state.capacity=baseline.capacity;state.vocabulary=baseline.vocabulary;
    state.scalar_type=baseline.scalar_type;state.block_positions=baseline.block_positions;
    state.publication_word=baseline.publication_word;
    semantic_stream_copy_identity(state.selection_identity,selection.identity,&state.work);
    const auto* canaries=reinterpret_cast<const SemanticTrainingCanaryRecord*>(inputs.canaries);
    const auto* rows=reinterpret_cast<const SemanticTrainingRosterRow*>(inputs.roster_rows);
    for(uint64_t item=0;item<5;++item) {
        const auto& canary=canaries[item];
        if(canary.evaluator_abi!=3 || canary.kind!=item+1 ||
           canary.row_ordinal>=selection.row_count || canary.row_ordinal>=state.row_count) {
            semantic_content_integrity_trap();return;
        }
        const auto& row=rows[canary.row_ordinal];
        if(row.ordinal!=canary.row_ordinal || row.window>state.capacity ||
           !publication_identity_equal(row.identity,canary.row_identity,&state.work) ||
           !publication_identity_equal(row.content_identity,canary.row_content_identity,&state.work)) {
            semantic_content_integrity_trap();return;
        }
        if(canary.kind!=1 && canary.kind!=4 && canary.obligation_member_count) {
            semantic_content_integrity_trap();return;
        }
        if(canary.kind==2) {
            if(canary.protected_member_offset>inputs.protected_member_count ||
               canary.protected_member_count>inputs.protected_member_count-canary.protected_member_offset) {
                semantic_content_integrity_trap();return;
            }
            const auto* members=reinterpret_cast<const uint64_t*>(inputs.protected_members);
            const auto* labels=reinterpret_cast<const int64_t*>(inputs.retention_labels);
            uint64_t previous=UINT64_MAX;
            for(uint64_t member=0;member<canary.protected_member_count;++member) {
                semantic_graph::charge_native(&state.work,semantic_graph::NativeWorkEvent::TableSlot,1);
                const uint64_t position=members[canary.protected_member_offset+member];
                if(position>=row.window || (member && position<=previous) ||
                   labels[canary.row_ordinal*state.capacity+position]<0) {
                    semantic_content_integrity_trap();return;
                }
                previous=position;
            }
        } else if(canary.protected_member_count) { semantic_content_integrity_trap();return; }
        if(canary.kind==1 || canary.kind==4) {
            TaskProgramBank task_bank{};
            const auto* task=reinterpret_cast<const uint64_t*>(inputs.task);
            if(!task_program_bank(task,inputs.task_words,&task_bank)) {
                semantic_content_integrity_trap();return;
            }
            const uint64_t* goal=task_bank.task.goal_witness;
            for(uint32_t root=0;root<4;++root) {
                bool present=false;
                for(uint32_t word=0;word<4;++word) {
                    semantic_graph::charge_native(&state.work,semantic_graph::NativeWorkEvent::TableSlot,1);
                    present|=goal[root*4+word]!=0;
                }
                if(!present) { semantic_content_integrity_trap();return; }
            }
            if(!goal[16] || !goal[17]) { semantic_content_integrity_trap();return; }
        }
        auto& output=state.rows[item];output.kind=canary.kind;output.row_ordinal=canary.row_ordinal;
        semantic_stream_copy_identity(output.identity,canary.identity,&state.work);
        semantic_stream_seed(canary.row_ordinal,0,state.row_count,state.capacity,
            state.vocabulary,state.scalar_type,output.baseline_digest,&state.work);
        semantic_stream_seed(canary.row_ordinal,1,state.row_count,state.capacity,
            state.vocabulary,state.scalar_type,output.candidate_digest,&state.work);
        semantic_graph::charge_native(&state.work,semantic_graph::NativeWorkEvent::TableSlot,1);
    }
    *reinterpret_cast<ModelCanaryStreamReceipt*>(inputs.receipt)=ModelCanaryStreamReceipt{};
    semantic_graph::charge_native(&state.work,semantic_graph::NativeWorkEvent::CanonicalByte,
        sizeof(ModelCanaryStreamReceipt));
}

extern "C" __global__ void semantic_model_canary_stream_block_leaves(ModelCanaryStreamInputs inputs) {
    const uint64_t index=uint64_t(blockIdx.x)*blockDim.x+threadIdx.x;
    const uint64_t role=blockIdx.y;
    const auto& state=*reinterpret_cast<const ModelCanaryStreamState*>(inputs.state);
    uint64_t bytes=0;
    const uint64_t pointer=role ? inputs.candidate_logits : inputs.baseline_logits;
    const uint64_t scratch=role ? inputs.candidate_leaf_scratch : inputs.baseline_leaf_scratch;
    if(role>1 || state.abi!=1 || state.phase!=1 || state.canary_index>=5 ||
       inputs.canary_index!=state.canary_index || inputs.position_begin!=state.position ||
       !semantic_stream_block_geometry(state.capacity,state.vocabulary,state.scalar_type,
           state.block_positions,inputs.position_begin,inputs.count,pointer,
           inputs.position_stride_bytes,&bytes)) { semantic_content_integrity_trap();return; }
    const uint64_t leaves=(bytes+MODEL_STREAM_LEAF_BYTES-1)/MODEL_STREAM_LEAF_BYTES;
    if(!scratch || leaves>inputs.leaf_capacity) { semantic_content_integrity_trap();return; }
    if(index>=leaves)return;
    semantic_stream_leaf(pointer,bytes,state.rows[state.canary_index].row_ordinal,
        inputs.position_begin,inputs.count,role,state.scalar_type,index,
        reinterpret_cast<ModelStreamLeaf*>(scratch),role==0);
}

extern "C" __global__ void semantic_model_canary_stream_block_positions(ModelCanaryStreamInputs inputs) {
    const uint64_t local=uint64_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if(local>=inputs.count)return;
    const auto& state=*reinterpret_cast<const ModelCanaryStreamState*>(inputs.state);
    ModelCanaryStreamPosition partial{};
    auto& output=partial.metrics;
    auto* work=&partial.work;
    if(local==0)semantic_graph::charge_native(work,semantic_graph::NativeWorkEvent::Command,1);
    uint64_t bytes=0,candidate_bytes=0;
    if(state.abi!=1 || state.phase!=1 || state.canary_index>=5 ||
       inputs.canary_index!=state.canary_index || inputs.position_begin!=state.position ||
       !semantic_stream_block_geometry(state.capacity,state.vocabulary,state.scalar_type,
           state.block_positions,inputs.position_begin,inputs.count,inputs.baseline_logits,
           inputs.position_stride_bytes,&bytes) ||
       !semantic_stream_block_geometry(state.capacity,state.vocabulary,state.scalar_type,
           state.block_positions,inputs.position_begin,inputs.count,inputs.candidate_logits,
           inputs.position_stride_bytes,&candidate_bytes)) { semantic_content_integrity_trap();return; }
    output.row_ordinal=state.rows[state.canary_index].row_ordinal;
    output.kind=state.rows[state.canary_index].kind;
    output.reason=state.rows[state.canary_index].reason;
    const auto& canary=reinterpret_cast<const SemanticTrainingCanaryRecord*>(inputs.canaries)[state.canary_index];
    const auto& row=reinterpret_cast<const SemanticTrainingRosterRow*>(inputs.roster_rows)[output.row_ordinal];
    const auto& objective=*reinterpret_cast<const SemanticTrainingObjectiveRecord*>(inputs.objective);
    const auto* labels=reinterpret_cast<const int64_t*>(inputs.retention_labels);
    const auto* kinds=reinterpret_cast<const int64_t*>(inputs.kinds);
    const auto* members=reinterpret_cast<const uint64_t*>(inputs.protected_members);
    ModelCanaryLogitLayout geometry{};geometry.scalar_type=state.scalar_type;
    geometry.vocabulary=state.vocabulary;geometry.position_stride_bytes=inputs.position_stride_bytes;
    geometry.vocabulary_stride_bytes=state.scalar_type==6 ? 4 : 2;
    ExecutionWork calculation{};
    // Each independent position keeps the canonical vocabulary iteration and
    // FP64 exp/sum order. Only integer counts and maxima combine afterward.
    for(uint32_t once=0;once<1;++once) {
        const uint64_t position=inputs.position_begin+local;
        if(position>=row.window || output.reason)continue;
        bool metric_position=false;
        int64_t retention_label=-1;
        if(canary.kind==1 || canary.kind==4) {
            if(canary.obligation_member_offset>inputs.protected_member_count ||
               canary.obligation_member_count>inputs.protected_member_count-canary.obligation_member_offset) {
                output.reason=7;continue;
            }
            for(uint64_t obligation=0;obligation<canary.obligation_member_count;++obligation) {
                semantic_graph::charge_native(work,semantic_graph::NativeWorkEvent::TableSlot,1);
                metric_position|=members[canary.obligation_member_offset+obligation]==position;
            }
        } else if(canary.kind==2) {
            retention_label=labels[output.row_ordinal*state.capacity+position];
            semantic_graph::charge_native(work,semantic_graph::NativeWorkEvent::CanonicalByte,sizeof(retention_label));
            metric_position=retention_label>=0;
        } else if(canary.kind==3) {
            semantic_graph::charge_native(work,semantic_graph::NativeWorkEvent::CanonicalByte,sizeof(int64_t));
            metric_position=kinds[output.row_ordinal*state.capacity+position]!=0;
        }
        if(!metric_position)continue;
        uint64_t baseline_token=0,candidate_token=0;
        if(canary.kind!=3 &&
           (!semantic_canary_argmax(geometry,inputs.baseline_logits,local,baseline_token,calculation,work) ||
            !semantic_canary_argmax(geometry,inputs.candidate_logits,local,candidate_token,calculation,work))) {
            output.reason=(canary.kind==1 || canary.kind==4) ? 7 : 1;continue;
        }
        if(canary.kind==1 || canary.kind==4) {
            if(!semantic_stream_task_position(inputs,canary,objective,position,
                    baseline_token,candidate_token,output,work))output.reason=7;
        } else if(canary.kind==2) {
            const int64_t label=retention_label;
            if(uint64_t(label)>=state.vocabulary) { output.reason=5;continue; }
            ++output.retention_denominator;
            const bool baseline_ok=baseline_token==uint64_t(label),candidate_ok=candidate_token==uint64_t(label);
            output.baseline_correct+=baseline_ok;output.candidate_correct+=candidate_ok;
            for(uint64_t member=0;member<canary.protected_member_count;++member) {
                semantic_graph::charge_native(work,semantic_graph::NativeWorkEvent::TableSlot,1);
                if(members[canary.protected_member_offset+member]==position) {
                    output.protected_lost+=baseline_ok && !candidate_ok;++output.protected_seen;
                }
            }
        } else if(canary.kind==3) {
            ++output.positions;
            double baseline_max=0.0,baseline_log=0.0,candidate_max=0.0,candidate_log=0.0;
            if(!semantic_canary_log_normalizer(geometry,inputs.baseline_logits,local,baseline_max,baseline_log,calculation,work) ||
               !semantic_canary_log_normalizer(geometry,inputs.candidate_logits,local,candidate_max,candidate_log,calculation,work)) {
                output.reason=1;continue;
            }
            double maximum=__longlong_as_double((long long)output.maximum_bits);
            for(uint64_t vocabulary=0;vocabulary<state.vocabulary;++vocabulary) {
                const uint64_t offset=local*inputs.position_stride_bytes+vocabulary*geometry.vocabulary_stride_bytes;
                const double baseline=__dsub_rn(__dsub_rn(semantic_canary_logit(inputs.baseline_logits,
                    state.scalar_type,offset),baseline_max),baseline_log);
                const double candidate=__dsub_rn(__dsub_rn(semantic_canary_logit(inputs.candidate_logits,
                    state.scalar_type,offset),candidate_max),candidate_log);
                const double difference=fabs(__dsub_rn(candidate,baseline));
                semantic_graph::charge_native(work,semantic_graph::NativeWorkEvent::Category,2);
                if(!isfinite(difference)) { output.reason=1;break; }
                if(difference>maximum)maximum=difference;
            }
            output.maximum_bits=(uint64_t)__double_as_longlong(maximum);
        }
    }
    if(calculation.overflow)work->overflow=1;
    semantic_graph::charge_native(work,semantic_graph::NativeWorkEvent::CanonicalByte,sizeof(partial));
    reinterpret_cast<ModelCanaryStreamPosition*>(inputs.position_scratch)[local]=partial;
}

extern "C" __global__ void semantic_model_canary_stream_block(ModelCanaryStreamInputs inputs) {
    if(blockIdx.x)return;
    __shared__ uint64_t s_bytes,s_candidate_bytes,s_leaf_count;
    __shared__ uint32_t s_valid;
    __shared__ uint64_t s_events[256][9];
    __shared__ uint32_t s_overflow[256];
    auto& state=*reinterpret_cast<ModelCanaryStreamState*>(inputs.state);
    if(threadIdx.x==0) {
        s_valid=0;s_bytes=0;s_candidate_bytes=0;s_leaf_count=0;
        semantic_graph::charge_native(&state.work,semantic_graph::NativeWorkEvent::Command,1);
        uint64_t bytes=0,candidate_bytes=0;
        if(state.abi!=1 || state.phase!=1 || state.canary_index>=5 ||
           inputs.canary_index!=state.canary_index || inputs.position_begin!=state.position ||
           !semantic_stream_block_geometry(state.capacity,state.vocabulary,state.scalar_type,
               state.block_positions,inputs.position_begin,inputs.count,inputs.baseline_logits,
               inputs.position_stride_bytes,&bytes) ||
           !semantic_stream_block_geometry(state.capacity,state.vocabulary,state.scalar_type,
               state.block_positions,inputs.position_begin,inputs.count,inputs.candidate_logits,
               inputs.position_stride_bytes,&candidate_bytes)) {
            semantic_content_integrity_trap();
        } else {
            const uint64_t leaf_count=(bytes+MODEL_STREAM_LEAF_BYTES-1)/MODEL_STREAM_LEAF_BYTES;
            if(!inputs.baseline_leaf_scratch || !inputs.candidate_leaf_scratch || !inputs.position_scratch ||
               leaf_count>inputs.leaf_capacity) {
                semantic_content_integrity_trap();
            } else {
                s_bytes=bytes;s_candidate_bytes=candidate_bytes;s_leaf_count=leaf_count;s_valid=1;
            }
        }
    }
    __syncthreads();
    if(!s_valid)return;
    const uint64_t leaf_count=s_leaf_count;
    const auto* baseline_leaves=reinterpret_cast<const ModelStreamLeaf*>(inputs.baseline_leaf_scratch);
    const auto* candidate_leaves=reinterpret_cast<const ModelStreamLeaf*>(inputs.candidate_leaf_scratch);
    uint64_t local_events[9]={};
    uint32_t local_ovf=0;
    auto accum_tally=[&](const semantic_graph::NativeWorkTally& src) {
        uint64_t sum=0;
        bool bad=src.overflow!=0;
        for(uint32_t ev=0;ev<9;++ev) {
            if(src.events[ev]>UINT64_MAX-sum)bad=true;
            else sum+=src.events[ev];
        }
        if(bad || sum!=src.units) {
            local_ovf=1u;
        } else {
            for(uint32_t ev=0;ev<9;++ev) {
                if(src.events[ev]>UINT64_MAX-local_events[ev])local_ovf=1u;
                else local_events[ev]+=src.events[ev];
            }
        }
    };
    for(uint64_t leaf=threadIdx.x;leaf<leaf_count;leaf+=blockDim.x) {
        accum_tally(baseline_leaves[leaf].work);
        accum_tally(candidate_leaves[leaf].work);
    }
    if(threadIdx.x<256) {
        for(uint32_t ev=0;ev<9;++ev)s_events[threadIdx.x][ev]=local_events[ev];
        s_overflow[threadIdx.x]=local_ovf;
    }
    __syncthreads();
    if(threadIdx.x!=0)return;
    auto* work=&state.work;
    auto& output=state.rows[state.canary_index];
    const auto* positions=reinterpret_cast<const ModelCanaryStreamPosition*>(inputs.position_scratch);
    for(uint64_t local=0;local<inputs.count;++local) {
        const auto& partial=positions[local];
        semantic_stream_merge_native(work,partial.work);
        semantic_graph::charge_native(work,semantic_graph::NativeWorkEvent::TableSlot,1);
        if(output.reason)continue;
        if(partial.metrics.reason) { output.reason=partial.metrics.reason;continue; }
        output.obligations+=partial.metrics.obligations;
        output.baseline_correct+=partial.metrics.baseline_correct;
        output.candidate_correct+=partial.metrics.candidate_correct;output.lost+=partial.metrics.lost;
        output.retention_denominator+=partial.metrics.retention_denominator;
        output.protected_seen+=partial.metrics.protected_seen;output.protected_lost+=partial.metrics.protected_lost;
        output.positions+=partial.metrics.positions;
        if(__longlong_as_double((long long)partial.metrics.maximum_bits)>
           __longlong_as_double((long long)output.maximum_bits))output.maximum_bits=partial.metrics.maximum_bits;
    }
    const uint32_t threads=blockDim.x<256 ? blockDim.x : 256;
    for(uint32_t t=0;t<threads;++t) {
        if(s_overflow[t])work->overflow=1;
        for(uint32_t ev=0;ev<9;++ev) {
            semantic_graph::charge_native(work,static_cast<semantic_graph::NativeWorkEvent>(ev),s_events[t][ev]);
        }
    }
    semantic_graph::charge_native(work,semantic_graph::NativeWorkEvent::TableSlot,38ULL*leaf_count);
    semantic_stream_fold_block(baseline_leaves,leaf_count,s_bytes,output.row_ordinal,
        inputs.position_begin,inputs.count,output.baseline_digest,work);
    semantic_stream_fold_block(candidate_leaves,leaf_count,s_candidate_bytes,output.row_ordinal,
        inputs.position_begin,inputs.count,output.candidate_digest,work);
    state.position+=inputs.count;
    if(state.position==state.capacity) {
        const auto* baseline_rows=reinterpret_cast<const uint64_t*>(inputs.baseline_row_seals);
        const auto* candidate_rows=reinterpret_cast<const uint64_t*>(inputs.candidate_row_seals);
        if(!publication_identity_equal(output.baseline_digest,baseline_rows+output.row_ordinal*4,work) ||
           !publication_identity_equal(output.candidate_digest,candidate_rows+output.row_ordinal*4,work)) {
            semantic_content_integrity_trap();return;
        }
        state.position=0;++state.canary_index;
    }
    semantic_graph::charge_native(work,semantic_graph::NativeWorkEvent::CanonicalByte,sizeof(output)+16);
}

extern "C" __global__ void semantic_model_canary_stream_finish(ModelCanaryStreamInputs inputs) {
    if(blockIdx.x || threadIdx.x)return;
    auto& state=*reinterpret_cast<ModelCanaryStreamState*>(inputs.state);
    auto* work=&state.work;
    semantic_graph::charge_native(work,semantic_graph::NativeWorkEvent::Command,1);
    if(state.abi!=1 || state.phase!=1 || state.canary_index!=5 || state.position) {
        semantic_content_integrity_trap();return;
    }
    const auto* canaries=reinterpret_cast<const SemanticTrainingCanaryRecord*>(inputs.canaries);
    for(uint64_t item=0;item<5;++item) {
        auto& row=state.rows[item];const auto& canary=canaries[item];
        if(!row.reason && ((canary.kind==1 || canary.kind==4) &&
           (!row.obligations || row.obligations!=canary.obligation_member_count)))row.reason=7;
        if(!row.reason && canary.kind==2 && (!row.retention_denominator ||
           row.protected_seen!=canary.protected_member_count))row.reason=5;
        if(!row.reason && canary.kind==3 && !row.positions)row.reason=5;
        semantic_graph::charge_native(work,semantic_graph::NativeWorkEvent::TableSlot,1);
    }
    const auto* forwards=reinterpret_cast<const ModelForwardReceipt*>(inputs.forward_receipts);
    ModelCanaryStreamReceipt receipt{};receipt.abi=1;receipt.availability=2;
    receipt.row_count=state.row_count;receipt.capacity=state.capacity;receipt.vocabulary=state.vocabulary;
    semantic_stream_copy_identity(receipt.baseline_identity,forwards[0].identity,work);
    semantic_stream_copy_identity(receipt.candidate_identity,forwards[1].identity,work);
    semantic_stream_copy_identity(receipt.selection_identity,state.selection_identity,work);
    semantic_graph::sha256(reinterpret_cast<const uint8_t*>(state.rows),sizeof(state.rows),receipt.summary_digest,work);
    semantic_graph::sha256(reinterpret_cast<const uint8_t*>(&receipt),
        sizeof(receipt)-sizeof(receipt.identity),receipt.identity,work);
    *reinterpret_cast<ModelCanaryStreamReceipt*>(inputs.receipt)=receipt;state.phase=2;
    semantic_graph::charge_native(work,semantic_graph::NativeWorkEvent::CanonicalByte,sizeof(receipt)+8);
}
