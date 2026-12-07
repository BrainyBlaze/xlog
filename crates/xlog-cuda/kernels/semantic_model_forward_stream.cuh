#ifndef XLOG_SEMANTIC_MODEL_FORWARD_STREAM_CUH
#define XLOG_SEMANTIC_MODEL_FORWARD_STREAM_CUH

// Included after the shared transition's publication, training-view,
// scalar-logit and native-work definitions. Blocks are consumed before the
// producer reuses its contiguous scratch allocation. No logits survive here.
struct ModelForwardStreamState {
    uint64_t abi,phase,row,position,row_count,capacity,vocabulary,scalar_type;
    uint64_t block_positions,role,generation,publication_word,finite,blocks;
    uint64_t row_digest[4],logits_digest[4],selection_identity[4];
    semantic_graph::NativeWorkTally work;
};
struct ModelForwardStreamInputs {
    uint64_t control,lease,selection,state,row_seals,receipt;
    uint64_t row_count,capacity,vocabulary,scalar_type,block_positions,role;
    uint64_t row,position_begin,count,logits,position_stride_bytes;
    uint64_t work_sequence;
    uint64_t leaf_scratch,leaf_capacity;
};
struct ModelStreamLeaf {
    uint64_t digest[4],finite;
    semantic_graph::NativeWorkTally work;
};
struct ModelCanaryStreamRow {
    uint64_t row_ordinal,kind,reason,obligations,baseline_correct,candidate_correct,lost;
    uint64_t retention_denominator,protected_seen,protected_lost,positions,maximum_bits;
    uint64_t baseline_digest[4],candidate_digest[4],identity[4];
};
struct ModelCanaryStreamState {
    uint64_t abi,phase,canary_index,position,row_count,capacity,vocabulary,scalar_type;
    uint64_t block_positions,publication_word,selection_identity[4];
    ModelCanaryStreamRow rows[5];
    semantic_graph::NativeWorkTally work;
};
struct ModelCanaryStreamPosition {
    ModelCanaryStreamRow metrics;
    semantic_graph::NativeWorkTally work;
};
struct ModelCanaryStreamReceipt {
    uint64_t abi,availability,row_count,capacity,vocabulary;
    uint64_t baseline_identity[4],candidate_identity[4],selection_identity[4];
    uint64_t summary_digest[4],identity[4];
};
struct ModelCanaryStreamInputs {
    uint64_t control,lease,selection,roster_rows,objective,canaries,protected_members;
    uint64_t protected_member_count,task,task_words,retention_labels,kinds;
    uint64_t state,receipt,baseline_state,candidate_state;
    uint64_t baseline_row_seals,candidate_row_seals,forward_receipts;
    uint64_t canary_index,position_begin,count,baseline_logits,candidate_logits;
    uint64_t position_stride_bytes;
    uint64_t baseline_leaf_scratch,candidate_leaf_scratch,leaf_capacity,position_scratch;
};
static_assert(sizeof(ModelForwardStreamState)==296,"model forward stream state ABI");
static_assert(sizeof(ModelForwardStreamInputs)==160,"model forward stream inputs ABI");
static_assert(sizeof(ModelStreamLeaf)==128,"model stream leaf ABI");
static_assert(sizeof(ModelCanaryStreamRow)==192,"model canary stream row ABI");
static_assert(sizeof(ModelCanaryStreamState)==1160,"model canary stream state ABI");
static_assert(sizeof(ModelCanaryStreamPosition)==280,"model canary stream position ABI");
static_assert(sizeof(ModelCanaryStreamReceipt)==200,"model canary stream receipt ABI");
static_assert(sizeof(ModelCanaryStreamInputs)==232,"model canary stream inputs ABI");

constexpr uint64_t MODEL_STREAM_LEAF_BYTES=65536;

__device__ void semantic_stream_seed(uint64_t row,uint64_t role,uint64_t rows,
        uint64_t capacity,uint64_t vocabulary,uint64_t scalar_type,uint64_t* digest,
        semantic_graph::NativeWorkTally* work) {
    const uint64_t words[]={0x6d61657274736c6dULL,1,row,role,rows,capacity,vocabulary,scalar_type};
    semantic_graph::sha256(reinterpret_cast<const uint8_t*>(words),sizeof(words),digest,work);
}

struct ModelStreamLeafBytes {
    uint64_t prefix[8];
    const uint8_t* values;
    __device__ uint8_t operator[](uint64_t index) const {
        return index<sizeof(prefix) ? reinterpret_cast<const uint8_t*>(prefix)[index] :
            values[index-sizeof(prefix)];
    }
};

__device__ XLOG_SEMANTIC_FORCEINLINE uint32_t sha256_load_word(const ModelStreamLeafBytes& input,uint64_t offset) {
    if(offset<sizeof(input.prefix)) {
        return semantic_graph::sha256_load_word(reinterpret_cast<const uint8_t*>(input.prefix),offset);
    }
    return semantic_graph::sha256_load_word(input.values,offset-sizeof(input.prefix));
}

struct ModelStreamDigestBytes {
    uint64_t prefix[8];
    const ModelStreamLeaf* leaves;
    __device__ uint8_t operator[](uint64_t index) const {
        if(index<sizeof(prefix))return reinterpret_cast<const uint8_t*>(prefix)[index];
        index-=sizeof(prefix);
        return reinterpret_cast<const uint8_t*>(leaves[index>>5].digest)[index&31ULL];
    }
};

__device__ XLOG_SEMANTIC_FORCEINLINE uint32_t sha256_load_word(const ModelStreamDigestBytes& input,uint64_t offset) {
    if(offset<sizeof(input.prefix)) {
        return semantic_graph::sha256_load_word(reinterpret_cast<const uint8_t*>(input.prefix),offset);
    }
    const uint64_t rel=offset-sizeof(input.prefix);
    const uint64_t leaf=rel>>5;
    const uint32_t word=static_cast<uint32_t>((rel&31ULL)>>2);
    return semantic_graph::sha256_bswap32(reinterpret_cast<const uint32_t*>(input.leaves[leaf].digest)[word]);
}

__device__ void semantic_stream_merge_native(semantic_graph::NativeWorkTally* destination,
        const semantic_graph::NativeWorkTally& source) {
    uint64_t sum=0;
    for(uint32_t event=0;event<9;++event) {
        semantic_graph::charge_native(destination,semantic_graph::NativeWorkEvent::TableSlot,1);
        if(source.events[event]>UINT64_MAX-sum) { destination->overflow=1;return; }
        sum+=source.events[event];
    }
    if(source.overflow || sum!=source.units) { destination->overflow=1;return; }
    for(uint32_t event=0;event<9;++event) {
        semantic_graph::charge_native(destination,semantic_graph::NativeWorkEvent::TableSlot,1);
        semantic_graph::charge_native(destination,static_cast<semantic_graph::NativeWorkEvent>(event),source.events[event]);
    }
}

__device__ void semantic_stream_leaf(uint64_t pointer,uint64_t bytes,uint64_t row,
        uint64_t begin,uint64_t count,uint64_t role,uint64_t scalar_type,uint64_t index,
        ModelStreamLeaf* destination,bool command) {
    ModelStreamLeaf leaf{};leaf.finite=1;
    auto* work=&leaf.work;
    if(index==0 && command)semantic_graph::charge_native(work,semantic_graph::NativeWorkEvent::Command,1);
    const uint64_t offset=index*MODEL_STREAM_LEAF_BYTES;
    const uint64_t length=bytes-offset<MODEL_STREAM_LEAF_BYTES ? bytes-offset : MODEL_STREAM_LEAF_BYTES;
    const uint64_t element=scalar_type==6 ? 4 : 2;
    semantic_graph::charge_native(work,semantic_graph::NativeWorkEvent::Category,length/element);
    semantic_graph::charge_native(work,semantic_graph::NativeWorkEvent::CanonicalByte,length);
    const uint8_t* base=reinterpret_cast<const uint8_t*>(pointer+offset);
    uint64_t byte=0;
    if((reinterpret_cast<uintptr_t>(base)&7ULL)==0ULL) {
        if(scalar_type==6) {
            for(;byte+8<=length;byte+=8) {
                const uint64_t w=*reinterpret_cast<const uint64_t*>(base+byte);
                if(((w&0x7f800000ULL)==0x7f800000ULL) ||
                   (((w>>32)&0x7f800000ULL)==0x7f800000ULL))leaf.finite=0;
            }
        } else {
            const uint16_t exponent=scalar_type==5 ? 0x7f80U : 0x7c00U;
            const uint64_t mask=static_cast<uint64_t>(exponent) |
                                (static_cast<uint64_t>(exponent)<<16) |
                                (static_cast<uint64_t>(exponent)<<32) |
                                (static_cast<uint64_t>(exponent)<<48);
            for(;byte+8<=length;byte+=8) {
                const uint64_t w=*reinterpret_cast<const uint64_t*>(base+byte);
                const uint64_t eq=w&mask;
                if((static_cast<uint16_t>(eq)==exponent) ||
                   (static_cast<uint16_t>(eq>>16)==exponent) ||
                   (static_cast<uint16_t>(eq>>32)==exponent) ||
                   (static_cast<uint16_t>(eq>>48)==exponent))leaf.finite=0;
            }
        }
    }
    for(;byte<length;byte+=element) {
        // IEEE finite classification needs no conversion, exponentiation or
        // reduction. It is identical to isfinite on the canonical scalar load.
        const auto* source=base+byte;
        if(scalar_type==6) {
            if((*reinterpret_cast<const uint32_t*>(source)&0x7f800000U)==0x7f800000U)leaf.finite=0;
        } else {
            const uint16_t bits=*reinterpret_cast<const uint16_t*>(source);
            const uint16_t exponent=scalar_type==5 ? 0x7f80U : 0x7c00U;
            if((bits&exponent)==exponent)leaf.finite=0;
        }
    }
    ModelStreamLeafBytes input{};
    input.prefix[0]=0x6661656c6d616572ULL;input.prefix[1]=1;input.prefix[2]=row;
    input.prefix[3]=begin;input.prefix[4]=count;input.prefix[5]=role;
    input.prefix[6]=index;input.prefix[7]=length;
    input.values=base;
    semantic_graph::charge_native(work,semantic_graph::NativeWorkEvent::CanonicalByte,sizeof(input.prefix)+length);
    semantic_graph::sha256(input,sizeof(input.prefix)+length,leaf.digest,work);
    semantic_graph::charge_native(work,semantic_graph::NativeWorkEvent::CanonicalByte,sizeof(leaf));
    destination[index]=leaf;
}

__device__ bool semantic_stream_block_geometry(uint64_t capacity,uint64_t vocabulary,
        uint64_t scalar_type,uint64_t block_positions,uint64_t begin,uint64_t count,
        uint64_t pointer,uint64_t stride,uint64_t* bytes) {
    const uint64_t element=scalar_type==6 ? 4 : 2;
    if((scalar_type!=4 && scalar_type!=5 && scalar_type!=6) || !capacity ||
       !vocabulary || !block_positions || begin>=capacity ||
       begin%block_positions || count!=(capacity-begin<block_positions ?
           capacity-begin : block_positions) || vocabulary>UINT64_MAX/element ||
       stride!=vocabulary*element || count>UINT64_MAX/stride || !pointer ||
       pointer%element || pointer>UINT64_MAX-count*stride ||
       count*stride>UINT64_MAX/8-64)return false;
    *bytes=count*stride;return true;
}

__device__ void semantic_stream_fold_block(const ModelStreamLeaf* leaves,uint64_t leaf_count,
        uint64_t bytes,uint64_t row,uint64_t begin,uint64_t count,uint64_t* digest,
        semantic_graph::NativeWorkTally* work) {
    ModelStreamDigestBytes input{};
    for(uint32_t word=0;word<4;++word)input.prefix[word]=digest[word];
    input.prefix[4]=row;input.prefix[5]=begin;input.prefix[6]=count;input.prefix[7]=bytes;
    input.leaves=leaves;
    const uint64_t total_bytes=sizeof(input.prefix)+leaf_count*32;
    semantic_graph::charge_native(work,semantic_graph::NativeWorkEvent::CanonicalByte,total_bytes);
    semantic_graph::sha256(input,total_bytes,digest,work);
}

__device__ void semantic_stream_copy_identity(uint64_t* destination,const uint64_t* source,
        semantic_graph::NativeWorkTally* work) {
    semantic_graph::copy_identity(destination,source,work);
}






__device__ bool semantic_stream_forward_valid(const ModelForwardStreamState& state,
        const ModelForwardReceipt& receipt,uint64_t pointer,uint64_t row_seals,
        uint64_t role,const PublicationHeader& baseline,semantic_graph::NativeWorkTally* work) {
    semantic_graph::charge_native(work,semantic_graph::NativeWorkEvent::CanonicalByte,
        sizeof(state)+sizeof(receipt));
    if(state.abi!=1 || state.phase!=2 || state.row!=state.row_count || state.position ||
       state.role!=role || state.publication_word!=baseline.publication_word ||
       state.generation!=baseline.model_generation+(role==1 ? 1 : 0) || receipt.abi!=2 ||
       receipt.availability!=2 || receipt.role!=role || receipt.stream_state!=pointer ||
       receipt.generation!=state.generation || !receipt.work_sequence ||
       receipt.scalar_type!=state.scalar_type || receipt.row_count!=state.row_count ||
       receipt.capacity!=state.capacity || receipt.vocabulary!=state.vocabulary ||
       receipt.block_positions!=state.block_positions || receipt.row_seals!=row_seals ||
       receipt.finite!=state.finite ||
       !publication_identity_equal(receipt.logits_digest,state.logits_digest,work) ||
       !publication_identity_equal(receipt.model_geometry_digest,baseline.model_geometry_digest,work))return false;
    uint64_t identity[4];
    semantic_graph::sha256(reinterpret_cast<const uint8_t*>(&receipt),
        sizeof(receipt)-sizeof(receipt.identity),identity,work);
    return publication_identity_equal(identity,receipt.identity,work);
}

// Complete the actual evaluation by combining its producer admissibility
// with the finite result of the full forward. The original model work enters
// the owning cold tally once per real captured execution.
struct ModelEvaluationStreamInputs {
    uint64_t state,admissible,gate,native_work;
};
static_assert(sizeof(ModelEvaluationStreamInputs)==32,"evaluation stream input ABI");



__device__ bool semantic_stream_task_position(const ModelCanaryStreamInputs& inputs,
        const SemanticTrainingCanaryRecord& canary,const SemanticTrainingObjectiveRecord& objective,
        uint64_t position,uint64_t baseline_token,uint64_t candidate_token,
        ModelCanaryStreamRow& output,semantic_graph::NativeWorkTally* work) {
    if(objective.canary_source_offset>inputs.protected_member_count ||
       objective.canary_source_words>inputs.protected_member_count-objective.canary_source_offset ||
       objective.canary_source_words<13 || canary.obligation_member_offset>inputs.protected_member_count ||
       canary.obligation_member_count>inputs.protected_member_count-canary.obligation_member_offset)return false;
    const auto* members=reinterpret_cast<const uint64_t*>(inputs.protected_members);
    const auto* source=members+objective.canary_source_offset;
    const uint64_t queries=source[12];
    if(!queries || queries>(UINT64_MAX-13)/5 || objective.canary_source_words!=13+5*queries ||
       queries!=canary.obligation_member_count)return false;
    for(uint32_t identity=0;identity<3;++identity) {
        semantic_graph::charge_native(work,semantic_graph::NativeWorkEvent::TableSlot,1);
        if(!(source[identity*4]|source[identity*4+1]|source[identity*4+2]|source[identity*4+3]))return false;
    }
    for(uint64_t query=0;query<queries;++query) {
        semantic_graph::charge_native(work,semantic_graph::NativeWorkEvent::TableSlot,1);
        if(members[canary.obligation_member_offset+query]!=position)continue;
        const auto* statement=source+13+5*query;
        if(!(statement[0]|statement[1]|statement[2]|statement[3]) || statement[4]>3)return false;
        const uint64_t expected=objective.truth_tokens[statement[4]];
        const bool baseline_ok=baseline_token==expected,candidate_ok=candidate_token==expected;
        ++output.obligations;output.baseline_correct+=baseline_ok;
        output.candidate_correct+=candidate_ok;output.lost+=baseline_ok && !candidate_ok;
    }
    return true;
}





// Called once by the existing whole-Update canary gate, after all three stream
// finishes. These are native checks, not producer-side verdicts or extra model
// invocations. The gate still owns resource canary, bounds, refusal precedence,
// final suffix accounting and the sole joint publication.
__device__ bool semantic_stream_comparison_valid(const ModelCanaryStreamState& state,
        const ModelCanaryStreamReceipt& receipt,const ModelForwardReceipt* forwards,
        const SemanticTrainingViewSelection& selection,const SemanticTrainingCanaryRecord* canaries,
        uint64_t rows,uint64_t capacity,uint64_t vocabulary,semantic_graph::NativeWorkTally* work) {
    semantic_graph::charge_native(work,semantic_graph::NativeWorkEvent::CanonicalByte,
        sizeof(state)+sizeof(receipt)+2*sizeof(ModelForwardReceipt));
    if(state.abi!=1 || state.phase!=2 || state.canary_index!=5 || state.position ||
       state.row_count!=rows || state.capacity!=capacity || state.vocabulary!=vocabulary ||
       receipt.abi!=1 || receipt.availability!=2 || receipt.row_count!=rows ||
       receipt.capacity!=capacity || receipt.vocabulary!=vocabulary ||
       !publication_identity_equal(state.selection_identity,selection.identity,work) ||
       !publication_identity_equal(receipt.selection_identity,selection.identity,work) ||
       !publication_identity_equal(receipt.baseline_identity,forwards[0].identity,work) ||
       !publication_identity_equal(receipt.candidate_identity,forwards[1].identity,work))return false;
    for(uint64_t item=0;item<5;++item) {
        semantic_graph::charge_native(work,semantic_graph::NativeWorkEvent::TableSlot,1);
        if(state.rows[item].kind!=canaries[item].kind ||
           state.rows[item].row_ordinal!=canaries[item].row_ordinal ||
           !publication_identity_equal(state.rows[item].identity,canaries[item].identity,work))return false;
    }
    uint64_t summary[4],identity[4];
    semantic_graph::sha256(reinterpret_cast<const uint8_t*>(state.rows),sizeof(state.rows),summary,work);
    semantic_graph::sha256(reinterpret_cast<const uint8_t*>(&receipt),
        sizeof(receipt)-sizeof(receipt.identity),identity,work);
    return publication_identity_equal(summary,receipt.summary_digest,work) &&
        publication_identity_equal(identity,receipt.identity,work);
}

__device__ void semantic_stream_merge_work(const ModelForwardStreamState& baseline,
        const ModelForwardStreamState& candidate,const ModelCanaryStreamState& comparison,
        ExecutionWork& work,semantic_graph::NativeWorkTally* native) {
    const semantic_graph::NativeWorkTally* sources[]={&baseline.work,&candidate.work,&comparison.work};
    for(uint32_t source=0;source<3;++source) {
        const auto& actual=*sources[source];
        uint64_t sum=0;
        for(uint32_t event=0;event<9;++event) {
            semantic_canary_charge(work,native,1,1);
            if(actual.events[event]>UINT64_MAX-sum) { native->overflow=work.overflow=1;return; }
            sum+=actual.events[event];
        }
        if(actual.overflow || sum!=actual.units) { native->overflow=work.overflow=1;return; }
        execution_work_merge_native(work,actual);
        for(uint32_t event=0;event<9;++event) {
            semantic_canary_charge(work,native,1,1);
            semantic_graph::charge_native(native,static_cast<semantic_graph::NativeWorkEvent>(event),actual.events[event]);
        }
        if(native->overflow)work.overflow=1;
    }
}

__device__ bool semantic_stream_full_finite(const ModelForwardStreamState& baseline,
        const ModelForwardStreamState& candidate,semantic_graph::NativeWorkTally* work) {
    semantic_graph::charge_native(work,semantic_graph::NativeWorkEvent::CanonicalByte,2*sizeof(uint64_t));
    semantic_graph::charge_native(work,semantic_graph::NativeWorkEvent::TableSlot,2);
    if(baseline.finite>1 || candidate.finite>1) { semantic_content_integrity_trap();return false; }
    return baseline.finite && candidate.finite;
}

__device__ bool semantic_stream_canary_measurement(const ModelCanaryStreamState& state,
        uint64_t item,const SemanticTrainingCanaryRecord& canary,uint64_t& availability,
        uint64_t& reason,double& measurement) {
    if(item>=5 || canary.kind!=item+1)return false;
    const auto& row=state.rows[item];
    availability=1;reason=row.reason;measurement=0.0;
    if(reason)return true;
    if(canary.kind==1) {
        if(!row.obligations || row.obligations!=canary.obligation_member_count) { reason=7;return true; }
        measurement=__ddiv_rn(double(int64_t(row.candidate_correct)-int64_t(row.baseline_correct)),
            double(row.obligations));availability=2;
    } else if(canary.kind==2) {
        if(!row.retention_denominator || row.protected_seen!=canary.protected_member_count) {
            reason=5;return true;
        }
        measurement=__ddiv_rn(double(int64_t(row.candidate_correct)-int64_t(row.baseline_correct)),
            double(row.retention_denominator));availability=2;
        if(row.protected_lost)reason=6;
    } else if(canary.kind==3) {
        if(!row.positions) { reason=5;return true; }
        measurement=__longlong_as_double((long long)row.maximum_bits);availability=2;
    } else if(canary.kind==4) {
        if(!row.obligations || row.obligations!=canary.obligation_member_count) { reason=7;return true; }
        measurement=-__ddiv_rn(double(row.lost),double(row.obligations));availability=2;
        if(row.lost)reason=7;
    } else {
        // Kind five remains the existing exact whole-attempt resource canary.
        return false;
    }
    return true;
}

#endif
