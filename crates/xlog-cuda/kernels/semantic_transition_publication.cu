#include "semantic_transition_device.cuh"

// Convergent across all threads in the launch block when convergent==true
// (works for blockDim.x == 1 and 256).
__device__ void publication_command(const Descriptor& descriptor,bool convergent=false) {
    if(!descriptor.publication.control)return;
    auto& control=*reinterpret_cast<PublicationControl*>(descriptor.publication.control);
    const uint64_t op=descriptor.publication.operation;
    if(convergent && (op==6 || op==8 || op==9) && descriptor.publication.lease) {
        semantic_graph::NativeWorkTally* work=nullptr;
        if(threadIdx.x==0) {
            semantic_graph::charge_native(work,semantic_graph::NativeWorkEvent::Command,1);
        }
        uint64_t status=1;
        if(op==6) {
            status=publication_acknowledge(descriptor,control,
                *reinterpret_cast<const PublicationDeliveryInput*>(descriptor.publication.lease));
        } else if(op==8) {
            const auto& input=*reinterpret_cast<const PublicationReplayDeliveryInput*>(descriptor.publication.lease);
            status=publication_acknowledge(descriptor,control,input.delivery,&input);
        } else {
            status=publication_materialize_training(control,
                *reinterpret_cast<const TrainingOriginalMaterializationInput*>(descriptor.publication.lease),work);
        }
        if(threadIdx.x==0) {
            if(op==8) {
                const auto& replay=*reinterpret_cast<const PublicationReplayDeliveryInput*>(descriptor.publication.lease);
                auto* replay_work=reinterpret_cast<semantic_graph::NativeWorkTally*>(replay.native_work);
                semantic_graph::charge_native(replay_work,semantic_graph::NativeWorkEvent::CanonicalByte,sizeof(control.refusal));
            }
            semantic_graph::charge_native(work,semantic_graph::NativeWorkEvent::CanonicalByte,8);
            control.refusal=status;
        }
        __syncthreads();
        return;
    }
    if(convergent && threadIdx.x!=0)return;
    if(op==11 && !publication_pointer_span(descriptor.publication.native_work,
        sizeof(semantic_graph::NativeWorkTally),alignof(semantic_graph::NativeWorkTally))) { control.refusal=1;return; }
    auto* work=op==2 || op==3 || op==10 || op==11 ?
        reinterpret_cast<semantic_graph::NativeWorkTally*>(descriptor.publication.native_work) : nullptr;
    semantic_graph::charge_native(work,semantic_graph::NativeWorkEvent::Command,1);
    uint64_t status=1;
    if(op==1 || op==4 || op==5 || op==7) {
        if(!publication_compare_exchange(control.reader_gate,0,1))status=2;
        else {status=publication_initialize(descriptor,control,op);publication_store(control.reader_gate,0);}
    } else if(op==11 && descriptor.publication.lease) {
        if(!publication_compare_exchange(control.reader_gate,0,1)) {
            status=2;
            if(publication_pointer_span(descriptor.publication.lease,sizeof(PreparedModelContextContinuationDevice),alignof(PreparedModelContextContinuationDevice))) {
                auto& proof=*reinterpret_cast<PreparedModelContextContinuationDevice*>(descriptor.publication.lease);
                if(proof.abi==1 && proof.status==1)proof.status=semantic_graph::written_word(2,work);
            }
        } else {
            semantic_graph::charge_native(work,semantic_graph::NativeWorkEvent::CanonicalByte,sizeof(control.reader_gate));
            status=publication_initialize_model_context_continuation(descriptor,control);
            publication_store(control.reader_gate,0);
            semantic_graph::charge_native(work,semantic_graph::NativeWorkEvent::CanonicalByte,sizeof(control.reader_gate));
        }
    } else if(op==10 && descriptor.publication.lease) {
        if(!publication_compare_exchange(control.reader_gate,0,1)) {
            status=2;
            if(publication_pointer_span(descriptor.publication.lease,sizeof(PreparedActorRefreshDevice),alignof(PreparedActorRefreshDevice))) {
                auto& proof=*reinterpret_cast<PreparedActorRefreshDevice*>(descriptor.publication.lease);
                if(proof.abi==1 && proof.status==1)proof.status=semantic_graph::written_word(2,work);
            }
        }
        else {
            status=publication_initialize_actor_refresh(descriptor,control);
            publication_store(control.reader_gate,0);
        }
    } else if(op==6 && descriptor.publication.lease) {
        status=publication_acknowledge(descriptor,control,
            *reinterpret_cast<const PublicationDeliveryInput*>(descriptor.publication.lease));
    } else if(op==8 && descriptor.publication.lease) {
        const auto& input=*reinterpret_cast<const PublicationReplayDeliveryInput*>(descriptor.publication.lease);
        status=publication_acknowledge(descriptor,control,input.delivery,&input);
    } else if(op==9 && descriptor.publication.lease) {
        status=publication_materialize_training(control,
            *reinterpret_cast<const TrainingOriginalMaterializationInput*>(descriptor.publication.lease),work);
    } else if(descriptor.publication.lease) {
        auto& lease=*reinterpret_cast<PublicationLease*>(descriptor.publication.lease);
        if(op==2)status=publication_acquire(control,lease,0,UINT64_MAX,work);
        if(op==3)status=publication_release(control,lease,work);
        semantic_graph::charge_native(work,semantic_graph::NativeWorkEvent::CanonicalByte,8);
        lease.status=status;
    }
    if(op==8 && descriptor.publication.lease) {
        const auto& replay=*reinterpret_cast<const PublicationReplayDeliveryInput*>(descriptor.publication.lease);
        auto* replay_work=reinterpret_cast<semantic_graph::NativeWorkTally*>(replay.native_work);
        semantic_graph::charge_native(replay_work,semantic_graph::NativeWorkEvent::CanonicalByte,sizeof(control.refusal));
    }
    semantic_graph::charge_native(work,semantic_graph::NativeWorkEvent::CanonicalByte,8);
    control.refusal=status;
}

extern "C" __global__ void semantic_transition_publication_command(Descriptor descriptor) {
    if(blockIdx.x)return;
    publication_command(descriptor,true);
}

extern "C" __global__ void semantic_publication_continue_model_context(Descriptor descriptor,uint64_t frozen_proof_ptr,
        uint64_t source_lease_ptr,uint64_t native_work_ptr) {
    if(blockIdx.x || threadIdx.x)return;
    if(!publication_pointer_span(frozen_proof_ptr,sizeof(PreparedModelContextContinuationDevice),alignof(PreparedModelContextContinuationDevice)) ||
       !publication_pointer_span(native_work_ptr,sizeof(semantic_graph::NativeWorkTally),alignof(semantic_graph::NativeWorkTally)))return;
    auto& proof=*reinterpret_cast<PreparedModelContextContinuationDevice*>(frozen_proof_ptr);
    if(proof.abi!=1 || proof.status!=1)return;
    auto* work=reinterpret_cast<semantic_graph::NativeWorkTally*>(native_work_ptr);
    if(!publication_pointer_span(proof.target_control,sizeof(PublicationControl),alignof(PublicationControl)) ||
       !publication_pointer_span(source_lease_ptr,sizeof(PublicationLease),alignof(PublicationLease))) {
        proof.status=semantic_graph::written_word(2,work);return;
    }
    proof.source_lease=semantic_graph::written_word(source_lease_ptr,work);
    descriptor.publication={proof.target_control,frozen_proof_ptr,11,native_work_ptr};
    publication_command(descriptor);
}

extern "C" __global__ void semantic_publication_prepare_continuation(uint64_t control_ptr,
        uint64_t lease_ptr,ContinuationInputs inputs,uint64_t native_work_ptr,
        uint64_t copied_bytes,uint64_t copy_commands) {
    if(blockIdx.x)return;
    __shared__ uint32_t s_bad;
    auto* work=reinterpret_cast<semantic_graph::NativeWorkTally*>(native_work_ptr);
    if(threadIdx.x==0) {
        semantic_graph::charge_native(work,semantic_graph::NativeWorkEvent::Command,1);
        // Reaching this ordered command proves the original fixed D2D copy list
        // preceding it on this stream completed. Capacity is never an actual charge.
        semantic_graph::charge_native(work,semantic_graph::NativeWorkEvent::Command,copy_commands);
        semantic_graph::charge_native(work,semantic_graph::NativeWorkEvent::CanonicalByte,copied_bytes);
        s_bad=(!control_ptr || control_ptr%alignof(PublicationControl) || control_ptr>UINT64_MAX-sizeof(PublicationControl) ||
               !lease_ptr || lease_ptr%alignof(PublicationLease) || lease_ptr>UINT64_MAX-sizeof(PublicationLease)) ? 1u : 0u;
    }
    __syncthreads();
    if(s_bad) {
        if(threadIdx.x==0)semantic_content_integrity_trap();
        return;
    }
    const uint64_t err=publication_prepare_continuation_convergent(
        *reinterpret_cast<PublicationControl*>(control_ptr),
        *reinterpret_cast<const PublicationLease*>(lease_ptr),inputs,
        threadIdx.x==0 ? work : nullptr);
    if(err && threadIdx.x==0)semantic_content_integrity_trap();
}

extern "C" __global__ void semantic_publication_prepare_model_update_admissibility(
        ModelUpdateCanaryInputs inputs) {
    if(blockIdx.x || threadIdx.x)return;
    if(!publication_pointer_span(inputs.native_work,sizeof(semantic_graph::NativeWorkTally),
            alignof(semantic_graph::NativeWorkTally))) { semantic_content_integrity_trap();return; }
    auto* native_work=reinterpret_cast<semantic_graph::NativeWorkTally*>(inputs.native_work);
    // The original canary counter retains this replay's reached work. Binding
    // work remains in its original model scratch and joins at final publication.
    semantic_graph::charge_native(native_work,semantic_graph::NativeWorkEvent::Command,1);
    ExecutionWork work{};
    execution_work_merge_native(work,*native_work);
    if(!publication_pointer_span(inputs.baseline_state,sizeof(ModelForwardStreamState),alignof(ModelForwardStreamState)) ||
       !publication_pointer_span(inputs.candidate_state,sizeof(ModelForwardStreamState),alignof(ModelForwardStreamState)) ||
       !publication_pointer_span(inputs.comparison_state,sizeof(ModelCanaryStreamState),alignof(ModelCanaryStreamState))) {
        semantic_content_integrity_trap();return;
    }
    const auto& baseline=*reinterpret_cast<const ModelForwardStreamState*>(inputs.baseline_state);
    const auto& candidate=*reinterpret_cast<const ModelForwardStreamState*>(inputs.candidate_state);
    const auto& comparison=*reinterpret_cast<const ModelCanaryStreamState*>(inputs.comparison_state);
    // The three original producers finish before this one ordered gate. Their
    // reached events enter the selected model scratch once, also on refusal.
    semantic_stream_merge_work(baseline,candidate,comparison,work,native_work);
    if(!inputs.control || inputs.control%alignof(PublicationControl) ||
       !inputs.lease || inputs.lease%alignof(PublicationLease) ||
       !inputs.selection || inputs.selection%alignof(SemanticTrainingViewSelection) ||
       !inputs.roster_rows || inputs.roster_rows%alignof(SemanticTrainingRosterRow) ||
       !inputs.objective || inputs.objective%alignof(SemanticTrainingObjectiveRecord) ||
       !inputs.canaries || inputs.canaries%alignof(SemanticTrainingCanaryRecord) || inputs.canary_count!=5 ||
       !inputs.task || inputs.task%alignof(uint64_t) || inputs.task_words<39 ||
       (inputs.protected_member_count && (!inputs.protected_members ||
        inputs.protected_members%alignof(uint64_t))) ||
       !publication_pointer_span(inputs.forward_receipts,2*sizeof(ModelForwardReceipt),alignof(ModelForwardReceipt)) ||
       !publication_pointer_span(inputs.comparison_receipt,sizeof(ModelCanaryStreamReceipt),alignof(ModelCanaryStreamReceipt)) ||
       !inputs.retention_labels || inputs.retention_labels%alignof(int64_t) ||
       !inputs.kinds || inputs.kinds%alignof(int64_t) ||
       !inputs.admissibility_source || !inputs.results ||
       inputs.results%alignof(SemanticTrainingCanaryResultRecord) ||
       !inputs.admissibility_destination || !inputs.refusal_destination ||
       inputs.refusal_destination%alignof(SemanticTrainingCanaryRefusalRecord)) {
        semantic_content_integrity_trap();return;
    }
    const bool has_retention_anchor=inputs.retention_anchor!=0;
    const double anchor_lower=__longlong_as_double((long long)inputs.retention_anchor_lower_bits);
    if(has_retention_anchor) {
        if(!publication_pointer_span(inputs.retention_anchor,sizeof(SemanticRetentionAnchorRecord),
                alignof(SemanticRetentionAnchorRecord)) || !isfinite(anchor_lower)) {
            semantic_content_integrity_trap();return;
        }
    } else if(inputs.retention_anchor_lower_bits!=0) {
        semantic_content_integrity_trap();return;
    }
    if((inputs.scalar_type!=4 && inputs.scalar_type!=5 && inputs.scalar_type!=6) ||
       !inputs.row_count || !inputs.capacity || !inputs.vocabulary || !inputs.block_positions ||
       inputs.row_count>UINT64_MAX/(4*sizeof(uint64_t)) ||
       !publication_pointer_span(inputs.baseline_row_seals,inputs.row_count*4*sizeof(uint64_t),alignof(uint64_t)) ||
       !publication_pointer_span(inputs.candidate_row_seals,inputs.row_count*4*sizeof(uint64_t),alignof(uint64_t)) ||
       inputs.row_count>UINT64_MAX/sizeof(SemanticTrainingRosterRow) ||
       inputs.capacity>UINT64_MAX/inputs.row_count) {
        semantic_content_integrity_trap();return;
    }
    const auto& control=*reinterpret_cast<const PublicationControl*>(inputs.control);
    const auto& lease=*reinterpret_cast<const PublicationLease*>(inputs.lease);
    semantic_graph::NativeWorkTally input_work{};
    const auto* base=publication_acquired_bank(control,lease,&input_work);
    const auto& selection=*reinterpret_cast<const SemanticTrainingViewSelection*>(inputs.selection);
    const auto* rows=reinterpret_cast<const SemanticTrainingRosterRow*>(inputs.roster_rows);
    const auto& objective=*reinterpret_cast<const SemanticTrainingObjectiveRecord*>(inputs.objective);
    const auto* canaries=reinterpret_cast<const SemanticTrainingCanaryRecord*>(inputs.canaries);
    const auto* task=reinterpret_cast<const uint64_t*>(inputs.task);
    const auto* protected_members=reinterpret_cast<const uint64_t*>(inputs.protected_members);
    const auto* forward_receipts=reinterpret_cast<const ModelForwardReceipt*>(inputs.forward_receipts);
    const auto& comparison_receipt=*reinterpret_cast<const ModelCanaryStreamReceipt*>(inputs.comparison_receipt);
    const auto* baseline_row_seals=reinterpret_cast<const uint64_t*>(inputs.baseline_row_seals);
    const auto* candidate_row_seals=reinterpret_cast<const uint64_t*>(inputs.candidate_row_seals);
    const auto* retention_labels=reinterpret_cast<const int64_t*>(inputs.retention_labels);
    auto* results=reinterpret_cast<SemanticTrainingCanaryResultRecord*>(inputs.results);
    const uint8_t numerical=*reinterpret_cast<const uint8_t*>(inputs.admissibility_source);
    TaskProgramBank program_bank{};
    const bool valid_inputs=!(numerical>1 || objective.evaluator_abi!=3 || objective.canary_count!=5 ||
       objective.row_count!=selection.row_count || objective.capacity!=inputs.capacity ||
       objective.protected_member_count!=inputs.protected_member_count ||
       !selection.row_count || selection.row_count>inputs.row_count || selection.capacity!=inputs.capacity ||
        task[0]!=13 || !task[1] ||
        !task_program_bank(task,inputs.task_words,&program_bank) ||
       !publication_identity_equal(objective.task_identity,task+2,&input_work));
    semantic_canary_merge(work,native_work,input_work);
    if(!valid_inputs) { semantic_content_integrity_trap();return; }
    const double evaluator_min=__longlong_as_double((long long)objective.evaluator_min_bits);
    const double evaluator_max=__longlong_as_double((long long)objective.evaluator_max_bits);
    if(!isfinite(evaluator_min) || !isfinite(evaluator_max) || evaluator_min>evaluator_max) {
        semantic_content_integrity_trap();return;
    }
    for(uint32_t left=0;left<4;++left) {
        semantic_canary_charge(work,native_work,1,1);
        if(objective.truth_tokens[left]>=inputs.vocabulary) { semantic_content_integrity_trap();return; }
        for(uint32_t right=left+1;right<4;++right) {
            semantic_canary_charge(work,native_work,1,1);
            if(objective.truth_tokens[left]==objective.truth_tokens[right]) {
                semantic_content_integrity_trap();return;
            }
        }
    }
    for(uint32_t query=0;query<program_bank.task.queries;++query) {
        semantic_canary_charge(work,native_work,1,1);
        const auto* row=program_bank.task.query(query);
        if(!(row[6]&(uint64_t(1)<<row[5]))) {
            semantic_content_integrity_trap();return;
        }
    }
    consume_model_work(inputs.model_work,work);
    semantic_canary_charge(work,native_work,inputs.copy_bytes,1,semantic_graph::NativeWorkEvent::CanonicalByte);
    uint64_t global_reason=0;
    if(!base || selection.status || inputs.model_work.count==0 ||
       (!inputs.model_work.bound && !inputs.model_work.invocation_counter) ||
       work.model_events!=inputs.model_work.count || work.model_bound!=inputs.model_work.bound)
        global_reason=5;
    semantic_graph::NativeWorkTally receipt_work{};
    if(!global_reason && (!semantic_stream_forward_valid(baseline,forward_receipts[0],inputs.baseline_state,
                inputs.baseline_row_seals,0,base->header,&receipt_work) ||
             !semantic_stream_forward_valid(candidate,forward_receipts[1],inputs.candidate_state,
                inputs.candidate_row_seals,1,base->header,&receipt_work) ||
             baseline.row_count!=inputs.row_count || candidate.row_count!=inputs.row_count ||
             baseline.capacity!=inputs.capacity || candidate.capacity!=inputs.capacity ||
             baseline.vocabulary!=inputs.vocabulary || candidate.vocabulary!=inputs.vocabulary ||
             baseline.scalar_type!=inputs.scalar_type || candidate.scalar_type!=inputs.scalar_type ||
             baseline.finite>1 || candidate.finite>1 ||
             baseline.block_positions!=inputs.block_positions || candidate.block_positions!=inputs.block_positions ||
             !publication_identity_equal(baseline.selection_identity,selection.identity,&receipt_work) ||
             !publication_identity_equal(candidate.selection_identity,selection.identity,&receipt_work) ||
             comparison.publication_word!=base->header.publication_word ||
             comparison.scalar_type!=inputs.scalar_type || comparison.block_positions!=inputs.block_positions ||
             !semantic_stream_comparison_valid(comparison,comparison_receipt,forward_receipts,
                selection,canaries,inputs.row_count,inputs.capacity,inputs.vocabulary,&receipt_work) ||
             forward_receipts[0].work_sequence>=forward_receipts[1].work_sequence ||
             forward_receipts[1].work_sequence>inputs.model_work.count ||
            publication_identity_equal(forward_receipts[0].identity,forward_receipts[1].identity,&receipt_work)))
        global_reason=9;
    for(uint64_t item=0;!global_reason && item<5;++item) {
        semantic_graph::charge_native(&receipt_work,semantic_graph::NativeWorkEvent::TableSlot,1);
        const auto& row=comparison.rows[item];
        if(row.row_ordinal>=selection.row_count || row.row_ordinal>=inputs.row_count ||
           !publication_identity_equal(row.baseline_digest,baseline_row_seals+row.row_ordinal*4,&receipt_work) ||
           !publication_identity_equal(row.candidate_digest,candidate_row_seals+row.row_ordinal*4,&receipt_work))
            global_reason=9;
    }
    if(!global_reason && !semantic_stream_full_finite(baseline,candidate,&receipt_work))global_reason=1;
    semantic_canary_merge(work,native_work,receipt_work);
    uint64_t seen=0;
    SemanticTrainingCanaryRefusalRecord refusal{};refusal.abi=1;
    semantic_canary_charge(work,native_work,sizeof(refusal)+sizeof(uint64_t),1,semantic_graph::NativeWorkEvent::CanonicalByte);
    uint8_t admissible=numerical && !global_reason;
    for(uint64_t item=0;item<inputs.canary_count;++item) {
        semantic_graph::NativeWorkTally canary_work{};
        const auto& canary=canaries[item];
        if(canary.evaluator_abi!=3 || canary.kind!=item+1 ||
           canary.row_ordinal>=selection.row_count || (seen&(uint64_t(1)<<(canary.kind-1))) ||
           !publication_identity_equal(canary.task_identity,objective.task_identity,&canary_work)) {
            semantic_content_integrity_trap();return;
        }
        seen|=uint64_t(1)<<(canary.kind-1);
        const auto& row=rows[canary.row_ordinal];
        if(row.ordinal!=canary.row_ordinal || row.window>inputs.capacity ||
           !publication_identity_equal(row.identity,canary.row_identity,&canary_work) ||
           !publication_identity_equal(row.content_identity,canary.row_content_identity,&canary_work)) {
            semantic_content_integrity_trap();return;
        }
        semantic_canary_merge(work,native_work,canary_work);
        if(canary.kind!=1 && canary.kind!=4 && canary.obligation_member_count) {
            semantic_content_integrity_trap();return;
        }
        if(canary.kind==2) {
            if(canary.protected_member_offset>inputs.protected_member_count ||
               canary.protected_member_count>
                   inputs.protected_member_count-canary.protected_member_offset) {
                semantic_content_integrity_trap();return;
            }
            uint64_t previous=UINT64_MAX;
            for(uint64_t member=0;member<canary.protected_member_count;++member) {
                semantic_canary_charge(work,native_work,1,1);
                const uint64_t position=protected_members[canary.protected_member_offset+member];
                if(position>=row.window || (member && position<=previous) ||
                   retention_labels[canary.row_ordinal*inputs.capacity+position]<0) {
                    semantic_content_integrity_trap();return;
                }
                previous=position;
            }
        } else if(canary.protected_member_count) {
            semantic_content_integrity_trap();return;
        }
        const double lower=__longlong_as_double((long long)canary.lower_bound_bits);
        const double upper=__longlong_as_double((long long)canary.upper_bound_bits);
        if(!isfinite(lower) || !isfinite(upper) || lower>upper ||
           !canary.memory_limit || !canary.work_limit) {
            semantic_content_integrity_trap();return;
        }
        semantic_canary_charge(work,native_work,1,1);
        uint64_t reason=global_reason;
        // Availability describes this calculation, not whole-Update acceptance.
        uint64_t availability=reason && reason!=1 ? 0 : 1;
        double measurement=0.0;
        if(!reason && canary.kind!=5) {
            if(!semantic_stream_canary_measurement(comparison,item,canary,availability,reason,measurement)) {
                semantic_content_integrity_trap();return;
            }
        } else if(!reason) {
            const double memory_ratio=__ddiv_rn(double(inputs.accounted_reserved_bytes),double(canary.memory_limit));
            const double work_ratio=__ddiv_rn(double(work.raw),double(canary.work_limit));
            measurement=memory_ratio>work_ratio ? memory_ratio : work_ratio;
            availability=2;
        }
        if(!reason && !isfinite(measurement))reason=1;
        // The resource ratio is only a prefix here. Its original bounds and
        // memory decision belong to the complete-attempt publication gate.
        if(!reason && canary.kind!=5 && (measurement<lower || measurement>upper))reason=2;
        if(!reason && canary.kind!=5 && inputs.accounted_reserved_bytes>canary.memory_limit)reason=3;
        if(canary.kind==2 && has_retention_anchor) {
            if(anchor_lower>upper) {
                semantic_content_integrity_trap();return;
            }
            if(!global_reason && availability==2) {
                auto* anchor=reinterpret_cast<SemanticRetentionAnchorRecord*>(inputs.retention_anchor);
                const auto& comp_row=comparison.rows[item];
                semantic_graph::NativeWorkTally anchor_work{};
                if(anchor->reserved!=0) {
                    semantic_content_integrity_trap();return;
                }
                if(anchor->abi==0) {
                    const bool zero_payload=
                        anchor->anchor_correct==0 && anchor->anchor_denominator==0 &&
                        anchor->anchor_model_generation==0 &&
                        anchor->row_content_identity[0]==0 && anchor->row_content_identity[1]==0 &&
                        anchor->row_content_identity[2]==0 && anchor->row_content_identity[3]==0 &&
                        anchor->seal[0]==0 && anchor->seal[1]==0 &&
                        anchor->seal[2]==0 && anchor->seal[3]==0;
                    if(!zero_payload ||
                       base->header.model_generation!=anchor->phase_start_generation ||
                       !publication_identity_equal(anchor->phase_instance,base->header.original_instance,&anchor_work)) {
                        semantic_content_integrity_trap();return;
                    }
                    anchor->abi=1;
                    anchor->anchor_correct=comp_row.baseline_correct;
                    anchor->anchor_denominator=comp_row.retention_denominator;
                    anchor->anchor_model_generation=base->header.model_generation;
                    for(uint32_t word=0;word<4;++word) {
                        semantic_graph::charge_native(&anchor_work,semantic_graph::NativeWorkEvent::TableSlot,1);
                        anchor->row_content_identity[word]=row.content_identity[word];
                    }
                    semantic_graph::sha256(
                        reinterpret_cast<const uint8_t*>(anchor),
                        sizeof(*anchor)-sizeof(anchor->seal),
                        anchor->seal,
                        &anchor_work);
                    semantic_graph::charge_native(
                        &anchor_work,
                        semantic_graph::NativeWorkEvent::CanonicalByte,
                        sizeof(*anchor));
                } else if(anchor->abi==1) {
                    uint64_t expected_seal[4]{};
                    semantic_graph::sha256(
                        reinterpret_cast<const uint8_t*>(anchor),
                        sizeof(*anchor)-sizeof(anchor->seal),
                        expected_seal,
                        &anchor_work);
                    semantic_graph::charge_native(
                        &anchor_work,
                        semantic_graph::NativeWorkEvent::CanonicalByte,
                        sizeof(*anchor));
                    if(!publication_identity_equal(expected_seal,anchor->seal,&anchor_work) ||
                       !publication_identity_equal(anchor->phase_instance,base->header.original_instance,&anchor_work) ||
                       !publication_identity_equal(anchor->row_content_identity,row.content_identity,&anchor_work) ||
                       anchor->anchor_denominator!=comp_row.retention_denominator ||
                       anchor->anchor_model_generation!=anchor->phase_start_generation ||
                       anchor->anchor_model_generation>base->header.model_generation) {
                        semantic_content_integrity_trap();return;
                    }
                } else {
                    semantic_content_integrity_trap();return;
                }
                semantic_canary_merge(work,native_work,anchor_work);
                semantic_canary_charge(work,native_work,1,1);
                const double anchor_delta=__ddiv_rn(
                    double(int64_t(comp_row.candidate_correct)-int64_t(anchor->anchor_correct)),
                    double(comp_row.retention_denominator));
                if(!reason && !isfinite(anchor_delta)) {
                    reason=1;
                    measurement=anchor_delta;
                } else if(!reason && anchor_delta<anchor_lower) {
                    reason=10;
                    measurement=anchor_delta;
                }
            }
        }
        semantic_canary_charge(work,native_work,3*sizeof(SemanticTrainingCanaryResultRecord),1,semantic_graph::NativeWorkEvent::CanonicalByte);
        SemanticTrainingCanaryResultRecord result{};
        result.abi=1;result.kind=canary.kind;result.row_ordinal=canary.row_ordinal;
        result.availability=availability;result.reason=reason;
        result.measurement_bits=(uint64_t)__double_as_longlong(measurement);
        result.memory_used=inputs.accounted_reserved_bytes;result.work_used=work.raw;
        for(uint32_t word=0;word<4;++word)result.identity[word]=canary.identity[word];
        results[item]=result;
        if(reason && (!refusal.reason || reason<refusal.reason ||
           (reason==refusal.reason && result.kind<refusal.kind))) {
            semantic_canary_charge(work,native_work,sizeof(refusal)-sizeof(uint64_t),1,semantic_graph::NativeWorkEvent::CanonicalByte);
            refusal.reason=reason;refusal.kind=result.kind;refusal.row_ordinal=result.row_ordinal;
            refusal.measurement_bits=result.measurement_bits;
            refusal.lower_bound_bits=canary.lower_bound_bits;refusal.upper_bound_bits=canary.upper_bound_bits;
            refusal.memory_used=result.memory_used;refusal.memory_limit=canary.memory_limit;
            refusal.work_used=result.work_used;refusal.work_limit=canary.work_limit;
            for(uint32_t word=0;word<4;++word) {
                refusal.identity[word]=result.identity[word];refusal.selection_identity[word]=selection.identity[word];
            }
        }
        admissible &= !reason;
    }
    for(uint64_t item=0;item<inputs.canary_count;++item) {
        semantic_canary_charge(work,native_work,1,1);
        const auto& canary=canaries[item];
        auto& result=results[item];
        const uint64_t reason=work.overflow ? 8 : work.raw>canary.work_limit ? 4 : 0;
        if(reason && (!result.reason || reason<result.reason)) {
            semantic_canary_charge(work,native_work,sizeof(uint64_t),1,semantic_graph::NativeWorkEvent::CanonicalByte);
            result.reason=reason;
        }
        if(reason && (!refusal.reason || reason<refusal.reason ||
           (reason==refusal.reason && result.kind<refusal.kind))) {
            semantic_canary_charge(work,native_work,sizeof(refusal)-sizeof(uint64_t),1,semantic_graph::NativeWorkEvent::CanonicalByte);
            refusal.reason=reason;refusal.kind=result.kind;refusal.row_ordinal=result.row_ordinal;
            refusal.measurement_bits=result.measurement_bits;
            refusal.lower_bound_bits=canary.lower_bound_bits;refusal.upper_bound_bits=canary.upper_bound_bits;
            refusal.memory_used=result.memory_used;refusal.memory_limit=canary.memory_limit;
            refusal.work_used=result.work_used;refusal.work_limit=canary.work_limit;
            for(uint32_t word=0;word<4;++word) {
                refusal.identity[word]=result.identity[word];refusal.selection_identity[word]=selection.identity[word];
            }
        }
        admissible &= !reason;
    }
    semantic_canary_charge(work,native_work,sizeof(refusal)+sizeof(uint8_t)+5*sizeof(uint64_t)+
        (refusal.reason ? sizeof(uint64_t) : 0),1,semantic_graph::NativeWorkEvent::CanonicalByte);
    for(uint32_t item=0;item<5;++item)results[item].work_used=work.raw;
    if(refusal.reason)refusal.work_used=work.raw;
    semantic_graph::NativeWorkTally validation_work{};
    const bool valid_refusal=seen==31 && semantic_training_canary_refusal_valid(refusal,results,&validation_work);
    semantic_canary_merge(work,native_work,validation_work);
    if(!valid_refusal) {
        semantic_content_integrity_trap();return;
    }
    semantic_canary_charge(work,native_work,5*sizeof(uint64_t)+
        (refusal.reason ? sizeof(uint64_t) : 0),1,semantic_graph::NativeWorkEvent::CanonicalByte);
    for(uint32_t item=0;item<5;++item)results[item].work_used=work.raw;
    if(refusal.reason)refusal.work_used=work.raw;
    *reinterpret_cast<SemanticTrainingCanaryRefusalRecord*>(inputs.refusal_destination)=refusal;
    *reinterpret_cast<uint8_t*>(inputs.admissibility_destination)=admissible;
}

extern "C" __global__ void semantic_publication_prepare_drain(uint64_t control_ptr,uint64_t lease_ptr) {
    if(blockIdx.x || threadIdx.x)return;
    if(!control_ptr || control_ptr%alignof(PublicationControl) ||
       control_ptr>UINT64_MAX-sizeof(PublicationControl) ||
       !lease_ptr || lease_ptr%alignof(PublicationLease) ||
       lease_ptr>UINT64_MAX-sizeof(PublicationLease)) {
        semantic_content_integrity_trap();return;
    }
    auto& control=*reinterpret_cast<PublicationControl*>(control_ptr);
    const auto& lease=*reinterpret_cast<const PublicationLease*>(lease_ptr);
    const auto* base=publication_acquired_bank(control,lease);
    if(!base || lease.transition_kind!=3 || !control.contract || !control.continuation ||
       control.contract%alignof(PublicationContract) || control.continuation%alignof(PendingContinuation) ||
       publication_validate_storage(control)) {
        semantic_content_integrity_trap();return;
    }
    const auto& contract=*reinterpret_cast<const PublicationContract*>(control.contract);
    auto& pending=*reinterpret_cast<PendingContinuation*>(control.continuation);
    const auto* ranges=reinterpret_cast<const PublicationRange*>(control.directories[lease.bank]);
    const auto* prefix=publication_find_range(ranges,base->header.range_count,3);
    const auto* prefix_bytes=prefix ? publication_range_bytes(control,*prefix) : nullptr;
    if(contract.abi!=1 || pending.abi!=1 || !pending.ranges ||
       pending.range_count>contract.range_capacity || !prefix || prefix->length_bytes!=32 || !prefix_bytes ||
       publication_validate_selected_model(control,*base) ||
       base->header.authority_generation!=contract.authority_generation) {
        semantic_content_integrity_trap();return;
    }
    pending.base_word=lease.word;
    pending.model_generation=base->header.model_generation;
    pending.authority_generation=base->header.authority_generation;
    pending.transition_kind=3;
    pending.text={};
    pending.numerical_admissibility=0;
    pending.numerical_blocks=0;
    pending.physical_blocks=0;
    for(uint32_t i=0;i<4;++i) {
        pending.model_schema_digest[i]=0;
        pending.model_identity[i]=0;
    }
    pending.training_selection=0;
    pending.model_update_bindings=0;
    pending.model_update_binding_count=0;
    pending.model_update_admissibility=0;
    pending.model_update_refusal=0;
    pending.model_update_canary_results=0;
    pending.model_update_canaries=0;
    pending.capacity_refusal=0;
    semantic_graph::copy_identity(pending.instance,base->header.instance);
    semantic_graph::copy_identity(pending.topology_identity,contract.topology_identity);
    semantic_graph::copy_identity(pending.table_identity,contract.table_identity);
    semantic_graph::copy_identity(pending.prefix_identity,
        reinterpret_cast<const uint64_t*>(prefix_bytes));
}

// Cold catalogue replacement is not publication. Live entries keep their exact
// address and generation; expired, unselected slots never retain reused addresses.
extern "C" __global__ void semantic_publication_replace_model_storage(uint64_t control_ptr,
        uint64_t original_ptr,uint64_t original_count,uint64_t expanded_ptr,uint64_t expanded_count) {
    if(blockIdx.x || threadIdx.x)return;
    if(!publication_pointer_span(control_ptr,sizeof(PublicationControl),alignof(PublicationControl)) ||
       original_count>UINT64_MAX/sizeof(PublicationStorageEntry) ||
       expanded_count>UINT64_MAX/sizeof(PublicationStorageEntry) || expanded_count<original_count ||
       !publication_pointer_span(original_ptr,original_count*sizeof(PublicationStorageEntry),alignof(PublicationStorageEntry)) ||
       !publication_pointer_span(expanded_ptr,expanded_count*sizeof(PublicationStorageEntry),alignof(PublicationStorageEntry))) {
        semantic_content_integrity_trap();return;
    }
    auto& control=*reinterpret_cast<PublicationControl*>(control_ptr);
    if(control.abi!=1 || control.storage!=original_ptr || control.storage_count!=original_count ||
       control.reader_gate || control.reader_counts[0] || control.reader_counts[1]) {
        semantic_content_integrity_trap();return;
    }
    const auto* original=reinterpret_cast<const PublicationStorageEntry*>(original_ptr);
    const auto* expanded=reinterpret_cast<const PublicationStorageEntry*>(expanded_ptr);
    const auto& selected=*reinterpret_cast<const PublicationBank*>(control.banks[control.word&1]);
    const auto& contract=*reinterpret_cast<const PublicationContract*>(control.contract);
    if(selected.header.abi!=1 || selected.header.publication_word!=control.word ||
       selected.header.range_count>contract.range_capacity) { semantic_content_integrity_trap();return; }
    const auto* ranges=reinterpret_cast<const PublicationRange*>(control.directories[control.word&1]);
    for(uint64_t i=0;i<original_count;++i) {
        if(original[i].pointer!=expanded[i].pointer || original[i].bytes!=expanded[i].bytes ||
           original[i].generation!=expanded[i].generation) {
            if(expanded[i].pointer || expanded[i].bytes || original[i].generation!=expanded[i].generation) {
                semantic_content_integrity_trap();return;
            }
            for(uint64_t j=0;j<selected.header.range_count;++j)
                if(ranges[j].storage_slot==i) { semantic_content_integrity_trap();return; }
        }
    }
    for(uint64_t i=original_count;i<expanded_count;++i) {
        if(!expanded[i].generation || (expanded[i].bytes &&
           (!expanded[i].pointer || expanded[i].pointer>UINT64_MAX-expanded[i].bytes))) {
            semantic_content_integrity_trap();return;
        }
        for(uint64_t j=0;j<i;++j)
            if(publication_spans_overlap(expanded[i].pointer,expanded[i].bytes,
                    expanded[j].pointer,expanded[j].bytes)) { semantic_content_integrity_trap();return; }
    }
    // The next transition validates both directories before applying its
    // continuation. An unleased inactive bank cannot keep a numerical range
    // pointing at a retired slot: ordinary continuations share the selected
    // generation, while a model update installs its own prepared destination.
    auto* inactive=reinterpret_cast<PublicationRange*>(control.directories[(control.word&1)^1]);
    for(uint64_t i=0;i<selected.header.range_count;++i) {
        if(ranges[i].role<18 || ranges[i].role>25)continue;
        if(!publication_find_range(inactive,selected.header.range_count,ranges[i].role,ranges[i].index)) {
            semantic_content_integrity_trap();return;
        }
    }
    for(uint64_t i=0;i<selected.header.range_count;++i) {
        if(ranges[i].role<18 || ranges[i].role>25)continue;
        auto* destination=const_cast<PublicationRange*>(publication_find_range(
            inactive,selected.header.range_count,ranges[i].role,ranges[i].index));
        *destination=ranges[i];
    }
    control.storage=expanded_ptr;control.storage_count=expanded_count;
}

// One admission selects one actual parent and one mode for the whole captured
// body. Refusal clears the IF handle before acquiring any publication reader.
extern "C" __global__ void semantic_publication_step_admit(uint64_t control_ptr,uint64_t lease_ptr,
        uint64_t requested_kind,uint64_t conditional_handle,uint64_t previous_result_ptr) {
    if(blockIdx.x || threadIdx.x)return;
    if(!conditional_handle) { semantic_content_integrity_trap();return; }
    cudaGraphSetConditional(static_cast<cudaGraphConditionalHandle>(conditional_handle),0);
    if(!publication_pointer_span(control_ptr,sizeof(PublicationControl),alignof(PublicationControl)) ||
       !publication_pointer_span(lease_ptr,sizeof(PublicationLease),alignof(PublicationLease)) ||
       publication_spans_overlap(control_ptr,sizeof(PublicationControl),lease_ptr,sizeof(PublicationLease))) {
        semantic_content_integrity_trap();return;
    }
    auto& control=*reinterpret_cast<PublicationControl*>(control_ptr);
    auto& lease=*reinterpret_cast<PublicationLease*>(lease_ptr);
    uint64_t expected_word=UINT64_MAX;
    if(previous_result_ptr) {
        if(!publication_pointer_span(previous_result_ptr,sizeof(PublicationStepResult),alignof(PublicationStepResult))) {
            semantic_content_integrity_trap();return;
        }
        const auto& previous=*reinterpret_cast<const PublicationStepResult*>(previous_result_ptr);
        if(previous.abi>1 || previous.advanced>1 || (!previous.abi && previous.advanced)) {
            semantic_content_integrity_trap();return;
        }
        // Status 7 means the preceding slot did not publish. Do not repeat its
        // unchanged RNG invocation in the remaining bounded slots.
        if(!previous.advanced) { lease.status=control.refusal=7;return; }
        if(previous.refusal || previous.header.abi!=1 || previous.header.publication_word!=previous.word ||
           !publication_identity_equal(previous.header.instance,control.instance)) {
            semantic_content_integrity_trap();return;
        }
        expected_word=previous.word;
    }
    for(uint64_t bank=0;bank<2;++bank)
        if(!publication_pointer_span(control.banks[bank],sizeof(PublicationBank),alignof(PublicationBank))) {
            semantic_content_integrity_trap();return;
        }
    const uint64_t status=requested_kind>=1 && requested_kind<=4 ? publication_acquire(control,lease,requested_kind,expected_word) : 1;
    lease.status=status;control.refusal=status;
    if(!status)cudaGraphSetConditional(static_cast<cudaGraphConditionalHandle>(conditional_handle),1);
}

extern "C" __global__ void semantic_publication_step_kind_gate(uint64_t lease_ptr,
        uint64_t expected_kind,uint64_t conditional_handle) {
    if(blockIdx.x || threadIdx.x)return;
    if(!conditional_handle) { semantic_content_integrity_trap();return; }
    cudaGraphSetConditional(static_cast<cudaGraphConditionalHandle>(conditional_handle),0);
    if(!publication_pointer_span(lease_ptr,sizeof(PublicationLease),alignof(PublicationLease))) {
        semantic_content_integrity_trap();return;
    }
    const auto& lease=*reinterpret_cast<const PublicationLease*>(lease_ptr);
    if(lease.abi!=1 || lease.status || expected_kind<1 || expected_kind>4)return;
    if(lease.active==1 && lease.transition_kind==expected_kind)
        cudaGraphSetConditional(static_cast<cudaGraphConditionalHandle>(conditional_handle),1);
}

extern "C" __global__ void semantic_publication_step_kind_bank_gate(uint64_t lease_ptr,
        uint64_t expected_kind,uint64_t expected_bank,uint64_t conditional_handle) {
    if(blockIdx.x || threadIdx.x)return;
    if(!conditional_handle) { semantic_content_integrity_trap();return; }
    cudaGraphSetConditional(static_cast<cudaGraphConditionalHandle>(conditional_handle),0);
    if(!publication_pointer_span(lease_ptr,sizeof(PublicationLease),alignof(PublicationLease))) {
        semantic_content_integrity_trap();return;
    }
    const auto& lease=*reinterpret_cast<const PublicationLease*>(lease_ptr);
    if(lease.abi!=1 || lease.status || expected_kind<1 || expected_kind>4 || expected_bank>1)return;
    if(lease.active==1 && lease.transition_kind==expected_kind && lease.bank==expected_bank)
        cudaGraphSetConditional(static_cast<cudaGraphConditionalHandle>(conditional_handle),1);
}

extern "C" __global__ void semantic_publication_step_active_gate(uint64_t lease_ptr,
        uint64_t conditional_handle) {
    if(blockIdx.x || threadIdx.x)return;
    if(!conditional_handle) { semantic_content_integrity_trap();return; }
    cudaGraphSetConditional(static_cast<cudaGraphConditionalHandle>(conditional_handle),0);
    if(!publication_pointer_span(lease_ptr,sizeof(PublicationLease),alignof(PublicationLease))) {
        semantic_content_integrity_trap();return;
    }
    const auto& lease=*reinterpret_cast<const PublicationLease*>(lease_ptr);
    if(lease.abi==1 && lease.active==1)
        cudaGraphSetConditional(static_cast<cudaGraphConditionalHandle>(conditional_handle),1);
}

// Preserve the actual result before release permits either physical bank to be
// reused. Ordinary refusals retain the original parent and its refusal status.
extern "C" __global__ void semantic_publication_step_result(uint64_t control_ptr,uint64_t lease_ptr,
        uint64_t result_ptr,uint64_t parent_header_ptr,uint64_t training_origin_ptr,
        uint64_t score_ptr,uint64_t score_state0,uint64_t score_state1) {
    if(blockIdx.x || threadIdx.x)return;
    if(!publication_pointer_span(control_ptr,sizeof(PublicationControl),alignof(PublicationControl)) ||
       !publication_pointer_span(lease_ptr,sizeof(PublicationLease),alignof(PublicationLease)) ||
       !publication_pointer_span(result_ptr,sizeof(PublicationStepResult),alignof(PublicationStepResult)) ||
       (training_origin_ptr &&
        !publication_pointer_span(parent_header_ptr,sizeof(PublicationHeader),alignof(PublicationHeader)))) {
        semantic_content_integrity_trap();return;
    }
    auto& control=*reinterpret_cast<PublicationControl*>(control_ptr);
    const auto& lease=*reinterpret_cast<const PublicationLease*>(lease_ptr);
    uint64_t storage_bytes=0,directory_bytes=0;
    if(!publication_pointer_span(control.contract,sizeof(PublicationContract),alignof(PublicationContract)) ||
       !semantic_graph::checked_mul(control.storage_count,sizeof(PublicationStorageEntry),&storage_bytes) ||
       !publication_pointer_span(control.storage,storage_bytes,alignof(PublicationStorageEntry))) {
        semantic_content_integrity_trap();return;
    }
    const auto& contract=*reinterpret_cast<const PublicationContract*>(control.contract);
    if(contract.abi!=1 || contract.role_count!=PUBLICATION_ROLE_COUNT ||
       !publication_pointer_span(contract.role_counts,PUBLICATION_ROLE_COUNT*sizeof(PublicationRoleCount),alignof(PublicationRoleCount)) ||
       !semantic_graph::checked_mul(contract.range_capacity,sizeof(PublicationRange),&directory_bytes)) {
        semantic_content_integrity_trap();return;
    }
    if(training_origin_ptr &&
       (!publication_step_output_span(control,lease_ptr,parent_header_ptr,sizeof(PublicationHeader),
            training_origin_ptr,sizeof(SemanticTrainingViewOriginRecord)) ||
        publication_spans_overlap(result_ptr,sizeof(PublicationStepResult),training_origin_ptr,
            sizeof(SemanticTrainingViewOriginRecord)))) {
        semantic_content_integrity_trap();return;
    }
    for(uint64_t bank=0;bank<2;++bank)
        if(!publication_pointer_span(control.banks[bank],sizeof(PublicationBank),alignof(PublicationBank)) ||
           !publication_pointer_span(control.directories[bank],directory_bytes,alignof(PublicationRange))) {
            semantic_content_integrity_trap();return;
        }
    if(!publication_acquired_bank(control,lease) || publication_load(control.reader_gate) ||
       publication_validate_storage(control) ||
       !publication_step_output_span(control,lease_ptr,0,0,result_ptr,sizeof(PublicationStepResult))) {
        semantic_content_integrity_trap();return;
    }
    if(training_origin_ptr &&
       !publication_header_equal(*reinterpret_cast<const PublicationHeader*>(parent_header_ptr),
           publication_acquired_bank(control,lease)->header)) {
        semantic_content_integrity_trap();return;
    }
    const uint64_t word=publication_load(control.word);
    const auto& bank=*publication_bank(control,word);
    if(score_ptr) {
        const uint64_t state_ptr=lease.bank ? score_state1 : score_state0;
        if(training_origin_ptr || !publication_pointer_span(score_ptr,sizeof(PreparedActorRefreshDevice),alignof(PreparedActorRefreshDevice)) ||
           !publication_pointer_span(state_ptr,sizeof(State),alignof(State)) ||
           !publication_pointer_span(parent_header_ptr,sizeof(PublicationHeader),alignof(PublicationHeader))) {
            semantic_content_integrity_trap();return;
        }
        const auto& proof=*reinterpret_cast<const PreparedActorRefreshDevice*>(score_ptr);
        const auto& state=*reinterpret_cast<const State*>(state_ptr);
        const auto& parent=*reinterpret_cast<const PublicationHeader*>(parent_header_ptr);
        if(proof.abi!=1 || proof.status || proof.role!=1 || proof.child_control!=control_ptr ||
           lease.transition_kind!=1 || word!=lease.word || control.refusal || state.blocks ||
           state.next_proposal!=parent.proposal || state.proposal!=parent.proposal ||
           state.model_generation!=parent.model_generation || state.stream_serial!=parent.stream_serial ||
           state.family_id!=parent.family_id || state.actor_eligible || state.action_batch.abi ||
           proof.acquired_generation!=parent.model_generation ||
           !publication_bank_matches(control,bank,word) || !publication_header_equal(parent,bank.header) ||
           !publication_identity_equal(proof.model_geometry_digest,parent.model_geometry_digest)) {
            semantic_content_integrity_trap();return;
        }
        *reinterpret_cast<PublicationStepResult*>(result_ptr)={2,word,state.status,bank.header,0,{}};
        return;
    }
    if(score_state0 || score_state1) { semantic_content_integrity_trap();return; }
    if(!publication_bank_matches(control,bank,word) || (word!=lease.word &&
       ((lease.word>>1)==(UINT64_MAX>>1) || word!=(((lease.word>>1)+1)<<1 | ((lease.word^1)&1)) ||
        bank.header.base_word!=lease.word))) { semantic_content_integrity_trap();return; }
    const uint64_t advanced=uint64_t(word!=lease.word && !control.refusal);
    PublicationStepResult retained={1,word,control.refusal,bank.header,advanced,{}};
    if(advanced) {
        const auto* ranges=reinterpret_cast<const PublicationRange*>(control.directories[word&1]);
        const auto* range=publication_find_range(ranges,bank.header.range_count,33);
        const auto* bytes=range ? publication_range_bytes(control,*range) : nullptr;
        if(!range || range->length_bytes!=sizeof(AttemptReceipt) || !bytes ||
           reinterpret_cast<uintptr_t>(bytes)%alignof(AttemptReceipt)) {
            semantic_content_integrity_trap();return;
        }
        retained.attempt=*reinterpret_cast<const AttemptReceipt*>(bytes);
    }
    *reinterpret_cast<PublicationStepResult*>(result_ptr)=retained;
    if(training_origin_ptr) {
        auto& origin=*reinterpret_cast<SemanticTrainingViewOriginRecord*>(training_origin_ptr);
        origin={};
        if(advanced) {
            const auto& parent=*reinterpret_cast<const PublicationHeader*>(parent_header_ptr);
            origin.present=1;
            origin.transition=lease.transition_kind;
            origin.predecessor_word=parent.publication_word;
            origin.successor_word=bank.header.publication_word;
            origin.model_generation=parent.model_generation;
            origin.stream_serial=parent.stream_serial;
            origin.family_id=parent.family_id;
            origin.proposal=parent.proposal;
            for(uint32_t i=0;i<4;++i) {
                origin.lineage_instance[i]=parent.original_instance[i];
                origin.predecessor_instance[i]=parent.instance[i];
                origin.predecessor_logical[i]=parent.logical_digest[i];
                origin.successor_instance[i]=bank.header.instance[i];
                origin.successor_logical[i]=bank.header.logical_digest[i];
                origin.model_geometry_digest[i]=parent.model_geometry_digest[i];
            }
        }
    }
}

// The graph places release after every admitted consumer. Failure traps instead
// of silently retrying or abandoning an acquired reader; mode remains retained.
extern "C" __global__ void semantic_publication_step_release(uint64_t control_ptr,uint64_t lease_ptr) {
    if(blockIdx.x || threadIdx.x)return;
    if(!publication_pointer_span(control_ptr,sizeof(PublicationControl),alignof(PublicationControl)) ||
       !publication_pointer_span(lease_ptr,sizeof(PublicationLease),alignof(PublicationLease))) {
        semantic_content_integrity_trap();return;
    }
    auto& control=*reinterpret_cast<PublicationControl*>(control_ptr);
    for(uint64_t bank=0;bank<2;++bank)
        if(!publication_pointer_span(control.banks[bank],sizeof(PublicationBank),alignof(PublicationBank))) {
            semantic_content_integrity_trap();return;
        }
    if(publication_release(control,*reinterpret_cast<PublicationLease*>(lease_ptr)))semantic_content_integrity_trap();
}

// Capture binds both resident input banks once. Every execution resolves the
// actual acquired parent and validates all originals before mutating any private
// output. Prefix, attention caches and model tensors remain direct device aliases;
// Source, feedback records, header and range coordinates remain private snapshots.
extern "C" __global__ void semantic_publication_step_inputs(uint64_t control_ptr,uint64_t lease_ptr,
        uint64_t bindings0_ptr,uint64_t bindings1_ptr,uint64_t binding_count,uint64_t header_output_ptr,
        uint64_t source_output_ptr,uint64_t range_output_ptr,uint64_t cold_work_ptr) {
    if(blockIdx.x)return;
    __shared__ uint32_t s_ok;
    __shared__ uint64_t s_count,s_copy_len,s_copy_cursor,s_binding_bytes,s_range_bytes;
    __shared__ const PublicationControl* s_control;
    __shared__ const PublicationBank* s_bank;
    __shared__ PublicationRange* s_ranges;
    __shared__ const PublicationStepInput* s_bindings;
    __shared__ uint8_t* s_copy_dst;
    __shared__ const uint8_t* s_copy_src;
    constexpr uint64_t kMaxCachedNonModel=512;
    __shared__ uint64_t s_non_model_slots[kMaxCachedNonModel];
    auto* work=reinterpret_cast<semantic_graph::NativeWorkTally*>(cold_work_ptr);
    if(threadIdx.x==0) {
        s_ok=[&]() -> uint32_t {
            semantic_graph::charge_native(work,semantic_graph::NativeWorkEvent::Command,1);
            uint64_t binding_bytes=0,range_bytes=0;
            if(!publication_pointer_span(control_ptr,sizeof(PublicationControl),alignof(PublicationControl)) ||
               !publication_pointer_span(lease_ptr,sizeof(PublicationLease),alignof(PublicationLease)) ||
               !semantic_graph::checked_mul(binding_count,sizeof(PublicationStepInput),&binding_bytes) ||
               !semantic_graph::checked_mul(binding_count,sizeof(PublicationRange),&range_bytes) ||
               !publication_pointer_span(bindings0_ptr,binding_bytes,alignof(PublicationStepInput)) ||
               !publication_pointer_span(bindings1_ptr,binding_bytes,alignof(PublicationStepInput)) ||
               !publication_pointer_span(header_output_ptr,sizeof(PublicationHeader),alignof(PublicationHeader)) ||
               !publication_pointer_span(source_output_ptr,32*sizeof(SourceSlot),alignof(SourceSlot)) ||
               !publication_pointer_span(range_output_ptr,range_bytes,alignof(PublicationRange))) {
                semantic_content_integrity_trap();return 0u;
            }
            const auto& control=*reinterpret_cast<const PublicationControl*>(control_ptr);
            const auto& lease=*reinterpret_cast<const PublicationLease*>(lease_ptr);
            const uint64_t bindings_ptr=lease.bank ? bindings1_ptr : bindings0_ptr;
            uint64_t storage_bytes=0;
            if(lease.bank>1 || !publication_pointer_span(control.contract,sizeof(PublicationContract),alignof(PublicationContract)) ||
               !semantic_graph::checked_mul(control.storage_count,sizeof(PublicationStorageEntry),&storage_bytes) ||
               !publication_pointer_span(control.storage,storage_bytes,alignof(PublicationStorageEntry))) {
                semantic_content_integrity_trap();return 0u;
            }
            const auto& contract=*reinterpret_cast<const PublicationContract*>(control.contract);
            uint64_t directory_bytes=0;
            if(contract.abi!=1 || contract.role_count!=PUBLICATION_ROLE_COUNT ||
               !publication_pointer_span(contract.role_counts,PUBLICATION_ROLE_COUNT*sizeof(PublicationRoleCount),alignof(PublicationRoleCount)) ||
               !semantic_graph::checked_mul(contract.range_capacity,sizeof(PublicationRange),&directory_bytes)) {
                semantic_content_integrity_trap();return 0u;
            }
            for(uint64_t bank=0;bank<2;++bank)
                if(!publication_pointer_span(control.banks[bank],sizeof(PublicationBank),alignof(PublicationBank)) ||
                   !publication_pointer_span(control.directories[bank],directory_bytes,alignof(PublicationRange))) {
                    semantic_content_integrity_trap();return 0u;
                }
            const auto* bank=publication_acquired_bank(control,lease);
            if(!bank || bank->header.range_count>contract.range_capacity || publication_validate_storage(control,work)) {
                semantic_content_integrity_trap();return 0u;
            }
            s_control=&control;
            s_bank=bank;
            s_ranges=reinterpret_cast<PublicationRange*>(control.directories[lease.bank]);
            s_count=bank->header.range_count;
            s_bindings=reinterpret_cast<const PublicationStepInput*>(bindings_ptr);
            s_binding_bytes=binding_bytes;
            s_range_bytes=range_bytes;
            return 1u;
        }();
    }
    __syncthreads();
    if(!s_ok)return;
    if(publication_validate_selected_model_convergent(*s_control,*s_bank,threadIdx.x==0 ? work : nullptr)) {
        if(threadIdx.x==0)semantic_content_integrity_trap();
        return;
    }
    if(threadIdx.x==0) {
        s_ok=[&]() -> uint32_t {
            const auto& control=*s_control;
            const auto& contract=*reinterpret_cast<const PublicationContract*>(control.contract);
            const auto* bank=s_bank;
            auto* ranges=s_ranges;
            const uint64_t count=s_count;
            const uint64_t binding_bytes=s_binding_bytes;
            const uint64_t range_bytes=s_range_bytes;
            if(publication_validate_directory(control,contract,ranges,count,work)) {
                semantic_content_integrity_trap();return 0u;
            }
            TensorLayoutTableView table{};
            if(!publication_tensor_table(control,ranges,count,&table,work)) {
                semantic_content_integrity_trap();return 0u;
            }
            const auto* roles=reinterpret_cast<const PublicationRoleCount*>(contract.role_counts);
            uint64_t expected=3;
            for(uint64_t role=4;role<=25;++role) {
                semantic_graph::charge_native(work,semantic_graph::NativeWorkEvent::TableSlot,1);
                if(role!=14 && !semantic_graph::checked_add(expected,roles[role-1].count,&expected)) {
                    semantic_content_integrity_trap();return 0u;
                }
            }
            if(roles[43].count!=1 || binding_count!=expected) { semantic_content_integrity_trap();return 0u; }
            const uint64_t output_pointers[]={header_output_ptr,source_output_ptr,range_output_ptr};
            const uint64_t output_bytes[]={sizeof(PublicationHeader),32*sizeof(SourceSlot),range_bytes};
            for(uint64_t i=0;i<3;++i) {
                semantic_graph::charge_native(work,semantic_graph::NativeWorkEvent::TableSlot,1);
                if(!publication_step_output_span(control,lease_ptr,bindings0_ptr,binding_bytes,output_pointers[i],output_bytes[i],work) ||
                   !publication_step_output_span(control,lease_ptr,bindings1_ptr,binding_bytes,output_pointers[i],output_bytes[i],work)) {
                    semantic_content_integrity_trap();return 0u;
                }
                for(uint64_t j=0;j<i;++j) {
                    semantic_graph::charge_native(work,semantic_graph::NativeWorkEvent::TableSlot,1);
                    if(publication_spans_overlap(output_pointers[i],output_bytes[i],output_pointers[j],output_bytes[j])) {
                        semantic_content_integrity_trap();return 0u;
                    }
                }
            }
            const auto* bindings=s_bindings;
            const auto* storage=reinterpret_cast<const PublicationStorageEntry*>(control.storage);
            uint64_t non_model_slot_bloom=0;
            uint64_t cursor=0,first_model_binding=0,range_cursor=0,layout_cursor=0;
            for(uint64_t role=1;role<=44;++role) {
                semantic_graph::charge_native(work,semantic_graph::NativeWorkEvent::TableSlot,1);
                const uint64_t role_count=roles[role-1].count;
                const bool is_tensor=publication_tensor_role(role);
                if(role==2 || role==14 || (role>25 && role!=44)) {
                    range_cursor+=role_count;
                    if(is_tensor)layout_cursor+=role_count;
                    continue;
                }
                if(role==18)first_model_binding=cursor;
                const bool model=role>=18 && role<=25;
                for(uint64_t index=0;index<role_count;++index) {
                    semantic_graph::charge_native(work,semantic_graph::NativeWorkEvent::TableSlot,1);
                    const uint64_t binding_idx=cursor++;
                    const auto& binding=bindings[binding_idx];
                    const PublicationRange* range=range_cursor<count ? &ranges[range_cursor++] : nullptr;
                    const PublicationTensorLayout* layout=is_tensor && layout_cursor<table.header->layout_count
                        ? &table.layouts[layout_cursor++] : nullptr;
                    if(!range || range->role!=role || range->index!=index ||
                       (is_tensor && (!layout || layout->role!=role || layout->index!=index)) ||
                       binding.role!=role || binding.index!=index ||
                       ((!model || binding.capacity_bytes) && !publication_pointer_span(binding.destination,binding.capacity_bytes))) {
                        semantic_content_integrity_trap();return 0u;
                    }
                    if(role<18 && binding_idx<kMaxCachedNonModel) {
                        s_non_model_slots[binding_idx]=range->storage_slot;
                        non_model_slot_bloom|=1ULL<<(range->storage_slot&63u);
                    }
                    const auto* original=publication_range_bytes(control,*range);
                    const bool prefix_cache=role==4 || role==5;
                    const bool alias=role==1 || prefix_cache || model;
                    if(model) {
                        uint64_t destination=0;
                        if(binding.backing!=storage[range->storage_slot].pointer ||
                           binding.backing_bytes!=storage[range->storage_slot].bytes ||
                           !semantic_graph::checked_add(binding.backing,range->offset_bytes,&destination) ||
                           binding.destination!=destination ||
                           (binding.backing_bytes && !publication_pointer_span(binding.backing,binding.backing_bytes))) {
                            semantic_content_integrity_trap();return 0u;
                        }
                        if(first_model_binding<=kMaxCachedNonModel) {
                            if(non_model_slot_bloom&(1ULL<<(range->storage_slot&63u))) {
                                for(uint64_t i=0;i<first_model_binding;++i) {
                                    semantic_graph::charge_native(work,semantic_graph::NativeWorkEvent::TableSlot,1);
                                    if(s_non_model_slots[i]==range->storage_slot) {
                                        if(bindings[i].backing!=binding.backing || bindings[i].backing_bytes!=binding.backing_bytes) {
                                            semantic_content_integrity_trap();return 0u;
                                        }
                                        break;
                                    }
                                }
                            }
                        } else {
                            for(uint64_t i=0;i<first_model_binding;++i) {
                                semantic_graph::charge_native(work,semantic_graph::NativeWorkEvent::TableSlot,1);
                                const auto* previous=publication_find_range(ranges,count,bindings[i].role,bindings[i].index,work);
                                if(previous->storage_slot==range->storage_slot) {
                                    if(bindings[i].backing!=binding.backing || bindings[i].backing_bytes!=binding.backing_bytes) {
                                        semantic_content_integrity_trap();return 0u;
                                    }
                                    break;
                                }
                            }
                        }
                    } else if(binding.backing!=binding.destination || binding.backing_bytes!=binding.capacity_bytes) {
                        semantic_content_integrity_trap();return 0u;
                    }
                    if(role==3 || (role>=15 && role<=17) || role==44) {
                        const auto* words=reinterpret_cast<const uint64_t*>(&binding.layout);
                        for(uint64_t word_i=0;word_i<sizeof(binding.layout)/8;++word_i) {
                            semantic_graph::charge_native(work,semantic_graph::NativeWorkEvent::TableSlot,1);
                            if(words[word_i]) { semantic_content_integrity_trap();return 0u; }
                        }
                        if(range->logical_begin || (role!=15 && range->logical_end) || binding.capacity_bytes!=range->length_bytes ||
                           (role==15 && (range->length_bytes%sizeof(RawFeedbackRecord) ||
                               range->logical_end>range->length_bytes/sizeof(RawFeedbackRecord))) ||
                           (role==3 && (range->length_bytes!=32 || binding.destination%alignof(uint64_t))) ||
                           (role==44 && !publication_model_contract_layout(contract.model_contract_layout,range->length_bytes))) {
                            semantic_content_integrity_trap();return 0u;
                        }
                    } else {
                        PublicationTensorLayout original_layout{};
                        if(role==1) {
                            original_layout.role=1;original_layout.element_bytes=8;original_layout.scalar_type=3;
                            original_layout.rank=2;original_layout.logical_axis=0;
                            original_layout.dimensions[0]=contract.prefix_capacity;original_layout.dimensions[1]=8;
                            original_layout.strides_bytes[0]=sizeof(SourceSlot);original_layout.strides_bytes[1]=8;
                        } else original_layout=*layout;
                        const auto* actual=reinterpret_cast<const uint64_t*>(&binding.layout);
                        const auto* sealed=reinterpret_cast<const uint64_t*>(&original_layout);
                        for(uint64_t word_i=0;word_i<sizeof(original_layout)/8;++word_i) {
                            semantic_graph::charge_native(work,semantic_graph::NativeWorkEvent::TableSlot,1);
                            if(actual[word_i]!=sealed[word_i]) { semantic_content_integrity_trap();return 0u; }
                        }
                        uint64_t capacity=0;
                        if(model)capacity=range->length_bytes;
                        if((!model && !publication_step_layout_capacity(original_layout,&capacity)) || binding.capacity_bytes!=capacity ||
                           binding.destination%original_layout.element_bytes ||
                           capacity>storage[range->storage_slot].bytes-range->offset_bytes ||
                           (!alias && (range->length_bytes!=capacity || range->logical_begin || range->logical_end))) {
                            semantic_content_integrity_trap();return 0u;
                        }
                        const uint64_t alias_logical_end=model ? 0 : bank->header.prefix_extent;
                        if(alias && (binding.destination!=reinterpret_cast<uint64_t>(original) || range->logical_begin ||
                           range->logical_end!=alias_logical_end ||
                           (role==1 && range->length_bytes!=bank->header.prefix_extent*sizeof(SourceSlot)) ||
                           (prefix_cache && (range->length_bytes!=capacity || original_layout.dimensions[2]!=contract.prefix_capacity)))) {
                            semantic_content_integrity_trap();return 0u;
                        }
                    }
                    if(alias)continue;
                    if(binding.backing_bytes &&
                       (!publication_step_output_span(control,lease_ptr,bindings0_ptr,binding_bytes,binding.backing,binding.backing_bytes,work) ||
                        !publication_step_output_span(control,lease_ptr,bindings1_ptr,binding_bytes,binding.backing,binding.backing_bytes,work))) {
                        semantic_content_integrity_trap();return 0u;
                    }
                    for(uint64_t i=0;i<3;++i) {
                        semantic_graph::charge_native(work,semantic_graph::NativeWorkEvent::TableSlot,1);
                        if(publication_spans_overlap(binding.backing,binding.backing_bytes,output_pointers[i],output_bytes[i])) {
                            semantic_content_integrity_trap();return 0u;
                        }
                    }
                    for(uint64_t i=0;i+1<cursor;++i) {
                        semantic_graph::charge_native(work,semantic_graph::NativeWorkEvent::TableSlot,1);
                        if(publication_spans_overlap(binding.backing,binding.backing_bytes,bindings[i].backing,bindings[i].backing_bytes)) {
                            semantic_content_integrity_trap();return 0u;
                        }
                    }
                }
            }
            semantic_graph::charge_native(work,semantic_graph::NativeWorkEvent::CanonicalByte,sizeof(PublicationHeader));
            *reinterpret_cast<PublicationHeader*>(header_output_ptr)=bank->header;
            publication_copy_bytes(reinterpret_cast<uint8_t*>(source_output_ptr),reinterpret_cast<const uint8_t*>(bank->source),sizeof(bank->source),work);
            semantic_graph::charge_native(work,semantic_graph::NativeWorkEvent::TableSlot,binding_count);
            semantic_graph::charge_native(work,semantic_graph::NativeWorkEvent::CanonicalByte,binding_count*sizeof(PublicationRange));
            s_copy_cursor=0;
            return 1u;
        }();
    }
    __syncthreads();
    if(!s_ok)return;
    auto* output_ranges=reinterpret_cast<PublicationRange*>(range_output_ptr);
    for(uint64_t i=threadIdx.x;i<binding_count;i+=blockDim.x) {
        const auto& binding=s_bindings[i];
        const auto* range=publication_find_range(s_ranges,s_count,binding.role,binding.index,nullptr);
        output_ranges[i]=*range;
    }
    __syncthreads();
    while(true) {
        if(threadIdx.x==0) {
            s_copy_dst=nullptr;s_copy_src=nullptr;s_copy_len=0;
            while(s_copy_cursor<binding_count && !s_copy_len) {
                const uint64_t i=s_copy_cursor++;
                const auto& binding=s_bindings[i];
                if(binding.role==3 || (binding.role>=6 && (binding.role<18 || binding.role>25))) {
                    const auto& range=output_ranges[i];
                    const uint64_t len=range.length_bytes;
                    if(len) {
                        semantic_graph::charge_native(work,semantic_graph::NativeWorkEvent::CanonicalByte,len);
                        s_copy_dst=reinterpret_cast<uint8_t*>(binding.destination);
                        s_copy_src=publication_range_bytes(*s_control,range);
                        s_copy_len=len;
                    }
                }
            }
        }
        __syncthreads();
        if(s_copy_len) {
            publication_copy_bytes_strided(s_copy_dst,s_copy_src,s_copy_len,threadIdx.x,blockDim.x);
            __syncthreads();
        } else {
            break;
        }
    }
}
