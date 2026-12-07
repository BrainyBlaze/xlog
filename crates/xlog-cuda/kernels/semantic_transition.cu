#include "semantic_transition_device.cuh"

extern "C" __global__ void semantic_transition_execute(Descriptor descriptor) {
    semantic_graph::NativeWorkTally sampler_work{};
    auto logits=reinterpret_cast<const float*>(descriptor.logits);
    auto support=reinterpret_cast<const uint8_t*>(descriptor.support);
    auto sorted=reinterpret_cast<uint32_t*>(descriptor.scratch);
    // Reuse the arena for one component only; no per-component CDF banks.
    auto legal=sorted+262144;
    auto receipts=reinterpret_cast<Receipt*>(descriptor.receipts);
    auto state=reinterpret_cast<State*>(descriptor.state);
    auto components=reinterpret_cast<const Component*>(descriptor.components);
    auto books=reinterpret_cast<const uint64_t*>(descriptor.codebooks);
    auto task=reinterpret_cast<const uint64_t*>(descriptor.task);
    const bool fixed_score=descriptor.policy_score!=0;
    const auto* demonstration=reinterpret_cast<const PreparedActorRefreshDevice*>(descriptor.policy_score);
    if(fixed_score && !publication_pointer_span(descriptor.policy_score,sizeof(PreparedActorRefreshDevice),
            alignof(PreparedActorRefreshDevice))) { semantic_content_integrity_trap();return; }
    auto viability=legal+262144;
    __shared__ semantic_graph::ResidentHandle base;
    __shared__ PublicationBank* acquired_bank;
    __shared__ uint64_t acquired_word,structural_end,transition_kind;
    __shared__ bool publication_held,publication_staged,numerical_refused,input_bank_admitted;
    __shared__ uint32_t count,invalid,width,failed;
    __shared__ uint32_t choices[18],actions[4][SEMANTIC_OPCODE_CARDINALITY],lane_live;
    __shared__ TaskProgramBank program_bank;
    __shared__ semantic_graph::Receipt candidate;
    if(threadIdx.x==0) {
        state->execution_work=ExecutionWork{};
        // Initialize availability before any original bank or admission refusal.
        if(descriptor.task_measure && descriptor.task_measure_words>=semantic_world::Measure::kHeaderWords) {
            auto* header=reinterpret_cast<uint64_t*>(descriptor.task_measure);
            for(uint32_t word=0;word<semantic_world::Measure::kHeaderWords;++word)header[word]=0;
            semantic_graph::NativeWorkTally initialization{};
            semantic_graph::charge_native(&initialization,semantic_graph::NativeWorkEvent::TableSlot,
                semantic_world::Measure::kHeaderWords);
            execution_work_merge_native(state->execution_work,initialization);
        }
    }
    __syncthreads();
    if(threadIdx.x==0 && descriptor.replay.parent.actual) {
        const auto* actual=reinterpret_cast<const uint64_t*>(descriptor.replay.parent.actual);
        const auto& lease=*reinterpret_cast<const PublicationLease*>(descriptor.publication.lease);
        if(actual[2]!=1 || actual[1]!=lease.word) { semantic_content_integrity_trap();return; }
        semantic_graph::NativeWorkTally copy_work{};
        semantic_graph::charge_native(&copy_work,semantic_graph::NativeWorkEvent::CanonicalByte,actual[0]);
        execution_work_merge_native(state->execution_work,copy_work);
    }
    __syncthreads();
    bool uniform_admissible=true;
#ifdef XLOG_SEMANTIC_POLICY
    if(descriptor.policy.z)uniform_admissible=policy_uniform_admissible(descriptor.policy,&sampler_work);
#endif
    execution_work_merge_parallel(state->execution_work,sampler_work);
    __shared__ uint32_t s_need_block_model_check,s_begin_mode,s_trap;
    __shared__ PublicationControl* s_block_control;
    __shared__ const PublicationBank* s_block_selected;
    PublicationAttemptWork admission_work(threadIdx.x==0 ? &state->execution_work : nullptr);
    uint8_t adm_numerical=1,adm_late_numerical=1,adm_original_numerical=1;
    bool adm_active=false;
    if(threadIdx.x==0) {
        s_need_block_model_check=0;s_begin_mode=0;s_trap=0;
        s_block_control=nullptr;s_block_selected=nullptr;
        base={books[14],semantic_graph::kRootKind,books[15],books[16]};
        acquired_bank=nullptr;publication_held=publication_staged=false;acquired_word=structural_end=0;
        numerical_refused=input_bank_admitted=false;
        transition_kind=1;
        state->blocks=0; state->status=0; state->proposal=state->next_proposal;
        state->importance_weight=0.0;
        state->retired_roots_mask=0;
        state->task_evaluation=TaskEvaluation{};
        state->actor_eligible=0;
        state->action_batch=ActionBatchReceipt{};
        for(uint32_t i=0;i<4;++i)state->action_batch_root[i]=0;
        // Drain never executes the model body. Other modes consume the common
        // original forward, including numerical refusals.
        if(!descriptor.publication.control)consume_model_work(descriptor.model_work,state->execution_work);
        for(uint32_t i=0;i<3;++i)semantic_graph::clear_receipt(&state->cleanup_receipts[i]);
        lane_live=0;
        for(uint32_t i=0;i<7;++i)semantic_graph::clear_receipt(&state->semantic_receipts[i]);
        for(uint32_t lane=0;lane<2;++lane)state->work[lane]=Work{};
        // Published execution validates its proposal on the acquired bank below.
        failed=state->catalogue_generation!=CATALOGUE_GENERATION ||
            (!descriptor.publication.control && state->next_proposal>0xffffffffULL);
        for(int j=0;j<32;++j)failed |= state->catalogue_digest[j]!=CATALOGUE_DIGEST[j];
        for(int j=0;j<32;++j)failed |= state->binding_digest[j]!=reinterpret_cast<const uint8_t*>(books+21)[j];
        if(failed)state->status=1;
        if(!failed && (task || descriptor.task_words)) {
            if(!task || descriptor.task%alignof(uint64_t) ||
                !task_program_bank(task,descriptor.task_words,&program_bank)) {
                failed=1;state->status=7;
            } else if(program_bank.editable) {
                ProgramWorkspace workspace{};
                semantic_task_ground::Plane workspace_plane{};
                if(!semantic_task_ground::decode_plane(descriptor.task_ground,descriptor.task_ground_bytes,
                        program_bank.task,&workspace_plane) ||
                    !program_workspace(descriptor,program_bank,workspace_plane,&workspace)) {
                    failed=1;state->status=7;
                }
            }
        } else program_bank=TaskProgramBank{};
        const bool critic_admissible=fixed_score || !task || !descriptor.policy.z ||
            (task && !failed && task_critic_admissible(descriptor.task_return_bound,descriptor.policy,&sampler_work));
        execution_work_merge_native(state->execution_work,sampler_work);
        sampler_work=semantic_graph::NativeWorkTally{};
        if(!failed && descriptor.publication.control) {
            adm_active=true;
            auto& control=*reinterpret_cast<PublicationControl*>(descriptor.publication.control);
            if(!control.continuation) { s_trap=1; }
            else {
                const auto& pending=*reinterpret_cast<const PendingContinuation*>(control.continuation);
                transition_kind=pending.transition_kind;
                if(fixed_score && (transition_kind!=1 || demonstration->abi!=1 || demonstration->status ||
                   demonstration->role!=1 || demonstration->demonstrated_lane<1 || demonstration->demonstrated_lane>2 ||
                   demonstration->child_control!=descriptor.publication.control)) {
                    s_trap=1;
                } else {
                    uint8_t numerical=1;
                    if(transition_kind==3) {
                        if(pending.numerical_admissibility || pending.training_selection ||
                            pending.model_update_bindings || pending.model_update_binding_count ||
                            pending.model_update_admissibility || pending.model_update_refusal ||
                            pending.model_update_canary_results || pending.model_update_canaries || pending.capacity_refusal) {
                            s_trap=1;
                        }
                    } else {
                        if(!pending.numerical_admissibility || pending.numerical_admissibility==UINT64_MAX) {
                            s_trap=1;
                        } else {
                            numerical=*reinterpret_cast<const uint8_t*>(pending.numerical_admissibility);
                            if(numerical>1) { s_trap=1; }
                            else consume_model_work(descriptor.model_work,state->execution_work);
                        }
                    }
                    if(!s_trap) {
                        adm_late_numerical=numerical;
                        if(transition_kind==4) {
                            numerical &= publication_merge_actor_refresh_work(descriptor,state->execution_work);
                        } else if(descriptor.publication.native_work) {
                            s_trap=1;
                        }
                    }
                    if(!s_trap) {
                        if(transition_kind!=3)
                            numerical &= publication_merge_policy_work(descriptor,state->execution_work);
                        else if(descriptor.policy_work) { s_trap=1; }
                    }
                    if(!s_trap) {
                        adm_original_numerical=numerical;
                        if(transition_kind==1)numerical &= critic_admissible && uniform_admissible;
                        adm_numerical=numerical;
                        if(pending.numerical_blocks && (transition_kind==1 || transition_kind==4)) {
                            uint64_t bound_bytes=0;
                            if(!descriptor.publication.lease || !control.contract ||
                               !pending.physical_blocks ||
                               !semantic_graph::checked_mul(pending.physical_blocks,6*sizeof(double),&bound_bytes) ||
                               !publication_pointer_span(pending.numerical_blocks,bound_bytes,alignof(double))) {
                                s_trap=1;
                            } else {
                                const auto& lease=*reinterpret_cast<const PublicationLease*>(descriptor.publication.lease);
                                const auto* selected=publication_acquired_bank(control,lease,&admission_work.actual);
                                if(!selected) { s_trap=1; }
                                else {
                                    s_block_control=&control;
                                    s_block_selected=selected;
                                    s_need_block_model_check=1;
                                }
                            }
                        }
                    }
                }
            }
        }
        if(!s_trap && !failed && !descriptor.publication.control && (!critic_admissible || !uniform_admissible)) {
            failed=1;state->status=5;
        }
    }
    __syncthreads();
    if(s_trap) { if(threadIdx.x==0)semantic_content_integrity_trap(); return; }
    if(s_need_block_model_check) {
        if(publication_validate_selected_model_convergent(
                *s_block_control,*s_block_selected,threadIdx.x==0 ? &admission_work.actual : nullptr)) {
            if(threadIdx.x==0)semantic_content_integrity_trap();
            return;
        }
    }
    if(threadIdx.x==0) {
        if(adm_active) {
            auto& control=*reinterpret_cast<PublicationControl*>(descriptor.publication.control);
            const auto& pending=*reinterpret_cast<const PendingContinuation*>(control.continuation);
            uint8_t numerical=adm_numerical;
            const uint8_t late_numerical=adm_late_numerical;
            const uint8_t original_numerical=adm_original_numerical;
            uint64_t training_status=0;
            if(pending.numerical_blocks && (transition_kind==1 || transition_kind==4)) {
                const auto* selected=s_block_selected;
                const auto& contract=*reinterpret_cast<const PublicationContract*>(control.contract);
                if(!publication_model_block_identity(control,*selected,contract,
                       pending.model_schema_digest,pending.model_identity,&admission_work.actual) ||
                   selected->header.model_generation!=pending.model_generation) {
                    s_trap=1;
                } else {
                    const auto* blocks=reinterpret_cast<const double*>(pending.numerical_blocks);
                    for(uint64_t block=0;block<pending.physical_blocks;++block)
                        for(uint32_t area=0;area<2;++area) {
                            const uint64_t offset=(block*2+area)*3;
                            const double budget=blocks[offset];
                            const double ordinary=blocks[offset+1];
                            const double underflow=blocks[offset+2];
                            if(!isfinite(budget) || !isfinite(ordinary) || !isfinite(underflow) ||
                               budget<0.0 || ordinary<0.0 || underflow<0.0 ||
                               (budget==0.0 ? ordinary!=0.0 : __dmul_ru(100.0,ordinary)>budget))
                                numerical=0;
                        }
                }
            } else if(pending.numerical_blocks || pending.physical_blocks ||
                      pending.model_schema_digest[0] || pending.model_schema_digest[1] ||
                      pending.model_schema_digest[2] || pending.model_schema_digest[3] ||
                      pending.model_identity[0] || pending.model_identity[1] ||
                      pending.model_identity[2] || pending.model_identity[3]) {
                s_trap=1;
            }
            const SemanticTrainingCanaryRefusalRecord* update_refusal=nullptr;
            bool capacity_refused=false;
            if(!s_trap) {
                if(publication_pending_model(pending.transition_kind)) {
                    if(!pending.training_selection || pending.training_selection%alignof(uint64_t) ||
                        pending.training_selection>UINT64_MAX-sizeof(uint64_t) ||
                        !pending.model_update_bindings || !pending.model_update_binding_count ||
                        !pending.model_update_admissibility ||
                        pending.model_update_admissibility==UINT64_MAX ||
                        !pending.model_update_refusal ||
                        pending.model_update_refusal%alignof(SemanticTrainingCanaryRefusalRecord) ||
                        pending.model_update_refusal>UINT64_MAX-sizeof(SemanticTrainingCanaryRefusalRecord) ||
                        !publication_pointer_span(pending.model_update_canaries,5*sizeof(SemanticTrainingCanaryRecord),alignof(SemanticTrainingCanaryRecord)) ||
                        !publication_pointer_span(pending.model_update_canary_results,5*sizeof(SemanticTrainingCanaryResultRecord),alignof(SemanticTrainingCanaryResultRecord))) {
                        s_trap=1;
                    } else {
                        training_status=*reinterpret_cast<const uint64_t*>(pending.training_selection);
                        if(training_status>3) { s_trap=1; }
                        if(!s_trap && pending.capacity_refusal) {
                            if(!publication_pointer_span(pending.capacity_refusal,sizeof(SemanticCapacityRefusalRecord),
                                    alignof(SemanticCapacityRefusalRecord))) {
                                s_trap=1;
                            } else {
                                const auto& refusal=*reinterpret_cast<const SemanticCapacityRefusalRecord*>(pending.capacity_refusal);
                                if(!publication_capacity_refusal_valid(refusal,&admission_work.actual) ||
                                   (refusal.reason && late_numerical!=0)) {
                                    s_trap=1;
                                } else {
                                    capacity_refused=refusal.reason==1;
                                }
                            }
                        }
                        if(!s_trap) {
                            const uint8_t update_admissibility=
                                *reinterpret_cast<const uint8_t*>(pending.model_update_admissibility);
                            if(update_admissibility>1) { s_trap=1; }
                            else {
                                update_refusal=reinterpret_cast<const SemanticTrainingCanaryRefusalRecord*>(
                                    pending.model_update_refusal);
                                if(!semantic_training_canary_refusal_valid(*update_refusal,
                                       reinterpret_cast<const SemanticTrainingCanaryResultRecord*>(
                                           pending.model_update_canary_results),&admission_work.actual) ||
                                   (update_admissibility && update_refusal->reason)) {
                                    s_trap=1;
                                } else {
                                    numerical &= update_admissibility==1;
                                }
                            }
                        }
                    }
                } else if(pending.training_selection || pending.model_update_bindings ||
                          pending.model_update_binding_count || pending.model_update_admissibility ||
                          pending.model_update_refusal || pending.model_update_canary_results || pending.model_update_canaries ||
                          pending.capacity_refusal) {
                    s_trap=1;
                }
            }
            if(!s_trap) {
                admission_work.flush();
                if(training_status || !numerical || state->execution_work.overflow) {
                    if(!descriptor.publication.lease || !control.contract) {
                        s_trap=1;
                    } else {
                        const auto& lease=*reinterpret_cast<const PublicationLease*>(descriptor.publication.lease);
                        acquired_bank=publication_acquired_bank(control,lease,&admission_work.actual);
                        const auto& contract=*reinterpret_cast<const PublicationContract*>(control.contract);
                        if(!acquired_bank || publication_load(control.word)!=lease.word ||
                           (lease.transition_kind && pending.transition_kind!=lease.transition_kind) ||
                           pending.abi!=1 || pending.base_word!=lease.word ||
                           !publication_identity_equal(pending.instance,lease.instance) || contract.abi!=1 ||
                           !publication_identity_equal(pending.topology_identity,contract.topology_identity) ||
                           !publication_identity_equal(pending.table_identity,contract.table_identity) ||
                            !task || task[0]!=13 || task[1]!=descriptor.arena[1] ||
                           !publication_identity_equal(contract.task_identity,task+2)) {
                            s_trap=1;
                        } else {
                            const auto& header=acquired_bank->header;
                            if(header.semantic_owner!=descriptor.arena[1] || publication_validate_selected_model(control,*acquired_bank,&admission_work.actual) ||
                               header.authority_generation!=contract.authority_generation ||
                               pending.model_generation!=header.model_generation || pending.authority_generation!=header.authority_generation ||
                               pending.transition_kind<1 || pending.transition_kind>5 ||
                               header.model_generation>UINT32_MAX || header.proposal>UINT32_MAX ||
                               header.stream_serial>(UINT64_MAX>>8) || header.family_id>255) {
                                s_trap=1;
                            } else {
                                base={header.semantic_owner,semantic_graph::kRootKind,header.semantic_slot,header.semantic_generation};
                                state->model_generation=uint32_t(header.model_generation);state->family_id=uint32_t(header.family_id);
                                state->stream_serial=header.stream_serial;state->proposal=state->next_proposal=header.proposal;
                                if(!fixed_score)publication_refusal_snapshot(descriptor,base,acquired_bank,state);
                                numerical_refused=true;failed=1;
                                state->status=state->execution_work.overflow ? 11 :
                                    training_status ? 11+training_status :
                                    capacity_refused ? 16 :
                                    !original_numerical ? 5 :
                                    (update_refusal && update_refusal->reason) ? 15 : 5;
                            }
                        }
                    }
                }
            }
            admission_work.flush();
        }
        input_bank_admitted=!s_trap && !failed && transition_kind==1;
    }
    __syncthreads();
    if(s_trap) { if(threadIdx.x==0)semantic_content_integrity_trap(); return; }
    if(numerical_refused) {
        if(threadIdx.x==0 && publication_pending_model(transition_kind)) {
            const auto& control=*reinterpret_cast<const PublicationControl*>(descriptor.publication.control);
            publication_finish_unpublished_model_work(
                *reinterpret_cast<const PendingContinuation*>(control.continuation),state->execution_work);
        }
        return;
    }
    // publication_begin reads selected support while deriving terminal intent
    // and may retire an inactive semantic root. Prove the entire immutable
    // proposal support bank binary before either semantic effect can occur.
    if(threadIdx.x==0)invalid=0;
    __syncthreads();
    if(input_bank_admitted) {
        uint64_t checked=0;
        for(uint32_t ordinal=0;ordinal<COMPONENT_COUNT;++ordinal) {
            const Component component=components[ordinal];
            const uint8_t* ptr=support+component.offset;
            const uint32_t len=component.cardinality;
            const uint32_t words=len>>3;
            if((reinterpret_cast<uintptr_t>(ptr)&7ULL)==0ULL) {
                const auto* wptr=reinterpret_cast<const uint64_t*>(ptr);
                for(uint32_t w=threadIdx.x;w<words;w+=blockDim.x) {
                    checked+=8;
                    if(wptr[w]&0xfefefefefefefefeULL)atomicExch(&invalid,1U);
                }
                for(uint32_t i=(words<<3)+threadIdx.x;i<len;i+=blockDim.x) {
                    ++checked;
                    if(ptr[i]>1)atomicExch(&invalid,1U);
                }
            } else {
                for(uint32_t i=threadIdx.x;i<len;i+=blockDim.x) {
                    ++checked;
                    if(ptr[i]>1)atomicExch(&invalid,1U);
                }
            }
        }
        semantic_graph::charge_native(&sampler_work,semantic_graph::NativeWorkEvent::Category,checked);
    }
    execution_work_merge_parallel(state->execution_work,sampler_work);
    if(invalid) { semantic_content_integrity_trap();return; }
    {
        PublicationAttemptWork fixed_work(threadIdx.x==0 ? &state->execution_work : nullptr);
        if(threadIdx.x==0) {
            s_begin_mode=0;s_trap=0;s_block_control=nullptr;
            if(!failed && descriptor.publication.control) {
                auto& control=*reinterpret_cast<PublicationControl*>(descriptor.publication.control);
                s_block_control=&control;
                if(fixed_score) {
                    const auto& lease=*reinterpret_cast<const PublicationLease*>(descriptor.publication.lease);
                    acquired_bank=publication_acquired_bank(control,lease,&fixed_work.actual);
                    acquired_word=lease.word;
                    if(!acquired_bank || publication_load(control.word)!=lease.word || lease.transition_kind!=1) {
                        s_trap=1;
                    } else {
                        s_begin_mode=1;
                    }
                } else {
                    s_begin_mode=2;
                }
            }
        }
        __syncthreads();
        if(s_trap) { if(threadIdx.x==0)semantic_content_integrity_trap(); return; }
        if(s_begin_mode==1) {
            if(publication_validate_selected_model_convergent(
                    *s_block_control,*acquired_bank,threadIdx.x==0 ? &fixed_work.actual : nullptr)) {
                if(threadIdx.x==0)semantic_content_integrity_trap();
                return;
            }
        } else if(s_begin_mode==2) {
            const uint64_t r=publication_begin(descriptor,state,&acquired_bank,&acquired_word,&structural_end,&publication_held,&publication_staged);
            if(threadIdx.x==0) {
                s_block_control->refusal=r;
                if(r){failed=1;state->status=10;}
            }
        }
        __syncthreads();
        if(threadIdx.x==0) {
            if(s_begin_mode==1) {
                auto& control=*s_block_control;
                if(!publication_model_cache_ready(control,*acquired_bank,&fixed_work.actual) ||
                   acquired_bank->header.model_generation!=demonstration->acquired_generation ||
                   !publication_identity_equal(acquired_bank->header.model_geometry_digest,
                       demonstration->model_geometry_digest,&fixed_work.actual)) {
                    s_trap=1;
                }
                fixed_work.flush();
            }
            if(!s_trap && !failed && descriptor.publication.control) {
                auto& control=*s_block_control;
                base={acquired_bank->header.semantic_owner,semantic_graph::kRootKind,
                    acquired_bank->header.semantic_slot,acquired_bank->header.semantic_generation};
                state->model_generation=uint32_t(acquired_bank->header.model_generation);
                state->family_id=uint32_t(acquired_bank->header.family_id);
                state->stream_serial=acquired_bank->header.stream_serial;
                state->proposal=state->next_proposal=acquired_bank->header.proposal;
                transition_kind=reinterpret_cast<const PendingContinuation*>(control.continuation)->transition_kind;
            }
            if(!s_trap && !failed && task && (task[0]!=13 || task[1]!=descriptor.arena[1])) {
                failed=1;state->status=7;
            }
            if(!s_trap && !failed && task && !fixed_score)state->actor_eligible=program_bank.task.actor_eligible;
            if(!s_trap && !failed && task && !task_ground_acquire(descriptor,acquired_bank,program_bank.task,base,fixed_score ? 1 : transition_kind,state)) {
                failed=1;state->status=9;
            }
            if(!s_trap && !failed && program_bank.editable) {
                semantic_task_ground::Plane plane{};
                if(!semantic_task_ground::decode_plane(descriptor.task_ground,descriptor.task_ground_bytes,
                        program_bank.task,&plane)) { failed=1;state->status=9; }
                else program_bank.selected_rule_count=uint32_t(plane.header[6]);
            }
            input_bank_admitted=!s_trap && !failed && transition_kind==1;
        }
        __syncthreads();
        if(s_trap) { if(threadIdx.x==0)semantic_content_integrity_trap(); return; }
    }
    if(acquired_bank && transition_kind==5 && !failed) {
        if(threadIdx.x==0) {
            auto& control=*reinterpret_cast<PublicationControl*>(descriptor.publication.control);
            semantic_graph::NativeWorkTally validation{};
            invalid=publication_validate_model_update(control,*acquired_bank,
                *reinterpret_cast<const PendingContinuation*>(control.continuation),&validation) ? 1 : 0;
            execution_work_merge_native(state->execution_work,validation);
        }
        __syncthreads();
        semantic_graph::NativeWorkTally copy_work{};
        bool changed=false;
        if(!invalid) {
            const auto& control=*reinterpret_cast<const PublicationControl*>(descriptor.publication.control);
            const auto& pending=*reinterpret_cast<const PendingContinuation*>(control.continuation);
            const auto* bindings=reinterpret_cast<const ModelUpdateBinding*>(pending.model_update_bindings);
            const auto* storage=reinterpret_cast<const PublicationStorageEntry*>(control.storage);
            for(uint64_t item=0;item<pending.model_update_binding_count;++item) {
                const auto& binding=bindings[item];
                const auto* original=reinterpret_cast<const uint8_t*>(storage[binding.slots[0]].pointer);
                const auto* candidate=reinterpret_cast<const uint8_t*>(binding.candidate);
                semantic_graph::charge_native(&copy_work,semantic_graph::NativeWorkEvent::TableSlot,2);
                uint64_t verified=0;
                for(uint64_t byte=threadIdx.x;byte<binding.bytes;byte+=blockDim.x) {
                    changed|=original[byte]!=candidate[byte];++verified;
                }
                semantic_graph::charge_native(&copy_work,semantic_graph::NativeWorkEvent::CanonicalByte,2*verified);
                semantic_graph::charge_native(&copy_work,semantic_graph::NativeWorkEvent::Category,verified);
            }
            if(changed) {
                atomicExch(&invalid,2U);
                semantic_graph::charge_native(&copy_work,semantic_graph::NativeWorkEvent::TableSlot,1);
            }
        }
        execution_work_merge_parallel(state->execution_work,copy_work);
        if(threadIdx.x==0 && invalid) {
            failed=1;state->status=invalid==2 ? 17 : 10;
            if(invalid!=2) {
                auto& control=*reinterpret_cast<PublicationControl*>(descriptor.publication.control);
                control.refusal=1;
            }
            publication_refusal_snapshot(descriptor,base,acquired_bank,state);
        }
        __syncthreads();
    }
    if(acquired_bank && transition_kind!=1) {
        __shared__ uint32_t s_do_publish;
        if(threadIdx.x==0) {
            s_do_publish=0;
            if(!failed) {
                publication_snapshot(descriptor,base,&state->semantic_receipts[0],&state->execution_work);
                failed=state->semantic_receipts[0].words[0]!=0;
                if(!failed)for(uint32_t i=0;i<4;++i)failed |=
                    state->semantic_receipts[0].words[16+i]!=acquired_bank->header.semantic_digest[i];
                if(failed)state->status=4;
            }
            if(!failed) {
                state->importance_weight=1.0;
                s_do_publish=1;
            }
        }
        __syncthreads();
        if(s_do_publish) {
            const uint64_t refusal=transition_kind==5 ?
                publication_discard_control(descriptor,*acquired_bank,acquired_word,structural_end,state) :
                publication_publish(descriptor,*acquired_bank,acquired_word,structural_end,base,state,receipts,true,transition_kind==3);
            if(threadIdx.x==0) {
                auto& control=*reinterpret_cast<PublicationControl*>(descriptor.publication.control);
                control.refusal=refusal;
                if(control.refusal){failed=1;state->status=state->execution_work.overflow ? 11 : 10;}
            }
        }
        __syncthreads();
        if(threadIdx.x==0) {
            auto& control=*reinterpret_cast<PublicationControl*>(descriptor.publication.control);
            if(failed && publication_staged) {
                publication_bank(control,acquired_word^1)->header.abi=0;
                semantic_graph::NativeWorkTally invalidation{};
                semantic_graph::charge_native(&invalidation,semantic_graph::NativeWorkEvent::CanonicalByte,sizeof(uint64_t));
                execution_work_merge_native(state->execution_work,invalidation);
            }
            if(failed && publication_pending_model(transition_kind))publication_finish_unpublished_model_work(
                *reinterpret_cast<const PendingContinuation*>(control.continuation),state->execution_work);
            if(publication_held)publication_store(control.reader_gate,0);
        }
        return;
    }
    // Validate the full immutable input bank before any component draw. Live
    // conditional logits are checked at their own factor, after the unchanged
    // numerical producer has evaluated the actual selected prefix.
    if(threadIdx.x==0)invalid=0;
    __syncthreads();
    {
        __shared__ uint32_t s_present;
        uint64_t local_checked=0;
        for(uint32_t ordinal=0;ordinal<COMPONENT_COUNT;++ordinal) {
            const Component c=components[ordinal];
            if(!input_bank_admitted)continue;
            const bool active_text=c.kind==COMPONENT_KIND_TEXT &&
                (!descriptor.policy.z || text_selected(descriptor.text,c.field));
            const uint64_t offset=descriptor.policy.z && active_text
                ? text_row_index(descriptor.text,c.field)*TEXT_CARDINALITY : c.offset;
            if(active_text) {
                if(threadIdx.x==0)s_present=0;
                __syncthreads();
            }
            uint32_t thread_present=0;
            for(uint32_t i=threadIdx.x;i<c.cardinality;i+=blockDim.x) {
                ++local_checked;
                const uint8_t value=support[c.offset+i];
                if(value) {
                    thread_present=1;
                    if(active_text && !isfinite(logits[offset+i]))atomicOr(&invalid,2U);
#ifdef XLOG_SEMANTIC_POLICY
                    if(active_text && descriptor.policy.z && !policy_domain_covers(
                            logits[offset+i],{0.0,0.0},
                            reinterpret_cast<const model_policy::DomainValue*>(descriptor.policy.numerical.text_domains)[offset+i]))
                        atomicOr(&invalid,2U);
#endif
                }
            }
            if(active_text) {
                if(thread_present)atomicOr(&s_present,1U);
                __syncthreads();
                if(threadIdx.x==0) {
                    local_checked+=c.cardinality;
                    if(!s_present)atomicOr(&invalid,1U);
                }
            }
        }
        semantic_graph::charge_native(&sampler_work,semantic_graph::NativeWorkEvent::Category,local_checked);
    }
#ifdef XLOG_SEMANTIC_POLICY
    if(descriptor.policy.z) {
        const auto p=descriptor.policy;
        const auto n=p.numerical;
        const auto* parameter_errors=reinterpret_cast<const model_policy::ErrorEnvelope*>(n.parameter_errors);
        const auto* parameter_domains=reinterpret_cast<const model_policy::DomainValue*>(n.parameter_domains);
        const auto* baseline_errors=reinterpret_cast<const model_policy::ErrorEnvelope*>(n.baseline_errors);
        const auto* baseline_domains=reinterpret_cast<const model_policy::DomainValue*>(n.baseline_domains);
        const auto* text_domains=reinterpret_cast<const model_policy::DomainValue*>(n.text_domains);
        auto* parameter_envelopes=reinterpret_cast<model_policy::PrimalEnvelope*>(n.parameter_envelopes);
        auto* baseline_envelopes=reinterpret_cast<model_policy::PrimalEnvelope*>(n.baseline_envelopes);
        uint64_t policy_checked=0;
        for(uint64_t i=threadIdx.x;i<n.parameter_cells;i+=blockDim.x) {
            ++policy_checked;
            if(!policy_domain_covers(reinterpret_cast<const float*>(p.z)[i],parameter_errors[i],parameter_domains[i]))
                atomicOr(&invalid,2U);
            // Pointwise E and independently derived ideal I have different
            // source strides. Assemble the actual 24-byte primal explicitly.
            parameter_envelopes[i]={parameter_errors[i],parameter_domains[i].ideal_magnitude};
        }
        for(uint32_t i=threadIdx.x;i<COMPONENT_COUNT;i+=blockDim.x) {
            ++policy_checked;
            if(!policy_domain_covers(reinterpret_cast<const float*>(p.component_baselines)[i],
                    baseline_errors[i],baseline_domains[i]))atomicOr(&invalid,2U);
            baseline_envelopes[i]={baseline_errors[i],baseline_domains[i].ideal_magnitude};
        }
        // Validate the numerical storage without reading inactive TEXT primal
        // rows. Active score coverage was checked with the original mapping
        // above; its canonical FP32 score anchor has no neural input error.
        for(uint64_t i=threadIdx.x;i<32ULL*TEXT_CARDINALITY;i+=blockDim.x) {
            ++policy_checked;
            if(!model_policy::finite_domain(text_domains[i]))atomicOr(&invalid,2U);
        }
        semantic_graph::charge_native(&sampler_work,semantic_graph::NativeWorkEvent::Category,policy_checked);
        for(uint32_t i=threadIdx.x;i<4*128;i+=blockDim.x)
            if(!isfinite(reinterpret_cast<const float*>(p.z)[i]))atomicOr(&invalid,2U);
        for(uint32_t i=threadIdx.x;i<128*128;i+=blockDim.x)
            if(!isfinite(reinterpret_cast<const float*>(p.recurrence)[i]))atomicOr(&invalid,2U);
        for(uint32_t i=threadIdx.x;i<18*128;i+=blockDim.x)
            if(!isfinite(reinterpret_cast<const float*>(p.positions)[i]))atomicOr(&invalid,2U);
        for(uint32_t f=0;f<18;++f) {
            const auto field=p.fields[f];
            const uint32_t rows=field.cardinality-uint32_t(field.null_category>=0);
            for(uint32_t i=threadIdx.x;i<rows*128;i+=blockDim.x)
                if(!isfinite(reinterpret_cast<const float*>(field.embeddings)[i]))atomicOr(&invalid,2U);
            if(field.biases)for(uint32_t i=threadIdx.x;i<field.cardinality;i+=blockDim.x)
                if(!isfinite(reinterpret_cast<const float*>(field.biases)[i]))atomicOr(&invalid,2U);
        }
    }
#endif
    __syncthreads();
    execution_work_merge_parallel(state->execution_work,sampler_work);
    if(threadIdx.x==0) {
        if(!failed && !fixed_score) {
            if(acquired_bank && transition_kind!=1)
                publication_snapshot(descriptor,base,&state->semantic_receipts[0],&state->execution_work);
            else semantic_call(descriptor,semantic_graph::kResidentPreflightTransitionAdmission,&base,nullptr,&state->semantic_receipts[0],nullptr,nullptr,&state->execution_work);
            failed=state->semantic_receipts[0].words[0]!=0;
            if(!failed)for(uint32_t i=0;i<4;++i)failed |= state->semantic_receipts[0].words[16+i]!=
                (acquired_bank ? acquired_bank->header.semantic_digest[i] : books[17+i]);
            if(failed)state->status=4;
        }
        if(!failed && !fixed_score && task && transition_kind==1) {
            state->execution_work.active_candidate=1;
            if(!(program_bank.editable
                ? task_program_queries(descriptor,task,program_bank,0,state)==TaskProgramQueryOutcome::Ok
                : task_queries(descriptor,task,0,&base,nullptr,state))) {
                failed=1;state->status=9;
            } else if(!state->task_evaluation.facts[0].eligible) {
                failed=1;state->status=8;
            }
            state->execution_work.active_candidate=0;
        }
        if(invalid && !failed) {
            failed=1;state->status=(invalid&2) ? 5 : 2;
        }
    }
    __syncthreads();
#ifdef XLOG_SEMANTIC_POLICY
    if (descriptor.policy.z) {
        // Initial states and every successor have separate addresses. No advance
        // aliases its input and the second slot continues the first slot's tape.
        auto tape = reinterpret_cast<float*>(descriptor.policy.recurrent);
        auto errors = reinterpret_cast<model_policy::PrimalEnvelope*>(descriptor.policy.numerical.recurrent_errors);
        for (uint32_t lane=0;lane<2;++lane)
            for (uint32_t d=threadIdx.x;d<model_policy::width;d+=blockDim.x)
                {
                    tape[lane*37*model_policy::width+d]=0.0f;
                    errors[lane*37*model_policy::width+d]={{0.0,0.0},0.0};
                }
    }
    __syncthreads();
#endif
    // Product support is cold-bound. Native image constraints additionally
    // follow the acquired, chronological edit prefix for this candidate.
    for(uint32_t edit=0;edit<4;++edit) {
        const uint32_t start=32+(edit/2)*68+(edit%2)*18;
        auto* viable=viability+edit*books[1];
        for(uint32_t target=threadIdx.x;target<books[1];target+=blockDim.x)
            viable[target]=target_completes(books,components,support,start,target,&sampler_work);
        __syncthreads();
        if(threadIdx.x==0)for(uint32_t opcode=0;opcode<SEMANTIC_OPCODE_CARDINALITY;++opcode)actions[edit][opcode]=0;
        __syncthreads();
    }
    execution_work_merge_parallel(state->execution_work,sampler_work);
    __shared__ union {
        uint32_t radix[4][256];
        uint32_t small_sort[512];
        U192 chunk_sum[256];
    } s_pol;
    __shared__ uint32_t s_red_cnt[256];
    __shared__ float s_red_max[256];
    __shared__ uint32_t s_red_cat[256];
    __shared__ uint32_t s_eq_cnt[256];
    __shared__ uint32_t s_near_off[256];
    __shared__ uint32_t s_bucket_base[4];
    __shared__ uint8_t s_chunk_extra[256];
    __shared__ float s_maximum;
    __shared__ uint32_t s_eq_total,s_near_total,s_single_cat;
    __shared__ U192 s_g,s_active_sum;
    __shared__ Receipt s_receipt;
    for(uint32_t ordinal=0;ordinal<COMPONENT_COUNT;++ordinal) {
        if(failed)continue;
        const Component component=components[ordinal];
        const uint32_t lane=ordinal/68;
        const uint32_t edit=lane*2+component.slot;
        const uint32_t* viable=viability+edit*books[1];
        uint8_t* final_masks=descriptor.policy.z
            ? reinterpret_cast<uint8_t*>(descriptor.policy.final_masks)+component.offset : nullptr;
        uint8_t* active_sets=descriptor.policy.z
            ? reinterpret_cast<uint8_t*>(descriptor.policy.active_sets)+component.offset : nullptr;
        if(threadIdx.x==0 && !fixed_score && ordinal%68==0) {
            state->execution_work.active_candidate=lane+2;
            semantic_call(descriptor,semantic_graph::kResidentForkAdmission,&base,nullptr,&candidate,nullptr,nullptr,&state->execution_work);
            lane_live=candidate.words[41]!=0;
            if(task && candidate.words[0]!=semantic_graph::kOk){failed=1;state->status=9;}
        }
        if(threadIdx.x==0 && component.kind==COMPONENT_KIND_EDIT && component.field==0) {
            for(uint32_t i=0;i<18;++i)choices[i]=0;
            if(program_bank.editable && !task_program_prefix(descriptor,&program_bank,lane,component.slot,
                    receipts,state,&sampler_work)) { failed=1;state->status=9; }
            for(uint32_t opcode=0;opcode<SEMANTIC_OPCODE_CARDINALITY;++opcode)
                actions[edit][opcode]=action_completes(books,components,support,viable,
                    32+lane*68+component.slot*18,opcode,program_bank,&sampler_work);
            bool complete=false;
            for(uint32_t opcode=0;opcode<SEMANTIC_OPCODE_CARDINALITY;++opcode)complete|=actions[edit][opcode]!=0;
            if(!complete){failed=1;state->status=2;}
        }
        __syncthreads();
        if(failed)continue;
        const bool inactive_text=descriptor.policy.z && component.kind==COMPONENT_KIND_TEXT && !text_selected(descriptor.text,component.field);
        if(inactive_text) {
            for(uint32_t i=threadIdx.x;i<component.cardinality;i+=blockDim.x) {
                final_masks[i]=uint8_t(i==TEXT_NULL);
                active_sets[i]=uint8_t(i==TEXT_NULL);
            }
            __syncthreads();
            if(threadIdx.x==0) {
                Receipt result=component_receipt(component,*state,&sampler_work,!fixed_score);
                if(fixed_score && demonstration->demonstrated_choices[ordinal]!=TEXT_NULL) {
                    failed=1;state->status=2;
                }
                result.choice=TEXT_NULL;result.legal_count=result.active_count=1;
                result.p.w[0]=result.q.w[0]=result.factor_denominator.w[0]=1;
                result.cdf_end=result.mass=uint64_t(1)<<63;
                retain_policy_cell(descriptor.policy,component,result,0.0f,U192{},U192{},true);
                receipts[ordinal]=result;if(!fixed_score)++state->blocks;
                semantic_graph::charge_native(&sampler_work,semantic_graph::NativeWorkEvent::CanonicalByte,sizeof(Receipt));
            }
            execution_work_merge_parallel(state->execution_work,sampler_work);
            continue;
        }
        const uint64_t offset=descriptor.policy.z && component.kind==COMPONENT_KIND_TEXT
            ? text_row_index(descriptor.text,component.field)*TEXT_CARDINALITY : component.offset;
        const float* row=descriptor.policy.z && component.kind==COMPONENT_KIND_EDIT ? nullptr : logits+offset;
        if(threadIdx.x==0){count=0;invalid=0;}
        __syncthreads();
#ifdef XLOG_SEMANTIC_POLICY
        if (descriptor.policy.z && component.kind==COMPONENT_KIND_EDIT) {
            const auto p=descriptor.policy;
            const auto f=p.fields[component.field];
            model_policy::FieldView field={reinterpret_cast<const float*>(f.embeddings),
                reinterpret_cast<const float*>(f.biases),f.cardinality,f.null_category};
            const uint32_t step=component.slot*18+component.field;
            policy_readout_hidden(p,lane,component.slot,step,component.field,&sampler_work);
            __syncthreads();
            policy_readout_scores(p,component.field,&sampler_work);
            __syncthreads();
            row=reinterpret_cast<const float*>(p.scores);
            float* retained=reinterpret_cast<float*>(p.retained_scores)
                +(lane*2+component.slot)*p.retained_score_stride+f.retained_offset;
            for(uint32_t i=threadIdx.x;i<component.cardinality;i+=blockDim.x) {
                retained[i]=row[i];
                if(!isfinite(row[i]) || !policy_primal_finite(
                        reinterpret_cast<const model_policy::PrimalEnvelope*>(p.numerical.score_errors)[i]))
                    atomicExch(&invalid,1U);
            }
            __syncthreads();
        }
#endif
        const uint8_t* mask=support+component.offset;
        if(component.kind==COMPONENT_KIND_TEXT) {
            uint32_t l_cnt=0,l_cat=0,l_work=0;
            float l_max=-INFINITY;
            for(uint32_t i=threadIdx.x;i<component.cardinality;i+=blockDim.x) {
                ++l_work;
                const bool admitted=mask[i]!=0;
                if(final_masks) {
                    final_masks[i]=uint8_t(admitted);
                    active_sets[i]=0;
                }
                if(admitted) {
                    const float z=row[i];
                    if(!isfinite(z))atomicExch(&invalid,1U);
                    ++l_cnt;
                    l_cat=i;
                    if(z>l_max)l_max=z;
                }
            }
            semantic_graph::charge_native(&sampler_work,semantic_graph::NativeWorkEvent::Category,l_work);
            s_red_cnt[threadIdx.x]=l_cnt;
            s_red_max[threadIdx.x]=l_max;
            s_red_cat[threadIdx.x]=l_cat;
            __syncthreads();
            if(threadIdx.x==0) {
                uint32_t total_cnt=0,single_cat=0;
                float best_max=-INFINITY;
                for(uint32_t t=0;t<blockDim.x;++t) {
                    if(s_red_cnt[t]) {
                        if(total_cnt==0 || s_red_max[t]>best_max)best_max=s_red_max[t];
                        total_cnt+=s_red_cnt[t];
                        single_cat=s_red_cat[t];
                    }
                }
                count=total_cnt;
                s_maximum=best_max;
                s_single_cat=single_cat;
                if(!count || invalid) { failed=1;state->status=invalid ? 5 : 2; }
            }
            __syncthreads();
            execution_work_merge_parallel(state->execution_work,sampler_work);
            if(failed)continue;
            if(count==1) {
                if(threadIdx.x==0) {
                    Receipt result=component_receipt(component,*state,&sampler_work,!fixed_score);
                    if(!fixed_score)++state->blocks;
                    result.legal_count=1;
                    result.choice=s_single_cat;
                    result.p.w[0]=result.q.w[0]=result.factor_denominator.w[0]=1;
                    result.active_count=1;
                    result.cdf_end=result.mass=uint64_t(1)<<63;
                    if(active_sets)active_sets[s_single_cat]=1;
                    if(fixed_score && uint32_t(demonstration->demonstrated_choices[ordinal])!=s_single_cat) {
                        failed=1;state->status=2;
                    }
                    retain_policy_cell(descriptor.policy,component,result,row[s_single_cat],U192{},U192{},true);
                    receipts[ordinal]=result;
                    semantic_graph::charge_native(&sampler_work,semantic_graph::NativeWorkEvent::CanonicalByte,sizeof(Receipt));
                }
                execution_work_merge_parallel(state->execution_work,sampler_work);
                continue;
            }
            const bool full_legal=(count==component.cardinality);
            const U192 g_local=sub(shifted(1,149),shifted(count,118));
            const float max_local=s_maximum;
            const uint32_t nchunks_card=blockDim.x<component.cardinality ? blockDim.x : component.cardinality;
            uint32_t my_eq=0,my_near=0;
            if(threadIdx.x<nchunks_card) {
                const uint32_t cb=uint32_t((uint64_t(threadIdx.x)*component.cardinality)/nchunks_card);
                const uint32_t ce=uint32_t((uint64_t(threadIdx.x+1)*component.cardinality)/nchunks_card);
                for(uint32_t i=cb;i<ce;++i) {
                    if(!full_legal && !mask[i])continue;
                    const float z=row[i];
                    if(z==max_local) {
                        ++my_eq;
                        if(active_sets)active_sets[i]=1;
                    } else if(double(max_local)-double(z)<2.0 &&
                              compare(distance_scaled(max_local,z),g_local)<0) {
                        ++my_near;
                    }
                }
            }
            s_eq_cnt[threadIdx.x]=my_eq;
            s_near_off[threadIdx.x]=my_near;
            __syncthreads();
            if(threadIdx.x==0) {
                uint32_t eq_tot=0,near_tot=0;
                for(uint32_t t=0;t<blockDim.x;++t) {
                    eq_tot+=s_eq_cnt[t];
                    const uint32_t n=s_near_off[t];
                    s_near_off[t]=near_tot;
                    near_tot+=n;
                }
                s_eq_total=eq_tot;
                s_near_total=near_tot;
            }
            __syncthreads();
            if(s_near_total>0) {
                if(my_near>0 && threadIdx.x<nchunks_card) {
                    const uint32_t cb=uint32_t((uint64_t(threadIdx.x)*component.cardinality)/nchunks_card);
                    const uint32_t ce=uint32_t((uint64_t(threadIdx.x+1)*component.cardinality)/nchunks_card);
                    uint32_t pos=s_near_off[threadIdx.x];
                    for(uint32_t i=cb;i<ce;++i) {
                        if(!full_legal && !mask[i])continue;
                        const float z=row[i];
                        if(z<max_local && double(max_local)-double(z)<2.0 &&
                           compare(distance_scaled(max_local,z),g_local)<0) {
                            sorted[pos++]=i;
                        }
                    }
                }
                __syncthreads();
                if(s_near_total<=512U) {
                    uint32_t w=1U;
                    while(w<s_near_total)w<<=1;
                    for(uint32_t i=threadIdx.x;i<w;i+=blockDim.x) {
                        s_pol.small_sort[i]=i<s_near_total ? sorted[i] : 0xffffffffU;
                    }
                    __syncthreads();
                    uint64_t local_cmp=0;
                    for(uint32_t k=2U;k<=w;k<<=1)for(uint32_t j=k>>1;j;j>>=1) {
                        for(uint32_t i=threadIdx.x;i<w;i+=blockDim.x) {
                            const uint32_t other=i^j;
                            if(other>i) {
                                ++local_cmp;
                                const uint32_t a=s_pol.small_sort[i],b=s_pol.small_sort[other];
                                const bool swap=(i&k) ? before(a,b,row) : before(b,a,row);
                                if(swap){s_pol.small_sort[i]=b;s_pol.small_sort[other]=a;}
                            }
                        }
                        __syncthreads();
                    }
                    semantic_graph::charge_native(&sampler_work,semantic_graph::NativeWorkEvent::SortComparison,local_cmp);
                    for(uint32_t i=threadIdx.x;i<s_near_total;i+=blockDim.x)sorted[i]=s_pol.small_sort[i];
                    __syncthreads();
                } else {
                    const uint32_t n=s_near_total;
                    const uint32_t nchunks_rad=blockDim.x<n ? blockDim.x : n;
                    const uint32_t rcb=threadIdx.x<nchunks_rad ? uint32_t((uint64_t(threadIdx.x)*n)/nchunks_rad) : n;
                    const uint32_t rce=threadIdx.x<nchunks_rad ? uint32_t((uint64_t(threadIdx.x+1)*n)/nchunks_rad) : n;
                    for(uint32_t pass=0;pass<16U;++pass) {
                        const uint32_t shift=pass*2U;
                        const uint32_t* in=(pass&1U) ? legal : sorted;
                        uint32_t* out=(pass&1U) ? sorted : legal;
                        uint32_t loc[4]={0U,0U,0U,0U};
                        for(uint32_t i=rcb;i<rce;++i) {
                            const uint32_t digit=(semantic_conditional_policy::float_to_desc_u32(row[in[i]])>>shift)&3U;
                            ++loc[digit];
                        }
                        for(uint32_t d=0;d<4U;++d)s_pol.radix[d][threadIdx.x]=loc[d];
                        __syncthreads();
                        for(uint32_t d=threadIdx.x;d<4U;d+=blockDim.x) {
                            uint32_t acc=0U;
                            for(uint32_t t=0;t<blockDim.x;++t) {
                                const uint32_t v=s_pol.radix[d][t];
                                s_pol.radix[d][t]=acc;
                                acc+=v;
                            }
                            s_bucket_base[d]=acc;
                        }
                        __syncthreads();
                        if(threadIdx.x==0) {
                            uint32_t acc=0U;
                            for(uint32_t d=0;d<4U;++d) {
                                const uint32_t v=s_bucket_base[d];
                                s_bucket_base[d]=acc;
                                acc+=v;
                            }
                        }
                        __syncthreads();
                        uint32_t off[4];
                        for(uint32_t d=0;d<4U;++d)off[d]=s_bucket_base[d]+s_pol.radix[d][threadIdx.x];
                        for(uint32_t i=rcb;i<rce;++i) {
                            const uint32_t id=in[i];
                            const uint32_t digit=(semantic_conditional_policy::float_to_desc_u32(row[id])>>shift)&3U;
                            out[off[digit]++]=id;
                        }
                        __syncthreads();
                    }
                    semantic_graph::charge_native(&sampler_work,semantic_graph::NativeWorkEvent::SortComparison,
                        uint64_t(rce-rcb)*16ULL);
                }
            }
            if(threadIdx.x==0) {
                Receipt result=component_receipt(component,*state,&sampler_work,!fixed_score);
                if(!fixed_score)++state->blocks;
                U192 g_out{},active_sum_out{};
                semantic_conditional_policy::prepare_conditional_cell_separated(
                    row,count,max_local,s_eq_total,sorted,s_near_total,active_sets,
                    result,g_out,active_sum_out,&sampler_work);
                s_receipt=result;
                s_g=g_out;
                s_active_sum=active_sum_out;
            }
            __syncthreads();
            if(!full_legal) {
                uint32_t my_leg=0;
                if(threadIdx.x<nchunks_card) {
                    const uint32_t cb=uint32_t((uint64_t(threadIdx.x)*component.cardinality)/nchunks_card);
                    const uint32_t ce=uint32_t((uint64_t(threadIdx.x+1)*component.cardinality)/nchunks_card);
                    for(uint32_t i=cb;i<ce;++i)if(mask[i])++my_leg;
                }
                s_near_off[threadIdx.x]=my_leg;
                __syncthreads();
                if(threadIdx.x==0) {
                    uint32_t acc=0U;
                    for(uint32_t t=0;t<blockDim.x;++t) {
                        const uint32_t v=s_near_off[t];
                        s_near_off[t]=acc;
                        acc+=v;
                    }
                }
                __syncthreads();
                if(my_leg>0 && threadIdx.x<nchunks_card) {
                    const uint32_t cb=uint32_t((uint64_t(threadIdx.x)*component.cardinality)/nchunks_card);
                    const uint32_t ce=uint32_t((uint64_t(threadIdx.x+1)*component.cardinality)/nchunks_card);
                    uint32_t pos=s_near_off[threadIdx.x];
                    for(uint32_t i=cb;i<ce;++i)if(mask[i])legal[pos++]=i;
                }
                __syncthreads();
            }
            const uint32_t nchunks_cdf=blockDim.x<count ? blockDim.x : count;
            if(threadIdx.x<nchunks_cdf) {
                const uint32_t h=s_receipt.active_count;
                const U192 floor=shifted(h,118);
                const U192 base_u=add(s_active_sum,s_g);
                const uint32_t cb=uint32_t((uint64_t(threadIdx.x)*count)/nchunks_cdf);
                const uint32_t ce=uint32_t((uint64_t(threadIdx.x+1)*count)/nchunks_cdf);
                uint64_t floor_cnt=0;
                U192 extra_sum{};
                uint8_t has_extra=0;
                for(uint32_t idx=cb;idx<ce;++idx) {
                    const uint32_t cat=full_legal ? idx : legal[idx];
                    const float z=row[cat];
                    ++floor_cnt;
                    if(double(max_local)-double(z)<2.0) {
                        const U192 hd=multiply(distance_scaled(max_local,z),h);
                        if(compare(base_u,hd)>0) {
                            extra_sum=add(extra_sum,sub(base_u,hd));
                            has_extra=1;
                        }
                    }
                }
                s_pol.chunk_sum[threadIdx.x]=add(multiply(floor,floor_cnt),extra_sum);
                s_chunk_extra[threadIdx.x]=has_extra;
            }
            __syncthreads();
            if(threadIdx.x==0) {
                Receipt result=s_receipt;
                const bool supported=semantic_conditional_policy::retain_selected_probability_from_chunks(
                    row,legal,full_legal,count,nchunks_cdf,s_pol.chunk_sum,s_chunk_extra,
                    fixed_score,fixed_score ? uint32_t(demonstration->demonstrated_choices[ordinal]) : 0,
                    result,max_local,s_g,s_active_sum,&sampler_work);
                if(!supported) { failed=1;state->status=fixed_score ? 2 : 3; }
                retain_policy_cell(descriptor.policy,component,result,max_local,s_g,s_active_sum,false);
                receipts[ordinal]=result;
                semantic_graph::charge_native(&sampler_work,semantic_graph::NativeWorkEvent::CanonicalByte,sizeof(Receipt));
            }
            execution_work_merge_parallel(state->execution_work,sampler_work);
            continue;
        }
        for(uint32_t i=threadIdx.x;i<component.cardinality;i+=blockDim.x) {
            bool admitted=(mask[i]!=0 ||
                (semantic_graph::charge_native(&sampler_work,semantic_graph::NativeWorkEvent::Category,1),false)) &&
                legal_category(component,i,books,components,support,
                32+(edit/2)*68+(edit%2)*18,program_bank,viable,choices,
                actions[edit],&sampler_work);
            if(final_masks) {
                final_masks[i]=uint8_t(admitted);
                active_sets[i]=0;
            }
            if(admitted) {
                if(!isfinite(row[i]))atomicExch(&invalid,1U);
                uint32_t index=atomicAdd(&count,1U); sorted[index]=i;
            }
        }
        __syncthreads();
        if(threadIdx.x==0) {
            if(!count || invalid) { failed=1;state->status=invalid ? 5 : 2; }
            width=1;while(width<count)width<<=1;
        }
        __syncthreads();
        execution_work_merge_parallel(state->execution_work,sampler_work);
        if(failed)continue;
        for(uint32_t i=count+threadIdx.x;i<width;i+=blockDim.x)sorted[i]=0xffffffffU;
        __syncthreads();
        // Bounded stable numeric order: ordinal breaks all FP32 ties, including ±0.
        for(uint32_t k=2;k<=width;k<<=1)for(uint32_t j=k>>1;j;j>>=1) {
            for(uint32_t i=threadIdx.x;i<width;i+=blockDim.x) {
                uint32_t other=i^j;
                if(other>i) {
                    semantic_graph::charge_native(&sampler_work,semantic_graph::NativeWorkEvent::SortComparison,1);
                    uint32_t a=sorted[i],b=sorted[other];
                    bool swap=(i&k) ? before(a,b,row) : before(b,a,row);
                    if(swap){sorted[i]=b;sorted[other]=a;}
                }
            }
            __syncthreads();
        }
        if(threadIdx.x==0) {
            Receipt result=component_receipt(component,*state,&sampler_work,!fixed_score);
            float maximum=0.0f;
            U192 g={{0,0,0}},active_sum={{0,0,0}};
            if(!fixed_score)++state->blocks;
            bool supported=semantic_conditional_policy::prepare_conditional_cell(
                row,sorted,count,active_sets,result,maximum,g,active_sum,&sampler_work);
            if(count>1) {
                // Restore original categorical order, independently of compaction.
                uint32_t n=0;
                for(uint32_t i=0;i<component.cardinality;++i)if((mask[i] ||
                    (semantic_graph::charge_native(&sampler_work,semantic_graph::NativeWorkEvent::Category,1),false)) &&
                    legal_category(component,i,books,components,support,
                        32+(edit/2)*68+(edit%2)*18,program_bank,viable,choices,
                        actions[edit],&sampler_work))legal[n++]=i;
            }
            supported &= semantic_conditional_policy::retain_selected_probability(
                row,legal,count,fixed_score,fixed_score ? uint32_t(demonstration->demonstrated_choices[ordinal]) : 0,
                result,maximum,g,active_sum,&sampler_work);
            if(!supported) { failed=1;state->status=fixed_score ? 2 : 3; }
            if(component.kind==COMPONENT_KIND_EDIT) {
                choices[component.field]=result.choice;
                if(choices[0]==ACTION_APPLY && component.field>=1) {
                    result.active_fields=semantic_opcode_active(choices[1]);
                    result.null_fields=semantic_opcode_null(choices[1]);
                    if(component.field==1) {
                        receipts[ordinal-1].active_fields=result.active_fields;
                        receipts[ordinal-1].null_fields=result.null_fields;
                    }
                }
            }
            retain_policy_cell(descriptor.policy,component,result,maximum,g,active_sum,count==1);
            receipts[ordinal]=result;
            semantic_graph::charge_native(&sampler_work,semantic_graph::NativeWorkEvent::CanonicalByte,sizeof(Receipt));
            if(!failed && component.kind==COMPONENT_KIND_EDIT && component.field==17) {
                auto output=&state->semantic_receipts[1+lane*3+component.slot];
                if(choices[0]==ACTION_APPLY && choices[1]>=2 && program_bank.editable) {
                    const auto status=task_program_mutate(descriptor,program_bank,lane,component.slot,
                        choices,state,output,&sampler_work);
                    if(!fixed_score)++state->work[lane].edit_commands;
                    if(status!=semantic_program::Status::Ok) {
                        if(status==semantic_program::Status::CyclicImage ||
                           status==semantic_program::Status::ProtectedObservation ||
                           status==semantic_program::Status::RuleCapacity ||
                           status==semantic_program::Status::FuelExhausted)
                            state->task_evaluation.lane_refusal[lane]=
                                status==semantic_program::Status::RuleCapacity ? 3 :
                                status==semantic_program::Status::FuelExhausted ? 4 : 1;
                        else { failed=1;state->status=9; }
                    }
                } else if(!fixed_score && choices[0]==ACTION_APPLY && candidate.words[0]==0) {
                    semantic_graph::DecodedStatement statement;
                    semantic_graph::DecodedSupport event;
                    decode_action(books,choices,&statement,&event);
                    if(task && !state->task_evaluation.lane_refusal[lane] &&
                       !task_allows(program_bank.task,statement,event))state->task_evaluation.lane_refusal[lane]=1;
                    if(!task || !state->task_evaluation.lane_refusal[lane]) {
                        ++state->work[lane].edit_commands;
                        semantic_call(descriptor,semantic_graph::kResidentInsertSupportAdmission,nullptr,&candidate,output,&statement,&event,&state->execution_work);
                        state->work[lane].added_supports+=semantic_graph::inserted_support_count(output);
                        state->work[lane].defined_truth_changes+=semantic_graph::defined_truth_changed(output);
                        semantic_graph::copy_receipt(&candidate,output);
                        if(task && output->words[0]!=semantic_graph::kOk){failed=1;state->status=9;}
                    } else {
                        semantic_graph::copy_receipt(output,&candidate);output->words[1]=0;
                    }
                } else {
                    semantic_graph::copy_receipt(output,&candidate);
                    if(output->words[0]==0)output->words[1]=0;
                }
            }
            if(!failed && !fixed_score && ordinal%68==67) {
                uint64_t admission=semantic_graph::kResidentSealAdmission;
                if(task) {
                    if(state->task_evaluation.lane_refusal[lane]) {
                        task_cost(state,lane+1,program_bank.task);admission=semantic_graph::kResidentDiscardAdmission;
                    } else {
                        const auto query=program_bank.editable
                            ? task_program_queries(descriptor,task,program_bank,lane+1,state)
                            : (task_queries(descriptor,task,lane+1,nullptr,&candidate,state)
                                ? TaskProgramQueryOutcome::Ok : TaskProgramQueryOutcome::Failure);
                        if(query==TaskProgramQueryOutcome::Failure) {
                            failed=1;state->status=9;
                        } else if(query==TaskProgramQueryOutcome::Scope || query==TaskProgramQueryOutcome::FactCapacity ||
                                  query==TaskProgramQueryOutcome::FuelExhausted) {
                            state->task_evaluation.lane_refusal[lane]=
                                query==TaskProgramQueryOutcome::Scope ? 1 : query==TaskProgramQueryOutcome::FactCapacity ? 3 : 4;
                            task_cost(state,lane+1,program_bank.task);
                            admission=semantic_graph::kResidentDiscardAdmission;
                        } else if(!state->task_evaluation.facts[lane+1].eligible) {
                            state->task_evaluation.lane_refusal[lane]=2;
                            admission=semantic_graph::kResidentDiscardAdmission;
                        }
                    }
                }
                if(!failed) {
                    auto output=&state->semantic_receipts[3+lane*3];
                    semantic_call(descriptor,admission,nullptr,&candidate,output,nullptr,nullptr,&state->execution_work);
                    if(task && output->words[0]!=semantic_graph::kOk){failed=1;state->status=9;}
                    else lane_live=0;
                }
            }
        }
        execution_work_merge_parallel(state->execution_work,sampler_work);
#ifdef XLOG_SEMANTIC_POLICY
        if (!failed && descriptor.policy.z && component.kind==COMPONENT_KIND_EDIT) {
            const auto p=descriptor.policy;
            const auto f=p.fields[component.field];
            model_policy::FieldView field={reinterpret_cast<const float*>(f.embeddings),
                reinterpret_cast<const float*>(f.biases),f.cardinality,f.null_category};
            const uint32_t step=component.slot*18+component.field;
            const model_policy::AdvanceErrors errors{
                reinterpret_cast<const model_policy::PrimalEnvelope*>(p.numerical.recurrent_errors)+(lane*37+step)*128,
                policy_parameter_errors(p,p.recurrence),
                policy_parameter_errors(p,p.positions)+component.field*128,
                policy_field_errors(p,f),
                reinterpret_cast<model_policy::PrimalEnvelope*>(p.numerical.recurrent_errors)+(lane*37+step+1)*128};
            model_policy::advance(
                reinterpret_cast<const float*>(p.recurrent)+(lane*37+step)*128,
                reinterpret_cast<const float*>(p.recurrence),
                reinterpret_cast<const float*>(p.positions)+component.field*128,
                field,receipts[ordinal].choice,
                reinterpret_cast<float*>(p.recurrent)+(lane*37+step+1)*128,
                threadIdx.x,blockDim.x,&errors);
            for(uint32_t d=threadIdx.x;d<128;d+=blockDim.x)
                if(!policy_primal_finite(errors.successor[d])) {
                    atomicExch(&failed,1U);atomicExch(reinterpret_cast<unsigned long long*>(&state->status),5ULL);
                }
        }
        __syncthreads();
#endif
    }
    __syncthreads();
    if(fixed_score) {
        if(threadIdx.x==0) {
            state->execution_work.active_candidate=0;
            if(state->execution_work.overflow)state->status=11;
        }
        return;
    }
    __shared__ uint32_t s_publish_tail;
    if(threadIdx.x==0) {
        s_publish_tail=0;
        if(failed && lane_live) {
            auto cleanup=&state->cleanup_receipts[0];
            semantic_call(descriptor,semantic_graph::kResidentDiscardAdmission,nullptr,&candidate,cleanup,nullptr,nullptr,&state->execution_work);
            if(cleanup->words[0]!=semantic_graph::kOk)state->status=6;
        }
        state->execution_work.active_candidate=0;
        if(state->execution_work.overflow){failed=1;state->status=11;}
        if(!failed) {
            const double weight=receipt_importance_weight(receipts);
            if(!isfinite(weight) || weight<=0.0) {
                failed=1;state->status=3;
            } else {
                if(task && acquired_bank) {
                    auto& control=*reinterpret_cast<PublicationControl*>(descriptor.publication.control);
                    auto& text_candidate=*publication_bank(control,acquired_word^1);
                    const auto& contract=*reinterpret_cast<const PublicationContract*>(control.contract);
                    semantic_graph::NativeWorkTally text_work{};
                    for(uint64_t lane=0;lane<2;++lane)if(!state->task_evaluation.lane_refusal[lane]) {
                        if(publication_prepare_text(*acquired_bank,text_candidate,contract,receipts,lane+1,structural_end,descriptor.text,&text_work)) {
                            state->task_evaluation.lane_refusal[lane]=2;
                            state->task_evaluation.facts[lane+1].eligible=0;
                        }
                    }
                    text_candidate.header.abi=0;
                    semantic_graph::charge_native(&text_work,semantic_graph::NativeWorkEvent::CanonicalByte,sizeof(uint64_t));
                    execution_work_merge_native(state->execution_work,text_work);
                }
                if(task && !select_task(descriptor,state,program_bank.task)) {failed=1;state->status=9;}
                if(!failed && task && program_bank.editable && state->task_evaluation.winner) {
                    const uint32_t lane=uint32_t(state->task_evaluation.winner-1);
                    if(!task_ground_accept_image(descriptor,program_bank,
                            uint32_t(state->task_evaluation.winner),state)) {
                        failed=1;state->status=9;
                    }
                }
                state->importance_weight=weight;
                if(!failed && acquired_bank)s_publish_tail=1;
                else if(!failed)state->next_proposal=state->proposal+1;
            }
        }
    }
    __syncthreads();
    if(s_publish_tail) {
        const uint64_t refusal=publication_publish(descriptor,*acquired_bank,acquired_word,structural_end,base,state,receipts);
        if(threadIdx.x==0) {
            auto& control=*reinterpret_cast<PublicationControl*>(descriptor.publication.control);
            control.refusal=refusal;
            if(control.refusal){failed=1;state->status=state->execution_work.overflow ? 11 : 10;}
        }
    }
    __syncthreads();
    if(threadIdx.x==0) {
        if(failed && !retire_pending_roots(descriptor,base,state))state->status=6;
        if(state->execution_work.overflow)state->status=11;
        if(state->status==2 || state->status==5)
            publication_refusal_snapshot(descriptor,base,acquired_bank,state);
        if(publication_held) {
            auto& control=*reinterpret_cast<PublicationControl*>(descriptor.publication.control);
            if(failed && publication_staged)publication_bank(control,acquired_word^1)->header.abi=0;
            publication_store(control.reader_gate,0);
        }
        if(failed && publication_pending_model(transition_kind) && descriptor.publication.control) {
            const auto& control=*reinterpret_cast<const PublicationControl*>(descriptor.publication.control);
            publication_finish_unpublished_model_work(
                *reinterpret_cast<const PendingContinuation*>(control.continuation),state->execution_work);
        }
    }
}
