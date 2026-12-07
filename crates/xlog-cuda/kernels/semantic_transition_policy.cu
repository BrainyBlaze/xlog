#include "semantic_transition_device.cuh"

extern "C" __global__ void semantic_numerical_block_snapshot(uint64_t source_ptr,
        uint64_t destination_ptr,uint64_t bytes,uint64_t native_work_ptr) {
    if(blockIdx.x || threadIdx.x)return;
    auto* work=reinterpret_cast<semantic_graph::NativeWorkTally*>(native_work_ptr);
    semantic_graph::charge_native(work,semantic_graph::NativeWorkEvent::Command,1);
    if(!publication_pointer_span(source_ptr,bytes,alignof(double)) ||
       !publication_pointer_span(destination_ptr,bytes,alignof(double)) ||
       publication_spans_overlap(source_ptr,bytes,destination_ptr,bytes)) {
        semantic_content_integrity_trap();return;
    }
    publication_copy_bytes(reinterpret_cast<uint8_t*>(destination_ptr),
        reinterpret_cast<const uint8_t*>(source_ptr),bytes,work);
}

__device__ void semantic_policy_backward_status_guard(uint64_t status_ptr,uint64_t mode) {
    if(!status_ptr || status_ptr%alignof(uint64_t) || status_ptr>UINT64_MAX-sizeof(uint64_t) ||
       (*reinterpret_cast<const uint64_t*>(status_ptr)!=0 &&
        !((mode==4 || mode==5) && *reinterpret_cast<const uint64_t*>(status_ptr)==4)))semantic_content_integrity_trap();
}

#ifdef XLOG_SEMANTIC_POLICY
// Late differentiation reads the original receipt and tape. It never enters
// semantic admission, generates random words, or writes forward state.
// The selected-score reference is anchored at the actual canonical FP32
// scores and saved piecewise cell, including structural readouts. Primal
// envelopes still enter the ideal neural Jacobian; they do not move that
// score anchor or select a different active set on idealized scores.
__device__ void semantic_policy_backward(const Descriptor& descriptor,
        semantic_graph::NativeWorkTally& work,model_policy::ScalarWorkTally& scalar_work) {
    const auto slot=[&](uint64_t count=1) {
        semantic_graph::charge_native(&work,semantic_graph::NativeWorkEvent::TableSlot,count);
    };
    const auto p=descriptor.policy;
    const auto b=descriptor.backward;
    const bool track_adjoint_numerical=!(b.mode==0 && b.numerical.parameter_cotangents==0);
    auto status=reinterpret_cast<uint64_t*>(b.status);
    auto coefficients=reinterpret_cast<double*>(b.cotangents);
    auto gradients=reinterpret_cast<float*>(b.parameters);
    auto text_gradients=reinterpret_cast<float*>(b.text);
    auto baseline_gradients=reinterpret_cast<float*>(b.baselines);
    auto recurrent_gradients=reinterpret_cast<float*>(b.recurrent);
    auto parameter_cotangents=reinterpret_cast<model_policy::CoherentCotangent*>(b.numerical.parameter_cotangents);
    auto text_cotangents=reinterpret_cast<model_policy::CoherentCotangent*>(b.numerical.text_cotangents);
    auto baseline_cotangents=reinterpret_cast<model_policy::CoherentCotangent*>(b.numerical.baseline_cotangents);
    auto recurrent_cotangents=reinterpret_cast<model_policy::CoherentCotangent*>(b.numerical.recurrent_errors);
    auto coefficient_cotangents=reinterpret_cast<model_policy::CoherentCotangent*>(b.numerical.coefficient_errors);
    const auto* original_baseline_envelopes=reinterpret_cast<const model_policy::PrimalEnvelope*>(p.numerical.baseline_envelopes);
    auto components=reinterpret_cast<const Component*>(descriptor.components);
    auto receipts=reinterpret_cast<const Receipt*>(descriptor.receipts);
    auto support=reinterpret_cast<const uint8_t*>(descriptor.support);
    auto books=reinterpret_cast<const uint64_t*>(descriptor.codebooks);
    auto viability=reinterpret_cast<uint32_t*>(descriptor.scratch)+2*262144;
    __shared__ uint32_t actions[4][SEMANTIC_OPCODE_CARDINALITY],choices[18];
    __shared__ TaskProgramBank backward_program_bank;
    __shared__ uint32_t legal_count,active_count,selected_active,apply_selected,apply_actor,apply_edit,edit_lane;
    __shared__ uint64_t actor_denominator,edit_denominator;
    __shared__ float maximum,reward_f32,critic_scale;
    __shared__ U192 threshold;
    __shared__ double reward,actor_scale,edit_scale,cost_scale;
    __shared__ PolicyBoundedScalar bounded_reward,bounded_edit_scale,bounded_cost_scale;
    __shared__ PolicyCoherentScalar bounded_scale,bounded_actor_scale;
    __shared__ model_policy::BoundedValue bounded_reward_f32,bounded_critic_scale;
    if(threadIdx.x==0) {
        *status=0;
        const bool any_adjoint_numerical=
            b.numerical.parameter_errors || b.numerical.text_errors || b.numerical.baseline_errors ||
            b.numerical.parameter_domains || b.numerical.text_domains || b.numerical.baseline_domains ||
            b.numerical.recurrent_errors || b.numerical.score_errors || b.numerical.coefficient_errors ||
            b.numerical.parameter_cotangents || b.numerical.text_cotangents || b.numerical.baseline_cotangents;
        const bool all_adjoint_numerical=
            b.numerical.parameter_errors && b.numerical.text_errors && b.numerical.baseline_errors &&
            b.numerical.parameter_domains && b.numerical.text_domains && b.numerical.baseline_domains &&
            b.numerical.recurrent_errors && b.numerical.score_errors && b.numerical.coefficient_errors &&
            b.numerical.parameter_cotangents && b.numerical.text_cotangents && b.numerical.baseline_cotangents;
        if(track_adjoint_numerical ? !all_adjoint_numerical : any_adjoint_numerical)*status=1;
        if(!*status && (b.mode==4 || b.mode==5)) {
            const uint64_t address=descriptor.publication.native_work;
            if(!publication_pointer_span(address,sizeof(ActorRefreshWorkEntry),alignof(ActorRefreshWorkEntry)) ||
               !publication_pointer_span(b.objective,sizeof(SemanticTrainingObjectiveRecord),alignof(SemanticTrainingObjectiveRecord)) ||
               !publication_pointer_span(b.derived_origin,sizeof(PreparedActorRefreshDevice),alignof(PreparedActorRefreshDevice))) *status=1;
            else {
                const auto& entry=*reinterpret_cast<const ActorRefreshWorkEntry*>(address);
                const auto& proof=*reinterpret_cast<const PreparedActorRefreshDevice*>(b.derived_origin);
                const auto& objective=*reinterpret_cast<const SemanticTrainingObjectiveRecord*>(b.objective);
                uint64_t row_bytes=0;
                if(entry.proof!=b.derived_origin || entry.member_ordinal!=b.member_ordinal ||
                   proof.member_ordinal!=b.member_ordinal || proof.target_header!=b.target_header ||
                   proof.role!=uint64_t(b.mode==5) ||
                   b.origin_bank!=1 ||
                   (b.mode==4 ? !publication_pointer_span(b.critic_term,sizeof(float),alignof(float)) : b.critic_term!=0) ||
                   entry.states[1]!=descriptor.state || entry.readers[1]!=b.origin_lease ||
                   b.member_ordinal>=objective.row_count ||
                   !semantic_graph::checked_mul(objective.row_count,sizeof(SemanticTrainingRosterRow),&row_bytes) ||
                   !publication_pointer_span(b.roster_rows,row_bytes,alignof(SemanticTrainingRosterRow))) *status=1;
                else {
                    const auto& row=reinterpret_cast<const SemanticTrainingRosterRow*>(b.roster_rows)[b.member_ordinal];
                    if(row.ordinal!=b.member_ordinal || row.basis!=1 || row.origin.present!=1 ||
                       row.origin.transition!=1 || (b.mode!=5 && row.origin_candidate==UINT64_MAX-1))*status=1;
                    for(uint32_t word=0;word<sizeof(row.origin)/sizeof(uint64_t);++word) {
                        slot(2);
                        if(reinterpret_cast<const uint64_t*>(&row.origin)[word]!=
                           reinterpret_cast<const uint64_t*>(&proof.original_origin)[word])*status=1;
                    }
                    if(!*status) {
                        const uint64_t outcome=publication_actor_refresh_outcome(entry);
                        if(outcome==2)*status=1;
                        else if(outcome==1)*status=4;
                    }
                }
            }
        }
    }
    __syncthreads();
    if(*status==4) {
        // A genuine reached refusal has no actor derivative or critic term.
        // Clear the original output buffers without reading unexecuted inputs.
        for(uint64_t i=threadIdx.x;i<b.parameter_cells;i+=blockDim.x) {
            slot(5);
            gradients[i]=0.0f;parameter_cotangents[i]=model_policy::zero_cotangent();
            reinterpret_cast<model_policy::ErrorEnvelope*>(b.numerical.parameter_errors)[i]={0.0,0.0};
            auto* domains=reinterpret_cast<model_policy::DomainValue*>(b.numerical.parameter_domains);
            domains[i]=domains[b.parameter_cells+i]=model_policy::zero_cotangent().full;
        }
        for(uint64_t i=threadIdx.x;i<b.text_cells;i+=blockDim.x) {
            slot(5);
            text_gradients[i]=0.0f;text_cotangents[i]=model_policy::zero_cotangent();
            reinterpret_cast<model_policy::ErrorEnvelope*>(b.numerical.text_errors)[i]={0.0,0.0};
            auto* domains=reinterpret_cast<model_policy::DomainValue*>(b.numerical.text_domains);
            domains[i]=domains[b.text_cells+i]=model_policy::zero_cotangent().full;
        }
        for(uint32_t i=threadIdx.x;i<2*37*128;i+=blockDim.x) {
            slot(2);
            recurrent_gradients[i]=0.0f;recurrent_cotangents[i]=model_policy::zero_cotangent();
        }
        for(uint32_t i=threadIdx.x;i<COMPONENT_COUNT;i+=blockDim.x) {
            slot(7);
            coefficients[i]=0.0;baseline_gradients[i]=0.0f;
            baseline_cotangents[i]=model_policy::zero_cotangent();
            coefficient_cotangents[i]=model_policy::zero_cotangent();
            reinterpret_cast<model_policy::ErrorEnvelope*>(b.numerical.baseline_errors)[i]={0.0,0.0};
            auto* domains=reinterpret_cast<model_policy::DomainValue*>(b.numerical.baseline_domains);
            domains[i]=domains[COMPONENT_COUNT+i]=model_policy::zero_cotangent().full;
        }
        if(threadIdx.x==0 && b.critic_term) { slot();*reinterpret_cast<float*>(b.critic_term)=0.0f; }
        return;
    }
    if(*status)return;
    if(threadIdx.x==0) {
        backward_program_bank=TaskProgramBank{};
        if(descriptor.task || descriptor.task_words) {
            if(!descriptor.task || descriptor.task%alignof(uint64_t) ||
               !task_program_bank(reinterpret_cast<const uint64_t*>(descriptor.task),
                                  descriptor.task_words,&backward_program_bank))*status=1;
            else if(backward_program_bank.editable) {
                semantic_task_ground::Plane ground{};
                if(!semantic_task_ground::decode_plane(descriptor.task_ground,descriptor.task_ground_bytes,
                        backward_program_bank.task,&ground))*status=1;
                else {
                    backward_program_bank.image.reset(ground.images[3]);
                    backward_program_bank.selected_rule_count=uint32_t(ground.images[3].header[4]);
                }
            }
        }
        apply_selected=1;
        apply_actor=apply_edit=0;
        edit_lane=UINT32_MAX;
        actor_denominator=edit_denominator=0;
        reward=actor_scale=edit_scale=cost_scale=0.0;
        reward_f32=critic_scale=0.0f;
        bounded_reward=bounded_edit_scale=bounded_cost_scale=policy_exact_scalar(0.0);
        bounded_scale=bounded_actor_scale=policy_cotangent_seed(policy_exact_scalar(0.0),false);
        bounded_reward_f32=bounded_critic_scale={0.0f,{0.0,0.0},0.0};
        if(b.mode==0) {
            for(uint32_t i=0;i<COMPONENT_COUNT;++i) {
                slot();
                if(!isfinite(coefficients[i]))*status=1;
            }
        } else if(b.mode==4 || b.mode==5) {
            if(!b.selection || b.selection%alignof(SemanticTrainingViewSelection) ||
               !b.objective || b.objective%alignof(SemanticTrainingObjectiveRecord) ||
               !b.objective_groups || b.objective_groups%alignof(SemanticTrainingObjectiveGroupRecord) ||
               !b.objective_group_members || b.objective_group_members%alignof(uint64_t) ||
               !b.roster_rows || b.roster_rows%alignof(SemanticTrainingRosterRow)) {
                *status=1;
            } else {
                const auto& selection=*reinterpret_cast<const SemanticTrainingViewSelection*>(b.selection);
                const auto& objective=*reinterpret_cast<const SemanticTrainingObjectiveRecord*>(b.objective);
                const auto* groups=reinterpret_cast<const SemanticTrainingObjectiveGroupRecord*>(b.objective_groups);
                const auto* members=reinterpret_cast<const uint64_t*>(b.objective_group_members);
                const auto* roster=reinterpret_cast<const SemanticTrainingRosterRow*>(b.roster_rows);
                constexpr uint64_t committed_append_origin=UINT64_MAX-1;
                const bool committed_append=selection.origin_candidate==committed_append_origin;
                if(selection.status || selection.basis!=1 || selection.origin.present!=1 ||
                   (!committed_append && selection.origin.transition!=1) || selection.origin_candidate==UINT64_MAX ||
                   selection.ordinal>=selection.row_count ||
                   selection.row_count!=objective.row_count ||
                   selection.capacity!=objective.capacity || objective.group_count!=8 ||
                   !objective.group_member_count || !objective.cost_cap ||
                   !semantic_policy_identity_present(objective.identity,&work) ||
                   !semantic_policy_identity_present(objective.cost_unit,&work)) {
                    *status=1;
                }
                const double evaluator_min=__longlong_as_double((long long)objective.evaluator_min_bits);
                const double evaluator_max=__longlong_as_double((long long)objective.evaluator_max_bits);
                slot();
                if(!descriptor.task || objective.coefficient_bits[1]!=
                   backward_program_bank.task.autoregressive_coefficient_bits ||
                   backward_program_bank.task.clean_conditioning>1)*status=1;
                float objective_coefficients[9];
                for(uint32_t i=0;i<9;++i) {
                    slot();
                    objective_coefficients[i]=__uint_as_float(uint32_t(objective.coefficient_bits[i]));
                    if((objective.coefficient_bits[i]>>32) || !isfinite(objective_coefficients[i]) ||
                       (i==1 ? (objective.coefficient_bits[i]!=0 &&
                           objective.coefficient_bits[i]!=0x3f800000ULL) :
                           objective_coefficients[i]<=0.0f))*status=1;
                }
                const uint32_t fixed_coefficients[]={0,2,3,4,5,8};
                for(uint32_t i=0;i<6;++i) {
                    slot();
                    if(objective_coefficients[fixed_coefficients[i]]!=1.0f)*status=1;
                }
                if(!isfinite(evaluator_min) || !isfinite(evaluator_max) || evaluator_min>evaluator_max)*status=1;
                uint64_t actor_groups=0,edit_groups=0,matching_edit_rows=0;
                bool selected_member=false,group_member=false;
                for(uint64_t i=0;i<objective.group_count && !*status;++i) {
                    slot();
                    const auto group=groups[i];
                    if(!group.denominator || group.denominator!=group.member_count ||
                       group.member_offset>objective.group_member_count ||
                       group.member_count>objective.group_member_count-group.member_offset) {
                        *status=1;break;
                    }
                    if(group.kind==8) {
                        ++actor_groups;
                        actor_denominator=group.denominator;
                        for(uint64_t member=0;member<group.member_count;++member) {
                            slot();
                            const uint64_t ordinal=members[group.member_offset+member];
                            if(ordinal>=objective.row_count) {*status=1;break;}
                            if(roster[ordinal].origin_candidate==committed_append_origin) {*status=1;break;}
                            selected_member |= ordinal==selection.ordinal;
                            group_member |= b.mode==4 && ordinal==b.member_ordinal;
                        }
                    } else if(group.kind==4) {
                        ++edit_groups;
                        edit_denominator=group.denominator;
                        for(uint64_t member=0;member<group.member_count;++member) {
                            slot();
                            const uint64_t ordinal=members[group.member_offset+member];
                            if(ordinal>=objective.row_count) {*status=1;break;}
                            const auto& row=roster[ordinal];
                            if(row.origin_candidate==committed_append_origin) {
                                if(row.ordinal!=ordinal || row.basis!=1 || row.origin.present!=1)*status=1;
                                if(b.mode==5 && ordinal==b.member_ordinal)++matching_edit_rows;
                                continue;
                            }
                            if(row.ordinal!=ordinal || row.basis!=1 || row.origin.present!=1 ||
                               row.origin.transition!=1) {
                                *status=1;break;
                            }
                            if(b.mode==5 && ordinal==b.member_ordinal) {
                                ++matching_edit_rows;
                            }
                        }
                    }
                }
                if(actor_groups!=1 || edit_groups!=1 ||
                   (!selected_member && !committed_append) || (selected_member && committed_append) ||
                   (b.mode==4 && (!group_member || b.member_ordinal>=objective.row_count ||
                    !b.critic_term || b.critic_term%alignof(float) ||
                    !publication_pointer_span(b.critic_term,sizeof(float),alignof(float)))) ||
                   (b.mode==5 && (b.member_ordinal>=objective.row_count ||
                    matching_edit_rows!=1)) ||
                   matching_edit_rows>1)*status=1;
                const auto* origin_lease=reinterpret_cast<const PublicationLease*>(b.origin_lease);
                if(!origin_lease || b.origin_bank>1 ||
                   !publication_pointer_span(b.origin_lease,sizeof(PublicationLease),alignof(PublicationLease)) ||
                   origin_lease->abi!=1 || origin_lease->bank>1)
                    *status=1;
                const auto* state=reinterpret_cast<const State*>(descriptor.state);
                const bool owned=origin_lease && origin_lease->bank==b.origin_bank;
                apply_actor=owned && b.mode==4 && group_member;
                apply_edit=b.mode==5 && owned && matching_edit_rows==1;
                apply_selected=apply_actor || apply_edit;
                if(apply_selected && !*status) {
                    const auto* target=reinterpret_cast<const PublicationHeader*>(b.target_header);
                    const auto& origin=roster[b.member_ordinal].origin;
                    if(!publication_pointer_span(b.target_header,sizeof(PublicationHeader),alignof(PublicationHeader)) ||
                       target->abi!=1 || origin.present!=1)*status=1;
                }
                if((apply_actor || apply_edit) && (!state || state->status))*status=1;
                if((b.mode==4 || b.mode==5) && !*status) {
                    const auto* proof=reinterpret_cast<const PreparedActorRefreshDevice*>(b.derived_origin);
                    if(!owned || !state || state->status || (b.mode==4 ? !apply_actor : !apply_edit) ||
                       !publication_pointer_span(b.derived_origin,sizeof(PreparedActorRefreshDevice),alignof(PreparedActorRefreshDevice)) ||
                       proof->abi!=1 || proof->status || proof->member_ordinal!=b.member_ordinal ||
                       proof->target_header!=b.target_header || proof->target_bank>1 ||
                       proof->acquired_generation>UINT32_MAX || !proof->acquired_generation ||
                       proof->stream_serial>=(1ULL<<56) || proof->family_id>UINT8_MAX ||
                       proof->proposal>=UINT32_MAX || b.origin_bank!=1 ||
                       origin_lease->status || origin_lease->transition_kind!=1 ||
                       origin_lease->word!=3 || origin_lease->epoch!=1 ||
                       !publication_pointer_span(proof->child_control,sizeof(PublicationControl),alignof(PublicationControl))) {
                        *status=1;
                    } else {
                        const auto& row=roster[b.member_ordinal];
                        const auto& child=*reinterpret_cast<const PublicationControl*>(proof->child_control);
                        const auto& target=*reinterpret_cast<const PublicationHeader*>(b.target_header);
                        const auto* actual=reinterpret_cast<const uint64_t*>(&row.origin);
                        const auto* original=reinterpret_cast<const uint64_t*>(&proof->original_origin);
                        if(row.ordinal!=b.member_ordinal || row.basis!=1 || row.origin.present!=1 ||
                           row.origin.transition!=1 || (b.mode!=5 && row.origin_candidate==committed_append_origin) ||
                           child.abi!=1 || child.word!=(b.mode==5 ? 3 : 4) ||
                           !publication_pointer_span(child.banks[1],sizeof(PublicationBank),alignof(PublicationBank)) ||
                           !publication_identity_equal(child.instance,origin_lease->instance) ||
                           state->model_generation!=proof->acquired_generation ||
                           state->stream_serial!=proof->stream_serial || state->family_id!=proof->family_id ||
                           state->proposal!=proof->proposal || state->next_proposal!=proof->proposal+uint64_t(b.mode==4) ||
                           (b.mode==4 ? state->actor_eligible!=1 : (state->blocks!=0 || state->actor_eligible || state->action_batch.abi)) ||
                           target.model_generation!=proof->acquired_generation ||
                           !publication_identity_equal(proof->model_geometry_digest,target.model_geometry_digest)) *status=1;
                        if(!*status) {
                            const auto& fresh=*reinterpret_cast<const PublicationBank*>(child.banks[1]);
                            if(!publication_bank_matches(child,fresh,origin_lease->word) ||
                               fresh.header.model_generation!=proof->acquired_generation ||
                               !publication_identity_equal(fresh.header.model_geometry_digest,proof->model_geometry_digest)) *status=1;
                        }
                        for(uint32_t word=0;word<sizeof(row.origin)/sizeof(uint64_t);++word) {
                            slot(2);
                            if(actual[word]!=original[word])*status=1;
                        }
                        const auto& batch=state->action_batch;
                        if(b.mode==4 && (batch.abi!=ACTION_BATCH_ABI || batch.actor_eligible!=1 || batch.model_generation!=proof->acquired_generation ||
                           batch.stream_serial!=proof->stream_serial || batch.family_id!=proof->family_id ||
                           batch.proposal!=proof->proposal || batch.base_word!=3 || batch.next_word!=4 ||
                           batch.rng_base!=COMPONENT_COUNT*proof->proposal || batch.rng_span!=COMPONENT_COUNT ||
                           batch.rng_successor!=COMPONENT_COUNT*(proof->proposal+1))) *status=1;
                        if(b.mode==5) {
                            if(proof->demonstrated_lane<1 || proof->demonstrated_lane>2)*status=1;
                            for(uint32_t ordinal=0;ordinal<COMPONENT_COUNT;++ordinal) {
                                const uint32_t choice=receipts[ordinal].choice;slot();
                                const uint64_t original=proof->demonstrated_choices[ordinal];slot();
                                const uint64_t draw=receipts[ordinal].draw;slot();
                                if(choice!=original || draw)*status=1;
                                for(uint32_t word=0;word<4;++word) {
                                    const uint32_t counter=receipts[ordinal].counter[word];slot();
                                    const uint32_t random=receipts[ordinal].random_words[word];slot();
                                    if(counter || random)*status=1;
                                }
                                for(uint32_t word=0;word<2;++word) {
                                    const uint32_t key=receipts[ordinal].key[word];slot();
                                    if(key)*status=1;
                                }
                            }
                        }
                    }
                }
                if(apply_edit && !*status) {
                    const auto& proof=*reinterpret_cast<const PreparedActorRefreshDevice*>(b.derived_origin);
                    edit_lane=uint32_t(proof.demonstrated_lane-1);
                    bounded_edit_scale=policy_scalar_divide(policy_exact_scalar(double(objective_coefficients[3])),
                        policy_uint64_bound(edit_denominator));
                    edit_scale=bounded_edit_scale.value;
                    if(!isfinite(edit_scale))*status=1;
                }
                if(apply_actor && !*status) {
                    if(!state || state->status ||
                       !isfinite(state->importance_weight) || state->importance_weight<=0.0 ||
                       !selected_task_cost_matches(state,objective.cost_cap,backward_program_bank)) {
                        *status=1;
                    } else {
                        bounded_reward=policy_exact_scalar(state->task_evaluation.return_value);
                        bounded_reward_f32=policy_double_float_bound(state->task_evaluation.return_value);
                        reward=bounded_reward.value;
                        reward_f32=bounded_reward_f32.value;
                        if(reward<evaluator_min || reward>evaluator_max || !isfinite(reward))*status=1;
                        const auto denominator=policy_uint64_bound(actor_denominator);
                        const auto weight=policy_importance_bound(receipts,&work);
                        if(weight.value!=state->importance_weight)*status=1;
                        const auto cost=policy_scalar_divide(
                            policy_uint64_bound(state->task_evaluation.facts[state->task_evaluation.winner].c),
                            policy_uint64_bound(objective.cost_cap));
                        // The actor label starts at its ORIGINAL loss term,
                        // before any coefficient operation or edit/cost mix.
                        bounded_actor_scale=policy_cotangent_divide(policy_cotangent_multiply(
                            policy_cotangent_seed(policy_exact_scalar(double(objective_coefficients[6])),true),
                            weight),denominator);
                        bounded_cost_scale=policy_scalar_divide(policy_scalar_multiply(policy_scalar_multiply(
                            policy_exact_scalar(double(objective_coefficients[8])),weight),cost),denominator);
                        // Reverse the original outer coefficient and episode
                        // normalization before the square's analytic adjoint.
                        // Moving 2 across the RN32 division can change the result.
                        bounded_critic_scale=model_policy::bounded_multiply(policy_float_divide(
                            {objective_coefficients[7],{0.0,0.0},double(objective_coefficients[7])},
                            policy_uint64_float_bound(actor_denominator),denominator.ideal_minimum),
                            {2.0f,{0.0,0.0},2.0});
                        actor_scale=bounded_actor_scale.value;cost_scale=bounded_cost_scale.value;
                        critic_scale=bounded_critic_scale.value;
                        if(!isfinite(actor_scale) || !isfinite(cost_scale) || !isfinite(critic_scale))*status=1;
                    }
                }
            }
        } else {
            *status=1;
        }
        if(b.mode==4 && b.critic_term && b.critic_term%alignof(float)==0 && !*status) {
            float raw=0.0f;
            const auto* baseline=reinterpret_cast<const float*>(p.component_baselines);
            for(uint32_t i=0;i<COMPONENT_COUNT;++i) {
                slot();
                if(receipts[i].legal_count>1) {
                    slot();
                    const float difference=__fsub_rn(baseline[i],reward_f32);
                    raw=__fadd_rn(raw,__fmul_rn(difference,difference));
                }
            }
            // Keep the raw episode sum representable, then normalize it.
            // The frozen coefficient belongs after the ordered group sum.
            const float term=__fdiv_rn(raw,__ull2float_rn(actor_denominator));
            if(!isfinite(term))*status=3;
            else { slot();*reinterpret_cast<float*>(b.critic_term)=term; }
        }
    }
    __syncthreads();
    if(*status)return;
    for(uint64_t i=threadIdx.x;i<b.parameter_cells;i+=blockDim.x) {
        slot(track_adjoint_numerical ? 2 : 1);
        gradients[i]=0.0f;
        if(track_adjoint_numerical)parameter_cotangents[i]=model_policy::zero_cotangent();
    }
    for(uint64_t i=threadIdx.x;i<b.text_cells;i+=blockDim.x) {
        slot(track_adjoint_numerical ? 2 : 1);
        text_gradients[i]=0.0f;
        if(track_adjoint_numerical)text_cotangents[i]=model_policy::zero_cotangent();
    }
    for(uint32_t i=threadIdx.x;i<2*37*128;i+=blockDim.x) {
        slot(track_adjoint_numerical ? 2 : 1);
        recurrent_gradients[i]=0.0f;
        if(track_adjoint_numerical)recurrent_cotangents[i]=model_policy::zero_cotangent();
    }
    for(uint32_t i=threadIdx.x;i<COMPONENT_COUNT;i+=blockDim.x) {
        slot(track_adjoint_numerical ? 2 : 1);
        if(track_adjoint_numerical) {
            baseline_cotangents[i]=model_policy::zero_cotangent();
            coefficient_cotangents[i]=model_policy::zero_cotangent();
        }
        if(b.mode==0) {
            slot(track_adjoint_numerical ? 3 : 1);
            baseline_gradients[i]=0.0f;
            if(track_adjoint_numerical)
                coefficient_cotangents[i]=policy_cotangent_seed(policy_exact_scalar(coefficients[i]),false).envelope;
        } else {
            slot(3);
            const float baseline=baseline_gradients[i];
            coefficients[i]=0.0;
            baseline_gradients[i]=0.0f;
            if(apply_selected) {
                slot(2);
                auto coefficient=policy_cotangent_seed(policy_exact_scalar(0.0),false);
                if(apply_edit && i>=edit_lane*68+32 && i<edit_lane*68+68)
                    coefficient=policy_cotangent_seed(policy_scalar_negate(bounded_edit_scale),false);
                if(apply_actor) {
                    slot(2);
                    const auto bounded_baseline=model_policy::bound(baseline,original_baseline_envelopes,i);
                    const auto bounded_difference=model_policy::bounded_add(bounded_baseline,
                        model_policy::bounded_negate(bounded_reward_f32));
                    const float difference=bounded_difference.value;
                    const float raw_square=__fmul_rn(difference,difference);
                    // The actor reference fixes the original FP32 baseline
                    // snapshot exactly. Its live model envelope belongs to the
                    // critic difference above, not this detached coefficient.
                    const auto advantage=policy_scalar_add(bounded_reward,
                        policy_scalar_negate(policy_exact_scalar(double(baseline))));
                    coefficient=policy_cotangent_add(coefficient,policy_cotangent_add(policy_cotangent_negate(
                        policy_cotangent_multiply(bounded_actor_scale,advantage)),
                        policy_cotangent_seed(bounded_cost_scale,false)));
                    if(receipts[i].legal_count>1) {
                        slot(2);
                        const auto gradient=model_policy::cotangent_multiply(
                            policy_full_cotangent(bounded_critic_scale),bounded_difference);
                        baseline_gradients[i]=gradient.value;baseline_cotangents[i]=gradient.envelope;
                    }
                    if(!isfinite(baseline) || !isfinite(raw_square) ||
                       !isfinite(coefficient.value) || !policy_cotangent_finite(coefficient.envelope) ||
                       !isfinite(baseline_gradients[i]) || !policy_cotangent_finite(baseline_cotangents[i]))
                        atomicExch(reinterpret_cast<unsigned long long*>(status),3ULL);
                }
                coefficients[i]=coefficient.value;coefficient_cotangents[i]=coefficient.envelope;
            }
        }
    }
    __syncthreads();
    if(*status)return;
    for(uint32_t edit=0;edit<4 && (b.mode!=1 || apply_selected);++edit) {
        const uint32_t start=32+(edit/2)*68+(edit%2)*18;
        auto* viable=viability+edit*books[1];
        for(uint32_t target=threadIdx.x;target<books[1];target+=blockDim.x)
            viable[target]=target_completes(books,components,support,start,target,&work);
        __syncthreads();
    }
    // Lanes are serial here because R, positions and field parameters are shared.
    for(int ordinal=COMPONENT_COUNT-1;ordinal>=0 && (b.mode!=1 || apply_selected);--ordinal) {
        if(threadIdx.x==0)slot(2);
        const Component c=components[ordinal];
        const Receipt receipt=receipts[ordinal];
        const uint32_t lane=uint32_t(ordinal)/68;
        const uint32_t edit=lane*2+c.slot;
        const uint32_t* viable=viability+edit*books[1];
        const bool structural=c.kind==COMPONENT_KIND_EDIT;
        if(threadIdx.x==0 && structural && c.field==17) {
            if(backward_program_bank.editable &&
               !task_program_prefix(descriptor,&backward_program_bank,lane,c.slot,receipts,
                    reinterpret_cast<const State*>(descriptor.state),&work))*status=1;
            if(!*status)for(uint32_t opcode=0;opcode<SEMANTIC_OPCODE_CARDINALITY;++opcode)
                actions[edit][opcode]=action_completes(books,components,support,viable,
                    32+lane*68+c.slot*18,opcode,backward_program_bank,&work);
        }
        __syncthreads();if(*status)return;
        if(!structural && !text_selected(descriptor.text,c.field)) {
            if(threadIdx.x==0 && !text_null_receipt(receipt))*status=2;
            __syncthreads();if(*status)return;
            continue;
        }
        const uint32_t step=c.slot*18+c.field;
        const uint64_t text_index=structural ? 0 : text_row_index(descriptor.text,c.field);
        if(!structural && text_index>=text_row_count(descriptor.text)) {
            if(threadIdx.x==0)*status=2;__syncthreads();return;
        }
        const float* row=structural ? nullptr : reinterpret_cast<const float*>(descriptor.logits)+text_index*TEXT_CARDINALITY;
        float* score_gradients=structural ? reinterpret_cast<float*>(b.scores)
            : text_gradients+text_index*TEXT_CARDINALITY;
        auto* score_cotangents=!track_adjoint_numerical ? nullptr
            : structural ? reinterpret_cast<model_policy::CoherentCotangent*>(b.numerical.score_errors)
            : text_cotangents+text_index*TEXT_CARDINALITY;
        model_policy::FieldView field={};
        model_policy::FieldAdjoint field_gradients={};
        if(structural) {
            const auto f=p.fields[c.field];
            field={reinterpret_cast<const float*>(f.embeddings),reinterpret_cast<const float*>(f.biases),
                f.cardinality,f.null_category};
            field_gradients={f.embeddings ? gradients+(f.embeddings-p.z)/4 : nullptr,
                f.biases ? gradients+(f.biases-p.z)/4 : nullptr};
            if(threadIdx.x==0)for(uint32_t j=0;j<18;++j) {
                slot();
                choices[j]=j<c.field ? receipts[ordinal-c.field+j].choice : 0;
            }
            policy_readout_hidden(p,lane,c.slot,step,c.field,&work);
            __syncthreads();
            policy_readout_scores(p,c.field,&work);
            __syncthreads();
            row=reinterpret_cast<const float*>(p.scores);
        }
        if(threadIdx.x==0) {
            legal_count=0;active_count=0;selected_active=0;maximum=-INFINITY;
            bounded_scale=policy_cotangent_seed(policy_exact_scalar(0.0),false);
            for(uint32_t j=0;j<c.cardinality;++j) {
                slot();
                if((support[c.offset+j] ||
                    (semantic_graph::charge_native(&work,semantic_graph::NativeWorkEvent::Category,1),false)) &&
                    legal_category(c,j,books,components,support,
                    32+(edit/2)*68+(edit%2)*18,backward_program_bank,viable,choices,
                    actions[edit],&work)) {
                    slot();
                    if(!isfinite(row[j]))*status=2;
                    if(row[j]>maximum)maximum=row[j];
                    ++legal_count;
                }
            }
            if(legal_count!=receipt.legal_count || !receipt.active_count || receipt.active_count>legal_count
                || receipt.choice>=c.cardinality || !(slot(),support[c.offset+receipt.choice] ||
                    (semantic_graph::charge_native(&work,semantic_graph::NativeWorkEvent::Category,1),false))
                 || !legal_category(c,receipt.choice,books,components,support,
                    32+(edit/2)*68+(edit%2)*18,backward_program_bank,viable,choices,
                    actions[edit],&work))*status=2;
            if(!*status && legal_count>1 && receipt.active_count>1) {
                U192 floor=shifted(receipt.active_count,118);
                const int positive=compare(receipt.p,floor);
                if(positive<0)*status=2;
                if(positive>0) {
                    slot();
                    selected_active=1;
                    threshold=add(sub(receipt.p,floor),multiply(distance_scaled(maximum,row[receipt.choice]),receipt.active_count));
                    // Active membership stays exact U192. Round its numerator
                    // once before the FP64 cotangent arithmetic.
                    auto divisor=policy_u192_bound(receipt.p);
                    divisor.value=ldexp(divisor.value,-149);
                    divisor.error.ordinary=ldexp(divisor.error.ordinary,-149);
                    divisor.ideal_magnitude=ldexp(divisor.ideal_magnitude,-149);
                    divisor.ideal_minimum=ldexp(divisor.ideal_minimum,-149);
                    bounded_scale=policy_cotangent_divide(
                        {coefficients[ordinal],track_adjoint_numerical ? coefficient_cotangents[ordinal] : model_policy::zero_cotangent()},divisor);
                }
            }
        }
        __syncthreads();
        if(*status)return;
        for(uint32_t j=threadIdx.x;j<c.cardinality;j+=blockDim.x) {
            slot(2);
            bool active=selected_active && (slot(),support[c.offset+j] ||
                (semantic_graph::charge_native(&work,semantic_graph::NativeWorkEvent::Category,1),false))
                && legal_category(c,j,books,components,support,
                    32+(edit/2)*68+(edit%2)*18,backward_program_bank,viable,choices,
                    actions[edit],&work)
                && compare(multiply(distance_scaled(maximum,(slot(),row[j])),receipt.active_count),threshold)<0;
            if(active)atomicAdd(&active_count,1U);
            if(track_adjoint_numerical) {
                const auto contribution=active ? policy_cotangent_narrow(policy_cotangent_multiply(bounded_scale,
                    policy_exact_scalar(j==receipt.choice ? double(receipt.active_count-1) : -1.0)))
                    : model_policy::BoundedCotangent{0.0f,model_policy::zero_cotangent()};
                if(structural) {
                    score_gradients[j]=contribution.value;score_cotangents[j]=contribution.envelope;
                } else {
                    slot(2);
                    model_policy::store_cotangent(model_policy::cotangent_add(
                        model_policy::cotangent_bound(score_gradients[j],score_cotangents,j),contribution),
                        score_gradients,score_cotangents,j);
                }
            } else {
                const float contribution=active
                    ? __double2float_rn(__dmul_rn(bounded_scale.value,j==receipt.choice ? double(receipt.active_count-1) : -1.0))
                    : 0.0f;
                if(structural) {
                    score_gradients[j]=contribution;
                } else {
                    slot(2);
                    score_gradients[j]=model_policy::add(score_gradients[j],contribution);
                }
            }
        }
        __syncthreads();
        if(threadIdx.x==0 && selected_active && active_count!=receipt.active_count)*status=2;
        __syncthreads();
        if(*status)return;
        if(structural) {
            float* position_gradient=gradients+(p.positions-p.z)/4+c.field*128;
            const auto f=p.fields[c.field];
            if(track_adjoint_numerical) {
                auto* position_cotangent=parameter_cotangents+(p.positions-p.z)/4+c.field*128;
                const model_policy::FieldCotangentAdjoint field_cotangent_adjoint{
                    f.embeddings ? parameter_cotangents+(f.embeddings-p.z)/4 : nullptr,
                    f.biases ? parameter_cotangents+(f.biases-p.z)/4 : nullptr};
                const auto* forward_recurrent_errors=reinterpret_cast<const model_policy::PrimalEnvelope*>(p.numerical.recurrent_errors);
                const model_policy::AdvanceVjpErrors advance_errors{
                    forward_recurrent_errors+(lane*37+step)*128,policy_parameter_errors(p,p.recurrence),
                    forward_recurrent_errors+(lane*37+step+1)*128,policy_field_errors(p,f),
                    recurrent_cotangents+(lane*37+step+1)*128,recurrent_cotangents+(lane*37+step)*128,
                    parameter_cotangents+(p.recurrence-p.z)/4,position_cotangent,field_cotangent_adjoint,&scalar_work};
                model_policy::advance_vjp(reinterpret_cast<const float*>(p.recurrent)+(lane*37+step)*128,
                    reinterpret_cast<const float*>(p.recurrence),
                    reinterpret_cast<const float*>(p.recurrent)+(lane*37+step+1)*128,
                    field,receipt.choice,recurrent_gradients+(lane*37+step+1)*128,
                    recurrent_gradients+(lane*37+step)*128,gradients+(p.recurrence-p.z)/4,
                    position_gradient,field_gradients,threadIdx.x,blockDim.x,&advance_errors);
                __syncthreads();
                const model_policy::ReadoutVjpErrors readout_errors{
                    reinterpret_cast<const model_policy::PrimalEnvelope*>(p.numerical.hidden_errors),
                    policy_field_errors(p,f),score_cotangents,parameter_cotangents+(lane*2+c.slot)*128,
                    recurrent_cotangents+(lane*37+step)*128,position_cotangent,field_cotangent_adjoint,&scalar_work};
                model_policy::readout_vjp(reinterpret_cast<const float*>(p.hidden),field,score_gradients,
                    gradients+(lane*2+c.slot)*128,recurrent_gradients+(lane*37+step)*128,
                    position_gradient,field_gradients,threadIdx.x,blockDim.x,&readout_errors);
            } else {
                model_policy::AdvanceVjpErrors advance_errors{};
                advance_errors.work=&scalar_work;
                model_policy::advance_vjp(reinterpret_cast<const float*>(p.recurrent)+(lane*37+step)*128,
                    reinterpret_cast<const float*>(p.recurrence),
                    reinterpret_cast<const float*>(p.recurrent)+(lane*37+step+1)*128,
                    field,receipt.choice,recurrent_gradients+(lane*37+step+1)*128,
                    recurrent_gradients+(lane*37+step)*128,gradients+(p.recurrence-p.z)/4,
                    position_gradient,field_gradients,threadIdx.x,blockDim.x,&advance_errors);
                __syncthreads();
                model_policy::ReadoutVjpErrors readout_errors{};
                readout_errors.work=&scalar_work;
                model_policy::readout_vjp(reinterpret_cast<const float*>(p.hidden),field,score_gradients,
                    gradients+(lane*2+c.slot)*128,recurrent_gradients+(lane*37+step)*128,
                    position_gradient,field_gradients,threadIdx.x,blockDim.x,&readout_errors);
            }
            __syncthreads();
        }
    }
    for(uint32_t root=0;root<3;++root) {
        const auto* values=root==0 ? gradients : root==1 ? text_gradients : baseline_gradients;
        const uint64_t count=root==0 ? b.parameter_cells : root==1 ? b.text_cells : COMPONENT_COUNT;
        if(track_adjoint_numerical) {
            const auto* cotangents=root==0 ? parameter_cotangents : root==1 ? text_cotangents : baseline_cotangents;
            auto* domains=reinterpret_cast<model_policy::DomainValue*>(root==0 ? b.numerical.parameter_domains
                : root==1 ? b.numerical.text_domains : b.numerical.baseline_domains);
            auto* errors=reinterpret_cast<model_policy::ErrorEnvelope*>(root==0 ? b.numerical.parameter_errors
                : root==1 ? b.numerical.text_errors : b.numerical.baseline_errors);
            for(uint64_t i=threadIdx.x;i<count;i+=blockDim.x) {
                slot(5);
                const auto envelope=cotangents[i];
                if(!isfinite(values[i]) || !policy_cotangent_finite(envelope) ||
                   envelope.full.magnitude<fabs(double(values[i])))
                    atomicExch(reinterpret_cast<unsigned long long*>(status),3ULL);
                // Internal [N,2,4] is NOT the external [2,...,4] layout. Pack
                // explicitly and derive full E from this SAME coherent result.
                domains[i]=envelope.actor;
                domains[count+i]=envelope.full;
                errors[i]=envelope.full.error;
            }
        } else {
            for(uint64_t i=threadIdx.x;i<count;i+=blockDim.x) {
                slot();
                if(!isfinite(values[i]))
                    atomicExch(reinterpret_cast<unsigned long long*>(status),3ULL);
            }
        }
    }
}

extern "C" __global__ void semantic_transition_policy_backward(Descriptor descriptor) {
    if(!publication_pointer_span(descriptor.backward.work,sizeof(semantic_graph::NativeWorkTally),
            alignof(semantic_graph::NativeWorkTally))) {
        if(threadIdx.x==0)semantic_content_integrity_trap();
        return;
    }
    auto* retained_work=reinterpret_cast<semantic_graph::NativeWorkTally*>(descriptor.backward.work);
    if(threadIdx.x==0)*retained_work=semantic_graph::NativeWorkTally{};
    __syncthreads();
    semantic_graph::NativeWorkTally local_work{};
    model_policy::ScalarWorkTally scalar_work{};
    // The original snapshots and their reached bytes share this one launch
    // boundary. A refused derivative still retains the copies it executed;
    // a rejected launch cannot leave an independently submitted copy prefix.
    if(descriptor.backward.baseline_snapshot) {
        const auto* source=reinterpret_cast<const uint32_t*>(descriptor.backward.baseline_snapshot);
        auto* destination=reinterpret_cast<uint32_t*>(descriptor.backward.baselines);
        for(uint32_t i=threadIdx.x;i<COMPONENT_COUNT;i+=blockDim.x) {
            destination[i]=source[i];
            semantic_graph::charge_native(&local_work,semantic_graph::NativeWorkEvent::CanonicalByte,sizeof(uint32_t));
        }
    }
    if(descriptor.backward.score_cotangent_snapshot) {
        const auto* source=reinterpret_cast<const uint64_t*>(descriptor.backward.score_cotangent_snapshot);
        auto* destination=reinterpret_cast<uint64_t*>(descriptor.backward.cotangents);
        for(uint32_t i=threadIdx.x;i<COMPONENT_COUNT;i+=blockDim.x) {
            destination[i]=source[i];
            semantic_graph::charge_native(&local_work,semantic_graph::NativeWorkEvent::CanonicalByte,sizeof(uint64_t));
        }
    }
    __syncthreads();
    semantic_policy_backward(descriptor,local_work,scalar_work);
    __syncthreads();
    semantic_graph::charge_native(&local_work,semantic_graph::NativeWorkEvent::TableSlot,scalar_work.slots);
    if(scalar_work.overflow)local_work.overflow=1;
    const auto actual=native_work_reduce_parallel(local_work);
    if(threadIdx.x==0) {
        for(uint32_t event=0;event<9;++event)
            semantic_graph::charge_native(retained_work,
                static_cast<semantic_graph::NativeWorkEvent>(event),actual.events[event]);
        if(actual.overflow)retained_work->overflow=1;
    }
    __syncthreads();
    if(threadIdx.x==0)semantic_policy_backward_status_guard(descriptor.backward.status,descriptor.backward.mode);
}

extern "C" __global__ void semantic_group_critic_reduce(
    uint64_t terms_ptr,uint64_t total_ptr,uint64_t count,uint64_t objective_ptr,uint64_t work_ptr) {
    if(threadIdx.x || blockIdx.x)return;
    if(!publication_pointer_span(work_ptr,sizeof(semantic_graph::NativeWorkTally),
            alignof(semantic_graph::NativeWorkTally))) {
        semantic_content_integrity_trap();return;
    }
    auto* work=reinterpret_cast<semantic_graph::NativeWorkTally*>(work_ptr);
    *work=semantic_graph::NativeWorkTally{};
    if(!count || !terms_ptr || !total_ptr ||
       terms_ptr%alignof(float) || total_ptr%alignof(float) ||
       count>UINT64_MAX/sizeof(float) ||
       !publication_pointer_span(terms_ptr,count*sizeof(float),alignof(float)) ||
       !publication_pointer_span(total_ptr,sizeof(float),alignof(float)) ||
       !publication_pointer_span(objective_ptr,sizeof(SemanticTrainingObjectiveRecord),
           alignof(SemanticTrainingObjectiveRecord)))
        semantic_content_integrity_trap();
    const auto& objective=*reinterpret_cast<const SemanticTrainingObjectiveRecord*>(objective_ptr);
    semantic_graph::charge_native(work,semantic_graph::NativeWorkEvent::TableSlot,1);
    const float coefficient=__uint_as_float(uint32_t(objective.coefficient_bits[7]));
    if((semantic_graph::charge_native(work,semantic_graph::NativeWorkEvent::TableSlot,1),objective.evaluator_abi!=3) ||
       (semantic_graph::charge_native(work,semantic_graph::NativeWorkEvent::TableSlot,1),objective.group_count!=8) ||
       !semantic_policy_identity_present(objective.identity,work) ||
       (objective.coefficient_bits[7]>>32) || !isfinite(coefficient) || coefficient<=0.0f)
        semantic_content_integrity_trap();
    const auto* terms=reinterpret_cast<const float*>(terms_ptr);
    float total=0.0f;
    for(uint64_t ordinal=0;ordinal<count;++ordinal) {
        semantic_graph::charge_native(work,semantic_graph::NativeWorkEvent::TableSlot,1);
        if(!isfinite(terms[ordinal]))semantic_content_integrity_trap();
        total=__fadd_rn(total,terms[ordinal]);
    }
    total=__fmul_rn(coefficient,total);
    if(!isfinite(total))semantic_content_integrity_trap();
    semantic_graph::charge_native(work,semantic_graph::NativeWorkEvent::TableSlot,1);
    *reinterpret_cast<float*>(total_ptr)=total;
}

extern "C" __global__ void semantic_policy_uniform_domains(PolicyDescriptor p,PolicyUniformDescriptor u,
        uint64_t components_pointer,uint64_t support_pointer,uint64_t snapshot_bytes) {
    semantic_policy_uniform_domains_body<false>(p,u,components_pointer,support_pointer,snapshot_bytes,
        {policy_uniform::ReferenceKind::ProspectiveFamily,0,0,UINT32_MAX});
    if(u.group.kind) {
        auto group=u;
        for(uint32_t root=0;root<3;++root) {
            group.outputs[root]=u.group.outputs[root];group.roots[root]=u.group.roots[root];
        }
        group.status=u.group.status;
        semantic_policy_uniform_domains_body<true>(p,group,components_pointer,support_pointer,0,
            {u.group.kind==1 ? policy_uniform::ReferenceKind::CurrentActor
                            : policy_uniform::ReferenceKind::FixedDemonstration,
             u.group.actor_rows,u.group.edit_rows,uint32_t(u.group.demonstrated_lane)});
    }
    if(threadIdx.x==0 && u.transfer_target) {
        policy_uniform::merge_work(u.transfer_target,*reinterpret_cast<const semantic_graph::NativeWorkTally*>(u.work));
        reinterpret_cast<PolicyUniformDescriptor*>(p.numerical.uniform)->transferred=1;
    }
}

extern "C" __global__ void semantic_policy_uniform_domains_core(PolicyDescriptor p,PolicyUniformDescriptor u,
        uint64_t components_pointer,uint64_t support_pointer,uint64_t snapshot_bytes,uint32_t family) {
    if(blockIdx.x)return;
    if(family==0u) {
        semantic_policy_uniform_domains_body<false,true>(p,u,components_pointer,support_pointer,snapshot_bytes,
            {policy_uniform::ReferenceKind::ProspectiveFamily,0,0,UINT32_MAX});
        if(threadIdx.x==0 && u.transfer_target) {
            reinterpret_cast<PolicyUniformDescriptor*>(p.numerical.uniform)->transferred=1ULL;
        }
        return;
    }
    if(!u.group.kind)return;
    if(family==1u) {
        auto group=u;
        for(uint32_t root=0;root<3;++root) {
            group.outputs[root]=u.group.outputs[root];group.roots[root]=u.group.roots[root];
        }
        group.status=u.group.status;
        semantic_policy_uniform_domains_body<true,true>(p,group,components_pointer,support_pointer,0,
            {u.group.kind==1 ? policy_uniform::ReferenceKind::CurrentActor
                            : policy_uniform::ReferenceKind::FixedDemonstration,
             u.group.actor_rows,u.group.edit_rows,uint32_t(u.group.demonstrated_lane)});
        return;
    }
    if(family==2u && *reinterpret_cast<const uint64_t*>(u.group.status)) {
        const uint64_t cells[3]={p.numerical.parameter_cells,32ULL*TEXT_CARDINALITY,COMPONENT_COUNT};
        semantic_graph::NativeWorkTally work{};
        for(uint32_t root=0;root<3;++root) {
            if(root==1)continue;
            auto* output=reinterpret_cast<model_policy::DomainValue*>(u.group.outputs[root]);
            uint64_t inv_checked=0;
            for(uint64_t i=threadIdx.x;i<2*cells[root];i+=blockDim.x) {
                output[i]=model_policy::invalid_domain();++inv_checked;
            }
            if(inv_checked)policy_uniform::charge(work,inv_checked);
        }
        policy_uniform::merge_work(u.work,work);
        if(u.transfer_target)policy_uniform::merge_work(u.transfer_target,work);
    }
}

extern "C" __global__ void semantic_policy_uniform_domains_text(PolicyDescriptor p,PolicyUniformDescriptor u,
        uint64_t components_pointer,uint64_t support_pointer,uint32_t family) {
    if(family<=1u) {
        semantic_policy_uniform_domains_text_body(p,u,components_pointer,support_pointer,family);
        return;
    }
    if(family==2u && u.group.kind && *reinterpret_cast<const uint64_t*>(u.group.status)) {
        auto* output=reinterpret_cast<model_policy::DomainValue*>(u.group.outputs[1]);
        const uint64_t total=2ULL*32ULL*TEXT_CARDINALITY;
        const uint64_t tid=uint64_t(blockIdx.x)*blockDim.x+threadIdx.x;
        const uint64_t stride=uint64_t(gridDim.x)*blockDim.x;
        uint64_t local_cat=0;
        for(uint64_t i=tid;i<total;i+=stride) {
            output[i]=model_policy::invalid_domain();++local_cat;
        }
        __shared__ uint64_t s_cat[256];
        s_cat[threadIdx.x]=local_cat;
        __syncthreads();
        if(threadIdx.x==0) {
            uint64_t block_cat=0;
            for(uint32_t t=0;t<blockDim.x;++t)block_cat+=s_cat[t];
            if(block_cat) {
                semantic_graph::NativeWorkTally block_work{};
                policy_uniform::charge(block_work,block_cat);
                policy_uniform::merge_work(u.work,block_work);
                if(u.transfer_target)policy_uniform::merge_work(u.transfer_target,block_work);
            }
        }
    }
}

extern "C" __global__ void semantic_policy_uniform_admissible_text(PolicyDescriptor p) {
    if(!p.numerical.uniform || gridDim.x!=policy_uniform::kTextParallelBlocks) {
        semantic_content_integrity_trap();return;
    }
    auto& u_mut=*reinterpret_cast<PolicyUniformDescriptor*>(p.numerical.uniform);
    const auto& u=u_mut;
    const uint64_t tid=uint64_t(blockIdx.x)*blockDim.x+threadIdx.x;
    const uint64_t stride=uint64_t(gridDim.x)*blockDim.x;
    const uint64_t text_cells=32ULL*TEXT_CARDINALITY;
    for(uint32_t family=0;family<(u.group.kind ? 2u : 1u);++family) {
        if(family && *reinterpret_cast<const uint64_t*>(u.group.status))continue;
        const auto* labels=reinterpret_cast<const model_policy::CoherentCotangent*>(
            family ? u.group.roots[1] : u.roots[1]);
        const auto* output=reinterpret_cast<const model_policy::DomainValue*>(
            family ? u.group.outputs[1] : u.outputs[1]);
        for(uint64_t category=tid;category<TEXT_CARDINALITY;category+=stride) {
            const auto value=labels[category];
            const auto* actor_words=reinterpret_cast<const uint64_t*>(&value.actor);
            const auto* full_words=reinterpret_cast<const uint64_t*>(&value.full);
            for(uint64_t row=0;row<32ULL;++row) {
                const uint64_t idx=row*TEXT_CARDINALITY+category;
                const auto* out_actor=reinterpret_cast<const uint64_t*>(output+idx);
                const auto* out_full=reinterpret_cast<const uint64_t*>(output+text_cells+idx);
                for(uint32_t word=0;word<4;++word) {
                    if(out_actor[word]!=actor_words[word] || out_full[word]!=full_words[word]) {
                        semantic_content_integrity_trap();return;
                    }
                }
            }
        }
    }
    __syncthreads();
#ifdef __CUDA_ARCH__
    __threadfence();
#endif
    if(threadIdx.x==0) {
        atomicAdd(reinterpret_cast<unsigned long long*>(&u_mut.transferred),1ULL<<32);
    }
}
#endif
