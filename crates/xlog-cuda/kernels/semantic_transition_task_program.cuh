#pragma once

struct WorldOriginalRange { const uint64_t* words=nullptr;uint64_t bytes=0; };
struct InitialPublicationDirectory { const PublicationRange* ranges;uint64_t count; };

// A prepared step captures these exact original ranges before a later sole
// publication can recycle either bank. Feedback instead supplies its acquired
// publication lease explicitly. Initialization supplies the checked directory
// of its private bank before any reader can acquire it.
__device__ WorldOriginalRange task_world_original(const Descriptor& d,uint64_t role,
        semantic_world::Measure& world,const PublicationLease* acquired=nullptr,
        const InitialPublicationDirectory* initial=nullptr) {
    const auto& copy=d.replay.parent;
    if(!initial && !acquired && copy.count) {
        if(!copy.actual || !copy.bank || !copy.directory || !copy.rows ||
           world.read(reinterpret_cast<const uint64_t*>(copy.actual),2)!=1)return {};
        const auto& bank=*reinterpret_cast<const PublicationBank*>(copy.bank);
        if(!world.charge(2) || bank.header.range_count!=copy.directory_count ||
           bank.header.publication_word!=world.read(reinterpret_cast<const uint64_t*>(copy.actual),1))return {};
        const auto* ranges=reinterpret_cast<const PublicationRange*>(copy.directory);
        const auto* rows=reinterpret_cast<const ReplayCopyRow*>(copy.rows);
        for(uint64_t index=0;index<copy.directory_count;++index) {
            if(!world.charge())return {};
            const auto& range=ranges[index];
            if(range.role!=role || range.index)continue;
            for(uint64_t row=0;row<copy.count;++row) {
                if(!world.charge())return {};
                const auto& saved=rows[row];
                if(saved.model || saved.role!=role || saved.index)continue;
                if(!saved.destination || saved.destination%8 || range.offset_bytes%8 ||
                   range.length_bytes>saved.capacity || saved.destination>UINT64_MAX-saved.capacity)return {};
                return {reinterpret_cast<const uint64_t*>(saved.destination),range.length_bytes};
            }
            return {};
        }
        return {};
    }
    if(!d.publication.control)return {};
    const auto& control=*reinterpret_cast<const PublicationControl*>(d.publication.control);
    const PublicationRange* ranges=nullptr;
    uint64_t count=0;
    if(initial) {
        ranges=initial->ranges;
        count=initial->count;
    } else {
        if(!acquired && !d.publication.lease)return {};
        const auto& lease=acquired ? *acquired : *reinterpret_cast<const PublicationLease*>(d.publication.lease);
        const auto* bank=publication_acquired_bank(control,lease);
        if(!bank)return {};
        ranges=reinterpret_cast<const PublicationRange*>(control.directories[lease.bank]);
        count=bank->header.range_count;
    }
    if(!ranges || !world.charge())return {};
    for(uint64_t index=0;index<count;++index) {
        if(!world.charge())return {};
        const auto& range=ranges[index];
        if(range.role!=role || range.index)continue;
        if(range.offset_bytes%8)return {};
        return {reinterpret_cast<const uint64_t*>(publication_range_bytes(control,range)),range.length_bytes};
    }
    return {};
}

__device__ semantic_program::Result task_program_closure(const Descriptor& descriptor,
        const TaskProgramBank& bank,const semantic_task_ground::Plane& plane,uint32_t slot,
        semantic_program::DualSupport* support,semantic_program::Fact** output,
        semantic_world::Measure* world,ExecutionWork* work=nullptr,
        semantic_graph::NativeWorkTally* native_work=nullptr,const PublicationLease* acquired=nullptr,
        const InitialPublicationDirectory* initial=nullptr) {
    ProgramWorkspace workspace{};
    semantic_program::DualSupport entry{},block{};
    if(slot>2 || !support || !output || !world || !program_workspace(descriptor,bank,plane,&workspace) ||
       plane.snapshot[0]!=0x584c4f47534e4150ULL || plane.snapshot[22]!=1)
        return {semantic_program::Status::InvalidProgram,0,0,0};
    uint64_t charged=0;
    world->spent=&charged;world->fuel=PROGRAM_FUEL;
    const auto original=task_world_original(descriptor,SEMANTIC_WORLD_SOURCE_ROLE,*world,acquired,initial);
    const auto cells=task_world_original(descriptor,SEMANTIC_WORLD_STATE_ROLE,*world,acquired,initial);
    semantic_world::Source source{};semantic_world::Context context{};
    auto read=[&](const uint64_t* words,uint64_t index) { return world->read(words,index); };
    bool initialized=cells.words && cells.bytes>=16*8 &&
        semantic_world::decode_source(original.words,original.bytes,&source,read) &&
        world->read(cells.words,15)<source.context_count &&
        semantic_world::decode_context(source,uint32_t(world->read(cells.words,15)),&context,read) &&
        context.facts==bank.program.initial_count && context.rules==bank.program.rule_count &&
        world->bind(source,context,reinterpret_cast<uint64_t*>(descriptor.task_measure),descriptor.task_measure_words,
            workspace.fact_capacity,plane.images[slot].geometry.nodes,bank.task.queries,workspace.rule_capacity,
            bank.task.bindings+plane.inherited_capacity+bank.task.snapshot_count) &&
        world->bind_ledger(cells.words,cells.bytes) && world->initialize() &&
        program_support_plane(descriptor,bank,plane,slot,support,world) &&
        program_support_plane(descriptor,bank,plane,3,&entry,world) &&
        program_support_plane(descriptor,bank,plane,4,&block,world);
    semantic_program::Result result{semantic_program::Status::InvalidProgram,0,0,0};
    *output=workspace.output;
    if(initialized)result=semantic_program_image::execute(bank.program,plane.images[slot],
        workspace.input,workspace.rules,workspace.rule_capacity,workspace.entry,entry,
        workspace.block,block,workspace.output,*support,workspace.fact_capacity,PROGRAM_FUEL-charged,
        EntryObservations{bank.task,plane},
        bank.task.rule_control==semantic_task_ground::kFixedRuleActivation ? bank.task.library_rules : nullptr,
        bank.task.rule_control==semantic_task_ground::kFixedRuleActivation ? bank.task.library_count : 0);
    result.charged_pairs+=charged;
    if(!initialized)world->fail(semantic_world::MeasureStatus::InvalidSource);
    world->spent=nullptr;world->fuel=0;
    if(work) {
        semantic_graph::NativeWorkTally actual{};
        semantic_graph::charge_native(&actual,semantic_graph::NativeWorkEvent::TableSlot,result.charged_pairs);
        execution_work_merge_native(*work,actual);
    } else semantic_graph::charge_native(native_work,semantic_graph::NativeWorkEvent::TableSlot,result.charged_pairs);
    return result;
}

// A logical copy of every reached support retains original scope/provenance
// digests and insertion order; process-local handles are deliberately absent.
struct EntrySupportCollector {
    uint64_t* rows;
    uint64_t capacity,count=0;
    uint32_t statement=0;
    semantic_graph::NativeWorkTally* work=nullptr;
    __device__ bool operator()(uint64_t,const uint64_t* version,const uint64_t* support) {
        if(count>=capacity || support[10]==UINT32_MAX)return false;
        auto* row=rows+13*count++;
        row[0]=statement;row[1]=support[10];row[2]=support[11];
        row[3]=0;row[4]=0;row[5]=0;row[6]=0;row[7]=version[13];row[8]=support[5];
        semantic_graph::copy_identity(row+9,support+6,work);
        semantic_graph::charge_native(work,semantic_graph::NativeWorkEvent::CanonicalByte,13*8);
        return true;
    }
};

__device__ semantic_program::Status task_program_entry(const Descriptor& d,
        const semantic_task_ground::Task& task,const semantic_task_ground::Plane& plane,
        const semantic_graph::ResidentHandle& root,semantic_graph::NativeWorkTally* work) {
    using semantic_program::Status;
    if(!task.editable)return Status::Ok;
    semantic_graph::Layout layout{};
    if(!semantic_graph::build_layout(reinterpret_cast<uint64_t*>(d.arena[0]),d.arena[2],d.arena[3],
            d.arena[4],d.arena[5],d.arena[6],&layout))return Status::InvalidProgram;
    layout.work=work;
    semantic_graph::Receipt checked{};
    if(root.owner!=d.arena[1] || root.kind!=semantic_graph::kRootKind ||
       !semantic_graph::validate_root(layout,root.slot,root.generation,&checked))return Status::InvalidProgram;
    // Every canonical support has a typed projection in this declared fragment.
    // An unknown live statement is a real unsupported input, never omitted.
    const auto* heads=layout.root_heads+root.slot*layout.statement_capacity;
    for(uint64_t statement=0;statement<layout.statement_capacity;++statement) {
        semantic_graph::charge_native(work,semantic_graph::NativeWorkEvent::TableSlot,1);
        if(!heads[statement])continue;
        const auto* native=semantic_graph::statement_record(layout,statement);
        bool found=false;
        for(uint32_t index=0;index<task.snapshot_count;++index) {
            semantic_graph::charge_native(work,semantic_graph::NativeWorkEvent::TableSlot,1);
            if(semantic_graph::equal_identity(native+3,task.snapshot_rows+uint64_t(index)*9)) {found=true;break;}
        }
        if(!found)return Status::UnsupportedStatement;
    }
    auto* header=plane.snapshot;
    for(uint32_t word=0;word<32;++word)header[word]=semantic_graph::written_word(0,work);
    header[0]=semantic_graph::written_word(0x584c4f47534e4150ULL,work);
    header[1]=semantic_graph::written_word(1,work);
    const auto* native_root=semantic_graph::root_record(layout,root.slot);
    semantic_graph::copy_identity(header+5,native_root+6,work);
    header[9]=semantic_graph::written_word(plane.images[3].header[2],work);
    semantic_graph::copy_identity(header+10,plane.images[3].header+10,work);
    Segments observed{};
    const uint64_t shape[2]={task.bindings,plane.inherited_capacity};
    observed.data[0]=reinterpret_cast<const uint8_t*>(shape);observed.lengths[0]=sizeof(shape);
    observed.data[1]=reinterpret_cast<const uint8_t*>(plane.observations);
    observed.lengths[1]=uint64_t(task.bindings)*sizeof(semantic_task_ground::Observation);
    observed.data[2]=reinterpret_cast<const uint8_t*>(plane.inherited);
    observed.lengths[2]=uint64_t(plane.inherited_capacity)*sizeof(semantic_task_ground::InheritedObservation);
    observed.count=3;
    semantic_graph::sha256(observed,observed.lengths[0]+observed.lengths[1]+observed.lengths[2],header+14,work);
    publication_copy_bytes(reinterpret_cast<uint8_t*>(header+32),
        reinterpret_cast<const uint8_t*>(plane.observations),observed.lengths[1],work);
    publication_copy_bytes(reinterpret_cast<uint8_t*>(header+32)+observed.lengths[1],
        reinterpret_cast<const uint8_t*>(plane.inherited),observed.lengths[2],work);
    auto* query_rows=header+32+uint64_t(task.bindings)*18+uint64_t(plane.inherited_capacity)*22;
    auto* support_rows=query_rows+uint64_t(task.snapshot_count)*42;
    for(uint64_t word=0;word<uint64_t(plane.image_geometry.entry_supports)*13;++word)
        support_rows[word]=semantic_graph::written_word(0,work);
    if(plane.image_geometry.entry_supports!=layout.support_capacity)return Status::InvalidProgram;
    EntrySupportCollector collector{support_rows,plane.image_geometry.entry_supports};
    collector.work=work;
    for(uint32_t index=0;index<task.snapshot_count;++index) {
        const auto* row=task.snapshot_rows+uint64_t(index)*9;
        semantic_graph::DecodedStatement statement{};
        statement.record=uint32_t(row[4]);
        for(uint32_t word=0;word<8;++word)
            statement.identity_words[word]=uint32_t(row[word/2]>>(32*(word%2)));
        semantic_graph::Receipt actual{};
        semantic_call(d,semantic_graph::kResidentRootTruthAdmission,&root,nullptr,
            &actual,&statement,nullptr,nullptr,work);
        if(actual.words[0]!=semantic_graph::kOk || actual.words[2]>3 ||
           !semantic_graph::equal_identity(actual.words+16,header+5) ||
           !semantic_graph::equal_identity(actual.words+20,row))return Status::InvalidProgram;
        bool first=true;
        for(uint32_t prior=0;prior<index;++prior) {
            semantic_graph::charge_native(work,semantic_graph::NativeWorkEvent::TableSlot,1);
            if(semantic_graph::equal_identity(task.snapshot_rows+uint64_t(prior)*9,row)) {first=false;break;}
        }
        collector.statement=index;
        semantic_graph::Receipt chain{};
        if(first && actual.words[12] && !semantic_graph::visit_support_chain(layout,actual.words[7],actual.words[11]+1,
            false,collector,&chain))return Status::InvalidProgram;
        auto* destination=query_rows+uint64_t(index)*42;
        for(uint32_t word=0;word<42;++word)
            destination[word]=semantic_graph::written_word(
                publication_receipt_runtime_word(word) ? 0 : actual.words[word],work);
    }
    header[23]=semantic_graph::written_word(collector.count,work);
    Segments material{};material.count=3;
    material.data[0]=reinterpret_cast<const uint8_t*>(header);material.lengths[0]=18*8;
    material.data[1]=reinterpret_cast<const uint8_t*>(header+23);material.lengths[1]=8;
    material.data[2]=reinterpret_cast<const uint8_t*>(header+32);
    material.lengths[2]=observed.lengths[1]+observed.lengths[2]+uint64_t(task.snapshot_count)*42*8+
        uint64_t(plane.image_geometry.entry_supports)*13*8;
    semantic_graph::sha256(material,material.lengths[0]+material.lengths[1]+material.lengths[2],header+18,work);
    header[22]=semantic_graph::written_word(1,work);
    return work && work->overflow ? Status::FuelExhausted : Status::Ok;
}

__device__ semantic_program::Status task_program_rebase_entry(const Descriptor& d,
        const semantic_task_ground::Task& task,const semantic_task_ground::Plane& plane,
        const semantic_graph::ResidentHandle& root,semantic_graph::NativeWorkTally* work) {
    if(!task.editable)return semantic_program::Status::Ok;
    for(uint32_t slot=1;slot<4;++slot)
        publication_copy_bytes(reinterpret_cast<uint8_t*>(plane.images[slot].header),
            reinterpret_cast<const uint8_t*>(plane.images[0].header),plane.image_geometry.frame_bytes,work);
    return task_program_entry(d,task,plane,root,work);
}

__device__ TaskProgramQueryOutcome task_program_queries(const Descriptor& descriptor,const uint64_t* task,
        const TaskProgramBank& bank,uint32_t slot,State* state,const InitialPublicationDirectory* initial=nullptr) {
    if(!bank.editable || slot>2)return TaskProgramQueryOutcome::Failure;
    const auto& view=bank.task;
    semantic_task_ground::Plane plane{};
    if(!semantic_task_ground::decode_plane(descriptor.task_ground,descriptor.task_ground_bytes,view,&plane))
        return TaskProgramQueryOutcome::Failure;
    semantic_program::DualSupport support{};
    semantic_world::Measure world{};
    if(slot) {
        world.candidate_updates=state->semantic_receipts[1+(slot-1)*3].words;
        world.candidate_update_count=2;
    }
    semantic_program::Fact* output=nullptr;
    const auto closure=task_program_closure(descriptor,bank,plane,slot,
        &support,&output,&world,&state->execution_work,nullptr,nullptr,initial);
    semantic_graph::NativeWorkTally work{};
    if(state->execution_work.overflow)return TaskProgramQueryOutcome::Failure;
    if(closure.status!=semantic_program::Status::Ok) {
        if(closure.status==semantic_program::Status::ProtectedObservation)world.fail(semantic_world::MeasureStatus::ScopeRefused);
        else if(closure.status==semantic_program::Status::FactCapacity)world.fail(semantic_world::MeasureStatus::FactCapacity);
        else if(closure.status==semantic_program::Status::RuleCapacity)world.fail(semantic_world::MeasureStatus::RuleCapacity);
        else if(closure.status==semantic_program::Status::FuelExhausted)world.fail(semantic_world::MeasureStatus::FuelExhausted);
        else world.fail(semantic_world::MeasureStatus::InvalidProgram);
        world.record_failure(slot);
        if(slot && closure.status==semantic_program::Status::ProtectedObservation)
            return TaskProgramQueryOutcome::Scope;
        if(slot && (closure.status==semantic_program::Status::FactCapacity || closure.status==semantic_program::Status::RuleCapacity))
            return TaskProgramQueryOutcome::FactCapacity;
        if(slot && closure.status==semantic_program::Status::FuelExhausted)
            return TaskProgramQueryOutcome::FuelExhausted;
        return TaskProgramQueryOutcome::Failure;
    }
    uint64_t measure_charged=0;
    semantic_world::MeasureFuel measure_fuel(&world,&measure_charged,PROGRAM_FUEL-closure.charged_pairs);
    struct MeasureWork {
        ExecutionWork* execution;uint64_t* charged;semantic_graph::NativeWorkTally* measured;
        bool merged=false;
        __device__ void finish() {
            if(merged)return;
            semantic_graph::charge_native(measured,semantic_graph::NativeWorkEvent::TableSlot,*charged);
            execution_work_merge_native(*execution,*measured);merged=true;
        }
        __device__ ~MeasureWork() { finish(); }
    } measure_work{&state->execution_work,&measure_charged,&work};
    auto measure_failure=[&]() {
        world.record_failure(slot);
        return slot && world.status==semantic_world::MeasureStatus::FuelExhausted ?
            TaskProgramQueryOutcome::FuelExhausted : TaskProgramQueryOutcome::Failure;
    };
    if(!world.begin_results(slot))return measure_failure();
    work=semantic_graph::NativeWorkTally{};
    ProgramWorkspace workspace{};
    if(!program_workspace(descriptor,bank,plane,&workspace))return TaskProgramQueryOutcome::Failure;
    uint64_t inspected_supports=0;
    uint64_t added_supports=0;
    if(slot==0) {
        publication_copy_bytes(reinterpret_cast<uint8_t*>(workspace.baseline),
            reinterpret_cast<const uint8_t*>(output),uint64_t(closure.fact_count)*sizeof(semantic_program::Fact),&work);
    } else {
        semantic_program::DualSupport baseline{};
        if(!program_support_plane(descriptor,bank,plane,0,&baseline) ||
            plane.query(0,0).receipt[38]>workspace.fact_capacity)return TaskProgramQueryOutcome::Failure;
        const uint32_t baseline_count=uint32_t(plane.query(0,0).receipt[38]);
        for(uint32_t index=0;index<closure.fact_count;++index) {
            const uint32_t prior=semantic_program::find_fact(workspace.baseline,baseline_count,output[index],
                &inspected_supports,UINT64_MAX);
            const uint8_t before=prior==baseline_count ? 0 : baseline.truth[prior];
            const uint8_t delta=support.truth[index]&~before;
            added_supports+=uint64_t((delta&1)!=0)+uint64_t((delta&2)!=0);
        }
    }
    auto& facts=state->task_evaluation.facts[slot];
    facts.g=0;facts.p=0;
    bool hard=true;
    uint32_t forbidden=0;
    for(uint32_t query=0;query<view.queries;++query) {
        const auto query_fact=semantic_program::bank_fact(bank.program,query);
        const uint32_t fact_index=semantic_program::find_fact(output,closure.fact_count,query_fact,&inspected_supports,UINT64_MAX);
        const uint32_t pro=fact_index==closure.fact_count ? 0 : uint32_t(world.read(support.events,uint64_t(fact_index)*2));
        const uint32_t contra=fact_index==closure.fact_count ? 0 : uint32_t(world.read(support.events,uint64_t(fact_index)*2+1));
        // Materialization retains every possible support for joint evaluation.
        // Assignment consumers observe only the original authored assignment.
        const uint32_t query_kind=world.query_kind(query);
        const uint64_t truth=query_kind==0 ?
            uint64_t(world.assignment(pro))|(uint64_t(world.assignment(contra))<<1) :
            UINT64_MAX;
        for(uint32_t outcome=0;outcome<4;++outcome) {
            const uint32_t event=world.query_event(query,pro,contra,outcome);
            if(!world.charge())return measure_failure();world.query_roots[uint64_t(query)*4+outcome]=event;
            if(query_kind==1 && !(view.query(query)[6] & (uint64_t(1)<<outcome)))
                forbidden=world.unite(forbidden,event);
        }
        if(!world.charge())return measure_failure();
        world.attainment_roots[query]=view.coding ? 0 : world.support_outcome(pro,contra,uint32_t(view.query(query)[5]));
        if(world.status!=semantic_world::MeasureStatus::Ok)return measure_failure();
        auto& record=plane.query(slot,query);
        auto* receipt=reinterpret_cast<semantic_graph::Receipt*>(record.receipt);
        for(uint32_t word=0;word<42;++word)receipt->words[word]=0;
        receipt->words[0]=semantic_graph::kOk;
        receipt->words[1]=PROGRAM_FOREST_QUERY_TAG;
        receipt->words[2]=truth;
        receipt->words[3]=slot;
        receipt->words[4]=query;
        for(uint32_t word=0;word<4;++word) {
            receipt->words[5+word]=task[2+word];
            uint64_t binding=0;
            for(uint32_t byte=0;byte<8;++byte)
                binding|=uint64_t(state->binding_digest[word*8+byte])<<(8*byte);
            receipt->words[9+word]=binding;
        }
        const auto image=plane.images[slot];
        receipt->words[13]=image.header[3]-plane.images[3].header[3];
        semantic_graph::copy_identity(receipt->words+14,image.header+10,&work);
        semantic_graph::copy_identity(receipt->words+18,image.header+6,&work);
        receipt->words[22]=image.header[2];
        semantic_graph::copy_identity(receipt->words+23,plane.snapshot+18,&work);
        semantic_graph::copy_identity(receipt->words+27,plane.snapshot+5,&work);
        receipt->words[31]=fact_index==closure.fact_count || !support.leaf_refs || (query_kind==0 && !(truth&1)) ?
            0 : support.leaf_refs[uint64_t(fact_index)*2];
        receipt->words[32]=fact_index==closure.fact_count || !support.leaf_refs || (query_kind==0 && !(truth&2)) ?
            0 : support.leaf_refs[uint64_t(fact_index)*2+1];
        receipt->words[33]=view.query(query)[4];
        receipt->words[34]=query_fact.predicate;
        receipt->words[35]=query_fact.first;
        receipt->words[36]=query_fact.second;
        receipt->words[37]=closure.charged_pairs;
        receipt->words[38]=closure.fact_count;
        receipt->words[39]=closure.derived_count;
        receipt->words[40]=bank.program.rule_count+plane.images[slot].header[4];
        receipt->words[41]=added_supports;
        semantic_graph::charge_native(&work,semantic_graph::NativeWorkEvent::CanonicalByte,
            sizeof(semantic_graph::Receipt)+3*8);
        ++state->task_evaluation.query_count;
        if(query_kind==0)hard&=(view.query(query)[6] & (uint64_t(1)<<truth))!=0;
        record.kind=query_kind;
        record.truth=truth;
        record.attained=query_kind==1 ? UINT64_MAX : view.coding ? 0 : truth==view.query(query)[5];
    }
    if(view.coding)for(uint32_t rank=0;rank<view.queries;++rank) {
        const uint32_t query=uint32_t(view.attainment_order[rank]);
        auto& record=plane.query(slot,query);
        const auto query_fact=semantic_program::bank_fact(bank.program,query);
        uint32_t fact_index=0;
        for(;fact_index<closure.fact_count;++fact_index) {
            semantic_graph::charge_native(&work,semantic_graph::NativeWorkEvent::TableSlot,1);
            if(output[fact_index].predicate==query_fact.predicate &&
               output[fact_index].arity==query_fact.arity &&
               output[fact_index].first==query_fact.first &&
               (query_fact.arity==1 || output[fact_index].second==query_fact.second))break;
        }
        // The shared event below owns attainment for both query kinds. A
        // Measure observation has no point completion witness.
        uint64_t target=0;
        const uint32_t pro=fact_index==closure.fact_count ? 0 : uint32_t(world.read(support.events,uint64_t(fact_index)*2));
        const uint32_t contra=fact_index==closure.fact_count ? 0 : uint32_t(world.read(support.events,uint64_t(fact_index)*2+1));
        uint32_t event=view.target(query,&target) ? world.support_outcome(pro,contra,uint32_t(target)) : 0;
        const auto* requirements=view.requirements+view.requirement_offsets[query];
        for(uint64_t index=0;index<requirements[1];++index)
            event=world.intersection(event,uint32_t(world.read(world.attainment_roots,uint32_t(requirements[3+index]))));
        for(uint64_t index=0;index<requirements[2];++index) {
            const uint32_t binding=uint32_t(requirements[3+requirements[1]+index]);
            const auto& observation=plane.observations[binding];
            semantic_program::Fact observed{};view.observation_fact(binding,&observed);
            if((observation.present!=1 && observation.present!=2) || observation.truth!=1 ||
               fact_index==closure.fact_count || observed.predicate!=query_fact.predicate ||
               observed.arity!=query_fact.arity || observed.first!=query_fact.first ||
               observed.second!=query_fact.second)event=0;
            else event=world.intersection(event,uint32_t(world.read(support.lineage_events,
                uint64_t(fact_index)*2*world.lineage_events+uint64_t(binding)*2)));
        }
        if(!world.charge())return measure_failure();world.attainment_roots[query]=event;
        if(world.status!=semantic_world::MeasureStatus::Ok)return measure_failure();
        if(world.query_kind(query)==0) {
            record.attained=uint64_t(world.assignment(event));
            if(world.status!=semantic_world::MeasureStatus::Ok)return measure_failure();
        }
    }
    semantic_graph::charge_native(&work,semantic_graph::NativeWorkEvent::TableSlot,inspected_supports);
    if(slot) {
        auto& lane_work=state->work[slot-1];
        lane_work.added_supports=added_supports;
        for(uint32_t query=0;query<view.queries;++query)
            lane_work.defined_truth_changes+=plane.query(slot,query).kind==0 &&
                plane.query(slot,query).truth!=plane.query(0,query).truth;
    }
    task_cost(state,slot,view);
    uint32_t joint=view.coding && !view.goal_count ? 0 : world.has_measure ? world.condition : world.view_condition;
    for(uint32_t query=0;query<view.queries;++query) {
        uint32_t event=uint32_t(world.read(world.attainment_roots,query));
        const uint32_t kind=world.query_kind(query);
        if(kind==1)event=world.intersection(event,world.condition);
        if(!world.charge())return measure_failure();world.attainment_roots[query]=event;
        uint64_t target=0;
        if(view.coding && !view.target(query,&target))continue;
        joint=world.intersection(joint,kind==1 ? event : uint32_t(world.assignment(event)));
    }
    if(!world.finish_results(slot,joint,forbidden,__ull2double_rn(view.scoring[0]),
            __ull2double_rn(view.scoring[1]),
            __dmul_rn(__ull2double_rn(view.scoring[2]),__ull2double_rn(facts.c)),
            [&](uint32_t query,const double* masses,double attained) {
                auto& record=plane.query(slot,query);
                for(uint32_t outcome=0;outcome<4;++outcome)
                    record.masses_bits[outcome]=__double_as_longlong(masses[outcome]);
                record.attainment_bits=__double_as_longlong(attained);
                semantic_graph::charge_native(&work,semantic_graph::NativeWorkEvent::CanonicalByte,5*8);
            }))
        return measure_failure();
    if(!world.charge(3))return measure_failure();
    facts.g=__longlong_as_double(world.header[14+slot]);
    facts.p=__longlong_as_double(world.header[17+slot]);
    facts.v=__longlong_as_double(world.header[20+slot]);
    facts.complete=world.complete;
    facts.eligible=hard && world.hard;
    measure_work.finish();
    if(state->execution_work.overflow)return TaskProgramQueryOutcome::Failure;
    return TaskProgramQueryOutcome::Ok;
}

__device__ bool task_program_prefix(const Descriptor& d,TaskProgramBank* bank,
        uint32_t lane,uint32_t slot,const Receipt* receipts,const State* state,
        semantic_graph::NativeWorkTally* work) {
    if(!bank || !bank->editable || lane>1 || slot>1 || !receipts || !state)return false;
    semantic_task_ground::Plane plane{};
    if(!semantic_task_ground::decode_plane(d.task_ground,d.task_ground_bytes,bank->task,&plane))return false;
    bank->image.reset(plane.images[3]);
    uint64_t inspected=0;
    semantic_world::Measure original{};
    semantic_world::MeasureFuel original_fuel(&original,&inspected,PROGRAM_FUEL);
    const auto source=task_world_original(d,SEMANTIC_WORLD_SOURCE_ROLE,original);
    const auto cells=task_world_original(d,SEMANTIC_WORLD_STATE_ROLE,original);
    auto read=[&](const uint64_t* data,uint64_t index) { return original.read(data,index); };
    const bool bound=semantic_world::decode_source(source.words,source.bytes,&original.source,read) &&
        semantic_rule_cells::bind(original.source,cells.words,cells.bytes,&bank->cells,read);
    semantic_graph::charge_native(work,semantic_graph::NativeWorkEvent::TableSlot,inspected);
    if(!bound)return false;
    if(slot) {
        const uint32_t begin=32+lane*68;
        uint32_t choices[18]{};
        for(uint32_t field=0;field<18;++field) {
            semantic_graph::charge_native(work,semantic_graph::NativeWorkEvent::TableSlot,1);
            choices[field]=receipts[begin+field].choice;
        }
        const auto& prior=state->semantic_receipts[1+lane*3];
        if(choices[0]==1 && choices[1]>=2 && prior.words[0]==semantic_graph::kOk &&
           prior.words[1]==PROGRAM_IMAGE_EDIT_TAG && prior.words[40]==0) {
            semantic_program_image::DecodedEdit decoded{};
            const bool fixed=bank->task.rule_control==semantic_task_ground::kFixedRuleActivation;
            const bool valid=choices[1]==semantic_rule_cells::kReplaceWeight ?
                bank->task.rule_control==semantic_task_ground::kStructuralRules &&
                    semantic_program_image_action::decode_weight(reinterpret_cast<const uint64_t*>(d.codebooks),
                        choices,bank->image,bank->cells,&decoded,NativePrefixWork{work}) :
                semantic_program_image_action::decode(reinterpret_cast<const uint64_t*>(d.codebooks),choices,
                    bank->program,bank->image,semantic_opcode_active(choices[1]),semantic_opcode_null(choices[1]),
                    fixed,bank->task.library_rules,bank->task.library_actions,bank->task.library_count,
                    &decoded,NativePrefixWork{work});
            if(!valid)return false;
            bank->image.after(decoded);
        }
    }
    bank->selected_rule_count=uint32_t(bank->image.selected_rules());
    return true;
}

__device__ semantic_program::Status task_program_mutate(const Descriptor& d,const TaskProgramBank& bank,
        uint32_t lane,uint32_t edit_slot,const uint32_t choices[18],State* state,
        semantic_graph::Receipt* receipt,semantic_graph::NativeWorkTally* work) {
    using semantic_program::Status;
    semantic_task_ground::Plane plane{};ProgramWorkspace workspace{};
    if(lane>1 || edit_slot>1 || !receipt ||
       !semantic_task_ground::decode_plane(d.task_ground,d.task_ground_bytes,bank.task,&plane) ||
       !program_workspace(d,bank,plane,&workspace))return Status::InvalidProgram;
    auto frame=plane.images[lane+1];
    if(frame.header[2]!=bank.image.generation() || frame.header[3]!=bank.image.mutations())
        return Status::InvalidProgram;
    semantic_program_image::DecodedEdit decoded{};
    const bool fixed=bank.task.rule_control==semantic_task_ground::kFixedRuleActivation;
    const bool valid=choices[1]==semantic_rule_cells::kReplaceWeight ?
        bank.task.rule_control==semantic_task_ground::kStructuralRules &&
            semantic_program_image_action::decode_weight(reinterpret_cast<const uint64_t*>(d.codebooks),
                choices,bank.image,bank.cells,&decoded,NativePrefixWork{work}) :
        semantic_program_image_action::decode(reinterpret_cast<const uint64_t*>(d.codebooks),choices,
            bank.program,bank.image,semantic_opcode_active(choices[1]),semantic_opcode_null(choices[1]),
            fixed,bank.task.library_rules,bank.task.library_actions,bank.task.library_count,
            &decoded,NativePrefixWork{work});
    if(!valid)return Status::InvalidProgram;
    uint64_t parent[4];semantic_graph::copy_identity(parent,frame.header+10,work);
    const uint64_t row_index=frame.header[3];
    uint64_t before_mask=0,after_mask=0;
    Status status=Status::Ok;
    if(decoded.opcode==3 || decoded.opcode==4) {
        uint64_t previous[8];
        auto* target=frame.node(decoded.target);
        for(uint32_t word=0;word<8;++word) {
            previous[word]=target[word];target[word]=semantic_graph::written_word(0,work);
        }
        if(decoded.opcode==3) {
            target[0]=semantic_graph::written_word(1,work);target[1]=semantic_graph::written_word(decoded.guard,work);
            for(uint32_t edge=0;edge<4;++edge)target[2+edge]=semantic_graph::written_word(decoded.children[edge],work);
            uint64_t charged=0;
            status=semantic_program_image::acyclic(frame,workspace.colors,workspace.stack,workspace.cursors,
                &charged,PROGRAM_FUEL,[&]() {});
            semantic_graph::charge_native(work,semantic_graph::NativeWorkEvent::TableSlot,charged);
        } else {
            target[0]=semantic_graph::written_word(2,work);target[6]=semantic_graph::written_word(decoded.effect,work);
        }
        bool different=false;
        for(uint32_t word=0;word<8;++word)different|=target[word]!=previous[word];
        if(!different && status==Status::Ok)status=Status::InvalidProgram;
        if(status!=Status::Ok)for(uint32_t word=0;word<8;++word)
            target[word]=semantic_graph::written_word(previous[word],work);
    } else if(decoded.opcode==5) {
        if(frame.roots[decoded.target]==decoded.children[0])status=Status::InvalidProgram;
        else frame.roots[decoded.target]=semantic_graph::written_word(decoded.children[0],work);
    } else if(decoded.opcode==2) {
        if(fixed) {
            before_mask=frame.activity[decoded.block];after_mask=before_mask^(uint64_t(1)<<decoded.library_index);
            frame.activity[decoded.block]=semantic_graph::written_word(after_mask,work);
        } else {
            const uint64_t index=frame.header[4];
            if(index>=frame.geometry.mutations)status=Status::RuleCapacity;
            else {
                publication_copy_bytes(reinterpret_cast<uint8_t*>(&frame.rules[index]),
                    reinterpret_cast<const uint8_t*>(&decoded.rule),sizeof(decoded.rule),work);
                frame.rule_blocks[index]=decoded.block;
                semantic_graph::charge_native(work,semantic_graph::NativeWorkEvent::CanonicalByte,4);
                frame.header[4]=semantic_graph::written_word(index+1,work);
            }
        }
    } else if(decoded.opcode!=semantic_rule_cells::kReplaceWeight)status=Status::InvalidProgram;
    if(status==Status::Ok) {
        const uint64_t generation=frame.header[2]+1;
        frame.header[2]=semantic_graph::written_word(generation,work);
        frame.header[3]=semantic_graph::written_word(row_index+1,work);
        semantic_graph::copy_identity(frame.header+14,parent,work);
        semantic_graph::copy_identity(frame.header+18,parent,work);
        frame.header[30]=semantic_graph::written_word(state->proposal,work);
        frame.header[31]=semantic_graph::written_word(lane+1,work);
        const semantic_program_image::GenomeBytes bytes{frame};
        semantic_graph::sha256(bytes,bytes.size(),frame.header+10,work);
        auto* row=frame.history(uint32_t(row_index));
        for(uint32_t word=0;word<semantic_program_image::kLineageWords;++word)
            row[word]=semantic_graph::written_word(0,work);
        row[0]=semantic_graph::written_word(generation,work);
        row[1]=semantic_graph::written_word(state->proposal,work);
        row[2]=semantic_graph::written_word(edit_slot,work);
        row[3]=semantic_graph::written_word(decoded.opcode,work);
        for(uint32_t word=0;word<18;++word)row[4+word]=semantic_graph::written_word(choices[word],work);
        semantic_graph::copy_identity(row+22,parent,work);
        semantic_graph::copy_identity(row+26,frame.header+10,work);
        semantic_graph::copy_identity(row+30,parent,work);
        semantic_graph::copy_identity(row+34,frame.header+6,work);
        semantic_graph::sha256(reinterpret_cast<const uint8_t*>(row),38*8,row+43,work);
    }
    for(uint32_t word=0;word<42;++word)receipt->words[word]=semantic_graph::written_word(0,work);
    receipt->words[0]=status==Status::Ok ? semantic_graph::kOk : semantic_graph::kInvalidCommand;
    receipt->words[1]=PROGRAM_IMAGE_EDIT_TAG;receipt->words[2]=lane+1;receipt->words[3]=edit_slot;
    semantic_graph::copy_identity(receipt->words+4,bank.task.words+2,work);
    uint64_t binding[4]{};
    for(uint32_t word=0;word<4;++word)for(uint32_t byte=0;byte<8;++byte)
        binding[word]|=uint64_t(state->binding_digest[word*8+byte])<<(8*byte);
    semantic_graph::copy_identity(receipt->words+8,binding,work);
    receipt->words[12]=decoded.opcode;receipt->words[13]=frame.header[2];
    semantic_graph::copy_identity(receipt->words+14,parent,work);
    semantic_graph::copy_identity(receipt->words+18,frame.header+10,work);
    semantic_graph::copy_identity(receipt->words+22,frame.header+6,work);
    receipt->words[26]=status==Status::Ok ? row_index : UINT64_MAX;
    receipt->words[27]=frame.header[4];receipt->words[28]=frame.geometry.roots;
    receipt->words[29]=frame.geometry.nodes;receipt->words[30]=decoded.effect;
    receipt->words[31]=decoded.opcode==2 ? decoded.block : decoded.target;
    receipt->words[32]=decoded.guard;
    for(uint32_t edge=0;edge<4;++edge)receipt->words[33+edge]=decoded.children[edge];
    receipt->words[37]=decoded.library_index==UINT32_MAX ? 0 : uint64_t(decoded.library_index)+1;
    receipt->words[38]=before_mask;receipt->words[39]=after_mask;
    receipt->words[40]=uint64_t(status);receipt->words[41]=bank.task.rule_control;
    if(decoded.opcode==semantic_rule_cells::kReplaceWeight) {
        receipt->words[32]=decoded.cell.code;receipt->words[33]=decoded.coefficient;
        receipt->words[34]=decoded.cell.birth_low;receipt->words[35]=decoded.cell.birth_high;
        receipt->words[36]=decoded.cell.generation;receipt->words[37]=decoded.cell.context;
        receipt->words[38]=decoded.cell.ordinal;receipt->words[39]=bank.cells.generation;
    }
    semantic_graph::charge_native(work,semantic_graph::NativeWorkEvent::CanonicalByte,42*8);
    return status;
}
