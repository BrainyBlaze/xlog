#include "semantic_transition_device.cuh"

extern "C" __global__ void semantic_prepared_replay_parent(uint64_t control_ptr,
        uint64_t lease_ptr,uint64_t arena,ReplayCopyDescriptor copy,
        uint64_t measure_status0,uint64_t measure_status1,uint64_t native_work0,uint64_t native_work1) {
    const auto& control=*reinterpret_cast<const PublicationControl*>(control_ptr);
    const auto& lease=*reinterpret_cast<const PublicationLease*>(lease_ptr);
    if(lease.bank>1) { semantic_content_integrity_trap();return; }
    auto* work=threadIdx.x ? nullptr : reinterpret_cast<semantic_graph::NativeWorkTally*>(
        lease.bank ? native_work1 : native_work0);
    if(!threadIdx.x)semantic_graph::charge_native(work,semantic_graph::NativeWorkEvent::Command,1);
    __shared__ PublicationBank* bank;
    __shared__ uint64_t bytes;
    if(threadIdx.x==0) {
        bank=publication_acquired_bank(control,lease,work);
        if(!bank) { semantic_content_integrity_trap();return; }
        bytes=replay_copy_extent(control,*bank,copy,work);
    }
    __syncthreads();
    replay_copy_snapshot(control,*bank,copy,arena,threadIdx.x,blockDim.x,work);
    __syncthreads();
    if(threadIdx.x==0) {
        // This producer precedes both conditional branches on every replay.
        // A skipped bank remains unavailable instead of exposing stale output.
        const uint64_t status_pointers[2]={measure_status0,measure_status1};
        for(uint32_t bank_index=0;bank_index<2;++bank_index) {
            if(!status_pointers[bank_index])continue;
            auto* status=reinterpret_cast<uint64_t*>(status_pointers[bank_index]);
            for(uint64_t word=0;word<semantic_world::Measure::kHeaderWords;++word)
                status[word]=semantic_graph::written_word(0,work);
        }
        auto* actual=reinterpret_cast<uint64_t*>(copy.actual);
        actual[0]=bytes;actual[1]=bank->header.publication_word;actual[2]=1;
    }
}

// A cold operation on original native-owned allocations. Numerical expectations
// precede all candidate writes; full physical aliases are checked byte-for-byte.
extern "C" __global__ void semantic_learning_fold(LearningFoldAssignment assignment,
        uint64_t stage,uint64_t status_ptr) {
    auto& status=*reinterpret_cast<uint64_t*>(status_ptr);
    if(publication_load(status))return;
    const uint64_t thread=uint64_t(blockIdx.x)*blockDim.x+threadIdx.x;
    const bool serial=stage==2 && assignment.serial_scatter;
    if(serial && thread)return;
    const uint64_t stride=serial ? 1 : uint64_t(gridDim.x)*blockDim.x;
    for(uint64_t ordinal=serial ? 0 : thread;ordinal<assignment.count;ordinal+=stride) {
        const uint64_t offset=learning_fold_offset(assignment.layout,ordinal);
        const uint64_t width=assignment.layout.element_bytes;
        auto* expected=reinterpret_cast<uint8_t*>(assignment.expected+ordinal*width);
        if(stage<=1) {
            uint64_t bits=0;
            if(assignment.mode==2) {
                const float value=learning_fold_float(assignment.source,assignment.source_layout,ordinal);
                if(!isfinite(value)) { publication_compare_exchange(status,0,1);return; }
                bits=__float_as_uint(value);
            } else if(assignment.mode==3)bits=assignment.phase;
            else if(assignment.mode==4) {
                const uint64_t columns=assignment.layout.dimensions[1];
                const uint64_t rank=assignment.down_layout.dimensions[0];
                const uint64_t row=ordinal/columns,column=ordinal%columns;
                const float weight=learning_fold_float(assignment.original,assignment.layout,ordinal);
                float sum=__uint_as_float(0);
                if(!isfinite(weight)) { publication_compare_exchange(status,0,1);return; }
                for(uint64_t j=0;j<rank;++j) {
                    const float up=learning_fold_float(assignment.up,assignment.up_layout,row*rank+j);
                    const float down=learning_fold_float(assignment.down,assignment.down_layout,j*columns+column);
                    if(!isfinite(up) || !isfinite(down)) { publication_compare_exchange(status,0,1);return; }
                    const float product=__fmul_rn(up,down);
                    sum=__fadd_rn(sum,product);
                    if(!isfinite(product) || !isfinite(sum)) { publication_compare_exchange(status,0,1);return; }
                }
                const float delta=__fmul_rn(__uint_as_float(uint32_t(assignment.scale_bits)),sum);
                const float value=__fadd_rn(weight,delta);
                if(!isfinite(delta) || !isfinite(value)) { publication_compare_exchange(status,0,1);return; }
                const uint32_t fp32=__float_as_uint(value);
                bits=assignment.layout.scalar_type==5 ? uint64_t((fp32+0x7fff+((fp32>>16)&1))>>16) : fp32;
                if(assignment.layout.scalar_type==5 && (bits&0x7f80)==0x7f80) {
                    publication_compare_exchange(status,0,1);return;
                }
            } else if(assignment.mode==5) {
                const auto* source=reinterpret_cast<const uint8_t*>(assignment.source)+learning_fold_offset(assignment.source_layout,ordinal);
                if(!isfinite(learning_fold_float(assignment.source,assignment.source_layout,ordinal))) {
                    publication_compare_exchange(status,0,1);return;
                }
                for(uint64_t i=0;i<width;++i)bits|=uint64_t(source[i])<<(8*i);
            }
            for(uint64_t i=0;i<width;++i)expected[i]=uint8_t(bits>>(8*i));
        } else if(stage==2) {
            auto* scratch=reinterpret_cast<uint8_t*>(assignment.scratch)+offset;
            for(uint64_t i=0;i<width;++i)scratch[i]=expected[i];
        } else {
            const auto* original=reinterpret_cast<const uint8_t*>(assignment.original)+offset;
            const auto* scratch=reinterpret_cast<const uint8_t*>(assignment.scratch)+offset;
            for(uint64_t i=0;i<width;++i)if(scratch[i]!=(assignment.mode ? expected[i] : original[i])) {
                publication_compare_exchange(status,0,1);return;
            }
        }
    }
}
