#include "semantic_hypergraph.cuh"

extern "C" __global__ void semantic_hypergraph_execute(uint64_t *arena,
                                    semantic_graph::LaunchDescriptor descriptor,
                                    uint64_t cold_work) {
    if (blockIdx.x == 0 && threadIdx.x == 0)
        semantic_graph::execute(arena, descriptor,
            reinterpret_cast<semantic_graph::NativeWorkTally *>(cold_work));
}
