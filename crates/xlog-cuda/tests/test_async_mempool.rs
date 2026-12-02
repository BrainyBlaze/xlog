use std::sync::Arc;

use xlog_cuda::device::{
    parse_mempool_release_threshold_bytes, DEFAULT_MEMPOOL_RELEASE_THRESHOLD_MB,
    ENV_DISABLE_ASYNC_MEMPOOL, ENV_MEMPOOL_RELEASE_THRESHOLD_MB,
};
use xlog_cuda::device_runtime::{
    Access, AllocTag, AsyncCudaResource, BlockId, DeviceMemoryResource, StreamId, StreamPool,
};
use xlog_cuda::CudaDevice;

#[test]
fn mempool_configuration_constants_and_threshold_parsing() {
    assert_eq!(ENV_DISABLE_ASYNC_MEMPOOL, "XLOG_DISABLE_ASYNC_MEMPOOL");
    assert_eq!(
        ENV_MEMPOOL_RELEASE_THRESHOLD_MB,
        "XLOG_CUDA_MEMPOOL_RELEASE_THRESHOLD_MB"
    );
    assert_eq!(DEFAULT_MEMPOOL_RELEASE_THRESHOLD_MB, 256);

    assert_eq!(parse_mempool_release_threshold_bytes("0"), Some(0));
    assert_eq!(
        parse_mempool_release_threshold_bytes("256"),
        Some(256 * 1024 * 1024)
    );
    assert_eq!(
        parse_mempool_release_threshold_bytes(" 512 "),
        Some(512 * 1024 * 1024)
    );
    assert_eq!(parse_mempool_release_threshold_bytes("max"), Some(u64::MAX));
    assert_eq!(
        parse_mempool_release_threshold_bytes("unlimited"),
        Some(u64::MAX)
    );
    assert_eq!(parse_mempool_release_threshold_bytes(""), None);
    assert_eq!(parse_mempool_release_threshold_bytes("-1"), None);
    assert_eq!(parse_mempool_release_threshold_bytes("abc"), None);
}

#[test]
fn async_mempool_alloc_free_roundtrip_and_trim() {
    let Ok(device) = CudaDevice::new(0) else {
        eprintln!("Skipping: no CUDA device");
        return;
    };
    let device = Arc::new(device);
    let pool = Arc::new(StreamPool::with_defaults(Arc::clone(&device)));
    let resource = AsyncCudaResource::new(Arc::clone(&device), 0, Arc::clone(&pool));
    let stream_a = pool.acquire().expect("acquire stream A");
    let stream_b = pool.acquire().expect("acquire stream B");

    for iter in 0..64usize {
        let stream = if iter % 2 == 0 { stream_a } else { stream_b };
        let block = resource
            .allocate(4096 * ((iter % 8) + 1), stream, AllocTag("mempool-test"))
            .expect("stream-ordered alloc");
        resource.deallocate(block).expect("deallocate");
        if iter % 8 == 7 {
            resource.reap_pending().expect("reap pending");
        }
    }
    resource.reap_pending().expect("final reap");
    assert_eq!(resource.bytes_outstanding(), 0);
    assert_eq!(resource.pending_free_bytes(), 0);
    device.trim_memory_pool(0).expect("trim pool");
    device.synchronize().expect("device sync");
}

#[test]
fn async_mempool_cross_stream_dependency_roundtrip() {
    let Ok(device) = CudaDevice::new(0) else {
        eprintln!("Skipping: no CUDA device");
        return;
    };
    let device = Arc::new(device);
    let pool = Arc::new(StreamPool::with_defaults(Arc::clone(&device)));
    let resource = AsyncCudaResource::new(Arc::clone(&device), 0, Arc::clone(&pool));
    let stream_a = pool.acquire().expect("acquire stream A");
    let stream_b = pool.acquire().expect("acquire stream B");

    let block = resource
        .allocate(8192, stream_a, AllocTag("cross-stream"))
        .expect("alloc on stream A");
    let block_id = BlockId::from_block(&block);
    assert_eq!(resource.pending_use_event_count(block.ptr), Some(0));

    resource
        .prepare_block_use(block_id, stream_b, Access::Write)
        .expect("prepare cross-stream write");
    resource
        .finish_block_use(block_id, stream_b, Access::Write)
        .expect("finish cross-stream write");
    assert_eq!(resource.pending_use_event_count(block.ptr), Some(1));

    resource
        .prepare_block_use(block_id, StreamId::DEFAULT, Access::Read)
        .expect("prepare default-stream read");
    resource
        .finish_block_use(block_id, StreamId::DEFAULT, Access::Read)
        .expect("finish default-stream read");
    assert_eq!(resource.pending_use_event_count(block.ptr), Some(2));

    resource.deallocate(block).expect("deallocate");
    resource.reap_pending().expect("stream-ordered reap");
    assert_eq!(resource.bytes_outstanding(), 0);
    device.synchronize().expect("device sync");
}
