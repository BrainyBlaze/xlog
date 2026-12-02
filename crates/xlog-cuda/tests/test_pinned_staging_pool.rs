use xlog_cuda::device::{
    ENV_DISABLE_PINNED_STAGING_POOL, PINNED_STAGING_MAX_SLABS, PINNED_STAGING_SLAB_BYTES,
};
use xlog_cuda::CudaDevice;

#[test]
fn pinned_staging_pool_constants_are_bounded() {
    assert_eq!(
        ENV_DISABLE_PINNED_STAGING_POOL,
        "XLOG_DISABLE_PINNED_STAGING_POOL"
    );
    assert_eq!(PINNED_STAGING_SLAB_BYTES, 64 * 1024);
    assert_eq!(PINNED_STAGING_MAX_SLABS, 8);
}

#[test]
fn pinned_staging_pool_reuses_slabs_across_small_transfers() {
    let Ok(device) = CudaDevice::new(0) else {
        eprintln!("Skipping: no CUDA device");
        return;
    };
    let inner = device.inner();

    for iter in 0..32u32 {
        let host_in = vec![iter, iter + 1, iter + 2, iter + 3];
        let dev = inner.htod_sync_copy(&host_in).expect("htod");
        let host_out = inner.dtoh_sync_copy(&dev).expect("dtoh");
        assert_eq!(host_out, host_in);
    }

    let (hits, misses, cached) = device.pinned_staging_pool_stats();
    assert!(
        hits >= 60,
        "expected small HtoD/DtoH transfers to reuse pooled slabs (hits={hits}, misses={misses})"
    );
    assert!(
        cached >= 1 && cached <= PINNED_STAGING_MAX_SLABS,
        "cached slab count {cached} must stay bounded"
    );
}
