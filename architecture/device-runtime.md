# Device Runtime

The provider-owned CUDA resource graph used to budget allocations, track cross-stream lifetimes, and defer frees safely.

<Note>
For contributors — how the device runtime works internally. It documents an
internal `xlog-cuda` component, not a feature you enable from the CLI.
</Note>

Every `CudaKernelProvider` owns a device runtime inside the `xlog-cuda` crate.
It sits between the code that runs CUDA kernels and the GPU's memory allocator.

It gives every provider four things: a stream-aware allocator (one that
knows which CUDA stream each allocation belongs to), a provider-owned device-memory
budget, block-use tracking, and deferred free/reap semantics for work that runs on
a non-default stream. A CUDA *stream* is an ordered queue of GPU operations;
"non-default" means work that runs on a stream other than the implicit default
one, so ordering between streams has to be tracked explicitly.

There is no alternate provider construction path with a separate allocator.
`CudaProviderBuilder` constructs and validates the complete ownership graph:
one device handle, one stream pool, one asynchronous resource stack, one runtime,
and one memory manager. Those exact shared handles are then used by ordinary,
recorded, solver, and resident execution.

`build()` registers the canonical device handle and loads CUDA modules **lazily**
on first kernel lookup (or via `ensure_modules_loaded` before CUDA stream/graph
capture, where module loading is forbidden by CUDA). Set
`XLOG_EAGER_CUDA_MODULES=1` (or `XLOG_WARMUP_PROFILE=1`) to preload all
non-semantic modules during `build()`. Checkpoint import and snapshot restoration
for native causal and grid world models call `build_tensor_executor()`, which
requests only `xlog_tensor` and `xlog_qwen4_moe` and initializes cuBLAS through
the same ownership graph. The restricted provider remains inside the tensor executor; if a full
provider is later requested on the same live device, the serialized loader adds
only the missing modules on demand and retains already loaded images and their
function owners. Every staged `.cubin` or `.portable.ptx` artifact is
FNV-1a hashed against the binary's canonical build manifest before loading so
stale staged files are skipped in favor of fresh embedded PTX. A module load
failure remains an error; it does not switch execution backends.

## Resource Stack

The core trait is `DeviceMemoryResource`. Implementations compose as decorators —
each layer wraps the one below it and adds one responsibility:

| Layer | Role |
| --- | --- |
| `GlobalDeviceBudget` | Enforces a configured byte limit and reports remaining budget. |
| `LoggingResource` | Emits allocation/deallocation telemetry when configured. |
| `AsyncCudaResource` | Allocates and frees through XLOG's per-device stream-ordered `CUmemoryPool` (`cuMemAllocFromPoolAsync` / `cuMemFreeAsync`, trimmed above `XLOG_CUDA_MEMPOOL_RELEASE_THRESHOLD_MB`, default `256` MiB), falling back transparently to direct `cuMemAlloc` / `cuMemFree` when a process backing observer, debug allocation poisoning, or `XLOG_DISABLE_ASYNC_MEMPOOL=1` is active; tracks live and pending bytes and records stream events. |
| `StreamPool` | Provides bounded reusable CUDA streams for recorded operations; `CudaKernelProvider` also caches dedicated resident-graph and WCOJ dispatch streams to avoid repeated stream creation overhead. |
| Pinned staging pool | Per-device pool of reusable page-locked host staging slabs (64 KiB small slabs and 2 MiB large slabs) backing synchronous HtoD/DtoH transfers (`dtoh_scalar_untracked`, `htod_sync_copy`), eliminating per-transfer `cuMemHostAlloc`/`cuMemFreeHost` overhead (disable with `XLOG_DISABLE_PINNED_STAGING_POOL=1`). |

`XlogDeviceRuntime` is provider-owned, not a process singleton. A process may
create more than one provider, and each provider has its own coherent runtime
graph. The builder rejects mismatched device or allocator components instead of
letting callers assemble them independently.

## Allocation Lifecycle

Each allocated block records:

- an allocation tag describing the caller;
- the stream that allocated it;
- a monotonic generation counter used to reject stale handles;
- the last writer event;
- outstanding read events;
- live and pending byte accounting.

The lifecycle enforces safe ordering across streams. Before a kernel uses a block
on another stream, `prepare_block_use` waits on the events needed for safe
ordering. After the kernel records a read or write, `finish_block_use` installs
the event that future users must respect. A free can be deferred until prior
stream work is complete; `reap_pending` then retires it.

The generation counter matters for correctness. If a pointer address is freed and
later reused for a new allocation, an old `DeviceBlock` handle will not silently
mutate the new allocation — its stale generation no longer matches. The companion
`BlockUseRegistry` partitions tracked byte ranges across 64 power-of-two
`SpanBucket` trees (`<= 64` KiB up to `u64::MAX`) with a fast single-bucket
root-block lookup path, caches `stream_execution_id` directly on `CudaStream`, and
initializes per-stream `StreamFrontierState` CUDA events lazily so high-frequency
single-stream kernel launches avoid redundant global overlap scans and event
allocations.

## Budget Behavior

`GlobalDeviceBudget` wraps an inner resource and refuses allocations that would
exceed the configured limit. It tracks three quantities separately:

- bytes reserved by live allocations;
- bytes pending a deferred free;
- bytes still available for new work.

The runtime uses this budget to make memory pressure explicit. A byte-addressed
allocation that cannot fit returns `ResourceExhausted`. A bounded row, slot,
candidate, or launch-element limit returns `CapacityExceeded` with its unit.
An optimized route may record a typed decline before the existing ordinary GPU
route runs; it never changes to host execution implicitly.

## Recorded Launches

"Recorded" kernel paths ask the runtime to preserve ordering across streams. Each
launch follows five steps:

1. Acquire or reuse a stream.
2. Prepare all input and output blocks for that stream.
3. Launch the kernel through the provider.
4. Record the block uses.
5. Reap pending frees once their stream work is complete.

This is the mechanism behind the runtime-backed WCOJ (worst-case-optimal join),
groupby, join, and solver paths — the execution routes that need reliable
non-default stream behavior.

## CUDA Version

XLOG supports NVIDIA CUDA Toolkit 12.x and 13.x. By default,
`crates/xlog-cuda/build.rs` compiles native cubins for `sm_80,sm_89,sm_90` (plus
`sm_100,sm_120` when `nvcc >= 12.8`) alongside portable PTX, and automatically gates
`--frandom-seed` on NVCC >= 13.0 so CUDA 12.x builds succeed without manual
flags. The workspace currently uses the `cudarc` crate's `cuda-12040` feature as
a driver API binding level. That binding level is not the same thing as the
toolkit requirement.

## Failure Modes

When the device runtime cannot proceed, it surfaces the problem as an explicit
resource error rather than failing silently. The cases are:

- allocation over budget;
- stale block use after free;
- invalid stream or generation state;
- CUDA allocation/free failure;
- inability to satisfy a launch dependency.

These are runtime diagnostics. A clean run of the device runtime does not prove
that a query result is correct or that an optimized route fired. To check those,
pair these diagnostics with route counters and validation gates.
