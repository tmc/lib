// Package hostemu runs CUDA kernel source on the host CPU, for testing
// kernels where no GPU is available.
//
// The emulation is a C++20 header, cudahostemu.h, that defines the CUDA
// qualifiers, built-in variables, mask-aware warp collectives (including
// disjoint sub-warp masks), named CTA barriers (bar.sync id, count),
// cp.async, ldmatrix, mma.sync and wgmma (bf16, f16 and e4m3 forms, with
// K-major or MN-major layouts and no/32B/64B/128B swizzle descriptors),
// thread-block clusters, and a host-memory subset of the CUDA runtime. Each
// CUDA thread is a host thread started for its launch. On the fiber engine,
// which [Schedule].Fibers selects (EG_EMU_FIBERS), each thread is instead a
// fiber that shares its warp's host thread on arm64 and switches only where
// it synchronizes or waits; elsewhere it is a thread from a pool kept
// between launches. Shared memory, cp.async destinations and
// cudaMalloc memory start as 0xff bytes (NaN in every float format the
// header handles), so a kernel that reads memory it never wrote fails
// visibly; define EG_EMU_ZERO_SMEM to start shared memory zeroed. cp.async
// and, in kernels that issue wgmma.fence, wgmma are modeled at their latest
// legal timing, so a result read or an operand overwritten before the
// matching wait_group shows up on the host; EG_EMU_SYNC_WGMMA, as a macro
// or as an environment variable of the running program, turns the wgmma
// model off. Hopper mbarriers, cp.async.bulk and 2D TMA tile loads
// (with the 128-byte swizzle) are modeled adversarially: a copy's
// destination reads NaN until a thread waits on the phase that completes it,
// so a missing wait or a wait for the wrong phase parity shows up, and a
// satisfied wait returns only once no other thread of the block can run, so
// a producer that refills a stage before its consumers release it shows up
// too; EG_EMU_SYNC_MBAR, as a macro or environment variable, turns that
// model off. EG_EMU_LAG_LANE=L, as a macro, holds lane L of every warp at
// each parity wait until the rest of the block is blocked, so a lane that
// releases a stage before its warp's other lanes have waited on it shows
// up as a deadlock. The rest of the mbarrier instructions are there too
// (eg_emu_mbar_*: arrive with a count, arrive_drop, .noComplete,
// expect_tx, complete_tx, waits on an arrival's state, a bounded
// try_wait, pending_count and inval), as are the shared::cluster forms
// that reach another CTA's mbarrier and the multicast arrive and copies;
// a misuse the PTX ISA leaves undefined, such as a count out of range, a
// stale state or a use after inval, fails the run. sgl_mock.h adds the
// parts of SGLang's JIT headers and tvm-ffi that generated launcher
// structs use.
//
// [Run] compiles kernel source with a launch statement and named buffers,
// runs it, and returns each buffer's final bytes. [WriteHeaders] writes the
// headers for callers that drive the compiler themselves.
//
// [MMAM16N8K16A], [MMAM16N8K16B], [MMAM16N8C], [MMAM16N8K32A], [MMAM16N8K32B],
// [MMAM16N8K64NVFP4A], [MMAM16N8K64NVFP4B], [LDMatrixM8N8X4], [WGMMADesc], and
// [SwizzleOffset] report the PTX ISA register-fragment and shared-memory
// descriptor layouts that the header emulates.
//
// A wait that no thread of the launch can satisfy, such as an epoch ready
// counter whose producers have all exited or are themselves waiting, fails
// as soon as every thread is blocked. A wait that a running thread may still
// satisfy fails only after EG_EMU_WAIT_TIMEOUT_MS milliseconds (default
// 120000), a backstop, so a slow host does not fail a correct kernel.
//
// The emulation checks a kernel's arithmetic, indexing and synchronization
// on small inputs. It does not model timing, memory ordering beyond
// barriers, or the GPU's floating-point contraction choices.
//
// # Dynamic shared memory
//
// A kernel declares dynamic shared memory as it does for a device,
//
//	extern __shared__ float s[];
//
// and the launch gives its size in bytes: the third argument of
// eg_emu_launch(grid, block, bytes, kernel, args...), the position it has in
// kernel<<<grid, block, bytes>>> and the value that
// [github.com/tmc/lib/nvidia/x/cudalaunch.Launcher.SharedMem] takes. No
// host-only macro or fixed size is needed. [Run] rewrites the declaration
// with [RewriteExternShared], because C++ cannot spell it.
//
// Each block has its own region, filled with 0xff bytes (zeros under
// EG_EMU_ZERO_SMEM) when the block starts and 1024-byte aligned whatever
// alignment the declaration asks for. Every extern __shared__ array names
// the region's first byte, so two of them alias and a kernel divides the
// region by hand. Static __shared__ arrays are separate storage: the
// emulator does not place the dynamic region directly after them as a
// device does (16 bytes after the start of a 12-byte static array on the
// one device tried, an NVIDIA GB10, where the region was therefore not
// 1024-byte aligned), so a kernel that runs off the end of a static array
// into dynamic memory, or that depends on the region's address, behaves
// differently here. TestDynamicSharedOnDevice prints both layouts and runs
// one kernel with two sizes on a device and on the emulator; on a device
// not listed here the kernel's results are expected to match and the layout
// is unknown.
//
// The emulator cannot check an index, because the kernel reaches the region
// through ordinary pointers. Instead 1024 bytes of 0xff follow the region:
// a read past the end reads 0xff, and a write past the end fails the run
// when the block finishes, naming the byte and the launch's size. That
// holds for a launch of zero bytes too, where every access is past the end.
// A write more than 1024 bytes past the end is not detected. Launches made
// by [CheckHazards] and [RunWithTMEM] allocate at least 65536 bytes, so
// they detect only writes past that.
//
// # Modeled constructs
//
// The table lists what the emulator does with each CUDA construct. Modeled
// means the result is the one a device gives, for the cases the named tests
// cover. Approximated means the emulator runs something close and the note
// below says how it differs. Not modeled means the kernel compiles and runs
// with the host's behavior, which may differ from a device's without any
// report. Rejected means the compile or the run fails. A row with no test
// is marked untested: it describes the code, and nothing checks it.
//
//	construct                                      status        tested by
//	thread = host thread, blocks in sequence       modeled       TestWarpCollectives, TestBlockOrder
//	blocks of a grid at once (Schedule.Concurrent) modeled       TestConcurrentGridBarrier, TestDynamicSharedPerBlock
//	warp lanes as fibers (Schedule.Fibers)         modeled       TestFiberMatchesThreads, TestFiberEngine
//	atomic spin on a lane of one warp, fibers      rejected      TestFiberAtomicSpin
//	thread-block clusters                          modeled       TestCluster
//	__syncthreads                                  modeled       TestDynamicSharedTwoSizes, TestPartialWarpsAndEarlyExit
//	named barriers (bar.sync id, count)            modeled       TestNamedBarriers
//	barrier that cannot complete                   rejected      TestNamedBarriers, TestMBarrierErrors
//	data race between barriers                     not modeled   untested
//	shared-memory race report (CheckHazards)       approximated  TestHazardSharedRace, TestHazardHappensBefore
//	async copy race report (CheckHazards)          approximated  TestHazardAsyncCopies
//	schedule perturbation (Schedule.Points)        approximated  TestSchedulePointsReplay
//	timing                                         not modeled   untested
//	__shfl_sync, _up_, _down_, _xor_               modeled       TestWarpCollectives, TestSubWarpMaskShuffles
//	__ballot_sync, __any_sync, __all_sync          modeled       TestSubWarpMaskShuffles
//	__syncwarp                                     modeled       TestSubWarpMaskShuffles
//	lane outside its mask, conflicting masks       rejected      untested
//	__popc                                         modeled       TestHostLanguage
//	__clz, __ffs, __brev, __activemask, __match_*  rejected      TestUndeclaredIntrinsics
//	__shfl, __ballot, __any, __all (no _sync)      rejected      TestUndeclaredIntrinsics
//	atomicAdd, Min, Max, Exch, CAS, Or, And        modeled       TestAtomicReadModifyWrite, TestAtomicOrAnd
//	atomic ordering weaker than sequential         not modeled   TestAtomicsSequentiallyConsistent
//	atomicSub, atomicXor, atomicInc, atomicDec     rejected      TestUndeclaredIntrinsics
//	__threadfence, __threadfence_block             approximated  untested
//	__threadfence_system                           rejected      TestUndeclaredIntrinsics
//	unsynchronized access, volatile                not modeled   untested
//	static __shared__                              approximated  TestSharedMemoryStartsPoisoned, TestDynamicSharedWithStatic
//	static __shared__ with blocks at once          rejected      TestConcurrentRefusesStaticShared
//	CUDAHOSTEMU_SHARED (per-block, keyed)          modeled       TestCluster
//	extern __shared__ (dynamic), aliasing          modeled       TestDynamicSharedTwoSizes, TestDynamicSharedAliases
//	write past dynamic shared memory               rejected      TestDynamicSharedLaunchSize
//	other out-of-bounds access                     not modeled   untested
//	unwritten shared and cudaMalloc memory         approximated  TestSharedMemoryStartsPoisoned, TestRuntime
//	uninitialized locals                           not modeled   untested
//	device shared-memory size limits               not modeled   untested
//	device functions, templates, recursion         modeled       TestHostLanguage
//	unsigned wraparound                            modeled       TestHostLanguage
//	signed overflow, wide shifts, division by 0    not modeled   untested
//	float to integer conversion out of range       not modeled   untested
//	__fmul_rn, __fadd_rn, __fsqrt_rn, fmaf         modeled       TestHostLanguage
//	__fsub_rn, __fdiv_rn, __frcp_rn                modeled       untested
//	__float2int_rn                                 modeled       TestHostLanguage
//	FMA contraction of a*b+c, fast math            not modeled   untested
//	expf, sinf and other math functions            approximated  untested
//	__nv_bfloat16 and its conversions              modeled       TestHostLanguage, TestMMABF16
//	__half, half2 and their conversions            rejected      TestUndeclaredIntrinsics
//	E4M3 and F16 values in matrix instructions     modeled       TestE4M3MatchesMoe8ops
//	cp.async                                       modeled       TestCpAsyncLandsAtWait
//	ldmatrix, mma.sync                             modeled       TestMMABF16
//	wgmma                                          modeled       TestWGMMAAsync, TestWGMMAMissingWait
//	mbarrier, cp.async.bulk, 2D TMA                modeled       TestMBarrierRing, TestTensorMap2D
//	mbarrier arrive with a count, arrive_drop      modeled       TestMBarrierSingleThread, TestMBarrierArriveDrop
//	mbarrier expect_tx, complete_tx                modeled       TestMBarrierSingleThread, TestMBarrierMutations
//	mbarrier state wait, noComplete, pending_count modeled       TestMBarrierStateWait, TestMBarrierSingleThread
//	mbarrier try_wait time limit                   approximated  TestMBarrierTryWait
//	mbarrier inval, reinit, count ranges           rejected      TestMBarrierMisuse
//	mbarrier of another CTA (shared::cluster)      modeled       TestMBarrierRemoteArrive
//	multicast arrive, bulk copy and 2D TMA         modeled       TestMBarrierMulticast
//	mbarrier .relaxed, .release, .acquire, scope   approximated  TestHazardMBarrierOrdering, TestMBarrierSemForms
//	layout::v1 mbarrier, cp.async.mbarrier.arrive  not modeled   untested
//	cudaMalloc, cudaMemcpy, streams                approximated  TestRuntime
//	launch configuration                           approximated  TestRuntime, TestRunErrors
//
// Scheduling. Each CUDA thread is a host thread, so the threads of a block
// interleave as the host schedules them, and __syncthreads is a real
// barrier that every live thread of the block must reach. Blocks run one
// after another unless a [Schedule] or a cluster runs them together. A
// kernel with a data race between barriers therefore has one here too, but
// nothing explores interleavings: a racy kernel usually produces the same
// answer on every run, and the answer may be the one the author expected.
// [Schedule.Points] perturbs threads only at __syncthreads, spin waits and
// atomics (not atomicOr or atomicAnd).
//
// Races. [CheckHazards] orders shared-memory accesses by happens-before,
// with the same vector-clock rules as the deterministic scheduler's
// detector: each thread has a clock, and __syncthreads, cluster barriers,
// named barriers (their participants only), __syncwarp (the lanes of its
// mask) and mbarrier arrive/wait pairs join clocks. A satisfied mbarrier
// wait orders only the waiting thread after the phase's arrivals. Writes
// by cp.async and bulk copies belong to a copy agent: cp.async.wait_group
// orders it before its issuer only, and a bulk copy's agent is ordered
// before threads that observe the completion of the phase the copy
// completes. Two accesses to a byte, at least one a write, race unless the
// later thread's clock covers the earlier access, including two lanes of
// one warp. Under clang every shared memory access the kernel source
// makes is tracked, through raw pointers too; with another compiler, or
// [Launch.NoRawPointers], only the shared arrays the checker can rewrite.
// The copies it wraps are tracked either way, and so are the atomic
// functions' accesses to shared memory. An atomic is relaxed, ordering
// nothing. It races a plain access it is not ordered with, and an atomic
// that overlaps it at another address or size, but never an atomic of
// the same size at the same address. An atomicCAS that fails only reads.
// The checker wraps the atomic functions in macros, so a qualified call
// such as ::atomicAdd(...) does not compile, and a call that names its
// template argument, as in atomicAdd<float>(...), or goes through a
// pointer such as &atomicAdd<float>, is not checked. Global memory is
// not tracked. Tensor-core operand reads are only tracked through
// eg_emu_hazard_umma_read and eg_emu_hazard_umma_commit, which no header
// calls yet. A tcgen05.mma reads its shared-memory operands until the
// covering tcgen05.commit arrives. Even the issuer races with that read
// if it writes before observing the commit's phase complete.
// [HazardReport.Coverage] counts what was and says which mode ran.
//
// Fences. __threadfence_block and __threadfence are fence.sc.cta and
// fence.sc.gpu, checked as fence.acq_rel at those scopes. A fence before
// an atomic write synchronizes with a fence after an atomic read of the
// same location, of the same size, that observes that write or a
// read-modify-write after it, when both fences' scopes include both
// threads; the edges fence.sc adds by its total order alone are left
// out. The atomic location can be in global memory. A plain or copy write
// over part of it ends what a later read can observe; under
// [Launch.NoRawPointers] or another compiler than clang, a plain write to
// global memory is not seen, so a race-free plain reset of a global flag
// does not end it, and a later read can be ordered by a write it did not
// observe. Clocks are per cluster and clusters run one at a time, so a
// handoff between clusters cannot be checked: a kernel that waits on
// another cluster does not finish. A thread that spins on a volatile load
// is reported as racing even when PTX orders it, as the checker sees a
// plain read, which is not strong. A fence also promotes .relaxed
// mbarrier operations, as eg_emu_fence_acq_rel does.
// [HazardReport.Races] gives the races as [Race] values, for tools that
// gate on them.
//
// Ordering qualifiers. The plain mbarrier functions stand for the forms
// [MBarrierForms] lists: .release.cta arrives and .acquire.cta waits, the
// PTX defaults, except that the shared::cluster arrives to one peer CTA
// are .release.cluster; the multicast arrive is .release.cta and orders
// no other CTA's wait. The _sem forms (eg_emu_mbar_arrive_sem,
// eg_emu_mbar_wait_sem and others in mbarsem.h) take EG_EMU_RELAXED and
// EG_EMU_SCOPE_CLUSTER. Run ignores them, as a host thread sees every
// write after any wait; CheckHazards gives a .relaxed arrive or wait no
// edge unless eg_emu_fence_acq_rel promotes it, at the narrower of the
// fence's scope and its own, and an arrive from another CTA an edge only
// when both it and the wait are .cluster scope. ptxas emits the same SASS
// on sm_121a for .relaxed and .release CTA arrives, so a GPU run cannot
// show the difference. [Launch.PermissiveScopes] lets a .release.cluster
// arrive from another CTA synchronize with a .cta wait, as some cluster
// pipelines assume; the PTX memory model gives that pair no edge.
//
// Under [Schedule.Fibers] on arm64 the lanes of a warp are fibers on one
// host thread and switch only at warp and block synchronization, spin
// waits (eg_emu_spin_until), mbarrier waits and __nanosleep; __syncthreads
// is still a barrier for the whole block. Two lanes of one warp then never
// interleave between those points, so a data race within a warp always
// resolves the same way and is hidden; races between warps and between
// blocks remain host-thread races. Atomics do not switch fibers: a lane
// that spins on atomics alone, waiting for a lane of its own warp, fails
// after EG_EMU_WAIT_TIMEOUT_MS (put __nanosleep in the loop, or use a
// barrier or eg_emu_spin_until).
//
// Warps. The collectives exchange values through a per-warp buffer between
// two barrier phases and honor the mask, including disjoint sub-warp masks.
// Shuffle operands are at most 8 bytes. A shuffle from a lane outside the
// mask returns that lane's stale value; a device leaves it undefined.
//
// Atomics. Every atomic function takes one process-wide lock, so all
// atomic operations of a launch, on any address and in any block, happen in
// one total order: they are sequentially consistent, and more, since no two
// overlap at all. A device promises only that each operation is an
// indivisible read-modify-write. The emulator therefore cannot show a bug
// that needs a weaker ordering, such as two threads that each store a flag
// and then read the other's and both read the old value, and it cannot show
// a bug in code that mixes atomics with plain reads and writes of the same
// word, which run unlocked with the host's memory model and whatever the
// host compiler does to them at -O1. __threadfence and __threadfence_block
// are a host sequentially consistent fence, and the emulated threads are
// host threads on the host's memory model, so a write is never held back
// the way a device may hold it: a kernel that omits the fence between
// writing data and publishing a flag for it passes here.
//
// Mbarriers. The emulation follows the PTX ISA's .layout::v0 mbarrier: a
// phase completes when its pending arrivals and its tx-count both reach
// zero, the tx-count may go negative, and counts outside the ranges the ISA
// gives fail the run. An arrival returns a state that names the barrier's
// init and phase, so a wait with the state of another barrier, of an
// earlier init, or of a phase before the preceding one fails. A try_wait
// (eg_emu_mbar_try_wait) returns false at once the first time a thread
// tries an incomplete phase, as a device may when its time limit expires,
// and blocks on later tries; the emulation keeps no clock, and the time
// hint changes nothing. That is an approximation: a correct kernel that
// needs two false results in one phase, to poll two barriers in turn, say,
// is reported deadlocked. Initializing a barrier again fails unless it was
// invalidated or is unused. In a cluster, the shared::cluster forms
// (eg_emu_mbar_arrive_cluster, eg_emu_mbar_expect_tx and the like) reach
// another CTA's barrier through an address from eg_emu_map_shared_rank, and
// the other forms fail on one. Multicast takes the barrier, and the copy's
// destination, at the same CTA-relative offset in each CTA of the mask,
// which must be in per-block shared memory (dynamic or CUDAHOSTEMU_SHARED).
// A block of a cluster whose threads all wait on its mbarriers fails once
// no thread of the cluster can run, but while a peer waits in a cluster
// barrier it fails only after EG_EMU_WAIT_TIMEOUT_MS. There are no
// multicast forms of expect_tx, complete_tx, arrive.expect_tx or
// arrive_drop, and no .cta_group::2 copies; clc.h reroutes only the parity
// waits. The emulation does not model the .layout::v1 conditional phase and
// report, cp.async.mbarrier.arrive or check_layout, and it does not check
// that multicast is used only on the architectures that have it (ptxas 13.4
// rejects the multicast arrive for sm_121a). [MBarrierForms] lists the SASS
// that ptxas emits for each form. Every arrival behaves as .release and
// every wait as .acquire, at cluster scope, so a kernel that arrives
// .relaxed where it needs .release, or at .cta scope where a peer CTA
// reads, passes here.
//
// What an emulator run can expose: a lost update, a protocol that deadlocks
// or releases a barrier or wait early, a read of memory never written, a
// read of a copy or accumulator before its wait. What it cannot: any bug
// that needs release/acquire or weaker ordering to appear, a missing or
// misplaced fence, and a race on plain memory except by chance. A kernel
// that passes here is not thereby free of ordering or race bugs on a
// device; a green run is not an ordering proof.
//
// Shared memory. Static __shared__ arrays are function-local statics in one
// linker section that is refilled with 0xff before each block (each
// cluster) runs. They are one object per program, not per block, so a
// launch that runs blocks at once refuses a program that has any; use
// CUDAHOSTEMU_SHARED or dynamic shared memory there. Nothing limits shared
// memory to what a device offers. Shared memory, cudaMalloc memory and a
// cp.async destination hold 0xff bytes until written, where a device holds
// arbitrary bytes; an uninitialized local holds whatever the host's stack
// does.
//
// Arithmetic. Kernel code is C++20 compiled by the host compiler at -O1
// with no fast-math flag, so device functions, templates and recursion are
// the host's, and so is everything C++ leaves undefined: signed overflow,
// shifts by the width or more, integer division by zero and float
// conversions that overflow the integer give the host's result, not the
// device's. The host compiler decides whether a*b+c becomes a fused
// multiply-add, and nvcc decides separately, so results can differ in the
// last bit; the __f*_rn functions are never fused. Math functions are the
// host C library's and are not bit-identical to the device's. There is no
// __half type: the header converts F16 and E4M3 bit patterns only inside
// the matrix instructions.
//
// The runtime calls complete synchronously on host memory. A launch is
// checked for 1 to 1024 threads per block and a nonzero grid, and for
// nothing else a device checks.
//
// Timing is estimated separately, without running kernel source:
// [SimulateTimeline] schedules a [TimelineProgram], each warp's TMA,
// mbarrier, MMA and tensor-memory instructions, against a fixed latency
// table and reports tensor-core utilization, TMA overlap, consumer stalls
// and tensor-memory occupancy. [TimelineSummary.WritePerfettoJSON] writes
// the result as Chrome trace-event JSON for ui.perfetto.dev. The latencies
// are round figures, not measurements; the estimates rank schedules of one
// kernel and do not predict a device's run time.
//
// This package is outside the compatibility promise of
// github.com/tmc/lib/nvidia. Its API may change or be removed in patch releases.
package hostemu
