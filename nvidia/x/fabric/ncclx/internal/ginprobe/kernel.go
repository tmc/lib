package ginprobe

import (
	"errors"
	"fmt"
	"runtime"
	"strings"
	"time"
	"unsafe"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/nccl"
	"github.com/tmc/lib/nvidia/x/compile/nvrtc"
)

// KernelName is the entry point of [Source].
const KernelName = "ginprobe"

// Ops selects the GIN operations the source rank issues.
type Ops uint32

const (
	// OpPut issues ncclGinPut of the pattern with signal Signal0.
	OpPut Ops = 1 << iota
	// OpSignal issues a data-free ncclGinSignal on Signal0+1.
	OpSignal
	// OpFlush issues ncclGinFlush after the put and signal.
	OpFlush

	// OpsAll is every operation.
	OpsAll = OpPut | OpSignal | OpFlush
)

func (o Ops) String() string {
	if o == 0 {
		return "none"
	}
	var parts []string
	for _, p := range []struct {
		op   Ops
		name string
	}{{OpPut, "put"}, {OpSignal, "signal"}, {OpFlush, "flush"}} {
		if o&p.op != 0 {
			parts = append(parts, p.name)
			o &^= p.op
		}
	}
	if o != 0 {
		parts = append(parts, fmt.Sprintf("%#x", uint32(o)))
	}
	return strings.Join(parts, "+")
}

// Indices of the 64-bit metadata words each rank writes, and the words of
// [Source]'s matching GP_META_* macros.
const (
	MetaMagic      = 0  // MetaMagicValue
	MetaRank       = 1  // ncclDevComm_Rank
	MetaNRanks     = 2  // ncclDevComm_NRanks
	MetaLsaRank    = 3  // ncclTeamLsa(comm).rank
	MetaLsaSize    = 4  // ncclTeamLsa(comm).nRanks
	MetaStatus     = 5  // Status bits
	MetaPutBase    = 6  // signal Signal0 before the first barrier (destination)
	MetaPutGot     = 7  // signal Signal0 when the wait ended (destination)
	MetaSigBase    = 8  // signal Signal0+1 before the first barrier (destination)
	MetaSigGot     = 9  // signal Signal0+1 when the wait ended (destination)
	MetaBarrier1NS = 10 // first GIN barrier sync
	MetaPutNS      = 11 // ncclGinPut issue (source)
	MetaSignalNS   = 12 // ncclGinSignal issue (source)
	MetaFlushNS    = 13 // ncclGinFlush (source)
	MetaPutWaitNS  = 14 // first barrier exit to put signal observed (destination)
	MetaSigWaitNS  = 15 // put wait end to signal observed (destination)
	MetaBarrier2NS = 16 // second GIN barrier sync
	MetaBarSignal0 = 17 // ncclDevComm_WorldGinBarrier(comm).signal0
	MetaWords      = 18
)

// MetaMagicValue is the first metadata word of every rank that ran
// [Source]: "GINPROBE" read as a little-endian integer.
const MetaMagicValue = 0x45424f52504e4947

// Status bits in metadata word [MetaStatus].
const (
	StatusSource         = 1 << 0 // this rank was Args.Src
	StatusDest           = 1 << 1 // this rank was Args.Dst
	StatusPutIssued      = 1 << 2
	StatusSignalIssued   = 1 << 3
	StatusFlushed        = 1 << 4
	StatusPutSeen        = 1 << 5 // Signal0 rose before the deadline
	StatusPutTimeout     = 1 << 6 // Signal0 did not rise before the deadline
	StatusSigSeen        = 1 << 7
	StatusSigTimeout     = 1 << 8
	StatusWaitReturned   = 1 << 9 // ncclGinWaitSignal on Signal0 returned
	StatusBarrier1       = 1 << 10
	StatusBarrier2       = 1 << 11
	StatusWordsRead      = 1 << 12 // the destination copied its window region to OutWords
	StatusInvalidRole    = 1 << 13 // Src == Dst or either outside the world team
	statusKnownBitsLimit = 1 << 14
)

// MaxWords is the largest Args.Words: [Word] encodes the index in 16 bits.
const MaxWords = 1 << 16

// Word returns word i of the pattern the source rank puts for seed. Its
// top bit is always set, so no word of any pattern is zero, and words of
// two seeds differing in their low 15 bits differ.
func Word(seed uint32, i int) uint32 {
	return 0x80000000 | (seed&0x7fff)<<16 | uint32(i)&0xffff
}

// Source is the probe kernel. It includes nccldev.h and so is compiled
// with nccldev's toolchain.
//
// Every rank initializes GIN context 0 and a world GIN barrier session on
// barrier 0. The destination records signals Signal0 and Signal0+1 before
// the first barrier sync, so a put issued after it is the only thing that
// can raise them. After the sync the source issues the operations in ops.
// The destination's thread 0 polls each signal with ncclGinReadSignal
// until it rises or timeoutNs of %globaltimer pass; only if the put signal
// rose does the block call ncclGinWaitSignal, which has no timeout, so a
// missing signal ends the kernel rather than hanging it. The destination
// then copies its window region to outWords, whether or not the signal
// came. A second barrier sync ends the kernel on every rank.
const Source = `#include "nccldev.h"

#define GP_META_MAGIC 0
#define GP_META_RANK 1
#define GP_META_NRANKS 2
#define GP_META_LSA_RANK 3
#define GP_META_LSA_SIZE 4
#define GP_META_STATUS 5
#define GP_META_PUT_BASE 6
#define GP_META_PUT_GOT 7
#define GP_META_SIG_BASE 8
#define GP_META_SIG_GOT 9
#define GP_META_BAR1_NS 10
#define GP_META_PUT_NS 11
#define GP_META_SIGNAL_NS 12
#define GP_META_FLUSH_NS 13
#define GP_META_PUT_WAIT_NS 14
#define GP_META_SIG_WAIT_NS 15
#define GP_META_BAR2_NS 16
#define GP_META_BAR_SIGNAL0 17
#define GP_META_WORDS 18

#define GP_OP_PUT 1u
#define GP_OP_SIGNAL 2u
#define GP_OP_FLUSH 4u

#define GP_ST_SOURCE (1u << 0)
#define GP_ST_DEST (1u << 1)
#define GP_ST_PUT_ISSUED (1u << 2)
#define GP_ST_SIGNAL_ISSUED (1u << 3)
#define GP_ST_FLUSHED (1u << 4)
#define GP_ST_PUT_SEEN (1u << 5)
#define GP_ST_PUT_TIMEOUT (1u << 6)
#define GP_ST_SIG_SEEN (1u << 7)
#define GP_ST_SIG_TIMEOUT (1u << 8)
#define GP_ST_WAIT_RETURNED (1u << 9)
#define GP_ST_BARRIER1 (1u << 10)
#define GP_ST_BARRIER2 (1u << 11)
#define GP_ST_WORDS_READ (1u << 12)
#define GP_ST_INVALID_ROLE (1u << 13)

__device__ __forceinline__ unsigned long long gpNow() {
	unsigned long long t;
	asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
	return t;
}

__device__ __forceinline__ unsigned int gpWord(unsigned int seed, unsigned int i) {
	return 0x80000000u | ((seed & 0x7fffu) << 16) | (i & 0xffffu);
}

// gpPoll is called by thread 0. It reads signal sig until it exceeds base or
// timeoutNs passes, stores the last value read in *got, and reports
// whether the signal rose.
__device__ bool gpPoll(ncclGin_C* gin, unsigned int sig, unsigned long long base,
		unsigned long long timeoutNs, unsigned long long* got) {
	unsigned long long start = gpNow();
	for (;;) {
		unsigned long long v = ncclGinReadSignal(gin, sig, 64, cuda::memory_order_acquire);
		*got = v;
		if (v - base >= 1ull && v - base < (1ull << 63)) {
			return true;
		}
		if (gpNow() - start > timeoutNs) {
			return false;
		}
		__nanosleep(256);
	}
}

extern "C" __global__ void ginprobe(const ncclDevComm* comm, ncclWindow_t win,
		unsigned int sig0, unsigned int ops, int src, int dst,
		unsigned long long srcOff, unsigned long long dstOff, unsigned int nwords,
		unsigned int seed, unsigned long long timeoutNs,
		unsigned int* outWords, unsigned long long* meta) {
	__shared__ unsigned int status;
	__shared__ unsigned long long putBase, putGot, sigBase, sigGot;
	__shared__ unsigned long long tBar1, tPut, tSignal, tFlush, tPutWait, tSigWait, tBar2;

	ncclCoopAny coop;
	ncclCoopAnyInitCta(&coop);
	alignas(ncclGin_C) char gbuf[sizeof(ncclGin_C)];
	ncclGin_C* gin = reinterpret_cast<ncclGin_C*>(gbuf);
	ncclGin_C_init(gin, 0x3c, *comm, 0);

	int rank = ncclDevComm_Rank(comm);
	ncclTeam world = ncclTeamWorld(*comm);
	ncclTeam lsa = ncclTeamLsa(*comm);
	bool valid = src != dst && src >= 0 && dst >= 0 && src < world.nRanks && dst < world.nRanks;
	bool isSrc = valid && rank == src;
	bool isDst = valid && rank == dst;

	if (threadIdx.x == 0) {
		status = (isSrc ? GP_ST_SOURCE : 0u) | (isDst ? GP_ST_DEST : 0u) | (valid ? 0u : GP_ST_INVALID_ROLE);
		putBase = putGot = sigBase = sigGot = 0;
		tBar1 = tPut = tSignal = tFlush = tPutWait = tSigWait = tBar2 = 0;
		if (isDst) {
			putBase = ncclGinReadSignal(gin, sig0, 64, cuda::memory_order_acquire);
			sigBase = ncclGinReadSignal(gin, sig0 + 1, 64, cuda::memory_order_acquire);
		}
	}
	if (isSrc) {
		unsigned int* s = (unsigned int*)ncclGetLocalPointer(win, srcOff);
		for (unsigned int i = threadIdx.x; i < nwords; i += blockDim.x) {
			s[i] = gpWord(seed, i);
		}
	}
	__syncthreads();

	alignas(ncclGinBarrierSession_C) char bbuf[sizeof(ncclGinBarrierSession_C)];
	ncclGinBarrierSession_C* bar = reinterpret_cast<ncclGinBarrierSession_C*>(bbuf);
	ncclGinBarrierSessionInitAllContexts(bar, coop, *comm, world, ncclDevComm_WorldGinBarrier(comm), 0);
	unsigned long long t0 = gpNow();
	ncclGinBarrierSessionSync(bar, coop, cuda::memory_order_acq_rel);
	unsigned long long t1 = gpNow();
	if (threadIdx.x == 0) {
		tBar1 = t1 - t0;
		status |= GP_ST_BARRIER1;
	}
	__syncthreads();

	if (isSrc && valid) {
		unsigned long long a = gpNow();
		if (ops & GP_OP_PUT) {
			ncclGinPut(gin, world, dst, win, dstOff, win, srcOff, 4ull * nwords,
				true, sig0, ncclGinSignalInc, 1, false, 0, coop, false, nullptr,
				cuda::thread_scope_thread, cuda::thread_scope_system);
		}
		unsigned long long b = gpNow();
		if (ops & GP_OP_SIGNAL) {
			ncclGinSignal(gin, world, dst, true, sig0 + 1, ncclGinSignalInc, 1, coop, false, nullptr,
				cuda::thread_scope_thread, cuda::thread_scope_system);
		}
		unsigned long long c = gpNow();
		if (ops & GP_OP_FLUSH) {
			ncclGinFlush(gin, coop, cuda::memory_order_acq_rel);
		}
		unsigned long long d = gpNow();
		if (threadIdx.x == 0) {
			tPut = b - a;
			tSignal = c - b;
			tFlush = d - c;
			status |= ((ops & GP_OP_PUT) ? GP_ST_PUT_ISSUED : 0u) |
				((ops & GP_OP_SIGNAL) ? GP_ST_SIGNAL_ISSUED : 0u) |
				((ops & GP_OP_FLUSH) ? GP_ST_FLUSHED : 0u);
		}
		__syncthreads();
	}

	if (isDst) {
		if (threadIdx.x == 0) {
			unsigned long long got;
			bool seen = gpPoll(gin, sig0, putBase, timeoutNs, &got);
			putGot = got;
			tPutWait = gpNow() - t1;
			status |= seen ? GP_ST_PUT_SEEN : GP_ST_PUT_TIMEOUT;
		}
		__syncthreads();
		if (status & GP_ST_PUT_SEEN) {
			ncclGinWaitSignal(gin, coop, sig0, putBase + 1, 64, cuda::memory_order_acquire);
			if (threadIdx.x == 0) {
				status |= GP_ST_WAIT_RETURNED;
			}
		}
		__syncthreads();
		const volatile unsigned int* d = (const volatile unsigned int*)ncclGetLocalPointer(win, dstOff);
		for (unsigned int i = threadIdx.x; i < nwords; i += blockDim.x) {
			outWords[i] = d[i];
		}
		__syncthreads();
		if (threadIdx.x == 0) {
			status |= GP_ST_WORDS_READ;
			unsigned long long s0 = gpNow();
			unsigned long long got;
			bool seen = gpPoll(gin, sig0 + 1, sigBase, timeoutNs, &got);
			sigGot = got;
			tSigWait = gpNow() - s0;
			status |= seen ? GP_ST_SIG_SEEN : GP_ST_SIG_TIMEOUT;
		}
		__syncthreads();
	}

	unsigned long long t2 = gpNow();
	ncclGinBarrierSessionSync(bar, coop, cuda::memory_order_acq_rel);
	unsigned long long t3 = gpNow();

	if (threadIdx.x == 0) {
		tBar2 = t3 - t2;
		status |= GP_ST_BARRIER2;
		meta[GP_META_RANK] = (unsigned long long)rank;
		meta[GP_META_NRANKS] = (unsigned long long)ncclDevComm_NRanks(comm);
		meta[GP_META_LSA_RANK] = (unsigned long long)lsa.rank;
		meta[GP_META_LSA_SIZE] = (unsigned long long)lsa.nRanks;
		meta[GP_META_STATUS] = status;
		meta[GP_META_PUT_BASE] = putBase;
		meta[GP_META_PUT_GOT] = putGot;
		meta[GP_META_SIG_BASE] = sigBase;
		meta[GP_META_SIG_GOT] = sigGot;
		meta[GP_META_BAR1_NS] = tBar1;
		meta[GP_META_PUT_NS] = tPut;
		meta[GP_META_SIGNAL_NS] = tSignal;
		meta[GP_META_FLUSH_NS] = tFlush;
		meta[GP_META_PUT_WAIT_NS] = tPutWait;
		meta[GP_META_SIG_WAIT_NS] = tSigWait;
		meta[GP_META_BAR2_NS] = tBar2;
		meta[GP_META_BAR_SIGNAL0] = (unsigned long long)ncclDevComm_WorldGinBarrier(comm).signal0;
		__threadfence_system();
		meta[GP_META_MAGIC] = 0x45424f52504e4947ull;
	}
}
`

// A Linker compiles CUDA source that includes nccldev.h and links it with
// the NCCL device library. nccldev.Toolchain is one.
type Linker interface {
	CompileAndLink(src, arch string, opts ...nvrtc.Option) ([]byte, error)
}

// Build compiles and links [Source] for arch, a physical target such as
// the one nccldev.FormatComputeArch returns for the device.
func Build(l Linker, arch string, opts ...nvrtc.Option) ([]byte, error) {
	if l == nil {
		return nil, errors.New("ginprobe: nil linker")
	}
	cubin, err := l.CompileAndLink(Source, arch, opts...)
	if err != nil {
		return nil, fmt.Errorf("ginprobe: build for %s: %w", arch, err)
	}
	return cubin, nil
}

// Layout returns the offsets in a window of windowSize bytes of the
// source region, at 0, and the destination region, at the first 4 KiB
// boundary past it, for a put of words 32-bit words.
func Layout(words int, windowSize uint64) (srcOff, dstOff uint64, err error) {
	if words <= 0 || words > MaxWords {
		return 0, 0, fmt.Errorf("ginprobe: word count %d out of range [1, %d]", words, MaxWords)
	}
	bytes := 4 * uint64(words)
	dstOff = (bytes + 4095) &^ 4095
	if dstOff+bytes > windowSize {
		return 0, 0, fmt.Errorf("ginprobe: %d words need a %d-byte window, have %d", words, dstOff+bytes, windowSize)
	}
	return 0, dstOff, nil
}

// Args are one rank's kernel arguments. Every rank of the communicator
// launches [Source] with the same Args apart from Comm, OutWords and Meta.
type Args struct {
	Comm     driver.DevicePtr // the rank's ncclDevComm in device memory
	Window   nccl.Window      // the symmetric window holding both regions
	Signal0  uint32           // first of the two GIN signals reserved on the session
	Ops      Ops
	Src, Dst int32 // world ranks
	// SrcOffset and DstOffset are the regions' byte offsets in Window,
	// from [Layout].
	SrcOffset, DstOffset uint64
	Words                uint32
	Seed                 uint32
	// Timeout bounds the destination's wait for each signal.
	Timeout  time.Duration
	OutWords driver.DevicePtr // Words 32-bit words
	Meta     driver.DevicePtr // MetaWords 64-bit words
}

func (a Args) validate() error {
	switch {
	case a.Comm == 0 || a.OutWords == 0 || a.Meta == 0:
		return errors.New("ginprobe: nil device pointer argument")
	case a.Window == 0:
		return errors.New("ginprobe: nil window")
	case a.Words == 0 || a.Words > MaxWords:
		return fmt.Errorf("ginprobe: word count %d out of range [1, %d]", a.Words, MaxWords)
	case a.Src == a.Dst:
		return fmt.Errorf("ginprobe: source and destination are both rank %d", a.Src)
	case a.Timeout <= 0:
		return fmt.Errorf("ginprobe: non-positive timeout %v", a.Timeout)
	case a.Ops&^OpsAll != 0:
		return fmt.Errorf("ginprobe: unknown ops %v", a.Ops)
	}
	return nil
}

// Launch launches f, the [KernelName] function of a module loaded from
// [Build]'s CUBIN, as one block of threads threads on stream s.
func Launch(f driver.Function, threads int, s driver.Stream, a Args) error {
	if err := a.validate(); err != nil {
		return err
	}
	if threads <= 0 || threads > 1024 || threads%32 != 0 {
		return fmt.Errorf("ginprobe: block size %d is not a positive multiple of 32 up to 1024", threads)
	}
	sig0, ops, src, dst := a.Signal0, uint32(a.Ops), a.Src, a.Dst
	words, seed, timeout := a.Words, a.Seed, uint64(a.Timeout.Nanoseconds())
	params := []unsafe.Pointer{
		unsafe.Pointer(&a.Comm),
		unsafe.Pointer(&a.Window),
		unsafe.Pointer(&sig0),
		unsafe.Pointer(&ops),
		unsafe.Pointer(&src),
		unsafe.Pointer(&dst),
		unsafe.Pointer(&a.SrcOffset),
		unsafe.Pointer(&a.DstOffset),
		unsafe.Pointer(&words),
		unsafe.Pointer(&seed),
		unsafe.Pointer(&timeout),
		unsafe.Pointer(&a.OutWords),
		unsafe.Pointer(&a.Meta),
	}
	err := f.LaunchKernel(driver.Dim3{X: 1, Y: 1, Z: 1}, driver.Dim3{X: uint32(threads), Y: 1, Z: 1}, 0, s, params)
	runtime.KeepAlive(params)
	if err != nil {
		return fmt.Errorf("ginprobe: launch: %w", err)
	}
	return nil
}
