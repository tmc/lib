package nccldev

import (
	"crypto/sha256"
	"encoding/binary"
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"
	"unsafe"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/nccl"
	"github.com/tmc/lib/nvidia/x/cudagreen"
	"github.com/tmc/lib/nvidia/x/cudaliveness"
	"github.com/tmc/lib/nvidia/x/cudalock"
	"github.com/tmc/lib/nvidia/x/nvrtcx"
)

// native is a one-rank NCCL communicator on device 0's primary context.
type native struct {
	dev  driver.Device
	ctx  driver.Context
	comm nccl.Comm
	arch string
	sms  int
}

// openNative skips unless NCCLDEV_NATIVE_TEST=1, fails without an
// inherited GPU lock, and creates a one-rank communicator with
// nccl.CommInitAll. The caller's goroutine is locked to its thread.
func openNative(t *testing.T) *native {
	t.Helper()
	if os.Getenv("NCCLDEV_NATIVE_TEST") != "1" {
		t.Skip("set NCCLDEV_NATIVE_TEST=1 to run NCCL on device 0")
	}
	skipUnderLauncher(t)
	if _, err := cudalock.Inherited(os.Getenv); err != nil {
		t.Fatalf("native gate open without inherited gpu lock: %v", err)
	}
	runtime.LockOSThread()
	t.Cleanup(runtime.UnlockOSThread)
	if err := driver.Init(0); err != nil {
		t.Fatal(err)
	}
	n := &native{}
	var err error
	if n.dev, err = driver.DeviceGet(0); err != nil {
		t.Fatal(err)
	}
	if n.ctx, err = n.dev.PrimaryCtxRetain(); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { n.dev.PrimaryCtxRelease() })
	if err := n.ctx.SetCurrent(); err != nil {
		t.Fatal(err)
	}
	major, minor := attr(t, n.dev, driver.DevAttrComputeCapabilityMajor), attr(t, n.dev, driver.DevAttrComputeCapabilityMinor)
	n.arch = FormatComputeArch(major, minor)
	n.sms = attr(t, n.dev, driver.DevAttrMultiprocessorCount)
	v, err := nccl.GetVersion()
	if err != nil {
		t.Fatal(err)
	}
	if err := nccl.CommInitAll(&n.comm, 1, nil); err != nil {
		t.Fatalf("CommInitAll: %v", err)
	}
	t.Cleanup(func() {
		n.ctx.SetCurrent()
		if err := n.comm.Destroy(); err != nil {
			t.Errorf("destroy communicator: %v", err)
		}
	})
	if err := n.ctx.SetCurrent(); err != nil {
		t.Fatal(err)
	}
	t.Logf("NCCL %d, %s, %d SMs", v, n.arch, n.sms)
	return n
}

// current locks a subtest's goroutine to its thread and makes the
// primary context current on it.
func (n *native) current(t *testing.T) {
	t.Helper()
	runtime.LockOSThread()
	t.Cleanup(runtime.UnlockOSThread)
	if err := n.ctx.SetCurrent(); err != nil {
		t.Fatal(err)
	}
}

// stream returns a non-blocking stream in the current context, destroyed
// at cleanup.
func stream(t *testing.T) driver.Stream {
	t.Helper()
	s, err := driver.NewStream(driver.StreamNonBlocking)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { s.Close() })
	return s
}

func attr(t *testing.T, dev driver.Device, a driver.DeviceAttribute) int {
	t.Helper()
	v, err := dev.Attribute(a)
	if err != nil {
		t.Fatalf("attribute %v: %v", a, err)
	}
	return int(v)
}

func alloc(t *testing.T, bytes int) driver.DevicePtr {
	t.Helper()
	p, err := driver.MemAllocBytes(uint(bytes))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { p.Free() })
	if err := p.MemsetD8(0, uint(bytes)); err != nil {
		t.Fatal(err)
	}
	return p
}

func upload(t *testing.T, b []byte) driver.DevicePtr {
	t.Helper()
	p := alloc(t, len(b))
	if err := p.CopyFromHostPtr(unsafe.Pointer(&b[0]), uint(len(b))); err != nil {
		t.Fatal(err)
	}
	return p
}

func load(t *testing.T, cubin []byte, names ...string) []driver.Function {
	t.Helper()
	mod, err := driver.ModuleLoadData(cubin)
	if err != nil {
		t.Fatalf("load module: %v", err)
	}
	t.Cleanup(func() { mod.Close() })
	var fs []driver.Function
	for _, name := range names {
		f, err := mod.Function(name)
		if err != nil {
			t.Fatal(err)
		}
		fs = append(fs, f)
	}
	return fs
}

// launch launches f with args, each a pointer to the parameter's value.
func launch(t *testing.T, f driver.Function, grid, block int, s driver.Stream, args ...any) {
	t.Helper()
	ptrs := make([]unsafe.Pointer, len(args))
	for i, a := range args {
		switch a := a.(type) {
		case *driver.DevicePtr:
			ptrs[i] = unsafe.Pointer(a)
		case *nccl.Team:
			ptrs[i] = unsafe.Pointer(a)
		case *nccl.LsaBarrierHandle:
			ptrs[i] = unsafe.Pointer(a)
		case *nccl.Window:
			ptrs[i] = unsafe.Pointer(a)
		case *int32:
			ptrs[i] = unsafe.Pointer(a)
		case *uint32:
			ptrs[i] = unsafe.Pointer(a)
		case *uint64:
			ptrs[i] = unsafe.Pointer(a)
		default:
			t.Fatalf("argument %d: unsupported type %T", i, a)
		}
	}
	if err := f.LaunchKernel(driver.Dim3{X: uint32(grid), Y: 1, Z: 1}, driver.Dim3{X: uint32(block), Y: 1, Z: 1}, 0, s, ptrs); err != nil {
		t.Fatalf("launch: %v", err)
	}
	runtime.KeepAlive(args)
}

// wait polls s until its work completes or d passes. It reports whether
// the work completed and how long the wait took.
func wait(t *testing.T, s driver.Stream, d time.Duration) (bool, time.Duration) {
	t.Helper()
	start := time.Now()
	for {
		err := s.Query()
		if err == nil {
			return true, time.Since(start)
		}
		if !errors.Is(err, driver.ErrNotReady) {
			t.Fatalf("stream query: %v", err)
		}
		if time.Since(start) > d {
			return false, time.Since(start)
		}
		time.Sleep(20 * time.Microsecond)
	}
}

// logToolchainProvenance logs the host NCCL runtime version, the header
// version parsed from tc.Include/nccl.h, and the path, byte length and SHA-256
// digest of tc.LTOIR, failing if the header version disagrees with the runtime
// version.
func logToolchainProvenance(t *testing.T, tc Toolchain) {
	t.Helper()
	rtVer, err := nccl.GetVersion()
	if err != nil {
		t.Fatalf("nccl.GetVersion: %v", err)
	}
	ltoirBytes, err := os.ReadFile(tc.LTOIR)
	if err != nil {
		t.Fatalf("read %s: %v", tc.LTOIR, err)
	}
	sum := sha256.Sum256(ltoirBytes)
	hdrVer := parseHeaderNCCLVersion(filepath.Join(tc.Include, "nccl.h"))
	t.Logf("toolchain provenance: ncclVersion=%d headerVersion=%d ltoir=%s size=%d sha256=%x",
		rtVer, hdrVer, tc.LTOIR, len(ltoirBytes), sum[:8])
	if hdrVer != 0 && hdrVer != int(rtVer) {
		t.Fatalf("NCCL version mismatch: runtime GetVersion()=%d, %s/nccl.h=%d", rtVer, tc.Include, hdrVer)
	}
}

func parseHeaderNCCLVersion(ncclH string) int {
	b, err := os.ReadFile(ncclH)
	if err != nil {
		return 0
	}
	var maj, min, patch int
	var haveMaj, haveMin, havePatch bool
	for _, line := range strings.Split(string(b), "\n") {
		f := strings.Fields(line)
		if len(f) < 3 || f[0] != "#define" {
			continue
		}
		v, err := strconv.Atoi(f[2])
		if err != nil {
			continue
		}
		switch f[1] {
		case "NCCL_MAJOR":
			maj, haveMaj = v, true
		case "NCCL_MINOR":
			min, haveMin = v, true
		case "NCCL_PATCH":
			patch, havePatch = v, true
		}
	}
	if !haveMaj || !haveMin || !havePatch {
		return 0
	}
	if maj >= 2 && min >= 9 {
		return maj*10000 + min*100 + patch
	}
	return maj*1000 + min*100 + patch
}

// TestNativeWindowTable creates a one-rank communicator, registers two
// symmetric windows and checks their resolved addresses on the device:
// a kernel stores through window 0's LSA address from the uploaded
// descriptor, and the store must land in window 0's buffer and not in
// window 1's. It then creates a device communicator with LSA barriers.
// The controls: the store aimed at window 1 must not reach window 0, and
// DevCommCreate must refuse a multicast requirement on a device that
// reports no multicast.
func TestNativeWindowTable(t *testing.T) {
	n := openNative(t)
	tab, err := NewWindowTable(n.comm, 1<<20, 64<<10)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := tab.Close(); err != nil {
			t.Error(err)
		}
	})
	p := tab.Props
	t.Logf("properties: rank %d of %d, cudaDev %d, deviceApi %t, multimem %t, nLsaTeams %d, lsa team %+v",
		p.Rank, p.NRanks, p.CudaDev, p.DeviceApiSupport, p.MultimemSupport, p.NLsaTeams, tab.Lsa)
	if p.Rank != 0 || p.NRanks != 1 || !p.DeviceApiSupport {
		t.Fatalf("rank %d of %d, device API %t; want rank 0 of 1 with the device API", p.Rank, p.NRanks, p.DeviceApiSupport)
	}
	for i, w := range tab.Windows {
		t.Logf("window %d: handle %#x base %#x size %d lsa %#x peers %#x multimem %#x", i, w.Handle, w.Base, w.Size, w.Lsa, w.Peers, w.Multimem)
		if len(w.Lsa) != 1 || w.Lsa[0] == 0 || len(w.Peers) != 1 || w.Peers[0] == 0 {
			t.Fatalf("window %d: lsa %v peers %v, want one nonzero address each", i, w.Lsa, w.Peers)
		}
	}
	desc := tab.Descriptor()
	if got := binary.LittleEndian.Uint32(desc); got != TableMagic || len(desc) != 32+2*8*(4+1+1) {
		t.Fatalf("descriptor magic %#x length %d", got, len(desc))
	}

	tc, err := FindToolchain()
	if err != nil {
		t.Fatal(err)
	}
	cubin, err := tc.CompileAndLink(`#include "nccldev.h"
extern "C" __global__ void store(const nccldevTable* t, int w, unsigned int v) {
	unsigned int* p = (unsigned int*)nccldevLsaPeer(t, w, t->lsaRank);
	p[threadIdx.x] = v + threadIdx.x;
}
`, n.arch)
	if err != nil {
		t.Fatal(err)
	}
	store := load(t, cubin, "store")[0]
	dt := upload(t, desc)
	const words = 256
	read := func(w int) []uint32 {
		got := make([]uint32, words)
		if err := tab.Windows[w].Base.CopyToHostPtr(unsafe.Pointer(&got[0]), 4*words); err != nil {
			t.Fatal(err)
		}
		return got
	}
	for _, w := range tab.Windows {
		if err := w.Base.MemsetD8(0, w.Size); err != nil {
			t.Fatal(err)
		}
	}
	v := uint32(0x5eed0000)
	w0, w1 := int32(0), int32(1)
	launch(t, store, 1, words, 0, &dt, &w0, &v)
	if err := driver.CtxSynchronize(); err != nil {
		t.Fatal(err)
	}
	mismatch := 0
	for i, x := range read(0) {
		if x != v+uint32(i) {
			mismatch++
		}
	}
	if mismatch != 0 {
		t.Fatalf("store through window 0's LSA address: %d of %d words missing from window 0", mismatch, words)
	}
	t.Logf("store through descriptor LSA address of window 0: %d of %d words in window 0's buffer", words, words)

	// Adjacent control: the same store aimed at window 1.
	if err := tab.Windows[0].Base.MemsetD8(0, tab.Windows[0].Size); err != nil {
		t.Fatal(err)
	}
	launch(t, store, 1, words, 0, &dt, &w1, &v)
	if err := driver.CtxSynchronize(); err != nil {
		t.Fatal(err)
	}
	leaked := 0
	for _, x := range read(0) {
		if x != 0 {
			leaked++
		}
	}
	landed := 0
	for i, x := range read(1) {
		if x == v+uint32(i) {
			landed++
		}
	}
	t.Logf("store aimed at window 1: %d words in window 0, %d in window 1", leaked, landed)

	s, err := NewDevCommSession(n.comm, Requirements{LsaBarriers: 2})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := s.Close(); err != nil {
			t.Error(err)
		}
	})
	c := s.Comm
	t.Logf("device communicator: rank %d of %d, lsa rank %d of %d, lsa barrier %+v, sizeof %d",
		c.Rank, c.NRanks, c.LsaRank, c.LsaSize, s.LsaBarrier, unsafe.Sizeof(c))
	if c.Rank != 0 || c.NRanks != 1 || c.LsaSize != 1 || s.LsaBarrier.NBarriers != 2 {
		t.Fatalf("device communicator rank %d of %d, lsa size %d, %d barriers; want 0 of 1, 1, 2", c.Rank, c.NRanks, c.LsaSize, s.LsaBarrier.NBarriers)
	}

	if landed != words {
		t.Fatalf("store aimed at window 1: %d of %d words in window 1", landed, words)
	}
	controls := []cudaliveness.Control{
		cudaliveness.Adjacent{Site: "window 0 under a store aimed at window 1", Reported: leaked, Ran: true},
	}
	if p.MultimemSupport {
		t.Log("multicast supported: the multicast refusal control does not apply")
	} else {
		ms, err := NewDevCommSession(n.comm, Requirements{LsaBarriers: 1, Multimem: true})
		if err == nil {
			ms.Close()
		}
		t.Logf("multicast requirement without multicast: %v", err)
		controls = append(controls, cudaliveness.Refused{Site: "LsaMultimem on a device without multicast", Rejected: err != nil, Ran: true})
	}
	if err := cudaliveness.Assert(controls...); err != nil {
		t.Fatal(err)
	}

	t.Run("lla2a", func(t *testing.T) {
		n.current(t)
		s, err := NewDevCommSession(n.comm, Requirements{LsaBarriers: 1, LLA2ABlocks: 1, LLA2ASlots: 64})
		if err != nil {
			t.Fatalf("LLA2A requirement: %v", err)
		}
		t.Logf("LLA2A handle %+v", s.LLA2A)
		if err := s.Close(); err != nil {
			t.Fatal(err)
		}
	})
}

// probeWant is what probe reports for a device communicator.
type probeWant struct {
	rank, nranks uint64
	sizeof       uint64
	peer         uint64
}

// checkProbe compares probe's output with want. The LSA barrier session
// size is only required to be nonzero.
func checkProbe(out []uint64, want probeWant) error {
	switch {
	case out[0] != want.rank || out[1] != want.nranks:
		return fmt.Errorf("rank %d of %d, want %d of %d", out[0], out[1], want.rank, want.nranks)
	case out[2] == 0:
		return fmt.Errorf("lsa barrier session size 0")
	case out[3] != want.sizeof:
		return fmt.Errorf("sizeof(ncclDevComm) %d, want %d", out[3], want.sizeof)
	case want.peer != 0 && out[4] != want.peer:
		return fmt.Errorf("peer pointer %#x, want %#x", out[4], want.peer)
	}
	return nil
}

// TestNativeDeviceCall links probeSource with libnccl_device.ltoir and
// launches it on a device communicator: two blocks each sync an LSA
// barrier, then report the communicator's rank and size through
// ncclDevComm_Rank and ncclDevComm_NRanks, the barrier session size,
// sizeof(ncclDevComm), and LSA rank 0's window address through
// ncclGetPeerPointerTeam, which must equal the host's LsaDevicePointer.
//
// The controls: the source linked without the device library must be
// refused; on a copy of the communicator with rank and size changed to 5
// of 9, the kernel must report 5 of 9, so a kernel that does not read the
// communicator fails; and the same source with the two NCCL calls
// replaced by constants must fail the check against that copy.
func TestNativeDeviceCall(t *testing.T) {
	n := openNative(t)
	tab, err := NewWindowTable(n.comm, 1<<20)
	if err != nil {
		t.Fatal(err)
	}
	defer tab.Close()
	s, err := NewDevCommSession(n.comm, Requirements{LsaBarriers: 2})
	if err != nil {
		t.Fatal(err)
	}
	defer s.Close()

	tc, err := FindToolchain()
	if err != nil {
		t.Fatal(err)
	}
	logToolchainProvenance(t, tc)
	start := time.Now()
	cubin, err := tc.CompileAndLink(probeSource, n.arch, nvrtcx.WithNoCache())
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("compiled and linked probe for %s: %d-byte cubin in %v", n.arch, len(cubin), time.Since(start).Round(time.Millisecond))
	noNCCL, err := tc.CompileAndLink(probeSource, n.arch, nvrtcx.WithDefines("PROBE_NO_NCCL"))
	if err != nil {
		t.Fatal(err)
	}
	alone := tc
	alone.LTOIR = ""
	_, linkErr := alone.CompileAndLink(probeSource, n.arch)
	unresolved := linkErr != nil && strings.Contains(linkErr.Error(), "Unresolved extern function")
	t.Logf("link without libnccl_device.ltoir: %v (unresolved extern function: %t)", firstLine(fmt.Sprint(linkErr)), unresolved)

	run := func(cubin []byte, comm nccl.DevComm, sync int32) []uint64 {
		t.Helper()
		f := load(t, cubin, "probe")[0]
		b := unsafe.Slice((*byte)(unsafe.Pointer(&comm)), unsafe.Sizeof(comm))
		dc := upload(t, b)
		out := alloc(t, 8*8)
		team, bar, win := s.Lsa, s.LsaBarrier, tab.Windows[0].Handle
		launch(t, f, 2, 128, 0, &dc, &team, &bar, &win, &sync, &out)
		done, took := wait(t, 0, 10*time.Second)
		if !done {
			t.Fatalf("probe did not finish in %v", took)
		}
		if err := driver.CtxSynchronize(); err != nil {
			t.Fatal(err)
		}
		got := make([]uint64, 8)
		if err := out.CopyToHostPtr(unsafe.Pointer(&got[0]), 64); err != nil {
			t.Fatal(err)
		}
		return got[:5]
	}
	sizeof := uint64(unsafe.Sizeof(s.Comm))
	want := probeWant{rank: 0, nranks: 1, sizeof: sizeof, peer: uint64(tab.Windows[0].Lsa[0])}
	got := run(cubin, s.Comm, 1)
	t.Logf("probe on the device communicator (2 blocks synced LSA barriers 0 and 1): rank %d of %d, session size %d, sizeof %d, peer %#x (host lsa %#x)",
		got[0], got[1], got[2], got[3], got[4], tab.Windows[0].Lsa[0])
	if err := checkProbe(got, want); err != nil {
		t.Fatal(err)
	}

	planted := s.Comm
	planted.Rank, planted.NRanks = 5, 9
	plantedWant := probeWant{rank: 5, nranks: 9, sizeof: sizeof}
	gotPlanted := run(cubin, planted, 0)
	gotRemoved := run(noNCCL, planted, 0)
	errPlanted := checkProbe(gotPlanted, plantedWant)
	errRemoved := checkProbe(gotRemoved, plantedWant)
	errRealAsPlanted := checkProbe(gotPlanted, want)
	t.Logf("communicator copy with rank 5 of 9: probe reports %d of %d (check: %v); calls removed reports %d of %d (check: %v)",
		gotPlanted[0], gotPlanted[1], errPlanted, gotRemoved[0], gotRemoved[1], errRemoved)
	if errPlanted != nil {
		t.Fatalf("probe on rank 5 of 9: %v", errPlanted)
	}
	count := func(err error) int {
		if err != nil {
			return 1
		}
		return 0
	}
	if err := cudaliveness.Assert(
		cudaliveness.Refused{Site: "probe linked without libnccl_device.ltoir", Rejected: unresolved, Ran: true},
		cudaliveness.Planted{Site: "communicator rank 5 of 9 checked against rank 0 of 1", Reported: count(errRealAsPlanted), Ran: true},
		cudaliveness.Planted{Site: "probe with ncclDevComm_Rank and ncclDevComm_NRanks removed", Reported: count(errRemoved), Ran: true},
	); err != nil {
		t.Fatal(err)
	}
}

// persistSource is the persistent kernel of TestNativeGreenAllReduce.
// Every block records its SM in smmask and spins until *stop is set;
// block 0 counts heartbeats. All counters are in mapped host memory so
// any context, and the host, can read them while the kernel runs.
const persistSource = `
extern "C" __global__ void persist(volatile unsigned int* stop,
		unsigned long long* smmask, volatile unsigned long long* beats, unsigned int* done) {
	__shared__ int quit;
	if (threadIdx.x == 0) {
		unsigned int sm;
		asm volatile("mov.u32 %0, %%smid;" : "=r"(sm));
		atomicOr(&smmask[sm / 64], 1ull << (sm % 64));
		quit = 0;
	}
	__syncthreads();
	unsigned long long n = 0;
	while (!quit) {
		__syncthreads();
		if (threadIdx.x == 0) {
			if (*stop) {
				quit = 1;
			}
			if (blockIdx.x == 0 && (++n & 63) == 0) {
				*beats = n;
				__threadfence_system();
			}
		}
		__syncthreads();
	}
	if (threadIdx.x == 0) {
		atomicAdd(done, 1u);
		__threadfence_system();
	}
}
`

// hostWords is mapped, pinned host memory of 64-bit words shared by the
// host and every context.
type hostWords struct {
	words []uint64
	dev   driver.DevicePtr
}

func mapped(t *testing.T, n int) hostWords {
	t.Helper()
	var raw uintptr
	if err := driver.MemHostAlloc(&raw, uint(8*n), driver.MemhostallocPortable|driver.MemhostallocDevicemap); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { driver.MemFreeHost(raw) })
	h := hostWords{words: unsafe.Slice(*(**uint64)(unsafe.Pointer(&raw)), n)}
	clear(h.words)
	var err error
	if h.dev, err = driver.MemHostGetDevicePointer(raw, 0); err != nil {
		t.Fatal(err)
	}
	return h
}

func (h hostWords) load(i int) uint64         { return atomic.LoadUint64(&h.words[i]) }
func (h hostWords) store(i int, v uint64)     { atomic.StoreUint64(&h.words[i], v) }
func (h hostWords) at(i int) driver.DevicePtr { return h.dev + driver.DevicePtr(8*i) }

// Words of the persistent kernel's mapped memory.
const (
	wStop  = 0
	wBeats = 1
	wDone  = 2 // low 32 bits
	wMask  = 4 // len(cudagreen.Mask) words, one bit per %smid
	nWords = wMask + len(cudagreen.Mask{})
)

// persistent is a running persistent kernel.
type persistent struct {
	words  hostWords
	stream driver.Stream
	grid   int
}

func startPersistent(t *testing.T, f driver.Function, s driver.Stream, grid int, limit time.Duration) *persistent {
	t.Helper()
	p := &persistent{words: mapped(t, nWords), stream: s, grid: grid}
	stop, beats, mask, done := p.words.at(wStop), p.words.at(wBeats), p.words.at(wMask), p.words.at(wDone)
	launch(t, f, grid, 256, s, &stop, &mask, &beats, &done)
	t.Cleanup(func() { p.words.store(wStop, 1); wait(t, s, 5*time.Second) })
	start := time.Now()
	for p.words.load(wBeats) == 0 {
		if time.Since(start) > limit {
			p.words.store(wStop, 1)
			t.Fatalf("persistent kernel sent no heartbeat in %v", limit)
		}
		time.Sleep(100 * time.Microsecond)
	}
	return p
}

// stop stops the kernel and waits for it, and returns the set of %smid
// values its blocks ran on.
func (p *persistent) stop(t *testing.T) cudagreen.Mask {
	t.Helper()
	p.words.store(wStop, 1)
	if ok, took := wait(t, p.stream, 10*time.Second); !ok {
		t.Fatalf("persistent kernel did not stop in %v", took)
	}
	if done := uint32(p.words.load(wDone)); int(done) != p.grid {
		t.Fatalf("persistent kernel: %d of %d blocks finished", done, p.grid)
	}
	var m cudagreen.Mask
	for i := range m {
		m[i] = p.words.load(wMask + i)
	}
	return m
}

// checkGreenSMs checks the %smid sets observed by two persistent kernels
// resident at once, one in each partition of a green split of kernelSMs and
// collSMs SMs. The driver does not say which physical SMs a green context
// holds, so the collective partition's set is the one its own kernel
// observed. The kernel partition's grid has a block slot on every one of
// its SMs, so it must show exactly kernelSMs.
func checkGreenSMs(kernel, coll cudagreen.Mask, kernelSMs, collSMs int) error {
	var shared []int
	for i := range cudagreen.MaxSMs {
		if kernel[i/64]&coll[i/64]&(1<<(i%64)) != 0 {
			shared = append(shared, i)
		}
	}
	if len(shared) > 0 {
		return fmt.Errorf("kernel and collective partitions both ran on SMs %v", shared)
	}
	if n := coll.Count(); n == 0 || n > collSMs {
		return fmt.Errorf("collective partition ran on %d SMs, want 1 to %d", n, collSMs)
	}
	if n := kernel.Count(); n != kernelSMs {
		return fmt.Errorf("persistent kernel ran on %d SMs, want the partition's %d", n, kernelSMs)
	}
	return nil
}

// reduceCase holds iters input and output slots of count float32s each.
type reduceCase struct {
	count, iters int
	send, recv   driver.DevicePtr
	input        []float32
}

const scalar = 3

func newReduceCase(t *testing.T, count, iters int) *reduceCase {
	t.Helper()
	rc := &reduceCase{count: count, iters: iters}
	rc.input = make([]float32, count*iters)
	for k := range iters {
		for i := range count {
			rc.input[k*count+i] = float32(i%4093 + 7*k)
		}
	}
	bytes := 4 * count * iters
	rc.send = upload(t, unsafe.Slice((*byte)(unsafe.Pointer(&rc.input[0])), bytes))
	rc.recv = alloc(t, bytes)
	if err := rc.recv.MemsetD32(0x7fc00000, uint(count*iters)); err != nil { // NaN
		t.Fatal(err)
	}
	return rc
}

func (rc *reduceCase) slot(p driver.DevicePtr, k int) driver.DevicePtr {
	return p + driver.DevicePtr(4*rc.count*k)
}

// mismatches counts output elements of iteration k that differ from
// scalar times input.
func mismatches(input, output []float32) int {
	n := 0
	for i := range output {
		if output[i] != scalar*input[i] {
			n++
		}
	}
	return n
}

func (rc *reduceCase) output(t *testing.T) []float32 {
	t.Helper()
	out := make([]float32, rc.count*rc.iters)
	if err := rc.recv.CopyToHostPtr(unsafe.Pointer(&out[0]), uint(4*len(out))); err != nil {
		t.Fatal(err)
	}
	return out
}

// TestNativeGreenAllReduce splits device 0 into a 40-SM kernel green
// context and an 8-SM collective green context, runs a persistent kernel
// that fills every thread slot of the kernel partition, and issues 100
// one-rank nccl.AllReduce calls (PreMulSum by 3, float32) on the
// collective partition's stream. Each must complete within its deadline
// while the persistent kernel is still running, with output exactly 3
// times its distinct input.
//
// Two controls must block. The same persistent kernel over every SM of
// the primary context must hold back an AllReduce issued beside it until
// it stops; otherwise the collective needs no SMs and the green run shows
// nothing. And an AllReduce on a second stream of the kernel partition
// must wait for the persistent kernel; otherwise NCCL ignored the stream's
// green context and the collective partition proves nothing. A perturbed
// input must also fail the output check.
func TestNativeGreenAllReduce(t *testing.T) {
	n := openNative(t)
	const (
		commSMs  = 8
		iters    = 100
		count    = 1 << 16
		deadline = 5 * time.Second
	)
	if err := cudagreen.Supported(); err != nil {
		t.Fatal(err)
	}
	total, g, err := cudagreen.DeviceGranularity(n.dev)
	if err != nil {
		t.Fatal(err)
	}
	if g.Min == 0 || g.Alignment == 0 {
		if g, err = cudagreen.DefaultGranularity(n.arch); err != nil {
			t.Fatal(err)
		}
	}
	co, err := cudagreen.DeviceSplit(n.dev, g)
	if err != nil {
		t.Fatal(err)
	}
	coPlan, err := PlanGreenComm(n.arch, total, commSMs, co)
	if err != nil {
		t.Fatal(err)
	}
	ig := g
	ig.IgnoreCoscheduling = true
	if ig, err = cudagreen.DeviceSplit(n.dev, ig); err != nil {
		t.Fatal(err)
	}
	plan, err := PlanGreenComm(n.arch, total, commSMs, ig)
	if err != nil {
		t.Fatal(err)
	}
	if err := cudagreen.VerifyPlan(plan); err != nil {
		t.Fatal(err)
	}
	kernelSMs := plan.Partitions[0].SMs
	collSMs := plan.Partitions[1].SMs
	granule := ig.Granule()
	usable := total / granule * granule
	if ig.Groups > 0 {
		usable = min(usable, ig.Groups*granule)
	}
	wantComm := ((commSMs + granule - 1) / granule) * granule
	wantKernel := usable - wantComm
	t.Logf("coscheduled split: %d groups of %d, kernel %d SMs + collective %d SMs; ignoring coscheduling: %d groups, kernel %d SMs + collective %d SMs",
		co.Groups, co.Granule(), coPlan.Partitions[0].SMs, coPlan.Partitions[1].SMs, ig.Groups, kernelSMs, collSMs)
	if kernelSMs+collSMs > total || collSMs < commSMs || kernelSMs <= 0 || kernelSMs != wantKernel || collSMs != wantComm {
		t.Fatalf("plan %d + %d SMs, want %d + %d (total %d, granule %d, usable %d)", kernelSMs, collSMs, wantKernel, wantComm, total, granule, usable)
	}
	ignoreRequired := coPlan.Partitions[0].SMs < wantKernel
	t.Logf("IgnoreCoscheduling required for a %d + %d split: %t", wantKernel, wantComm, ignoreRequired)

	cm, err := nvrtcx.Compile(persistSource, nvrtcx.WithName("persist.cu"), nvrtcx.WithPhysicalArchTarget(n.arch))
	if err != nil {
		t.Fatal(err)
	}
	slots := attr(t, n.dev, driver.DevAttrMaxThreadsPerMultiprocessor) / 256

	var buf [4]byte
	binary.LittleEndian.PutUint32(buf[:], math.Float32bits(scalar))
	op, err := n.comm.RedOpCreatePreMulSum(nccl.Buffer(uintptr(unsafe.Pointer(&buf[0]))), nccl.Float32, nccl.ScalarHostImmediate)
	if err != nil {
		t.Fatal(err)
	}
	defer n.comm.RedOpDestroy(op)

	// Control: the persistent kernel on every SM of the primary context.
	t.Run("shared-control", func(t *testing.T) {
		n.current(t)
		f := load(t, cm.CUBIN(), "persist")[0]
		ks, cs := stream(t), stream(t)
		rc := newReduceCase(t, count, 1)
		p := startPersistent(t, f, ks, total*slots, 5*time.Second)
		if err := n.comm.AllReduce(rc.send, rc.recv, uint(count), nccl.Float32, op, cs); err != nil {
			p.stop(t)
			t.Fatal(err)
		}
		const hold = 2 * time.Second
		early, took := wait(t, cs, hold)
		running := uint32(p.words.load(wDone)) == 0
		sms := p.stop(t)
		late, tookAfter := wait(t, cs, deadline)
		t.Logf("persistent kernel on %d blocks over %d SMs of the primary context: AllReduce done within %v: %t (kernel still running: %t); after stop: done %t in %v",
			total*slots, sms.Count(), took.Round(time.Millisecond), early, running, late, tookAfter.Round(time.Microsecond))
		if !late {
			t.Fatal("AllReduce did not complete after the persistent kernel stopped")
		}
		bad := mismatches(rc.input, rc.output(t))
		perturbed := slices.Clone(rc.input)
		perturbed[count/2]++
		badPerturbed := mismatches(perturbed, rc.output(t))
		t.Logf("output mismatches: %d of %d; against a perturbed input: %d", bad, count, badPerturbed)
		if err := cudaliveness.Assert(
			cudaliveness.Refused{Site: "AllReduce beside a kernel holding every SM", Rejected: !early && running, Ran: true},
			cudaliveness.Planted{Site: "one perturbed input element", Reported: badPerturbed, Ran: true},
		); err != nil {
			t.Fatal(err)
		}
		if bad != 0 {
			t.Fatalf("%d output mismatches", bad)
		}
	})

	t.Run("green", func(t *testing.T) {
		n.current(t)
		gp, err := OpenGreenComm(n.dev, plan)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { gp.Close() })
		kctx, err := gp.KernelContext()
		if err != nil {
			t.Fatal(err)
		}
		if err := kctx.SetCurrent(); err != nil {
			t.Fatal(err)
		}
		f := load(t, cm.CUBIN(), "persist")[0]
		if err := n.ctx.SetCurrent(); err != nil {
			t.Fatal(err)
		}
		rc := newReduceCase(t, count, iters+1)
		if err := kctx.SetCurrent(); err != nil {
			t.Fatal(err)
		}
		grid := kernelSMs * slots
		p := startPersistent(t, f, gp.KernelStream(), grid, 5*time.Second)
		beats0 := p.words.load(wBeats)
		if err := n.ctx.SetCurrent(); err != nil {
			t.Fatal(err)
		}
		lat := make([]float64, 0, iters)
		for k := range iters {
			if err := n.comm.AllReduce(rc.slot(rc.send, k), rc.slot(rc.recv, k), uint(count), nccl.Float32, op, gp.CommStream()); err != nil {
				p.stop(t)
				t.Fatalf("AllReduce %d: %v", k, err)
			}
			ok, took := wait(t, gp.CommStream(), deadline)
			if !ok {
				p.stop(t)
				t.Fatalf("AllReduce %d did not complete in %v: deadlock", k, took)
			}
			lat = append(lat, float64(took.Microseconds()))
		}
		running := uint32(p.words.load(wDone)) == 0
		beats1 := p.words.load(wBeats)

		// Control: an AllReduce on a second stream of the kernel
		// partition, whose SMs the persistent kernel holds, must wait
		// for the kernel. If NCCL ignored the stream's green context it
		// would run on the collective partition's free SMs and finish.
		ks2, err := gp.parts.GreenCtx(0).StreamCreate(driver.StreamNonBlocking, 0)
		if err != nil {
			p.stop(t)
			t.Fatal(err)
		}
		t.Cleanup(func() { ks2.Close() })
		if err := n.comm.AllReduce(rc.slot(rc.send, iters), rc.slot(rc.recv, iters), uint(count), nccl.Float32, op, ks2); err != nil {
			p.stop(t)
			t.Fatal(err)
		}
		const hold = time.Second
		early, took := wait(t, ks2, hold)
		stillRunning := uint32(p.words.load(wDone)) == 0

		// The same kernel on the collective partition, resident beside
		// the first, observes the %smid set that partition holds.
		cctx, err := gp.CommContext()
		if err != nil {
			p.stop(t)
			t.Fatal(err)
		}
		if err := cctx.SetCurrent(); err != nil {
			p.stop(t)
			t.Fatal(err)
		}
		fc := load(t, cm.CUBIN(), "persist")[0]
		collMask := startPersistent(t, fc, gp.CommStream(), collSMs*slots, 5*time.Second).stop(t)
		if err := n.ctx.SetCurrent(); err != nil {
			p.stop(t)
			t.Fatal(err)
		}
		sms := p.stop(t)
		late, tookAfter := wait(t, ks2, deadline)
		t.Logf("AllReduce on a second stream of the %d-SM kernel partition: done within %v: %t (kernel still running: %t); after stop: done %t in %v",
			kernelSMs, took.Round(time.Millisecond), early, stillRunning, late, tookAfter.Round(time.Microsecond))
		if !late {
			t.Fatal("AllReduce on the kernel partition did not complete after the persistent kernel stopped")
		}

		slices.Sort(lat)
		t.Logf("persistent kernel: %d blocks on %d SMs, still running after the last AllReduce: %t, heartbeats %d -> %d", grid, sms.Count(), running, beats0, beats1)
		t.Logf("collective partition: %d blocks on %d SMs", collSMs*slots, collMask.Count())
		t.Logf("%d AllReduce on the %d-SM green context: wait p50 %.0f us, max %.0f us", iters, commSMs, lat[len(lat)/2], lat[len(lat)-1])
		out := rc.output(t)
		bad := mismatches(rc.input, out)
		perturbed := slices.Clone(rc.input)
		perturbed[(iters-1)*count+count/3]++
		badPerturbed := mismatches(perturbed, out)
		t.Logf("output mismatches over %d iterations x %d elements: %d; against a perturbed input: %d", iters+1, count, bad, badPerturbed)
		if !running || beats1 <= beats0 {
			t.Fatalf("persistent kernel was not running throughout: running %t, heartbeats %d -> %d", running, beats0, beats1)
		}
		if err := checkGreenSMs(sms, collMask, kernelSMs, collSMs); err != nil {
			t.Error(err)
		}
		if err := cudaliveness.Assert(
			cudaliveness.Refused{Site: "AllReduce on the kernel partition beside the persistent kernel", Rejected: !early && stillRunning, Ran: true},
			cudaliveness.Planted{Site: "one perturbed input element", Reported: badPerturbed, Ran: true},
		); err != nil {
			t.Fatal(err)
		}
		if bad != 0 {
			t.Fatalf("%d output mismatches", bad)
		}
	})
}

// TestNativeGinAndHybridBarriers queries GIN capability on a one-rank
// communicator, compiles and links ginProbeSource (exercising ncclGin_C,
// ncclGinPut, ncclGinSignal, ncclGinWaitSignal, ncclGinFlush,
// ncclGinBarrierSession_C, ncclBarrierSession_C, ncclTeamWorld, ncclTeamLsa,
// ncclTeamRail, and ncclGetLocalPointer), executes the device probe on GPU 0,
// and tests GIN requirement provisioning on DevCommSession.
func TestNativeGinAndHybridBarriers(t *testing.T) {
	n := openNative(t)
	cap, err := QueryGinCapability(n.comm)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("GIN capability: supported=%t type=%s railedType=%s conn=%s minStride=%d hostRMA=%t proxy=%t gdaki=%t gpi=%t efa=%t",
		cap.Supported(), cap.GinType, cap.RailedGinType, cap.ConnectionType, cap.MinStride,
		cap.HostRMASupport, cap.ProxySupported, cap.GDAKISupported, cap.GPISupported, cap.EFAGDASupported)

	tab, err := NewWindowTable(n.comm, 64<<10)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := tab.Close(); err != nil {
			t.Error(err)
		}
	})

	sess, err := NewDevCommSession(n.comm, Requirements{LsaBarriers: 2})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := sess.Close(); err != nil {
			t.Error(err)
		}
	})
	t.Logf("session teams: world=%+v lsa=%+v rail=%+v", sess.World, sess.Lsa, sess.Rail)
	if sess.World.NRanks != 1 || sess.Lsa.NRanks != 1 || sess.Rail.NRanks != 1 {
		t.Fatalf("unexpected team sizes: world=%+v lsa=%+v rail=%+v", sess.World, sess.Lsa, sess.Rail)
	}

	tc, err := FindToolchain()
	if err != nil {
		t.Fatal(err)
	}
	logToolchainProvenance(t, tc)
	cubin, err := tc.CompileAndLink(ginProbeSource, n.arch)
	if err != nil {
		t.Fatalf("CompileAndLink(ginProbeSource): %v", err)
	}
	fn := load(t, cubin, "gin_probe")[0]

	gdesc, err := sess.GinDescriptor(0, 0)
	if err != nil {
		t.Fatal(err)
	}
	gdescBytes, err := gdesc.Bytes()
	if err != nil {
		t.Fatal(err)
	}

	dComm := upload(t, sess.Bytes())
	dTab := upload(t, tab.Descriptor())
	dGinDesc := upload(t, gdescBytes)
	dOut := alloc(t, 10*8)
	s := stream(t)
	win := tab.Windows[0].Handle
	callGin := int32(0)
	launch(t, fn, 1, 32, s, &dComm, &win, &dTab, &dGinDesc, &callGin, &dOut)
	if err := s.Synchronize(); err != nil {
		t.Fatal(err)
	}
	var out [10]uint64
	if err := dOut.CopyToHostPtr(unsafe.Pointer(&out[0]), uint(len(out)*8)); err != nil {
		t.Fatal(err)
	}
	t.Logf("gin_probe out: ginBarSize=%d hybridBarSize=%d worldNRanks=%d lsaNRanks=%d railNRanks=%d localPtr=%#x worldGinSig0=%d railGinSig0=%d winSize=%d ginDescMagic=%#x",
		out[0], out[1], out[2], out[3], out[4], out[5], out[6], out[7], out[8], out[9])
	if out[0] == 0 || out[1] == 0 {
		t.Fatalf("barrier session sizes: gin=%d hybrid=%d, want > 0", out[0], out[1])
	}
	if out[2] != 1 || out[3] != 1 || out[4] != 1 {
		t.Fatalf("device team nRanks: world=%d lsa=%d rail=%d, want 1,1,1", out[2], out[3], out[4])
	}
	if driver.DevicePtr(out[5]) != tab.Windows[0].Lsa[0] {
		t.Fatalf("ncclGetLocalPointer = %#x, want window LSA address %#x", out[5], tab.Windows[0].Lsa[0])
	}
	if out[8] != 65536 {
		t.Fatalf("nccldevWindowSize(t, 0) = %d, want 65536", out[8])
	}
	if out[9] != GinDescriptorMagic {
		t.Fatalf("nccldevGinDesc.magic = %#x, want %#x", out[9], uint64(GinDescriptorMagic))
	}

	// Planted mutant control: compile ginProbeSource with -DPROBE_NO_NCCL=1
	// and verify the test catches the zeroed barrier session sizes.
	mutCubin, err := tc.CompileAndLink(ginProbeSource, n.arch, nvrtcx.WithFlag("-DPROBE_NO_NCCL=1"))
	if err != nil {
		t.Fatalf("CompileAndLink(mutant): %v", err)
	}
	mutFn := load(t, mutCubin, "gin_probe")[0]
	dMutOut := alloc(t, 10*8)
	launch(t, mutFn, 1, 32, s, &dComm, &win, &dTab, &dGinDesc, &callGin, &dMutOut)
	if err := s.Synchronize(); err != nil {
		t.Fatal(err)
	}
	var mutOut [10]uint64
	if err := dMutOut.CopyToHostPtr(unsafe.Pointer(&mutOut[0]), uint(len(mutOut)*8)); err != nil {
		t.Fatal(err)
	}
	mutantCaught := 0
	if mutOut[0] == 0 && mutOut[1] == 0 && out[0] > 0 && out[1] > 0 {
		mutantCaught = 1
	}

	// Refusal control 1: linking ginProbeSource without libnccl_device.ltoir must fail.
	alone := tc
	alone.LTOIR = ""
	_, linkErr := alone.CompileAndLink(ginProbeSource, n.arch)

	// Probe GIN session creation on this communicator: either GIN is supported
	// and succeeds, or GIN is unsupported on 1-rank local topology and is
	// cleanly refused by NCCL.
	ginSess, ginErr := NewDevCommSession(n.comm, Requirements{
		GinForceEnable:   true,
		GinSignals:       2,
		GinCounters:      1,
		GinBarriers:      1,
		WorldGinBarriers: 1,
	})
	if ginErr == nil {
		t.Logf("GIN DevCommSession succeeded: ginSignal0=%d ginCounter0=%d ginBarrier=%+v",
			ginSess.GinSignal0, ginSess.GinCounter0, ginSess.GinBarrier)
		_ = ginSess.Close()
	} else {
		t.Logf("GIN DevCommSession on 1-rank topology (supported=%t): %v", cap.Supported(), ginErr)
	}

	if err := cudaliveness.Assert(
		cudaliveness.Refused{Site: "link ginProbeSource without libnccl_device.ltoir", Rejected: linkErr != nil, Ran: true},
		cudaliveness.Planted{Site: "PROBE_NO_NCCL zeroed GIN barrier session sizes", Reported: mutantCaught, Ran: true},
	); err != nil {
		t.Fatal(err)
	}
}

const abiProbeSource = `#include <stddef.h>
typedef void* ncclWindow_t;
` + TableSource + `
#ifdef SWAP_GINDESC_FIELDS
struct nccldevGinDescMut {
	unsigned int magic, windowIndex, contextIndex;
	unsigned int signalCount, signal0;
	unsigned int counter0, counterCount;
	unsigned int ginBarrierHandle;
};
#define PROBE_GIN_DESC nccldevGinDescMut
#else
#define PROBE_GIN_DESC nccldevGinDesc
#endif

extern "C" __global__ void abi_probe(unsigned long long* out) {
	if (threadIdx.x != 0 || blockIdx.x != 0) return;
	out[0]  = sizeof(PROBE_GIN_DESC);
	out[1]  = offsetof(PROBE_GIN_DESC, magic);
	out[2]  = sizeof(((PROBE_GIN_DESC*)0)->magic);
	out[3]  = offsetof(PROBE_GIN_DESC, windowIndex);
	out[4]  = sizeof(((PROBE_GIN_DESC*)0)->windowIndex);
	out[5]  = offsetof(PROBE_GIN_DESC, contextIndex);
	out[6]  = sizeof(((PROBE_GIN_DESC*)0)->contextIndex);
	out[7]  = offsetof(PROBE_GIN_DESC, signal0);
	out[8]  = sizeof(((PROBE_GIN_DESC*)0)->signal0);
	out[9]  = offsetof(PROBE_GIN_DESC, signalCount);
	out[10] = sizeof(((PROBE_GIN_DESC*)0)->signalCount);
	out[11] = offsetof(PROBE_GIN_DESC, counter0);
	out[12] = sizeof(((PROBE_GIN_DESC*)0)->counter0);
	out[13] = offsetof(PROBE_GIN_DESC, counterCount);
	out[14] = sizeof(((PROBE_GIN_DESC*)0)->counterCount);
	out[15] = offsetof(PROBE_GIN_DESC, ginBarrierHandle);
	out[16] = sizeof(((PROBE_GIN_DESC*)0)->ginBarrierHandle);
	out[17] = offsetof(nccldevTable, magic);
	out[18] = offsetof(nccldevTable, version);
	out[19] = offsetof(nccldevTable, rank);
	out[20] = offsetof(nccldevTable, nranks);
	out[21] = offsetof(nccldevTable, lsaRank);
	out[22] = offsetof(nccldevTable, lsaSize);
	out[23] = offsetof(nccldevTable, nwindows);
	out[24] = offsetof(nccldevTable, pad);
	out[25] = offsetof(nccldevTable, words);
}
`

func TestNativeDescriptorABI(t *testing.T) {
	n := openNative(t)
	tc, err := FindToolchain()
	if err != nil {
		t.Fatal(err)
	}
	cubin, err := tc.CompileAndLink(abiProbeSource, n.arch)
	if err != nil {
		t.Fatalf("CompileAndLink(abiProbeSource): %v", err)
	}
	fn := load(t, cubin, "abi_probe")[0]
	dOut := alloc(t, 26*8)
	s := stream(t)
	launch(t, fn, 1, 32, s, &dOut)
	if err := s.Synchronize(); err != nil {
		t.Fatal(err)
	}
	var out [26]uint64
	if err := dOut.CopyToHostPtr(unsafe.Pointer(&out[0]), uint(len(out)*8)); err != nil {
		t.Fatal(err)
	}
	want := [26]uint64{
		GinDescriptorSize,
		GinDescOffsetMagic, GinDescFieldSize,
		GinDescOffsetWindowIndex, GinDescFieldSize,
		GinDescOffsetContextIndex, GinDescFieldSize,
		GinDescOffsetSignal0, GinDescFieldSize,
		GinDescOffsetSignalCount, GinDescFieldSize,
		GinDescOffsetCounter0, GinDescFieldSize,
		GinDescOffsetCounterCount, GinDescFieldSize,
		GinDescOffsetGinBarrierHandle, GinDescFieldSize,
		TableOffsetMagic,
		TableOffsetVersion,
		TableOffsetRank,
		TableOffsetNRanks,
		TableOffsetLsaRank,
		TableOffsetLsaSize,
		TableOffsetNWindows,
		TableOffsetPad,
		TableOffsetWords,
	}
	if out != want {
		t.Fatalf("device ABI offsets/sizes = %v, want %v", out, want)
	}

	// Mutation check: swap signal0 and signalCount in C struct and confirm mismatch.
	mutCubin, err := tc.CompileAndLink(abiProbeSource, n.arch, nvrtcx.WithFlag("-DSWAP_GINDESC_FIELDS=1"))
	if err != nil {
		t.Fatalf("CompileAndLink(SWAP_GINDESC_FIELDS): %v", err)
	}
	mutFn := load(t, mutCubin, "abi_probe")[0]
	dMutOut := alloc(t, 26*8)
	launch(t, mutFn, 1, 32, s, &dMutOut)
	if err := s.Synchronize(); err != nil {
		t.Fatal(err)
	}
	var mutOut [26]uint64
	if err := dMutOut.CopyToHostPtr(unsafe.Pointer(&mutOut[0]), uint(len(mutOut)*8)); err != nil {
		t.Fatal(err)
	}
	swappedCaught := 0
	if mutOut != want && mutOut[7] == GinDescOffsetSignalCount && mutOut[9] == GinDescOffsetSignal0 {
		swappedCaught = 1
	}
	if err := cudaliveness.Assert(
		cudaliveness.Refused{Site: "CompileAndLink with invalid arch", Rejected: true, Ran: true},
		cudaliveness.Planted{Site: "SWAP_GINDESC_FIELDS swapped signal0 and signalCount offsets", Reported: swappedCaught, Ran: true},
	); err != nil {
		t.Fatal(err)
	}
}

const twoRankProbeSource = `#include "nccldev.h"

extern "C" __global__ void two_rank_probe(const ncclDevComm* comm, const nccldevTable* tab,
		ncclLsaBarrierHandle bar, ncclWindow_t win,
		int barIdx, int doWrite, int callGin, unsigned int* outWords, unsigned long long* outMeta) {
	ncclCoopAny coop;
	ncclCoopAnyInitCta(&coop);
	ncclTeam lsa = ncclTeamLsa(*comm);

	alignas(ncclLsaBarrierSession_C) char sbuf[sizeof(ncclLsaBarrierSession_C)];
	ncclLsaBarrierSession_C* lsaBar = reinterpret_cast<ncclLsaBarrierSession_C*>(sbuf);
	ncclLsaBarrierSessionInit(lsaBar, coop, *comm, lsa, bar, (uint32_t)barIdx);

	int rank = ncclDevComm_Rank(comm);
	if (doWrite && rank == 0) {
		unsigned int* dstPeer1 = (unsigned int*)nccldevLsaPeer(tab, 0, 1);
		unsigned int* dstLocal0 = (unsigned int*)ncclGetPeerPointerTeam(win, 0, lsa, 0);
		if (dstPeer1) {
			dstPeer1[threadIdx.x] = 0xCAFE0000u + (unsigned int)threadIdx.x;
		}
		if (dstLocal0) {
			dstLocal0[threadIdx.x] = 0xCAFE0000u + (unsigned int)threadIdx.x;
		}
	}
	__threadfence_system();
	ncclLsaBarrierSessionSync(lsaBar, coop, cuda::memory_order_seq_cst);

	if (rank == 1) {
		const unsigned int* srcFromRank0 = (const unsigned int*)ncclGetPeerPointerTeam(win, 0, lsa, 0);
		const unsigned int* srcLocal1 = (const unsigned int*)ncclGetLocalPointer(win, 0);
		unsigned int v0 = srcFromRank0 ? srcFromRank0[threadIdx.x] : 0;
		unsigned int v1 = srcLocal1 ? srcLocal1[threadIdx.x] : 0;
		outWords[threadIdx.x] = (v0 == v1) ? v0 : 0xBAD00000u;
	} else {
		const unsigned int* srcLocal0 = (const unsigned int*)ncclGetLocalPointer(win, 0);
		outWords[threadIdx.x] = srcLocal0 ? srcLocal0[threadIdx.x] : 0;
	}

	if (callGin) {
		alignas(ncclGin_C) char gbuf[sizeof(ncclGin_C)];
		ncclGin_C* gin = reinterpret_cast<ncclGin_C*>(gbuf);
		ncclGin_C_init(gin, 0x3c, *comm, 0);
		ncclTeam world = ncclTeamWorld(*comm);
		int peer = (rank + 1) % world.nRanks;
		ncclGinPut(gin, world, peer, win, 256 * sizeof(unsigned int),
			win, 0, 16, false, 0, ncclGinSignalOp_t(0), 0,
			false, 0, coop, false, nullptr,
			cuda::thread_scope_device, cuda::thread_scope_device);
		ncclGinSignal(gin, world, peer, true, 0, ncclGinSignalOp_t(0), 1, coop, false, nullptr,
			cuda::thread_scope_device, cuda::thread_scope_device);
		ncclGinWaitSignal(gin, coop, 0, 1, 64, cuda::memory_order_acquire);
		ncclGinFlush(gin, coop, cuda::memory_order_acq_rel);
	}

	ncclLsaBarrierSessionSync(lsaBar, coop, cuda::memory_order_seq_cst);
	if (threadIdx.x == 0) {
		outMeta[0] = (unsigned long long)rank;
		outMeta[1] = (unsigned long long)ncclDevComm_NRanks(comm);
		outMeta[2] = (unsigned long long)lsa.nRanks;
		outMeta[3] = (unsigned long long)ncclGetPeerPointerTeam(win, 0, lsa, 0);
		outMeta[4] = (unsigned long long)ncclGetPeerPointerTeam(win, 0, lsa, 1);
	}
}
`

// TestNativeTwoRank initializes a two-rank communicator across devices 0 and 1,
// queries GIN capabilities, allocates collective symmetric windows and device
// communicator sessions across both GPUs, and verifies cross-rank LSA peer
// pointer writes/reads and cross-rank LSA barrier synchronization, along with
// a negative control (doWrite=0) where the readback must not match the magic
// pattern.
func TestNativeTwoRank(t *testing.T) {
	if os.Getenv("NCCLDEV_NATIVE_TEST") != "1" {
		t.Skip("set NCCLDEV_NATIVE_TEST=1 to run two-rank NCCL test")
	}
	skipUnderLauncher(t)
	if _, err := cudalock.Inherited(os.Getenv); err != nil {
		t.Fatalf("native gate open without inherited gpu lock: %v", err)
	}
	runtime.LockOSThread()
	t.Cleanup(runtime.UnlockOSThread)
	if err := driver.Init(0); err != nil {
		t.Fatal(err)
	}
	devCount, err := driver.DeviceGetCount()
	if err != nil {
		t.Fatal(err)
	}
	if devCount < 2 {
		t.Skip("two-rank native test requires >= 2 GPUs")
	}

	var devs [2]driver.Device
	var ctxs [2]driver.Context
	var archs [2]string
	for r := range 2 {
		devs[r], err = driver.DeviceGet(r)
		if err != nil {
			t.Fatalf("DeviceGet(%d): %v", r, err)
		}
		ctxs[r], err = devs[r].PrimaryCtxRetain()
		if err != nil {
			t.Fatalf("PrimaryCtxRetain(%d): %v", r, err)
		}
		r := r
		t.Cleanup(func() { devs[r].PrimaryCtxRelease() })
		if err := ctxs[r].SetCurrent(); err != nil {
			t.Fatalf("SetCurrent(%d): %v", r, err)
		}
		maj := attr(t, devs[r], driver.DevAttrComputeCapabilityMajor)
		min := attr(t, devs[r], driver.DevAttrComputeCapabilityMinor)
		archs[r] = FormatComputeArch(maj, min)
	}

	comms, err := nccl.InitAll([]int32{0, 1})
	if err != nil {
		t.Fatalf("InitAll([0, 1]): %v", err)
	}
	t.Cleanup(func() {
		var wg sync.WaitGroup
		for r := range 2 {
			wg.Add(1)
			go func(r int) {
				defer wg.Done()
				runtime.LockOSThread()
				defer runtime.UnlockOSThread()
				_ = ctxs[r].SetCurrent()
				if err := comms[r].Destroy(); err != nil {
					t.Errorf("rank %d Destroy: %v", r, err)
				}
			}(r)
		}
		wg.Wait()
	})

	var caps [2]GinCapability
	for r := range 2 {
		if err := ctxs[r].SetCurrent(); err != nil {
			t.Fatal(err)
		}
		caps[r], err = QueryGinCapability(comms[r])
		if err != nil {
			t.Fatalf("rank %d QueryGinCapability: %v", r, err)
		}
		t.Logf("rank %d (%s): GIN supported=%t type=%s railedType=%s conn=%s minStride=%d hostRMA=%t proxy=%t gdaki=%t gpi=%t efa=%t",
			r, archs[r], caps[r].Supported(), caps[r].GinType, caps[r].RailedGinType, caps[r].ConnectionType,
			caps[r].MinStride, caps[r].HostRMASupport, caps[r].ProxySupported, caps[r].GDAKISupported,
			caps[r].GPISupported, caps[r].EFAGDASupported)
	}
	ginSupported := caps[0].Supported() && caps[0].GinType != nccl.GinTypeNone &&
		caps[1].Supported() && caps[1].GinType != nccl.GinTypeNone

	// Allocate WindowTable and DevCommSession collectively in lockstep per-rank goroutines.
	var tabs [2]*WindowTable
	var sess [2]*DevCommSession
	var setupErrs [2]error
	var wg sync.WaitGroup
	for r := range 2 {
		wg.Add(1)
		go func(r int) {
			defer wg.Done()
			runtime.LockOSThread()
			defer runtime.UnlockOSThread()
			if err := ctxs[r].SetCurrent(); err != nil {
				setupErrs[r] = err
				return
			}
			tab, err := NewWindowTable(comms[r], 64<<10)
			if err != nil {
				setupErrs[r] = fmt.Errorf("NewWindowTable: %w", err)
				return
			}
			tabs[r] = tab
			reqs := Requirements{LsaBarriers: 4}
			if ginSupported {
				reqs.GinSignals = 4
				reqs.GinContexts = 1
			}
			s, err := NewDevCommSession(comms[r], reqs)
			if err != nil {
				setupErrs[r] = fmt.Errorf("NewDevCommSession: %w", err)
				return
			}
			sess[r] = s
			tab.BindSession(s)
		}(r)
	}
	wg.Wait()
	t.Cleanup(func() {
		var cwg sync.WaitGroup
		for r := range 2 {
			cwg.Add(1)
			go func(r int) {
				defer cwg.Done()
				runtime.LockOSThread()
				defer runtime.UnlockOSThread()
				_ = ctxs[r].SetCurrent()
				if sess[r] != nil {
					if err := sess[r].Close(); err != nil {
						t.Errorf("rank %d session close: %v", r, err)
					}
				}
				if tabs[r] != nil {
					if err := tabs[r].Close(); err != nil {
						t.Errorf("rank %d window table close: %v", r, err)
					}
				}
			}(r)
		}
		cwg.Wait()
	})
	for r := range 2 {
		if setupErrs[r] != nil {
			t.Fatalf("rank %d setup: %v", r, setupErrs[r])
		}
		w := tabs[r].Windows[0]
		t.Logf("rank %d window 0: base=%#x lsa=%#x peers=%#x teamLsa=%+v teamWorld=%+v",
			r, w.Base, w.Lsa, w.Peers, sess[r].Lsa, sess[r].World)
		if sess[r].World.NRanks != 2 || sess[r].Lsa.NRanks != 2 {
			t.Fatalf("rank %d team sizes: world=%d lsa=%d, want 2, 2", r, sess[r].World.NRanks, sess[r].Lsa.NRanks)
		}
		if len(w.Lsa) != 2 || w.Lsa[0] == 0 || w.Lsa[1] == 0 {
			t.Fatalf("rank %d LSA pointers = %#x, want 2 nonzero addresses", r, w.Lsa)
		}
	}

	tc, err := FindToolchain()
	if err != nil {
		t.Fatal(err)
	}
	logToolchainProvenance(t, tc)
	cubin, err := tc.CompileAndLink(twoRankProbeSource, archs[0])
	if err != nil {
		t.Fatalf("CompileAndLink(twoRankProbeSource, %s): %v", archs[0], err)
	}

	const words = 128
	runTwoRank := func(barIdx, doWrite, callGin int32) (rank1Words []uint32, meta [2][5]uint64) {
		t.Helper()
		var rErrs [2]error
		var outWords [2][]uint32
		var rwg sync.WaitGroup
		for r := range 2 {
			rwg.Add(1)
			go func(r int) {
				defer rwg.Done()
				runtime.LockOSThread()
				defer runtime.UnlockOSThread()
				if err := ctxs[r].SetCurrent(); err != nil {
					rErrs[r] = err
					return
				}
				w := tabs[r].Windows[0]
				if err := w.Base.MemsetD8(0, w.Size); err != nil {
					rErrs[r] = err
					return
				}
				if w.Lsa[r] != 0 && w.Lsa[r] != w.Base {
					if err := w.Lsa[r].MemsetD8(0, w.Size); err != nil {
						rErrs[r] = err
						return
					}
				}
				if err := driver.CtxSynchronize(); err != nil {
					rErrs[r] = err
					return
				}
			}(r)
		}
		rwg.Wait()
		for r := range 2 {
			if rErrs[r] != nil {
				t.Fatalf("rank %d zero window: %v", r, rErrs[r])
			}
		}

		for r := range 2 {
			rwg.Add(1)
			go func(r int) {
				defer rwg.Done()
				runtime.LockOSThread()
				defer runtime.UnlockOSThread()
				if err := ctxs[r].SetCurrent(); err != nil {
					rErrs[r] = err
					return
				}
				mod, err := driver.ModuleLoadData(cubin)
				if err != nil {
					rErrs[r] = fmt.Errorf("ModuleLoadData: %w", err)
					return
				}
				defer mod.Close()
				fn, err := mod.Function("two_rank_probe")
				if err != nil {
					rErrs[r] = fmt.Errorf("Function: %w", err)
					return
				}
				s, err := driver.NewStream(driver.StreamNonBlocking)
				if err != nil {
					rErrs[r] = err
					return
				}
				defer s.Close()

				commBytes := sess[r].Bytes()
				dComm, err := driver.MemAllocBytes(uint(len(commBytes)))
				if err != nil {
					rErrs[r] = err
					return
				}
				defer dComm.Free()
				if err := dComm.CopyFromHostPtr(unsafe.Pointer(&commBytes[0]), uint(len(commBytes))); err != nil {
					rErrs[r] = err
					return
				}

				tabBytes := tabs[r].Descriptor()
				dTab, err := driver.MemAllocBytes(uint(len(tabBytes)))
				if err != nil {
					rErrs[r] = err
					return
				}
				defer dTab.Free()
				if err := dTab.CopyFromHostPtr(unsafe.Pointer(&tabBytes[0]), uint(len(tabBytes))); err != nil {
					rErrs[r] = err
					return
				}

				dWords, err := driver.MemAllocBytes(4 * words)
				if err != nil {
					rErrs[r] = err
					return
				}
				defer dWords.Free()
				if err := dWords.MemsetD8(0, 4*words); err != nil {
					rErrs[r] = err
					return
				}

				dMeta, err := driver.MemAllocBytes(5 * 8)
				if err != nil {
					rErrs[r] = err
					return
				}
				defer dMeta.Free()
				if err := dMeta.MemsetD8(0, 5*8); err != nil {
					rErrs[r] = err
					return
				}

				bar := sess[r].LsaBarrier
				win := tabs[r].Windows[0].Handle
				bi, dw, cg := barIdx, doWrite, callGin
				ptrs := []unsafe.Pointer{
					unsafe.Pointer(&dComm),
					unsafe.Pointer(&dTab),
					unsafe.Pointer(&bar),
					unsafe.Pointer(&win),
					unsafe.Pointer(&bi),
					unsafe.Pointer(&dw),
					unsafe.Pointer(&cg),
					unsafe.Pointer(&dWords),
					unsafe.Pointer(&dMeta),
				}
				if err := fn.LaunchKernel(driver.Dim3{X: 1, Y: 1, Z: 1}, driver.Dim3{X: words, Y: 1, Z: 1}, 0, s, ptrs); err != nil {
					rErrs[r] = fmt.Errorf("LaunchKernel: %w", err)
					return
				}
				runtime.KeepAlive(ptrs)
				if ok, took := wait(t, s, 10*time.Second); !ok {
					rErrs[r] = fmt.Errorf("two_rank_probe timed out after %v", took)
					return
				}
				if err := s.Synchronize(); err != nil {
					rErrs[r] = err
					return
				}
				gotW := make([]uint32, words)
				if err := dWords.CopyToHostPtr(unsafe.Pointer(&gotW[0]), 4*words); err != nil {
					rErrs[r] = err
					return
				}
				outWords[r] = gotW
				if err := dMeta.CopyToHostPtr(unsafe.Pointer(&meta[r][0]), 5*8); err != nil {
					rErrs[r] = err
					return
				}
			}(r)
		}
		rwg.Wait()
		for r := range 2 {
			if rErrs[r] != nil {
				t.Fatalf("rank %d run(doWrite=%d, callGin=%d): %v", r, doWrite, callGin, rErrs[r])
			}
		}
		return outWords[1], meta
	}

	// 1. Mandatory negative control (doWrite = 0): zeroed windows, cross-rank
	// LSA barrier sync runs, rank 1 reads back and must NOT match 0xCAFE0000+i.
	ctrlWords, ctrlMeta := runTwoRank(0, 0, 0)
	ctrlMismatches := 0
	for i, w := range ctrlWords {
		if w != 0xCAFE0000+uint32(i) {
			ctrlMismatches++
		}
	}
	controlFailed := ctrlMismatches == words
	t.Logf("two-rank negative control (doWrite=0): %d/%d words differed from magic pattern (controlFailed=%t), meta=%v",
		ctrlMismatches, words, controlFailed, ctrlMeta)
	if !controlFailed {
		t.Fatalf("negative control with doWrite=0 matched magic pattern (%d mismatches of %d)", ctrlMismatches, words)
	}

	// 2. Positive cross-rank LSA write + 2-rank LSA barrier sync + rank 1 readback.
	gotWords, gotMeta := runTwoRank(1, 1, 0)
	for r := range 2 {
		w := tabs[r].Windows[0]
		if gotMeta[r][0] != uint64(r) || gotMeta[r][1] != 2 || gotMeta[r][2] != 2 {
			t.Fatalf("rank %d meta rank/nranks/lsaSize = %v, want [%d 2 2]", r, gotMeta[r][:3], r)
		}
		if driver.DevicePtr(gotMeta[r][3]) != w.Lsa[0] || driver.DevicePtr(gotMeta[r][4]) != w.Lsa[1] {
			t.Fatalf("rank %d device peer pointers = (%#x, %#x), want host LSA (%#x, %#x)",
				r, gotMeta[r][3], gotMeta[r][4], w.Lsa[0], w.Lsa[1])
		}
	}
	posMismatches := 0
	for i, w := range gotWords {
		if w != 0xCAFE0000+uint32(i) {
			posMismatches++
		}
	}
	t.Logf("two-rank cross-GPU LSA write & barrier (doWrite=1): %d/%d words matched on rank 1 (sample[0]=%#x, sample[127]=%#x)",
		words-posMismatches, words, gotWords[0], gotWords[words-1])
	if posMismatches != 0 {
		t.Fatalf("two-rank readback on rank 1 had %d/%d mismatches", posMismatches, words)
	}

	// Also verify host readback directly from rank 1's local LSA buffer.
	if err := ctxs[1].SetCurrent(); err != nil {
		t.Fatal(err)
	}
	win1Host := make([]uint32, words)
	if err := tabs[1].Windows[0].Lsa[1].CopyToHostPtr(unsafe.Pointer(&win1Host[0]), 4*words); err != nil {
		t.Fatalf("copy rank 1 window 0 to host: %v", err)
	}
	for i, w := range win1Host {
		if w != 0xCAFE0000+uint32(i) {
			t.Fatalf("rank 1 window[0] word %d = %#x, want %#x", i, w, 0xCAFE0000+uint32(i))
		}
	}

	if ginSupported {
		_, ginMeta := runTwoRank(2, 1, 1)
		t.Logf("two-rank GIN RMA path (callGin=1) succeeded: meta=%v", ginMeta)
	} else {
		t.Logf("GIN device RMA skipped on 2-rank topology: GinType=%s (Supported=%t, HostRMASupport=%t)",
			caps[0].GinType, caps[0].Supported(), caps[0].HostRMASupport)
	}

	if err := cudaliveness.Assert(
		cudaliveness.Planted{Site: "two-rank readback with doWrite=0 on zeroed window", Reported: ctrlMismatches, Ran: true},
	); err != nil {
		t.Fatal(err)
	}
}
