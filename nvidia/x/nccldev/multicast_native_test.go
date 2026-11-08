package nccldev

import (
	"errors"
	"fmt"
	"os"
	"runtime"
	"strings"
	"sync"
	"testing"
	"unsafe"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/nccl"
	"github.com/tmc/lib/nvidia/x/cudaliveness"
	"github.com/tmc/lib/nvidia/x/cudalock"
	"github.com/tmc/lib/nvidia/x/nvrtcx"
)

// multicastSource stores and reduces through the multicast address of a
// window, read from the descriptor with nccldevMultimem. It needs no NCCL
// device library: multimem.st and multimem.ld_reduce are PTX instructions
// (sm_90 and later) on the address NCCL resolved on the host.
const multicastSource = `typedef void* ncclWindow_t;
` + TableSource + `
// mc_store writes base+i to word i of every LSA rank's window w with one
// multimem.st per word, if do_store is nonzero.
extern "C" __global__ void mc_store(const nccldevTable* t, int w, int do_store, unsigned int base, unsigned int n) {
	float* mc = (float*)nccldevMultimem(t, w);
	for (unsigned int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
		if (do_store != 0 && mc != nullptr) {
			float v = (float)(base + i);
			asm volatile("multimem.st.relaxed.sys.global.f32 [%0], %1;" :: "l"(mc + i), "f"(v) : "memory");
		}
	}
	__threadfence_system();
}

// mc_reduce writes to out[i] the sum over LSA ranks of word i of window w,
// read with one multimem.ld_reduce per word.
extern "C" __global__ void mc_reduce(const nccldevTable* t, int w, float* out, unsigned int n) {
	const float* mc = (const float*)nccldevMultimem(t, w);
	for (unsigned int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
		float r = -1.0f;
		if (mc != nullptr) {
			asm volatile("multimem.ld_reduce.relaxed.sys.global.add.f32 %0, [%1];" : "=f"(r) : "l"(mc + i) : "memory");
		}
		out[i] = r;
	}
}

// mc_reduce_v4 is mc_reduce four words at a time, as cudamultimem lowers it.
extern "C" __global__ void mc_reduce_v4(const nccldevTable* t, int w, float4* out, unsigned int n4) {
	const float4* mc = (const float4*)nccldevMultimem(t, w);
	for (unsigned int i = blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += gridDim.x * blockDim.x) {
		float4 r = make_float4(-1.0f, -1.0f, -1.0f, -1.0f);
		if (mc != nullptr) {
			asm volatile("multimem.ld_reduce.relaxed.sys.global.add.v4.f32 {%0, %1, %2, %3}, [%4];"
				: "=f"(r.x), "=f"(r.y), "=f"(r.z), "=f"(r.w) : "l"(mc + i) : "memory");
		}
		out[i] = r;
	}
}
`

// multicastInstructions are the PTX instructions multicastSource must
// lower to.
var multicastInstructions = []string{
	"multimem.st.relaxed.sys.global.f32",
	"multimem.ld_reduce.relaxed.sys.global.add.f32",
	"multimem.ld_reduce.relaxed.sys.global.add.v4.f32",
}

// TestCompileMulticastPTX compiles multicastSource with NVRTC to PTX and
// to CUBIN (which runs ptxas) for sm_90a, sm_100a and sm_103a. The control
// compiles it for sm_89, which has no multimem instructions and must be
// refused. It needs no GPU; set NCCLDEV_LINK_TEST=1.
func TestCompileMulticastPTX(t *testing.T) {
	if os.Getenv("NCCLDEV_LINK_TEST") != "1" {
		t.Skip("set NCCLDEV_LINK_TEST=1 to compile multimem PTX with NVRTC")
	}
	for _, cc := range [][2]int{{9, 0}, {10, 0}, {10, 3}} {
		arch := FormatComputeArch(cc[0], cc[1])
		virt := "compute_" + strings.TrimPrefix(arch, "sm_")
		cm, err := nvrtcx.Compile(multicastSource, nvrtcx.WithName("multicast.cu"), nvrtcx.WithNoCache(),
			nvrtcx.WithFlag("--gpu-architecture="+virt))
		if err != nil {
			t.Fatalf("%s: %v", virt, err)
		}
		ptx := cm.PTX()
		for _, inst := range multicastInstructions {
			if !strings.Contains(ptx, inst) {
				t.Errorf("%s PTX has no %s", virt, inst)
			}
		}
		cm, err = nvrtcx.Compile(multicastSource, nvrtcx.WithName("multicast.cu"), nvrtcx.WithNoCache(),
			nvrtcx.WithPhysicalArchTarget(arch))
		if err != nil {
			t.Fatalf("%s: %v", arch, err)
		}
		if len(cm.CUBIN()) == 0 {
			t.Fatalf("%s: no CUBIN", arch)
		}
		t.Logf("%s: %d-byte PTX, %s: %d-byte CUBIN", virt, len(ptx), arch, len(cm.CUBIN()))
	}
	_, err := nvrtcx.Compile(multicastSource, nvrtcx.WithName("multicast.cu"), nvrtcx.WithNoCache(),
		nvrtcx.WithPhysicalArchTarget("sm_89"))
	if err == nil {
		t.Fatal("multimem compiled for sm_89; the compile check cannot refuse anything")
	}
	if !strings.Contains(err.Error(), "multimem") {
		t.Fatalf("sm_89 refused for a reason other than multimem: %v", err)
	}
	t.Logf("sm_89 control refused: %s", firstLine(err.Error()))
	for _, line := range strings.Split(err.Error(), "\n") {
		if strings.Contains(line, "multimem") {
			t.Logf("sm_89 control: %s", strings.TrimSpace(line))
			break
		}
	}
}

// skipOrRequire skips t, or fails it when the environment variable
// require is "1".
func skipOrRequire(t *testing.T, require, format string, args ...any) {
	t.Helper()
	msg := fmt.Sprintf(format, args...)
	if os.Getenv(require) == "1" {
		t.Fatalf("%s=1: %s", require, msg)
	}
	t.Skip(msg)
}

// TestNativeMulticast writes and reduces through the LSA multicast address
// of a symmetric window on a two-rank communicator over devices 0 and 1.
// Rank 0 stores through the multicast address and both ranks must read
// the words in their own buffers; a no-store control must leave them
// zero. Each rank then reduces both ranks' words with multimem.ld_reduce
// and must read their sum; a control with rank 1's words zeroed must read
// rank 0's words alone.
//
// It needs NCCLDEV_NATIVE_TEST=1, an inherited GPU lock and two GPUs whose
// communicator reports multicast (CommProperties.MultimemSupport, or a
// DevCommCreate with a multicast requirement that succeeds). Otherwise it
// skips with the reason; NCCLDEV_REQUIRE_MULTICAST=1 turns every skip into
// a failure. It is single-process and skips under nccllaunch.
func TestNativeMulticast(t *testing.T) {
	const require = "NCCLDEV_REQUIRE_MULTICAST"
	if os.Getenv("NCCLDEV_NATIVE_TEST") != "1" {
		skipOrRequire(t, require, "set NCCLDEV_NATIVE_TEST=1 to run the two-rank multicast test")
	}
	// Multicast reaches only the GPUs of one NVLink domain, which the
	// ranks of one process already cover.
	skipUnderLauncher(t)
	if _, err := cudalock.Inherited(os.Getenv); err != nil {
		t.Fatalf("native gate open without inherited gpu lock: %v", err)
	}
	runtime.LockOSThread()
	t.Cleanup(runtime.UnlockOSThread)
	if err := driver.Init(0); err != nil {
		t.Fatal(err)
	}
	count, err := driver.DeviceGetCount()
	if err != nil {
		t.Fatal(err)
	}
	if count < 2 {
		skipOrRequire(t, require, "multicast needs 2 GPUs, have %d", count)
	}

	var ctxs [2]driver.Context
	var archs [2]string
	for r := range 2 {
		dev, err := driver.DeviceGet(r)
		if err != nil {
			t.Fatal(err)
		}
		if ctxs[r], err = dev.PrimaryCtxRetain(); err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { dev.PrimaryCtxRelease() })
		archs[r] = FormatComputeArch(attr(t, dev, driver.DevAttrComputeCapabilityMajor), attr(t, dev, driver.DevAttrComputeCapabilityMinor))
	}
	// perRank runs f for both ranks concurrently, each on a locked thread
	// with its context current: the collective calls need both ranks.
	perRank := func(f func(r int) error) [2]error {
		var errs [2]error
		var wg sync.WaitGroup
		for r := range 2 {
			wg.Add(1)
			go func() {
				defer wg.Done()
				runtime.LockOSThread()
				defer runtime.UnlockOSThread()
				if errs[r] = ctxs[r].SetCurrent(); errs[r] == nil {
					errs[r] = f(r)
				}
			}()
		}
		wg.Wait()
		return errs
	}
	current := func(r int) {
		t.Helper()
		if err := ctxs[r].SetCurrent(); err != nil {
			t.Fatal(err)
		}
	}

	comms, err := nccl.InitAll([]int32{0, 1})
	if err != nil {
		t.Fatalf("InitAll([0, 1]): %v", err)
	}
	t.Cleanup(func() {
		perRank(func(r int) error { return comms[r].Destroy() })
	})

	props := true
	for r := range 2 {
		p := nccl.NewCommProperties()
		if err := comms[r].QueryProperties(&p); err != nil {
			t.Fatal(err)
		}
		t.Logf("rank %d (%s): multimem %t, deviceApi %t, nLsaTeams %d", r, archs[r], p.MultimemSupport, p.DeviceApiSupport, p.NLsaTeams)
		props = props && p.MultimemSupport
	}
	devcomm := perRank(func(r int) error {
		s, err := NewDevCommSession(comms[r], Requirements{LsaBarriers: 1, Multimem: true})
		if err != nil {
			return err
		}
		return s.Close()
	})
	t.Logf("DevCommCreate with a multicast requirement: rank 0 %v, rank 1 %v", devcomm[0], devcomm[1])
	if !props && (devcomm[0] != nil || devcomm[1] != nil) {
		skipOrRequire(t, require, "no multicast: MultimemSupport false and DevCommCreate(lsaMultimem) refused (%v)", errors.Join(devcomm[0], devcomm[1]))
	}
	for r := range 2 {
		if !strings.HasSuffix(archs[r], "a") {
			skipOrRequire(t, require, "rank %d is %s; multimem needs sm_90 or later", r, archs[r])
		}
	}

	const words = 1024
	var tabs [2]*WindowTable
	for r, err := range perRank(func(r int) error {
		var err error
		tabs[r], err = NewWindowTable(comms[r], 64<<10)
		return err
	}) {
		if err != nil {
			t.Fatalf("rank %d window table: %v", r, err)
		}
	}
	t.Cleanup(func() {
		perRank(func(r int) error { return tabs[r].Close() })
	})
	for r := range 2 {
		w := &tabs[r].Windows[0]
		if w.Multimem == 0 {
			if w.Multimem, err = w.Handle.LsaMultimemDevicePointer(0); err != nil || w.Multimem == 0 {
				skipOrRequire(t, require, "rank %d: no multicast address for window 0 (%#x, %v)", r, w.Multimem, err)
			}
		}
		t.Logf("rank %d window 0: base %#x multimem %#x lsa %#x", r, w.Base, w.Multimem, w.Lsa)
	}

	type rankKernels struct {
		store, reduce, reduce4 driver.Function
		tab, out               driver.DevicePtr
		s                      driver.Stream
	}
	var ks [2]rankKernels
	for r := range 2 {
		current(r)
		cm, err := nvrtcx.Compile(multicastSource, nvrtcx.WithName("multicast.cu"), nvrtcx.WithPhysicalArchTarget(archs[r]))
		if err != nil {
			t.Fatalf("rank %d compile for %s: %v", r, archs[r], err)
		}
		fs := load(t, cm.CUBIN(), "mc_store", "mc_reduce", "mc_reduce_v4")
		ks[r] = rankKernels{store: fs[0], reduce: fs[1], reduce4: fs[2],
			tab: upload(t, tabs[r].Descriptor()), out: alloc(t, 4*words), s: stream(t)}
	}
	drain := func(r int) {
		t.Helper()
		current(r)
		if err := ks[r].s.Synchronize(); err != nil {
			t.Fatalf("rank %d: %v", r, err)
		}
	}
	read := func(r int, p driver.DevicePtr) []float32 {
		t.Helper()
		current(r)
		got := make([]float32, words)
		if err := p.CopyToHostPtr(unsafe.Pointer(&got[0]), 4*words); err != nil {
			t.Fatal(err)
		}
		return got
	}
	fill := func(r int, f func(i int) float32) {
		t.Helper()
		current(r)
		host := make([]float32, words)
		for i := range host {
			host[i] = f(i)
		}
		if err := tabs[r].Windows[0].Base.CopyFromHostPtr(unsafe.Pointer(&host[0]), 4*words); err != nil {
			t.Fatal(err)
		}
		if err := driver.CtxSynchronize(); err != nil {
			t.Fatal(err)
		}
	}
	mismatches := func(got []float32, want func(i int) float32) int {
		n := 0
		for i, v := range got {
			if v != want(i) {
				n++
			}
		}
		return n
	}
	zero := func(int) float32 { return 0 }
	win, n, n4 := int32(0), uint32(words), uint32(words/4)

	// Store through the multicast address from rank 0, without and then
	// with the store.
	const base = 1000
	stored := func(i int) float32 { return float32(base + i) }
	var storeCtrl, storeBad [2]int
	for _, doStore := range []int32{0, 1} {
		fill(0, zero)
		fill(1, zero)
		current(0)
		b := uint32(base)
		launch(t, ks[0].store, 4, 256, ks[0].s, &ks[0].tab, &win, &doStore, &b, &n)
		drain(0)
		for r := range 2 {
			got := read(r, tabs[r].Windows[0].Base)
			if doStore == 0 {
				storeCtrl[r] = mismatches(got, stored)
				if z := mismatches(got, zero); z != 0 {
					t.Errorf("rank %d: no-store control changed %d words", r, z)
				}
			} else {
				storeBad[r] = mismatches(got, stored)
			}
		}
	}
	t.Logf("multimem.st from rank 0: %d/%d and %d/%d words wrong on ranks 0 and 1; no-store control left %d and %d words unwritten",
		storeBad[0], words, storeBad[1], words, storeCtrl[0], storeCtrl[1])
	if storeBad != [2]int{} {
		t.Errorf("multimem.st from rank 0 missed words: %v", storeBad)
	}

	// Reduce both ranks' words, then with rank 1's zeroed.
	contrib := func(r int) func(i int) float32 { return func(i int) float32 { return float32((r + 1) * (i + 1)) } }
	sum := func(i int) float32 { return contrib(0)(i) + contrib(1)(i) }
	var reduceBad, reduce4Bad, ctrlBad [2]int
	fill(0, contrib(0))
	fill(1, contrib(1))
	for r := range 2 {
		current(r)
		launch(t, ks[r].reduce, 4, 256, ks[r].s, &ks[r].tab, &win, &ks[r].out, &n)
		drain(r)
		reduceBad[r] = mismatches(read(r, ks[r].out), sum)
		current(r)
		launch(t, ks[r].reduce4, 4, 64, ks[r].s, &ks[r].tab, &win, &ks[r].out, &n4)
		drain(r)
		reduce4Bad[r] = mismatches(read(r, ks[r].out), sum)
	}
	fill(1, zero)
	for r := range 2 {
		current(r)
		launch(t, ks[r].reduce, 4, 256, ks[r].s, &ks[r].tab, &win, &ks[r].out, &n)
		drain(r)
		got := read(r, ks[r].out)
		ctrlBad[r] = mismatches(got, sum)
		if m := mismatches(got, contrib(0)); m != 0 {
			t.Errorf("rank %d: reduction with rank 1 zeroed differs from rank 0's words in %d places", r, m)
		}
	}
	t.Logf("multimem.ld_reduce sum of 2 ranks: %v wrong (v4 %v) of %d; control with rank 1 zeroed differed from the sum in %v",
		reduceBad, reduce4Bad, words, ctrlBad)
	if reduceBad != [2]int{} || reduce4Bad != [2]int{} {
		t.Errorf("multimem.ld_reduce mismatches: scalar %v, v4 %v", reduceBad, reduce4Bad)
	}

	if err := cudaliveness.Assert(
		cudaliveness.Planted{Site: "rank 0 window under a no-store multicast launch", Reported: storeCtrl[0], Ran: true},
		cudaliveness.Planted{Site: "rank 1 window under a no-store multicast launch", Reported: storeCtrl[1], Ran: true},
		cudaliveness.Planted{Site: "rank 0 reduction with rank 1 zeroed", Reported: ctrlBad[0], Ran: true},
		cudaliveness.Planted{Site: "rank 1 reduction with rank 1 zeroed", Reported: ctrlBad[1], Ran: true},
	); err != nil {
		t.Fatal(err)
	}
}
