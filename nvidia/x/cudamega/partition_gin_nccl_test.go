package cudamega_test

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"math"
	"os"
	"runtime"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"
	"unsafe"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/nccl"
	"github.com/tmc/lib/nvidia/nvrtc"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cudaerrors"
	"github.com/tmc/lib/nvidia/x/cudaliveness"
	"github.com/tmc/lib/nvidia/x/cudalock"
	"github.com/tmc/lib/nvidia/x/cudamega"
	"github.com/tmc/lib/nvidia/x/cudaprofile"
	"github.com/tmc/lib/nvidia/x/nccldev"
	"github.com/tmc/lib/nvidia/x/nccldev/ncclboot"
)

func ginTestProgram(t *testing.T) *cudamega.PartitionedProgram {
	t.Helper()
	split := cudamega.RoleSplit{
		TrainSMs:      36,
		ServeSMs:      8,
		SimSMs:        4,
		BlocksPerSM:   1,
		ThreadsPerCTA: 128,
	}
	prog, err := cudamega.DefaultPartitionedProgram(split, 8, 6, 4)
	if err != nil {
		t.Fatalf("DefaultPartitionedProgram: %v", err)
	}
	return prog
}

func ginTestSpec(backend cudamega.GINBackend) cudamega.GINCollectiveSpec {
	return cudamega.GINCollectiveSpec{
		Desc:             nccldev.GinDescriptor{SignalCount: 4, CounterCount: 2},
		NRanks:           2,
		PeerRank:         1,
		DataWindowSlot:   0,
		SignalWindowSlot: 1,
		Backend:          backend,
	}
}

// TestGINBackendSource checks that each backend's source calls its own GIN
// primitives and none of the other's.
func TestGINBackendSource(t *testing.T) {
	prog := ginTestProgram(t)
	loopbackCalls := []string{"ginLoopbackPutSignal(", "ginLoopbackWaitSignal(", "ginLoopbackFlush("}
	ncclCalls := []string{
		`#include "nccldev.h"`,
		"ncclGin_C_init(",
		"ncclGinPut(",
		"ncclGinSignalInc",
		"ncclGinReadSignal(",
		"ncclGinWaitSignal(",
		"ncclGinFlush(",
		"const ncclDevComm* __restrict__ gin_comm",
		"unsigned int gin_put_enable",
	}
	tests := []struct {
		backend   cudamega.GINBackend
		want, not []string
	}{
		{cudamega.BackendLoopback, loopbackCalls, ncclCalls},
		{cudamega.BackendNCCLGin, ncclCalls, loopbackCalls},
	}
	for _, tt := range tests {
		t.Run(tt.backend.String(), func(t *testing.T) {
			src, entry, err := prog.GINKernelSource(ginTestSpec(tt.backend))
			if err != nil {
				t.Fatal(err)
			}
			if entry != "cudamega_partitioned_tri_worker_gin" {
				t.Errorf("entry = %q", entry)
			}
			for _, s := range tt.want {
				if !strings.Contains(src, s) {
					t.Errorf("source missing %q", s)
				}
			}
			for _, s := range tt.not {
				if strings.Contains(src, s) {
					t.Errorf("source contains %q", s)
				}
			}
			for _, s := range []string{"const nccldevGinDesc* gdesc", "cudaprofile_range_start(180u)", "cudaprofile_range_start(280u)"} {
				if !strings.Contains(src, s) {
					t.Errorf("source missing %q", s)
				}
			}
		})
	}
}

// TestGINBackendRefusal checks that each launcher refuses the other's
// backend and that the NCCL launcher refuses missing resources and an
// unsupported GIN capability, all without a GPU.
func TestGINBackendRefusal(t *testing.T) {
	prog := ginTestProgram(t)
	in := func() ([]float32, []int32, []int32) { return []float32{1}, []int32{1}, []int32{1} }

	w, d, p := in()
	_, err := cudamega.LaunchPartitionedProgramGIN(context.Background(), nil, nil, "sm_90a", prog,
		ginTestSpec(cudamega.BackendNCCLGin), cudaprofile.Config{}, w, d, p)
	if err == nil || !strings.Contains(err.Error(), "LaunchPartitionedProgramNCCLGin") {
		t.Errorf("LaunchPartitionedProgramGIN(BackendNCCLGin) = %v, want refusal naming LaunchPartitionedProgramNCCLGin", err)
	}

	_, err = cudamega.LaunchPartitionedProgramNCCLGin(context.Background(), nil, nil, "sm_90a", prog,
		ginTestSpec(cudamega.BackendLoopback), cudamega.GINResources{}, cudaprofile.Config{}, w, d, p)
	if err == nil || !strings.Contains(err.Error(), "nccl-gin") {
		t.Errorf("LaunchPartitionedProgramNCCLGin(BackendLoopback) = %v, want backend refusal", err)
	}

	_, err = cudamega.LaunchPartitionedProgramNCCLGin(context.Background(), nil, nil, "sm_90a", prog,
		ginTestSpec(cudamega.BackendNCCLGin), cudamega.GINResources{}, cudaprofile.Config{}, w, d, p)
	if err == nil || !strings.Contains(err.Error(), "device communicator session") {
		t.Errorf("LaunchPartitionedProgramNCCLGin without a session = %v, want refusal", err)
	}

	for _, spec := range []cudamega.GINCollectiveSpec{
		func() cudamega.GINCollectiveSpec { s := ginTestSpec(cudamega.BackendNCCLGin); s.NRanks = 0; return s }(),
		func() cudamega.GINCollectiveSpec {
			s := ginTestSpec(cudamega.BackendNCCLGin)
			s.Desc.SignalCount = 1
			s.PeerRank = 0
			return s
		}(),
		func() cudamega.GINCollectiveSpec { s := ginTestSpec(cudamega.BackendNCCLGin); s.Backend = 7; return s }(),
	} {
		if err := spec.Validate(); err == nil {
			t.Errorf("Validate(%+v) = nil, want error", spec)
		}
	}

	caps := []struct {
		name string
		c    nccldev.GinCapability
		ok   bool
	}{
		{"none", nccldev.GinCapability{HostRMASupport: true}, false},
		{"railed only", nccldev.GinCapability{RailedGinType: nccl.GinTypeProxy}, false},
		{"gdaki", nccldev.GinCapability{GinType: nccl.GinTypeGdaki, GDAKISupported: true}, true},
		{"proxy", nccldev.GinCapability{GinType: nccl.GinTypeProxy, ProxySupported: true}, true},
	}
	for _, tc := range caps {
		err := cudamega.RequireGIN(tc.c)
		if tc.ok != (err == nil) {
			t.Errorf("RequireGIN(%s) = %v, want ok=%t", tc.name, err, tc.ok)
		}
		if err != nil && !errors.Is(err, cudaerrors.ErrUnsupported) {
			t.Errorf("RequireGIN(%s) = %v, want ErrUnsupported", tc.name, err)
		}
	}
}

// TestLinkNCCLGinKernel compiles the BackendNCCLGin worker with NVRTC and
// links it with libnccl_device.ltoir into a CUBIN for each architecture in
// NCCLDEV_LINK_ARCHS (default sm_90a,sm_100a). The control links the same
// source without the device library, which must leave the NCCL calls
// unresolved. It needs no GPU; set NCCLDEV_LINK_TEST=1.
func TestLinkNCCLGinKernel(t *testing.T) {
	if os.Getenv("NCCLDEV_LINK_TEST") != "1" {
		t.Skip("set NCCLDEV_LINK_TEST=1 to link against the NCCL device library")
	}
	tc, err := nccldev.FindToolchain()
	if err != nil {
		t.Fatal(err)
	}
	prog := ginTestProgram(t)
	src, entry, err := prog.GINKernelSource(ginTestSpec(cudamega.BackendNCCLGin))
	if err != nil {
		t.Fatal(err)
	}
	archs := []string{nccldev.FormatComputeArch(9, 0), nccldev.FormatComputeArch(10, 0)}
	if v := os.Getenv("NCCLDEV_LINK_ARCHS"); v != "" {
		archs = strings.Split(v, ",")
	}
	for _, arch := range archs {
		cubin, err := tc.CompileAndLink(src, arch)
		if err != nil {
			t.Fatalf("%s: %v", arch, err)
		}
		if !bytes.Contains(cubin, []byte(entry)) {
			t.Fatalf("%s: %d-byte cubin has no %s symbol", arch, len(cubin), entry)
		}
		t.Logf("%s: linked %d-byte cubin with %s", arch, len(cubin), entry)
	}
	alone := tc
	alone.LTOIR = ""
	_, err = alone.CompileAndLink(src, archs[0])
	if err == nil || !strings.Contains(err.Error(), "Unresolved extern function") {
		t.Fatalf("%s without the device library: %v, want unresolved extern function", archs[0], err)
	}
	first, _, _ := strings.Cut(err.Error(), "\n")
	t.Logf("%s without the device library: %s", archs[0], first)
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

// A ginTestRank is one communicator rank TestNativeNCCLGinTwoRank drives.
type ginTestRank struct {
	rank int // world rank
	dev  *cuda.Device
	comm nccl.Comm
	arch string
}

// openGinTestRanks returns the ranks this process drives and the world
// size. Under nccllaunch (NCCLBOOT_NRANKS set) that is the one rank
// ncclboot.InitComm creates; otherwise both ranks of nccl.InitAll over
// devices 0 and 1. It returns nil and the reason when there are too few
// devices or ranks.
func openGinTestRanks(t *testing.T) ([]*ginTestRank, int, string) {
	t.Helper()
	newRank := func(rank, ordinal int, comm nccl.Comm) *ginTestRank {
		t.Helper()
		d, err := cuda.NewDevice(ordinal)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { d.Close() })
		maj, _ := d.Raw().Attribute(driver.DevAttrComputeCapabilityMajor)
		min, _ := d.Raw().Attribute(driver.DevAttrComputeCapabilityMinor)
		return &ginTestRank{rank: rank, dev: d, comm: comm, arch: nccldev.FormatComputeArch(int(maj), int(min))}
	}
	if os.Getenv("NCCLBOOT_NRANKS") != "" {
		cfg, err := ncclboot.ConfigFromEnv(os.Getenv)
		if err != nil {
			t.Fatal(err)
		}
		if cfg.NRanks < 2 || cfg.NRanks%2 != 0 {
			return nil, 0, fmt.Sprintf("GIN pairs ranks: needs an even number of ranks, launch has %d", cfg.NRanks)
		}
		ctx := context.Background()
		if dl, ok := t.Deadline(); ok {
			var cancel context.CancelFunc
			ctx, cancel = context.WithDeadline(ctx, dl)
			defer cancel()
		}
		r, err := ncclboot.InitComm(ctx, cfg)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() {
			if err := r.Close(); err != nil {
				t.Errorf("close rank: %v", err)
			}
		})
		t.Logf("ncclboot: rank %d of %d on device %d, launch %s", cfg.Rank, cfg.NRanks, cfg.LocalRank, cfg.LaunchID)
		return []*ginTestRank{newRank(cfg.Rank, cfg.LocalRank, r.Comm)}, cfg.NRanks, ""
	}
	n, err := driver.DeviceGetCount()
	if err != nil {
		t.Fatal(err)
	}
	if n < 2 {
		return nil, 0, fmt.Sprintf("two-rank GIN needs 2 GPUs, have %d; or run one process per rank with nccllaunch", n)
	}
	ranks := []*ginTestRank{newRank(0, 0, 0), newRank(1, 1, 0)}
	comms, err := nccl.InitAll([]int32{0, 1})
	if err != nil {
		t.Fatalf("InitAll([0, 1]): %v", err)
	}
	for i, k := range ranks {
		k.comm = comms[i]
	}
	t.Cleanup(func() {
		for i, err := range perGinRank(ranks, func(k *ginTestRank) error { return k.comm.Destroy() }) {
			if err != nil {
				t.Errorf("rank %d destroy: %v", ranks[i].rank, err)
			}
		}
	})
	return ranks, 2, ""
}

// perGinRank runs f for each rank concurrently, each on its own locked
// thread with its device's context current, and returns their errors.
// Collective NCCL calls need every local rank to enter them at once.
func perGinRank(ranks []*ginTestRank, f func(k *ginTestRank) error) []error {
	errs := make([]error, len(ranks))
	var wg sync.WaitGroup
	for i, k := range ranks {
		wg.Add(1)
		go func() {
			defer wg.Done()
			runtime.LockOSThread()
			defer runtime.UnlockOSThread()
			errs[i] = k.dev.WithContext(func() error { return f(k) })
		}()
	}
	wg.Wait()
	return errs
}

// ginAllReduce reduces v(k) with op over every rank of the communicator
// and returns the result, which every rank computes alike. A one-element
// all-reduce is also a host barrier.
func ginAllReduce(ranks []*ginTestRank, op nccl.RedOp, v func(k *ginTestRank) int64) (int64, error) {
	out := make([]int64, len(ranks))
	errs := perGinRank(ranks, func(k *ginTestRank) error {
		i := slices.Index(ranks, k)
		out[i] = v(k)
		buf, err := driver.MemAllocBytes(8)
		if err != nil {
			return err
		}
		defer buf.Free()
		if err := buf.CopyFromHostPtr(unsafe.Pointer(&out[i]), 8); err != nil {
			return err
		}
		s, err := driver.NewStream(driver.StreamNonBlocking)
		if err != nil {
			return err
		}
		defer s.Close()
		if err := k.comm.AllReduce(buf, buf, 1, nccl.Int64, op, s); err != nil {
			return fmt.Errorf("all-reduce: %w", err)
		}
		if err := s.Synchronize(); err != nil {
			return fmt.Errorf("all-reduce: %w", err)
		}
		return buf.CopyToHostPtr(unsafe.Pointer(&out[i]), 8)
	})
	if err := errors.Join(errs...); err != nil {
		return 0, err
	}
	return out[0], nil
}

// TestNativeNCCLGinTwoRank runs the BackendNCCLGin megakernel on pairs of
// ranks of one communicator: rank r and rank (r+n/2) mod n of n are peers.
// Each rank's first train and serve task of every step puts a rank-tagged
// word into the peer's data window with a signal and waits for the peer's.
// A no-put control runs first: its waits must all time out and every
// window must stay zero. The positive run must then see no timeouts and
// every word the peer sent.
//
// Without NCCLBOOT_NRANKS it drives ranks 0 and 1 on devices 0 and 1 of
// one process. Under nccllaunch each process drives its own rank and
// checks what it received; across two hosts with -gpus-per-host g, rank
// r's peer is on the other host.
//
// It needs NCCLDEV_NATIVE_TEST=1, an inherited GPU lock, two GPUs or an
// even number of launched ranks, and a communicator with an active GIN
// backend on every rank. Without one it checks that the launcher refuses
// with ErrUnsupported on the real communicator and skips;
// NCCLDEV_REQUIRE_GIN=1 turns every skip into a failure.
func TestNativeNCCLGinTwoRank(t *testing.T) {
	const require = "NCCLDEV_REQUIRE_GIN"
	if os.Getenv("NCCLDEV_NATIVE_TEST") != "1" {
		skipOrRequire(t, require, "set NCCLDEV_NATIVE_TEST=1 to run the two-rank NCCL GIN megakernel")
	}
	var err error
	for range 20 { // ranks of one host start together and may find the lock guard busy
		if _, err = cudalock.Inherited(os.Getenv); err == nil {
			break
		}
		time.Sleep(50 * time.Millisecond)
	}
	if err != nil {
		t.Fatalf("native gate open without inherited gpu lock: %v", err)
	}
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	if err := driver.Load(""); err != nil {
		t.Fatalf("load cuda driver: %v", err)
	}
	if err := nvrtc.Load(""); err != nil {
		t.Fatalf("load nvrtc: %v", err)
	}
	if err := driver.Init(0); err != nil {
		t.Fatal(err)
	}
	ranks, nranks, reason := openGinTestRanks(t)
	if ranks == nil {
		skipOrRequire(t, require, "%s", reason)
	}
	peerOf := func(r int) int { return (r + nranks/2) % nranks }

	caps := make([]nccldev.GinCapability, len(ranks))
	local := true
	for i, k := range ranks {
		err := k.dev.WithContext(func() error {
			var err error
			caps[i], err = nccldev.QueryGinCapability(k.comm)
			return err
		})
		if err != nil {
			t.Fatalf("rank %d: %v", k.rank, err)
		}
		t.Logf("rank %d (%s): GIN type %v supported %t host RMA %t gdaki %t proxy %t; peer rank %d",
			k.rank, k.arch, caps[i].GinType, caps[i].Supported(), caps[i].HostRMASupport, caps[i].GDAKISupported, caps[i].ProxySupported, peerOf(k.rank))
		local = local && cudamega.RequireGIN(caps[i]) == nil
	}
	// Every rank must agree: the session requirements below differ with
	// and without GIN, and DevCommCreate is collective.
	n, err := ginAllReduce(ranks, nccl.Min, func(*ginTestRank) int64 {
		if local {
			return 1
		}
		return 0
	})
	if err != nil {
		t.Fatalf("agree on GIN support: %v", err)
	}
	supported := n == 1

	reqs := nccldev.Requirements{LsaBarriers: 1}
	if supported {
		reqs.GinSignals, reqs.GinContexts = 4, 1
	}
	tabs := make([]*nccldev.WindowTable, len(ranks))
	sess := make([]*nccldev.DevCommSession, len(ranks))
	setup := perGinRank(ranks, func(k *ginTestRank) error {
		i := slices.Index(ranks, k)
		var err error
		if tabs[i], err = nccldev.NewWindowTable(k.comm, 4096); err != nil {
			return err
		}
		if sess[i], err = nccldev.NewDevCommSession(k.comm, reqs); err != nil {
			return err
		}
		tabs[i].BindSession(sess[i])
		return nil
	})
	t.Cleanup(func() {
		perGinRank(ranks, func(k *ginTestRank) error {
			i := slices.Index(ranks, k)
			var errs []error
			if sess[i] != nil {
				errs = append(errs, sess[i].Close())
			}
			if tabs[i] != nil {
				errs = append(errs, tabs[i].Close())
			}
			return errors.Join(errs...)
		})
	})
	for i, err := range setup {
		if err != nil {
			t.Fatalf("rank %d setup: %v", ranks[i].rank, err)
		}
	}

	tc, err := nccldev.FindToolchain()
	if err != nil {
		t.Fatal(err)
	}
	prog := ginTestProgram(t)
	initWeights := make([]float32, 64)
	for i := range initWeights {
		initWeights[i] = float32(math.Sin(float64(i+1)*0.23)) * 0.4
	}
	dataTokens := make([]int32, 32)
	for i := range dataTokens {
		dataTokens[i] = int32((i*7 + 5) % 31)
	}
	promptTokens := []int32{3, 11, 7, 19, 23, 5, 13, 29}

	specs := make([]cudamega.GINCollectiveSpec, len(ranks))
	for i, k := range ranks {
		desc, err := sess[i].GinDescriptor(0, 0)
		if err != nil {
			t.Fatal(err)
		}
		if !supported {
			desc.SignalCount = 4
		}
		specs[i] = cudamega.GINCollectiveSpec{
			Desc:             desc,
			NRanks:           uint32(nranks),
			PeerRank:         uint32(peerOf(k.rank)),
			DataWindowSlot:   0,
			SignalWindowSlot: 1,
			Backend:          cudamega.BackendNCCLGin,
		}
	}

	launch := func(i int, disablePut bool) (*cudamega.GINReceipt, error) {
		k := ranks[i]
		stream, err := k.dev.NewStream()
		if err != nil {
			return nil, err
		}
		defer stream.Close()
		ctx, cancel := context.WithTimeout(context.Background(), 2*time.Minute)
		defer cancel()
		return cudamega.LaunchPartitionedProgramNCCLGin(ctx, k.dev, stream, k.arch, prog, specs[i],
			cudamega.GINResources{Comm: k.comm, Session: sess[i], Windows: tabs[i], Toolchain: tc, DisablePut: disablePut},
			cudaprofile.Config{Rings: 64, Capacity: 4096}, initWeights, dataTokens, promptTokens)
	}

	if !supported {
		_, err := launch(0, false)
		t.Logf("NCCL GIN launch on a communicator without GIN: %v", err)
		if err := cudaliveness.Assert(cudaliveness.Refused{
			Site:     "BackendNCCLGin launch on a communicator without an active GIN backend",
			Rejected: errors.Is(err, cudaerrors.ErrUnsupported),
			Ran:      true,
		}); err != nil {
			t.Fatal(err)
		}
		skipOrRequire(t, require, "no active GIN backend on every rank (rank %d type %v, supported %t, host RMA %t); the BackendNCCLGin path is compiled/linked, never executed over a network",
			ranks[0].rank, caps[0].GinType, caps[0].Supported(), caps[0].HostRMASupport)
	}

	runArm := func(disablePut bool) []*cudamega.GINReceipt {
		t.Helper()
		for i, err := range perGinRank(ranks, func(k *ginTestRank) error {
			w := tabs[slices.Index(ranks, k)].Windows[0]
			if err := w.Base.MemsetD8(0, w.Size); err != nil {
				return err
			}
			return driver.CtxSynchronize()
		}) {
			if err != nil {
				t.Fatalf("rank %d zero window: %v", ranks[i].rank, err)
			}
		}
		// No rank may put before its peer has zeroed its window.
		if _, err := ginAllReduce(ranks, nccl.Sum, func(*ginTestRank) int64 { return 0 }); err != nil {
			t.Fatalf("barrier: %v", err)
		}
		got := make([]*cudamega.GINReceipt, len(ranks))
		errs := make([]error, len(ranks))
		var wg sync.WaitGroup
		for i := range ranks {
			wg.Add(1)
			go func() {
				defer wg.Done()
				runtime.LockOSThread()
				defer runtime.UnlockOSThread()
				got[i], errs[i] = launch(i, disablePut)
			}()
		}
		wg.Wait()
		for i, err := range errs {
			if err != nil {
				t.Fatalf("rank %d launch (disablePut=%t): %v", ranks[i].rank, disablePut, err)
			}
		}
		return got
	}

	waits := int64(prog.TrainSteps + prog.ServeTokens)
	ctrl := runArm(true)
	var ctrlTimeouts int64
	for i, rc := range ctrl {
		nonzero := 0
		for _, w := range rc.Received {
			if w != 0 {
				nonzero++
			}
		}
		t.Logf("rank %d no-put control: %d/%d waits timed out, %d nonzero received words", ranks[i].rank, rc.WaitTimeouts, waits, nonzero)
		if nonzero != 0 {
			t.Errorf("rank %d no-put control received %d nonzero words", ranks[i].rank, nonzero)
		}
		ctrlTimeouts += int64(rc.WaitTimeouts)
	}

	pos := runArm(false)
	for i, rc := range pos {
		r, peer := ranks[i].rank, uint32(peerOf(ranks[i].rank))
		bad := 0
		for s := range prog.TrainSteps {
			if want := 0x47000000 | peer<<16 | (s + 1); rc.Received[s%64] != want {
				bad++
				t.Errorf("rank %d train word %d = %#x, want %#x", r, s, rc.Received[s%64], want)
			}
		}
		for k := range prog.ServeTokens {
			if want := 0x53000000 | peer<<16 | (k + 1); rc.Received[64+k%64] != want {
				bad++
				t.Errorf("rank %d serve word %d = %#x, want %#x", r, k, rc.Received[64+k%64], want)
			}
		}
		t.Logf("rank %d positive: %d timeouts, %d/%d words from rank %d, final loss %g",
			r, rc.WaitTimeouts, waits-int64(bad), waits, peer, rc.Run.FinalLoss)
		if rc.WaitTimeouts != 0 {
			t.Errorf("rank %d positive run had %d wait timeouts", r, rc.WaitTimeouts)
		}
	}

	if err := cudaliveness.Assert(cudaliveness.Counted{
		Site: "GIN waits timing out with no puts on any rank this process drives",
		Want: int64(len(ranks)) * waits,
		Got:  ctrlTimeouts,
		Why:  "each rank waits once per train step and once per serve token",
		Ran:  true,
	}); err != nil {
		t.Fatal(err)
	}
}
