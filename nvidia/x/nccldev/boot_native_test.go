package nccldev

import (
	"context"
	"errors"
	"fmt"
	"os"
	"runtime"
	"sync"
	"testing"
	"time"
	"unsafe"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/nccl"
	"github.com/tmc/lib/nvidia/x/cudaliveness"
	"github.com/tmc/lib/nvidia/x/cudalock"
	"github.com/tmc/lib/nvidia/x/nccldev/ncclboot"
)

// A testRank is one NCCL rank this test process drives.
type testRank struct {
	rank   int // world rank
	nranks int
	local  int    // device ordinal on this host
	launch string // NCCLBOOT_LAUNCH_ID under nccllaunch
	dev    driver.Device
	ctx    driver.Context
	comm   nccl.Comm
	arch   string
}

// multiProcess reports whether nccllaunch started this process as one rank
// of a multi-process communicator.
func multiProcess() bool { return os.Getenv("NCCLBOOT_NRANKS") != "" }

// skipUnderLauncher skips a test that creates its communicator in one
// process, since under nccllaunch every rank's process would run it.
func skipUnderLauncher(t *testing.T) {
	t.Helper()
	if multiProcess() {
		t.Skip("single-process test; NCCLBOOT_NRANKS is set")
	}
}

// requireInheritedLock fails unless an ancestor holds the GPU lock. Ranks
// of one host start together, and cudalock.Inherited reports a busy guard
// as not inherited, so it retries briefly.
func requireInheritedLock(t *testing.T) {
	t.Helper()
	var err error
	for range 20 {
		if _, err = cudalock.Inherited(os.Getenv); err == nil {
			return
		}
		time.Sleep(50 * time.Millisecond)
	}
	t.Fatalf("native gate open without inherited gpu lock: %v", err)
}

// openRanks returns the ranks this process drives. Under nccllaunch
// (NCCLBOOT_NRANKS set) that is the one rank ncclboot.InitComm creates on
// device NCCLBOOT_LOCAL_RANK. Otherwise it is ndev ranks on devices
// 0..ndev-1 created with nccl.InitAll. It skips unless
// NCCLDEV_NATIVE_TEST=1, on a host with fewer than ndev devices, and in a
// launch of fewer than ndev ranks. It requires an inherited GPU lock.
func openRanks(t *testing.T, ndev int) []*testRank {
	t.Helper()
	ranks, reason := tryOpenRanks(t, ndev)
	if ranks == nil {
		t.Skip(reason)
	}
	return ranks
}

// tryOpenRanks is openRanks, but returns nil and the reason instead of
// skipping when there are too few devices or ranks. Every rank of a launch
// returns the same.
func tryOpenRanks(t *testing.T, ndev int) ([]*testRank, string) {
	t.Helper()
	if os.Getenv("NCCLDEV_NATIVE_TEST") != "1" {
		t.Skip("set NCCLDEV_NATIVE_TEST=1 to run native NCCL tests")
	}
	requireInheritedLock(t)
	runtime.LockOSThread()
	t.Cleanup(runtime.UnlockOSThread)
	if multiProcess() {
		rk := bootRank(t)
		if rk.nranks < ndev {
			return nil, fmt.Sprintf("needs %d ranks, launch has %d", ndev, rk.nranks)
		}
		return []*testRank{rk}, ""
	}
	if err := driver.Init(0); err != nil {
		t.Fatal(err)
	}
	n, err := driver.DeviceGetCount()
	if err != nil {
		t.Fatal(err)
	}
	if n < ndev {
		return nil, fmt.Sprintf("needs %d GPUs, have %d; or run one process per rank with nccllaunch", ndev, n)
	}
	ranks := make([]*testRank, ndev)
	devs := make([]int32, ndev)
	for r := range ranks {
		rk := &testRank{rank: r, nranks: ndev, local: r}
		if rk.dev, err = driver.DeviceGet(r); err != nil {
			t.Fatal(err)
		}
		if rk.ctx, err = rk.dev.PrimaryCtxRetain(); err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { rk.dev.PrimaryCtxRelease() })
		rk.arch = deviceArch(t, rk.dev)
		ranks[r], devs[r] = rk, int32(r)
	}
	comms, err := nccl.InitAll(devs)
	if err != nil {
		t.Fatalf("InitAll(%v): %v", devs, err)
	}
	for r, rk := range ranks {
		rk.comm = comms[r]
	}
	t.Cleanup(func() {
		if err := forRanks(ranks, func(rk *testRank) error { return rk.comm.Destroy() }); err != nil {
			t.Errorf("destroy communicators: %v", err)
		}
	})
	return ranks, ""
}

// bootRank creates this process's rank with ncclboot.InitComm.
func bootRank(t *testing.T) *testRank {
	t.Helper()
	cfg, err := ncclboot.ConfigFromEnv(os.Getenv)
	if err != nil {
		t.Fatal(err)
	}
	ctx := context.Background()
	if dl, ok := t.Deadline(); ok {
		var cancel context.CancelFunc
		ctx, cancel = context.WithDeadline(ctx, dl)
		defer cancel()
	}
	start := time.Now()
	r, err := ncclboot.InitComm(ctx, cfg)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := r.Close(); err != nil {
			t.Errorf("close rank: %v", err)
		}
	})
	rk := &testRank{rank: cfg.Rank, nranks: cfg.NRanks, local: cfg.LocalRank, launch: cfg.LaunchID,
		dev: r.Device, ctx: r.Context, comm: r.Comm}
	rk.arch = deviceArch(t, rk.dev)
	t.Logf("ncclboot: rank %d of %d on device %d (%s), launch %s, init %v",
		cfg.Rank, cfg.NRanks, cfg.LocalRank, rk.arch, cfg.LaunchID, time.Since(start).Round(time.Millisecond))
	return rk
}

func deviceArch(t *testing.T, dev driver.Device) string {
	t.Helper()
	return FormatComputeArch(attr(t, dev, driver.DevAttrComputeCapabilityMajor), attr(t, dev, driver.DevAttrComputeCapabilityMinor))
}

// forRanks runs f for each rank concurrently, each on its own locked
// thread with the rank's context current, and joins the errors. NCCL
// collectives need every local rank to enter them at once.
func forRanks(ranks []*testRank, f func(*testRank) error) error {
	errs := make([]error, len(ranks))
	var wg sync.WaitGroup
	for i, rk := range ranks {
		wg.Add(1)
		go func() {
			defer wg.Done()
			runtime.LockOSThread()
			defer runtime.UnlockOSThread()
			if err := rk.ctx.SetCurrent(); err != nil {
				errs[i] = fmt.Errorf("rank %d: set context: %w", rk.rank, err)
				return
			}
			if err := f(rk); err != nil {
				errs[i] = fmt.Errorf("rank %d: %w", rk.rank, err)
			}
		}()
	}
	wg.Wait()
	return errors.Join(errs...)
}

// hostBarrier returns once every rank of the communicator has called it:
// a one-element all-reduce, waited for on the host. The calling thread must
// have rk's context current.
func hostBarrier(rk *testRank, timeout time.Duration) error {
	buf, err := driver.MemAllocBytes(4)
	if err != nil {
		return err
	}
	defer buf.Free()
	s, err := driver.NewStream(driver.StreamNonBlocking)
	if err != nil {
		return err
	}
	defer s.Close()
	if err := rk.comm.AllReduce(buf, buf, 1, nccl.Float32, nccl.Sum, s); err != nil {
		return fmt.Errorf("barrier all-reduce: %w", err)
	}
	if err := waitStream(s, timeout); err != nil {
		return fmt.Errorf("barrier: %w", err)
	}
	return nil
}

// waitStream polls s until its work completes, fails, or timeout passes.
func waitStream(s driver.Stream, timeout time.Duration) error {
	for start := time.Now(); ; time.Sleep(50 * time.Microsecond) {
		err := s.Query()
		if err == nil {
			return nil
		}
		if !errors.Is(err, driver.ErrNotReady) {
			return err
		}
		if time.Since(start) > timeout {
			return fmt.Errorf("not complete after %v", timeout)
		}
	}
}

// allReduce reduces v(rk) with op over every rank of the communicator and
// returns the result, which every rank computes alike. The ranks this
// process drives take part concurrently, as forRanks runs them.
func allReduce(ranks []*testRank, op nccl.RedOp, v func(*testRank) int64) (int64, error) {
	out := make([]int64, len(ranks))
	err := forRanks(ranks, func(rk *testRank) error {
		x := v(rk)
		buf, err := devCopy(unsafe.Slice((*byte)(unsafe.Pointer(&x)), 8))
		if err != nil {
			return err
		}
		defer buf.Free()
		s, err := driver.NewStream(driver.StreamNonBlocking)
		if err != nil {
			return err
		}
		defer s.Close()
		if err := rk.comm.AllReduce(buf, buf, 1, nccl.Int64, op, s); err != nil {
			return fmt.Errorf("all-reduce: %w", err)
		}
		if err := waitStream(s, 30*time.Second); err != nil {
			return fmt.Errorf("all-reduce: %w", err)
		}
		if err := buf.CopyToHostPtr(unsafe.Pointer(&x), 8); err != nil {
			return err
		}
		for i := range ranks {
			if ranks[i] == rk {
				out[i] = x
			}
		}
		return nil
	})
	if err != nil {
		return 0, err
	}
	return out[0], nil
}

// anyRank reports whether f is true on any rank of the communicator.
func anyRank(ranks []*testRank, f func(*testRank) bool) (bool, error) {
	n, err := allReduce(ranks, nccl.Max, func(rk *testRank) int64 {
		if f(rk) {
			return 1
		}
		return 0
	})
	return n != 0, err
}

// lsaProbeRank is one rank's resources for twoRankProbeSource.
type lsaProbeRank struct {
	*testRank
	tab  *WindowTable
	sess *DevCommSession
}

type lsaProbeResult struct {
	words []uint32
	meta  [5]uint64
}

// TestNativeMultiProcessLSAWrite is TestNativeTwoRank's LSA write, in one
// process per rank: world rank 0 writes 0xCAFE0000+i through its LSA peer
// pointer into rank 1's window, both pass an LSA barrier, and rank 1 reads
// the words back through its own and rank 0's mapping. A negative control
// with no write runs first and must not read the pattern. Ranks 0 and 1
// must be LSA peers (on one host); further ranks, on this host or others,
// only take part in the barriers.
//
// Without NCCLBOOT_NRANKS it runs the same body with two ranks in this
// process, created with nccl.InitAll. Under nccllaunch:
//
//	nccllaunch -gpus-per-host 2 -env NCCLDEV_NATIVE_TEST=1 -- \
//		./nccldev.test -test.run TestNativeMultiProcessLSAWrite -test.v
func TestNativeMultiProcessLSAWrite(t *testing.T) {
	ranks := openRanks(t, 2)
	tc, err := FindToolchain()
	if err != nil {
		t.Fatal(err)
	}
	logToolchainProvenance(t, tc)
	cubin, err := tc.CompileAndLink(twoRankProbeSource, ranks[0].arch)
	if err != nil {
		t.Fatalf("CompileAndLink(twoRankProbeSource, %s): %v", ranks[0].arch, err)
	}

	probes := make([]*lsaProbeRank, len(ranks))
	for i, rk := range ranks {
		probes[i] = &lsaProbeRank{testRank: rk}
	}
	byRank := func(f func(*lsaProbeRank) error) error {
		return forRanks(ranks, func(rk *testRank) error {
			for _, p := range probes {
				if p.testRank == rk {
					return f(p)
				}
			}
			return fmt.Errorf("no probe for rank %d", rk.rank)
		})
	}
	setupErr := byRank(func(p *lsaProbeRank) error {
		tab, err := NewWindowTable(p.comm, 64<<10)
		if err != nil {
			return fmt.Errorf("NewWindowTable: %w", err)
		}
		p.tab = tab
		s, err := NewDevCommSession(p.comm, Requirements{LsaBarriers: 4})
		if err != nil {
			return fmt.Errorf("NewDevCommSession: %w", err)
		}
		p.sess = s
		tab.BindSession(s)
		return nil
	})
	t.Cleanup(func() {
		err := byRank(func(p *lsaProbeRank) error {
			var errs []error
			if p.sess != nil {
				errs = append(errs, p.sess.Close())
			}
			if p.tab != nil {
				errs = append(errs, p.tab.Close())
			}
			return errors.Join(errs...)
		})
		if err != nil {
			t.Errorf("close: %v", err)
		}
	})
	if setupErr != nil {
		t.Fatal(setupErr)
	}
	for _, p := range probes {
		w := p.tab.Windows[0]
		t.Logf("rank %d window 0: base=%#x lsa=%#x teamLsa=%+v teamWorld=%+v", p.rank, w.Base, w.Lsa, p.sess.Lsa, p.sess.World)
		if int(p.sess.World.NRanks) != p.nranks || int(p.sess.World.Rank) != p.rank {
			t.Fatalf("rank %d world team = %+v, want rank %d of %d", p.rank, p.sess.World, p.rank, p.nranks)
		}
		if p.rank < 2 && (p.sess.Lsa.NRanks < 2 || int(p.sess.Lsa.Rank) != p.rank) {
			t.Fatalf("rank %d LSA team = %+v: ranks 0 and 1 must be LSA peers 0 and 1 (put two GPUs on the first host)", p.rank, p.sess.Lsa)
		}
		if len(w.Lsa) != int(p.sess.Lsa.NRanks) || w.Lsa[p.sess.Lsa.Rank] == 0 {
			t.Fatalf("rank %d LSA pointers = %#x, want %d with our own nonzero", p.rank, w.Lsa, p.sess.Lsa.NRanks)
		}
	}

	const words = 128
	run := func(barIdx, doWrite int32) map[int]lsaProbeResult {
		t.Helper()
		var mu sync.Mutex
		out := make(map[int]lsaProbeResult)
		err := byRank(func(p *lsaProbeRank) error {
			res, err := p.run(cubin, barIdx, doWrite, words)
			if err != nil {
				return err
			}
			mu.Lock()
			out[p.rank] = res
			mu.Unlock()
			return nil
		})
		if err != nil {
			t.Fatalf("run(doWrite=%d): %v", doWrite, err)
		}
		return out
	}
	matches := func(ws []uint32) int {
		n := 0
		for i, w := range ws {
			if w == 0xCAFE0000+uint32(i) {
				n++
			}
		}
		return n
	}

	ctrl := run(0, 0)
	pos := run(1, 1)
	for _, p := range probes {
		got := pos[p.rank]
		w := p.tab.Windows[0]
		if got.meta[0] != uint64(p.rank) || got.meta[1] != uint64(p.nranks) || got.meta[2] != uint64(p.sess.Lsa.NRanks) {
			t.Fatalf("rank %d meta rank/nranks/lsaSize = %v, want [%d %d %d]", p.rank, got.meta[:3], p.rank, p.nranks, p.sess.Lsa.NRanks)
		}
		if len(w.Lsa) >= 2 && (driver.DevicePtr(got.meta[3]) != w.Lsa[0] || driver.DevicePtr(got.meta[4]) != w.Lsa[1]) {
			t.Fatalf("rank %d device peer pointers = (%#x, %#x), want host LSA (%#x, %#x)", p.rank, got.meta[3], got.meta[4], w.Lsa[0], w.Lsa[1])
		}
		if p.rank != 1 {
			t.Logf("rank %d: barriers and metadata ok; rank 1 verifies the write", p.rank)
			continue
		}
		ctrlMatched := matches(ctrl[1].words)
		t.Logf("negative control (doWrite=0): %d/%d words matched the pattern on rank 1", ctrlMatched, words)
		if ctrlMatched != 0 {
			t.Fatalf("negative control with doWrite=0 matched %d/%d pattern words", ctrlMatched, words)
		}
		posMatched := matches(got.words)
		t.Logf("LSA write rank 0 -> rank 1 (doWrite=1): %d/%d words matched on rank 1 (word[0]=%#x word[%d]=%#x)",
			posMatched, words, got.words[0], words-1, got.words[words-1])
		if posMatched != words {
			t.Fatalf("rank 1 readback matched %d/%d words", posMatched, words)
		}
		host := make([]uint32, words)
		err := forRanks([]*testRank{p.testRank}, func(*testRank) error {
			return w.Lsa[1].CopyToHostPtr(unsafe.Pointer(&host[0]), 4*words)
		})
		if err != nil {
			t.Fatalf("copy rank 1 window to host: %v", err)
		}
		if n := matches(host); n != words {
			t.Fatalf("rank 1 window host readback matched %d/%d words", n, words)
		}
		if err := cudaliveness.Assert(
			cudaliveness.Planted{Site: "rank 1 readback with doWrite=0 on zeroed window", Reported: words - ctrlMatched, Ran: true},
		); err != nil {
			t.Fatal(err)
		}
	}
}

// run zeroes the window, waits for every rank to do the same, then runs
// two_rank_probe and returns rank's output words and metadata.
func (p *lsaProbeRank) run(cubin []byte, barIdx, doWrite int32, words int) (lsaProbeResult, error) {
	var res lsaProbeResult
	w := p.tab.Windows[0]
	if err := w.Base.MemsetD8(0, w.Size); err != nil {
		return res, err
	}
	if own := w.Lsa[p.sess.Lsa.Rank]; own != w.Base {
		if err := own.MemsetD8(0, w.Size); err != nil {
			return res, err
		}
	}
	if err := driver.CtxSynchronize(); err != nil {
		return res, err
	}
	// Without this, rank 0 can write into rank 1's window before rank 1
	// zeroes it.
	if err := hostBarrier(p.testRank, 30*time.Second); err != nil {
		return res, err
	}
	mod, err := driver.ModuleLoadData(cubin)
	if err != nil {
		return res, fmt.Errorf("ModuleLoadData: %w", err)
	}
	defer mod.Close()
	fn, err := mod.Function("two_rank_probe")
	if err != nil {
		return res, err
	}
	s, err := driver.NewStream(driver.StreamNonBlocking)
	if err != nil {
		return res, err
	}
	defer s.Close()
	dComm, err := devCopy(p.sess.Bytes())
	if err != nil {
		return res, err
	}
	defer dComm.Free()
	dTab, err := devCopy(p.tab.Descriptor())
	if err != nil {
		return res, err
	}
	defer dTab.Free()
	dWords, err := devCopy(make([]byte, 4*words))
	if err != nil {
		return res, err
	}
	defer dWords.Free()
	dMeta, err := devCopy(make([]byte, 8*len(res.meta)))
	if err != nil {
		return res, err
	}
	defer dMeta.Free()
	bar, win, callGin := p.sess.LsaBarrier, w.Handle, int32(0)
	args := []unsafe.Pointer{
		unsafe.Pointer(&dComm), unsafe.Pointer(&dTab), unsafe.Pointer(&bar), unsafe.Pointer(&win),
		unsafe.Pointer(&barIdx), unsafe.Pointer(&doWrite), unsafe.Pointer(&callGin),
		unsafe.Pointer(&dWords), unsafe.Pointer(&dMeta),
	}
	if err := fn.LaunchKernel(driver.Dim3{X: 1, Y: 1, Z: 1}, driver.Dim3{X: uint32(words), Y: 1, Z: 1}, 0, s, args); err != nil {
		return res, fmt.Errorf("LaunchKernel: %w", err)
	}
	runtime.KeepAlive(args)
	for start := time.Now(); ; time.Sleep(20 * time.Microsecond) {
		err := s.Query()
		if err == nil {
			break
		}
		if !errors.Is(err, driver.ErrNotReady) {
			return res, fmt.Errorf("two_rank_probe: %w", err)
		}
		if time.Since(start) > 10*time.Second {
			return res, errors.New("two_rank_probe did not finish in 10s")
		}
	}
	res.words = make([]uint32, words)
	if err := dWords.CopyToHostPtr(unsafe.Pointer(&res.words[0]), uint(4*words)); err != nil {
		return res, err
	}
	if err := dMeta.CopyToHostPtr(unsafe.Pointer(&res.meta[0]), uint(8*len(res.meta))); err != nil {
		return res, err
	}
	return res, nil
}

// devCopy allocates device memory holding b.
func devCopy(b []byte) (driver.DevicePtr, error) {
	p, err := driver.MemAllocBytes(uint(len(b)))
	if err != nil {
		return 0, err
	}
	if err := p.CopyFromHostPtr(unsafe.Pointer(&b[0]), uint(len(b))); err != nil {
		p.Free()
		return 0, err
	}
	return p, nil
}
