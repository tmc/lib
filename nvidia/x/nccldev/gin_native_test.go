package nccldev

import (
	"errors"
	"fmt"
	"os"
	"runtime"
	"strconv"
	"strings"
	"testing"
	"time"
	"unsafe"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/nccl"
	"github.com/tmc/lib/nvidia/x/cudaliveness"
	"github.com/tmc/lib/nvidia/x/nccldev/internal/ginprobe"
	"github.com/tmc/lib/nvidia/x/nccldev/ncclboot"
)

// Parameters of the GIN probe runs.
const (
	ginWords      = 1024 // 4 KiB per put
	ginWindowSize = 64 << 10
	ginThreads    = 256
	ginIters      = 20                     // iterations of the primary row; latencies are their median
	ginTimeout    = 200 * time.Millisecond // device-side deadline for each signal
	ginDeadline   = 10 * time.Second       // host-side deadline for each launch
)

// requireGin reports whether NCCLDEV_REQUIRE_GIN=1, which turns every
// reason GIN cannot run into a failure: a skip counts as a pass, and a
// qualification run must not pass without GIN executing.
func requireGin() bool { return os.Getenv("NCCLDEV_REQUIRE_GIN") == "1" }

// ginUnavailable skips t, or fails it under NCCLDEV_REQUIRE_GIN=1.
func ginUnavailable(t *testing.T, reason string) {
	t.Helper()
	if requireGin() {
		t.Fatalf("NCCLDEV_REQUIRE_GIN=1: %s", reason)
	}
	t.Skip(reason)
}

// A ginRank is one rank of a ginRig, with the resources its launches use.
type ginRank struct {
	*testRank
	cap    GinCapability
	tab    *WindowTable
	sess   *DevCommSession
	fn     driver.Function
	stream driver.Stream
	dComm  driver.DevicePtr
	dWords driver.DevicePtr
	dMeta  driver.DevicePtr
	dMetas driver.DevicePtr // every rank's dMeta, gathered after each launch
}

// A ginRig is a communicator with GIN resources and the probe loaded on
// the ranks this process drives (see openRanks): both ranks of a
// single-process communicator over the first two devices, or this
// process's rank of an nccllaunch launch. Rank src puts into rank dst's
// window; only the process that drives dst judges a run.
type ginRig struct {
	ranks          []*ginRank // the ranks this process drives
	nranks         int
	src, dst       int
	srcOff, dstOff uint64
	cubinBytes     map[string]int // by arch
	toolchain      Toolchain
}

// rank returns world rank r, or nil if this process does not drive it.
func (g *ginRig) rank(r int) *ginRank {
	for _, k := range g.ranks {
		if k.rank == r {
			return k
		}
	}
	return nil
}

// evaluates reports whether this process judges the runs.
func (g *ginRig) evaluates() bool { return g.rank(g.dst) != nil }

func (g *ginRig) testRanks() []*testRank {
	ranks := make([]*testRank, len(g.ranks))
	for i, k := range g.ranks {
		ranks[i] = k.testRank
	}
	return ranks
}

// each runs f for each rank this process drives, concurrently and with
// the rank's context current, as collective NCCL calls require.
func (g *ginRig) each(f func(k *ginRank) error) error {
	return forRanks(g.testRanks(), func(rk *testRank) error { return f(g.rank(rk.rank)) })
}

// ginPeers returns the probe's source and destination: rank 0, and the
// rank peer names (NCCLDEV_GIN_PEER) or else the first rank of the last
// host. nccllaunch places perHost consecutive ranks on each host, so that
// rank drives the same local device as rank 0, which on a rail-aligned
// system means the same NIC rail. When every rank shares one host, the
// destination is the last rank.
func ginPeers(nranks, perHost int, peer string) (src, dst int, err error) {
	if nranks < 2 {
		return 0, 0, fmt.Errorf("GIN probe needs 2 ranks, have %d", nranks)
	}
	if peer != "" {
		dst, err := strconv.Atoi(peer)
		if err != nil || dst < 1 || dst >= nranks {
			return 0, 0, fmt.Errorf("NCCLDEV_GIN_PEER=%q: want a rank in [1, %d)", peer, nranks)
		}
		return 0, dst, nil
	}
	if dst = nranks - perHost; dst < 1 {
		dst = nranks - 1
	}
	return 0, dst, nil
}

// openGinRig builds the probe for every rank's architecture and opens the
// rig. It returns a nil rig and the reason when GIN cannot run. It fails t
// when GIN is reported available but the run cannot be set up, and when
// the destination would be reachable by load/store. Under nccllaunch every
// decision is agreed on by all ranks (anyRank), so that no rank goes on
// to a collective call the others have abandoned.
func openGinRig(t *testing.T, rec *ginRecord) (*ginRig, string) {
	t.Helper()
	if os.Getenv("NCCLDEV_NATIVE_TEST") != "1" {
		t.Skip("set NCCLDEV_NATIVE_TEST=1 to run the GIN probe")
	}
	rec.MultiProcess = multiProcess()
	ranks, reason := tryOpenRanks(t, 2)
	if n, err := driver.DeviceGetCount(); err == nil {
		rec.Devices = n
	}
	if ranks == nil {
		return nil, "GIN probe " + reason
	}
	g := &ginRig{nranks: ranks[0].nranks, cubinBytes: make(map[string]int)}
	rec.NRanks, rec.LaunchID = g.nranks, ranks[0].launch
	for _, rk := range ranks {
		g.ranks = append(g.ranks, &ginRank{testRank: rk})
		rec.Ranks = append(rec.Ranks, rk.rank)
		dmabuf := attr(t, rk.dev, driver.DevAttrDmaBufSupported)
		rdma := attr(t, rk.dev, driver.DevAttrGpuDirectRdmaSupported)
		name, _ := rk.dev.Name()
		rec.GPUs = append(rec.GPUs, ginGPU{Rank: rk.rank, Device: rk.local, Name: name, Arch: rk.arch,
			DMABUF: dmabuf != 0, GPUDirectRDMA: rdma != 0})
	}

	// Build before asking NCCL about GIN, so a host without GIN still
	// shows the probe compiles and links for its architecture.
	tc, err := FindToolchain()
	if err != nil {
		t.Fatal(err)
	}
	g.toolchain = tc
	logToolchainProvenance(t, tc)
	if d, err := ginprobe.DigestFile(os.ReadFile, tc.LTOIR); err == nil {
		rec.LTOIR = &d
	}
	cubins := make(map[string][]byte)
	for _, k := range g.ranks {
		if cubins[k.arch] != nil {
			continue
		}
		start := time.Now()
		cubin, err := ginprobe.Build(tc, k.arch)
		if err != nil {
			t.Fatal(err)
		}
		cubins[k.arch] = cubin
		g.cubinBytes[k.arch] = len(cubin)
		t.Logf("ginprobe linked for %s: %d-byte cubin in %v", k.arch, len(cubin), time.Since(start).Round(time.Millisecond))
	}
	rec.CubinBytes = g.cubinBytes

	v, err := nccl.GetVersion()
	if err != nil {
		t.Fatal(err)
	}
	rec.NCCLVersion = int(v)
	perHost, err := allReduce(ranks, nccl.Max, func(rk *testRank) int64 { return int64(rk.local) + 1 })
	if err != nil {
		t.Fatalf("count ranks per host: %v", err)
	}
	if g.src, g.dst, err = ginPeers(g.nranks, int(perHost), os.Getenv("NCCLDEV_GIN_PEER")); err != nil {
		t.Fatal(err)
	}
	rec.Src, rec.Dst = g.src, g.dst
	t.Logf("GIN probe: rank %d puts to rank %d of %d (up to %d ranks per host); this process drives ranks %v",
		g.src, g.dst, g.nranks, perHost, rec.Ranks)

	var reasons []string
	for _, k := range g.ranks {
		if err := k.ctx.SetCurrent(); err != nil {
			t.Fatal(err)
		}
		if k.cap, err = QueryGinCapability(k.comm); err != nil {
			t.Fatalf("rank %d: %v", k.rank, err)
		}
		c := k.cap
		t.Logf("rank %d (%s): GinType=%s railed=%s conn=%s minStride=%d hostRMA=%t proxy=%t gdaki=%t gpi=%t efa=%t",
			k.rank, k.arch, c.GinType, c.RailedGinType, c.ConnectionType, c.MinStride, c.HostRMASupport,
			c.ProxySupported, c.GDAKISupported, c.GPISupported, c.EFAGDASupported)
		rec.Capabilities = append(rec.Capabilities, ginCapRecord{
			Rank:    k.rank,
			GinType: c.GinType.String(), RailedGinType: c.RailedGinType.String(), Connection: c.ConnectionType.String(),
			MinStride: c.MinStride, HostRMA: c.HostRMASupport,
			Proxy: c.ProxySupported, GDAKI: c.GDAKISupported, GPI: c.GPISupported, EFAGDA: c.EFAGDASupported,
		})
		if c.GinType == nccl.GinTypeNone || c.ConnectionType == nccl.GinConnectionNone {
			reasons = append(reasons, fmt.Sprintf("rank %d: NCCL selected no GIN backend (GinType=%s, connection=%s)", k.rank, c.GinType, c.ConnectionType))
		}
	}
	noGin, err := anyRank(ranks, func(*testRank) bool { return reasons != nil })
	if err != nil {
		t.Fatalf("agree on GIN capability: %v", err)
	}
	if noGin {
		if reasons == nil {
			reasons = []string{"another rank: NCCL selected no GIN backend"}
		}
		return nil, strings.Join(reasons, "; ") +
			"; NCCL 2.31 GIN runs only on the IB verbs transport (GDAKI needs nvidia_peermem, the proxy backend nvidia_peermem or DMA-BUF)"
	}

	if g.srcOff, g.dstOff, err = ginprobe.Layout(ginWords, ginWindowSize); err != nil {
		t.Fatal(err)
	}
	err = g.each(func(k *ginRank) error {
		var err error
		if k.tab, err = NewWindowTable(k.comm, ginWindowSize); err != nil {
			return err
		}
		k.sess, err = NewDevCommSession(k.comm, Requirements{GinSignals: 2, GinContexts: 1, WorldGinBarriers: 1})
		if err != nil {
			return err
		}
		k.tab.BindSession(k.sess)
		return nil
	})
	t.Cleanup(func() {
		err := g.each(func(k *ginRank) error {
			var errs []error
			if k.sess != nil {
				errs = append(errs, k.sess.Close())
			}
			if k.tab != nil {
				errs = append(errs, k.tab.Close())
			}
			return errors.Join(errs...)
		})
		if err != nil {
			t.Errorf("close GIN sessions: %v", err)
		}
	})
	if err != nil {
		t.Fatalf("GIN reported available but setup failed: %v", err)
	}

	// The source and the destination each check that the other is
	// outside its LSA team and has no load/store peer pointer.
	var lsaErr string
	for _, k := range g.ranks {
		peer := g.dst
		switch k.rank {
		case g.src:
			rec.LsaSize = int(k.sess.Comm.LsaSize)
		case g.dst:
			peer = g.src
		default:
			continue
		}
		w := k.tab.Windows[0]
		t.Logf("teams of rank %d: world %+v lsa %+v rail %+v; device communicator lsa size %d; signal0 %d; world GIN barrier signal0 %d",
			k.rank, k.sess.World, k.sess.Lsa, k.sess.Rail, k.sess.Comm.LsaSize, k.sess.GinSignal0, k.sess.Comm.WorldGinBarrier.Signal0)
		if ginprobe.PeerInTeam(k.rank, k.sess.Lsa, peer) || w.Peers[peer] != 0 {
			lsaErr = fmt.Sprintf("rank %d is in rank %d's LSA team %+v (LsaSize %d, peer pointer %#x)",
				peer, k.rank, k.sess.Lsa, k.sess.Comm.LsaSize, w.Peers[peer])
		}
	}
	inLsa, err := anyRank(ranks, func(*testRank) bool { return lsaErr != "" })
	if err != nil {
		t.Fatalf("agree on LSA teams: %v", err)
	}
	if inLsa {
		if lsaErr == "" {
			lsaErr = fmt.Sprintf("rank %d or rank %d reported the other in its LSA team", g.src, g.dst)
		}
		t.Fatalf("%v: %s; on one host set %s before NCCL initializes (missing: %s)",
			ginprobe.ErrLSA, lsaErr, ginprobe.EnvLine(ginprobe.RequiredEnv), ginprobe.EnvLine(ginprobe.MissingEnv(os.Getenv)))
	}

	var railReason string
	if k := g.rank(g.src); k != nil && k.cap.ConnectionType == nccl.GinConnectionRail && !ginprobe.PeerInTeam(g.src, k.sess.Rail, g.dst) {
		railReason = fmt.Sprintf("GIN connection is rail-only and rank %d is outside rank %d's rail team %+v: "+
			"set NCCLDEV_GIN_PEER to a rank in it; on one host, a full (cross-NIC) GIN connection is needed",
			g.dst, g.src, k.sess.Rail)
	}
	offRail, err := anyRank(ranks, func(*testRank) bool { return railReason != "" })
	if err != nil {
		t.Fatalf("agree on rail teams: %v", err)
	}
	if offRail {
		if railReason == "" {
			railReason = fmt.Sprintf("GIN connection is rail-only and rank %d is outside rank %d's rail team", g.dst, g.src)
		}
		return nil, railReason
	}

	sig0 := func(rk *testRank) int64 { return int64(g.rank(rk.rank).sess.GinSignal0) }
	lo, err := allReduce(ranks, nccl.Min, sig0)
	if err != nil {
		t.Fatal(err)
	}
	hi, err := allReduce(ranks, nccl.Max, sig0)
	if err != nil {
		t.Fatal(err)
	}
	if lo != hi {
		t.Fatalf("ranks reserved different signals: %d to %d", lo, hi)
	}

	for _, k := range g.ranks {
		if err := k.ctx.SetCurrent(); err != nil {
			t.Fatal(err)
		}
		k.fn = load(t, cubins[k.arch], ginprobe.KernelName)[0]
		k.stream = stream(t)
		k.dComm = upload(t, k.sess.Bytes())
		k.dWords = alloc(t, 4*ginWords)
		k.dMeta = alloc(t, 8*ginprobe.MetaWords)
		k.dMetas = alloc(t, 8*ginprobe.MetaWords*g.nranks)
		t.Logf("rank %d window 0: base %#x size %d peers %#x", k.rank, k.tab.Windows[0].Base, k.tab.Windows[0].Size, k.tab.Windows[0].Peers)
	}
	return g, ""
}

// ginRun is one launch of the probe on every rank.
type ginRun struct {
	result         ginprobe.Result
	hostMismatches int // the destination window region read by the host
}

// run launches the probe on every rank this process drives and gathers
// every rank's metadata. It reports false, with no result, unless this
// process drives the destination and so judged the run.
func (g *ginRig) run(t *testing.T, ops ginprobe.Ops, seed uint32) (ginRun, bool) {
	t.Helper()
	for _, k := range g.ranks {
		if err := k.ctx.SetCurrent(); err != nil {
			t.Fatal(err)
		}
		w := k.tab.Windows[0]
		for _, err := range []error{
			w.Base.MemsetD8(0, w.Size),
			k.dWords.MemsetD8(0, 4*ginWords),
			k.dMeta.MemsetD8(0, 8*ginprobe.MetaWords),
			driver.CtxSynchronize(),
		} {
			if err != nil {
				t.Fatalf("rank %d: clear: %v", k.rank, err)
			}
		}
	}
	// No host barrier is needed between the clears and the launches: the
	// source puts only after the first GIN barrier, which the destination
	// enters after its clear.
	for _, k := range g.ranks {
		if err := k.ctx.SetCurrent(); err != nil {
			t.Fatal(err)
		}
		err := ginprobe.Launch(k.fn, ginThreads, k.stream, ginprobe.Args{
			Comm: k.dComm, Window: k.tab.Windows[0].Handle, Signal0: uint32(k.sess.GinSignal0),
			Ops: ops, Src: int32(g.src), Dst: int32(g.dst), SrcOffset: g.srcOff, DstOffset: g.dstOff,
			Words: ginWords, Seed: seed, Timeout: ginTimeout, OutWords: k.dWords, Meta: k.dMeta,
		})
		if err != nil {
			t.Fatalf("rank %d: %v", k.rank, err)
		}
	}
	for _, k := range g.ranks {
		if err := k.ctx.SetCurrent(); err != nil {
			t.Fatal(err)
		}
		if ok, took := wait(t, k.stream, ginDeadline); !ok {
			t.Fatalf("rank %d: probe (%v) did not finish in %v", k.rank, ops, took)
		}
		if err := k.stream.Synchronize(); err != nil {
			t.Fatalf("rank %d: %v", k.rank, err)
		}
	}
	err := g.each(func(k *ginRank) error {
		if err := k.comm.AllGather(k.dMeta, k.dMetas, ginprobe.MetaWords, nccl.Uint64, k.stream); err != nil {
			return fmt.Errorf("gather metadata: %w", err)
		}
		if err := waitStream(k.stream, ginDeadline); err != nil {
			return fmt.Errorf("gather metadata: %w", err)
		}
		return nil
	})
	if err != nil {
		t.Fatal(err)
	}

	k := g.rank(g.dst)
	if k == nil {
		return ginRun{}, false
	}
	if err := k.ctx.SetCurrent(); err != nil {
		t.Fatal(err)
	}
	raw := make([]uint64, ginprobe.MetaWords*g.nranks)
	if err := k.dMetas.CopyToHostPtr(unsafe.Pointer(&raw[0]), uint(8*len(raw))); err != nil {
		t.Fatal(err)
	}
	metas := make([]ginprobe.Meta, g.nranks)
	for r := range metas {
		m, err := ginprobe.DecodeMeta(raw[r*ginprobe.MetaWords : (r+1)*ginprobe.MetaWords])
		if err != nil {
			t.Fatalf("rank %d: %v", r, err)
		}
		metas[r] = m
	}
	words := make([]uint32, ginWords)
	if err := k.dWords.CopyToHostPtr(unsafe.Pointer(&words[0]), 4*ginWords); err != nil {
		t.Fatal(err)
	}
	host := make([]uint32, ginWords)
	region := k.tab.Windows[0].Base + driver.DevicePtr(g.dstOff)
	if err := region.CopyToHostPtr(unsafe.Pointer(&host[0]), 4*ginWords); err != nil {
		t.Fatal(err)
	}
	res, err := ginprobe.Evaluate(ginprobe.Config{
		Ops: ops, Src: g.src, Dst: g.dst, Words: ginWords, Seed: seed,
		Signal0:        uint64(k.sess.GinSignal0),
		BarrierSignals: g.nranks, // one world barrier: one signal per rank
	}, metas, words)
	if err != nil {
		t.Fatal(err)
	}
	hostBad, _ := ginprobe.CountMismatches(seed, host)
	return ginRun{result: res, hostMismatches: hostBad}, true
}

// A ginRow is one line of the qualification matrix.
type ginRow struct {
	Name           string   `json:"name"`
	Ops            string   `json:"ops"`
	Control        bool     `json:"control"`
	Iterations     int      `json:"iterations"`
	Bytes          int      `json:"bytes"`
	Outcomes       []string `json:"outcomes"`
	HostMismatches []int    `json:"host_mismatches"`
	Errors         []string `json:"errors,omitempty"`
	// Device-timed medians over the iterations, in nanoseconds.
	PutNS      int64 `json:"put_issue_ns"`
	SignalNS   int64 `json:"signal_issue_ns"`
	FlushNS    int64 `json:"flush_ns"`
	PutWaitNS  int64 `json:"put_wait_ns"`
	SigWaitNS  int64 `json:"signal_wait_ns"`
	Barrier1NS int64 `json:"barrier1_ns"`
	Barrier2NS int64 `json:"barrier2_ns"`
}

// ginMatrix is the set of rows every GIN run makes. Rows with Control set
// skip the put and are judged by [ginprobe.Result.ControlErr].
var ginMatrix = []struct {
	name    string
	ops     ginprobe.Ops
	iters   int
	control bool
}{
	{"put+signal+flush", ginprobe.OpsAll, ginIters, false},
	{"put", ginprobe.OpPut, 3, false},
	{"put+flush", ginprobe.OpPut | ginprobe.OpFlush, 3, false},
	{"signal-only", ginprobe.OpSignal, 3, true},
	{"control-no-put", ginprobe.OpsAll &^ ginprobe.OpPut, 3, true},
}

// runMatrix runs every row of ginMatrix and returns the rows, with each
// failure recorded in its row's Errors. A process that does not drive the
// destination takes part in every launch and returns no rows.
func (g *ginRig) runMatrix(t *testing.T) []ginRow {
	t.Helper()
	var rows []ginRow
	seed := uint32(1)
	for _, m := range ginMatrix {
		if !g.evaluates() {
			for range m.iters {
				g.run(t, m.ops, seed)
				seed++
			}
			t.Logf("%-16s ops=%-16s %d launches as rank %d; rank %d judges them", m.name, m.ops, m.iters, g.ranks[0].rank, g.dst)
			continue
		}
		row := ginRow{Name: m.name, Ops: m.ops.String(), Control: m.control, Iterations: m.iters, Bytes: 4 * ginWords}
		var put, sig, flush, putWait, sigWait, bar1, bar2 []time.Duration
		for i := range m.iters {
			run, _ := g.run(t, m.ops, seed)
			seed++
			r := run.result
			row.Outcomes = append(row.Outcomes, r.Outcome.String())
			row.HostMismatches = append(row.HostMismatches, run.hostMismatches)
			judge := r.Err
			wantHost := 0
			if m.control {
				judge, wantHost = r.ControlErr, ginWords
			}
			if err := judge(); err != nil {
				row.Errors = append(row.Errors, fmt.Sprintf("iteration %d: %v", i, err))
			}
			if run.hostMismatches != wantHost {
				row.Errors = append(row.Errors, fmt.Sprintf("iteration %d: host read %d mismatched words of the destination region, want %d",
					i, run.hostMismatches, wantHost))
			}
			put, sig, flush = append(put, r.Put), append(sig, r.Signal), append(flush, r.Flush)
			putWait, sigWait = append(putWait, r.PutWait), append(sigWait, r.SigWait)
			bar1, bar2 = append(bar1, r.Barrier1), append(bar2, r.Barrier2)
		}
		row.PutNS, row.SignalNS, row.FlushNS = int64(ginprobe.Median(put)), int64(ginprobe.Median(sig)), int64(ginprobe.Median(flush))
		row.PutWaitNS, row.SigWaitNS = int64(ginprobe.Median(putWait)), int64(ginprobe.Median(sigWait))
		row.Barrier1NS, row.Barrier2NS = int64(ginprobe.Median(bar1)), int64(ginprobe.Median(bar2))
		t.Logf("%-16s ops=%-16s %d x %d bytes: outcomes %v; device medians: put issue %v, signal issue %v, flush %v, put signal wait %v, signal wait %v, barriers %v / %v",
			row.Name, row.Ops, row.Iterations, row.Bytes, compact(row.Outcomes),
			time.Duration(row.PutNS), time.Duration(row.SignalNS), time.Duration(row.FlushNS),
			time.Duration(row.PutWaitNS), time.Duration(row.SigWaitNS), time.Duration(row.Barrier1NS), time.Duration(row.Barrier2NS))
		rows = append(rows, row)
	}
	return rows
}

// compact summarizes outcomes as "name xN" runs.
func compact(outcomes []string) string {
	var b strings.Builder
	for i := 0; i < len(outcomes); {
		j := i
		for j < len(outcomes) && outcomes[j] == outcomes[i] {
			j++
		}
		if b.Len() > 0 {
			b.WriteString(", ")
		}
		fmt.Fprintf(&b, "%s x%d", outcomes[i], j-i)
		i = j
	}
	return b.String()
}

// checkMatrix fails t for every row error and asserts the liveness
// controls: each control iteration must have been reported as not
// delivered, and each primary iteration as delivered.
func checkMatrix(t *testing.T, rows []ginRow) {
	t.Helper()
	controlsCaught, delivered, wantDelivered := 0, 0, 0
	ranControl, ranPrimary := false, false
	for _, row := range rows {
		if !row.Control {
			wantDelivered += row.Iterations
		}
		for _, e := range row.Errors {
			t.Errorf("%s: %s", row.Name, e)
		}
		for _, o := range row.Outcomes {
			switch {
			case row.Control && o != ginprobe.OutcomeDelivered.String():
				controlsCaught++
			case !row.Control && o == ginprobe.OutcomeDelivered.String():
				delivered++
			}
		}
		ranControl = ranControl || row.Control
		ranPrimary = ranPrimary || !row.Control
	}
	if err := cudaliveness.Assert(
		cudaliveness.Planted{Site: "ncclGinPut skipped (control rows)", Reported: controlsCaught, Ran: ranControl},
		cudaliveness.Counted{Site: "delivered puts", Want: int64(wantDelivered), Got: int64(delivered),
			Why: "every iteration of every row that issues the put must deliver", Ran: ranPrimary},
	); err != nil {
		t.Error(err)
	}
}

// TestNativeGinPutSignal runs the GIN probe. Rank 0 puts 4 KiB into the
// destination rank's window with ncclGinPut and a signal, sends a
// data-free ncclGinSignal and flushes, between two world GIN barriers; the
// destination waits for each signal with a device-side deadline and reads
// the words back. Every iteration uses a fresh pattern on zeroed windows.
//
// Without NCCLBOOT_NRANKS it drives two ranks over the first two GPUs of
// one process (nccl.InitAll), and the destination is rank 1. Under
// nccllaunch each process drives its own rank; the destination is the
// first rank of the last host (see ginPeers), or NCCLDEV_GIN_PEER; its
// process judges the runs, and every other rank only takes part in the
// barriers.
//
// It skips, or under NCCLDEV_REQUIRE_GIN=1 fails, when NCCL selects no GIN
// backend on any rank. It fails if the destination is in rank 0's LSA
// team, since NCCL would then serve the window by load/store and GIN would
// carry nothing. The controls skip the put: the put signal must time out
// and no word of the pattern may land, while the data-free signal still
// arrives.
func TestNativeGinPutSignal(t *testing.T) {
	var rec ginRecord
	g, reason := openGinRig(t, &rec)
	if g == nil {
		ginUnavailable(t, reason)
		return
	}
	rows := g.runMatrix(t)
	if !g.evaluates() {
		return
	}
	checkMatrix(t, rows)
}

func TestGinPeers(t *testing.T) {
	for _, tt := range []struct {
		name            string
		nranks, perHost int
		peer            string
		want            int // -1: error
	}{
		{"one process", 2, 2, "", 1},
		{"one host, two processes", 2, 2, "", 1},
		{"two hosts of one", 2, 1, "", 1},
		{"two hosts of two", 4, 2, "", 2},
		{"two hosts of eight", 16, 8, "", 8},
		{"four hosts of eight", 32, 8, "", 24},
		{"one host of four", 4, 4, "", 3},
		{"peer named", 4, 2, "3", 3},
		{"peer is source", 4, 2, "0", -1},
		{"peer out of range", 4, 2, "4", -1},
		{"peer not a number", 4, 2, "x", -1},
		{"one rank", 1, 1, "", -1},
	} {
		src, dst, err := ginPeers(tt.nranks, tt.perHost, tt.peer)
		if tt.want < 0 {
			if err == nil {
				t.Errorf("%s: ginPeers = %d, %d, want error", tt.name, src, dst)
			}
			continue
		}
		if err != nil || src != 0 || dst != tt.want {
			t.Errorf("%s: ginPeers = %d, %d, %v; want 0, %d", tt.name, src, dst, err, tt.want)
		}
	}
}

// ginGPU, ginCapRecord and ginRecord are the qualification record.
type ginGPU struct {
	Rank          int    `json:"rank"`
	Device        int    `json:"device"`
	Name          string `json:"name"`
	Arch          string `json:"arch"`
	DMABUF        bool   `json:"dmabuf_supported"`
	GPUDirectRDMA bool   `json:"gpudirect_rdma_supported"`
}

type ginCapRecord struct {
	Rank          int    `json:"rank"`
	GinType       string `json:"gin_type"`
	RailedGinType string `json:"railed_gin_type"`
	Connection    string `json:"connection"`
	MinStride     int    `json:"min_stride"`
	HostRMA       bool   `json:"host_rma"`
	Proxy         bool   `json:"proxy"`
	GDAKI         bool   `json:"gdaki"`
	GPI           bool   `json:"gpi"`
	EFAGDA        bool   `json:"efa_gda"`
}

type ginRecord struct {
	// Status is "pass", "fail" or "skip"; Reason says why GIN did not run.
	Status      string               `json:"status"`
	Reason      string               `json:"reason,omitempty"`
	RequireGin  bool                 `json:"require_gin"`
	Test        string               `json:"test"`
	GoVersion   string               `json:"go_version"`
	NCCLVersion int                  `json:"nccl_version"`
	LTOIR       *ginprobe.FileDigest `json:"ltoir,omitempty"`
	CubinBytes  map[string]int       `json:"cubin_bytes,omitempty"`
	Devices     int                  `json:"devices"`
	// MultiProcess is set under nccllaunch, where each rank writes its
	// own record and only the destination's has Rows (Evaluated).
	MultiProcess bool                `json:"multi_process"`
	LaunchID     string              `json:"launch_id,omitempty"`
	NRanks       int                 `json:"nranks,omitempty"`
	Ranks        []int               `json:"ranks,omitempty"` // world ranks this process drove
	Src          int                 `json:"src"`
	Dst          int                 `json:"dst"`
	Evaluated    bool                `json:"evaluated"`
	GPUs         []ginGPU            `json:"gpus,omitempty"`
	Capabilities []ginCapRecord      `json:"gin_capabilities,omitempty"`
	LsaSize      int                 `json:"lsa_size,omitempty"` // of the source, when this process drove it
	Rows         []ginRow            `json:"rows,omitempty"`
	Host         ginprobe.Provenance `json:"host"`
}

// TestNativeQualifyMatrix records the host state (GPUs, topology, RDMA
// devices, kernel modules, NCCL_* environment, NCCL version, the device
// library's SHA-256) and the GIN probe matrix to a JSON file in the
// directory NCCLDEV_QUAL_OUT, so every result is stamped with the state it
// ran under. The record is written whether the run passes, fails or
// skips. Under nccllaunch every rank writes its own record, named with its
// rank.
func TestNativeQualifyMatrix(t *testing.T) {
	if os.Getenv("NCCLDEV_NATIVE_TEST") != "1" {
		t.Skip("set NCCLDEV_NATIVE_TEST=1 and NCCLDEV_QUAL_OUT to record a qualification run")
	}
	dir := os.Getenv("NCCLDEV_QUAL_OUT")
	if dir == "" {
		ginUnavailable(t, "set NCCLDEV_QUAL_OUT to a directory to record a qualification run")
	}
	now := time.Now()
	rec := ginRecord{Test: t.Name(), GoVersion: runtime.Version(), RequireGin: requireGin()}
	rec.Host = ginprobe.Collect(ginprobe.LocalHost(), now)
	name := ginprobe.FileName(rec.Host.Hostname, now)
	if cfg, err := ncclboot.ConfigFromEnv(os.Getenv); err == nil {
		name = ginprobe.RankFileName(rec.Host.Hostname, cfg.Rank, now)
	}
	t.Cleanup(func() {
		switch {
		case t.Failed():
			rec.Status = "fail"
		case t.Skipped():
			rec.Status = "skip"
		default:
			rec.Status = "pass"
		}
		path, err := ginprobe.WriteRecord(dir, name, rec)
		if err != nil {
			t.Error(err)
			return
		}
		t.Logf("qualification record (%s): %s", rec.Status, path)
	})
	g, reason := openGinRig(t, &rec)
	if g == nil {
		rec.Reason = reason
		ginUnavailable(t, reason)
		return
	}
	rec.Rows = g.runMatrix(t)
	if rec.Evaluated = g.evaluates(); rec.Evaluated {
		checkMatrix(t, rec.Rows)
	}
}

// TestGinProbeSource checks that the probe source includes nccldev's header
// and that the package documentation's RDMA-host command line sets the
// environment the probe requires.
func TestGinProbeSource(t *testing.T) {
	if !strings.HasPrefix(ginprobe.Source, `#include "`+HeaderName+`"`) {
		t.Errorf("ginprobe.Source does not begin with #include %q", HeaderName)
	}
	doc, err := os.ReadFile("doc.go")
	if err != nil {
		t.Fatal(err)
	}
	var cmd string
	for _, line := range strings.Split(string(doc), "\n") {
		if strings.Contains(line, "NCCLDEV_REQUIRE_GIN=1") && strings.Contains(line, "go test") {
			cmd = line
		}
	}
	if cmd == "" {
		t.Fatal("doc.go has no go test command line with NCCLDEV_REQUIRE_GIN=1")
	}
	for _, s := range ginprobe.RequiredEnv {
		if !strings.Contains(cmd, s.Name+"="+s.Value) {
			t.Errorf("doc.go command line lacks %s=%s: %s", s.Name, s.Value, cmd)
		}
	}
}
