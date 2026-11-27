package layout

import (
	"math/rand"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/isa/ptx"
)

func syncKernel(t *testing.T, path string) *ptx.Kernel {
	t.Helper()
	b, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	m, err := ptx.ParseBytes(b)
	if err != nil {
		t.Fatal(err)
	}
	if len(m.Kernels) != 1 {
		t.Fatalf("%s: %d kernels", path, len(m.Kernels))
	}
	return m.Kernels[0]
}

func gemmLaunch(k int64) SyncLaunch {
	return SyncLaunch{
		Args:        map[string]int64{"gemm_K": k},
		TensorBytes: map[string]int64{"gemm_tmA": 16384, "gemm_tmB": 16384},
	}
}

func TestCheckSync(t *testing.T) {
	ring := SyncLaunch{Args: map[string]int64{"ring_n": 6}}
	tests := []struct {
		file   string
		launch SyncLaunch
		want   SyncVerdict
		check  SyncCheck
		lines  []int
	}{
		{"gemm.ptx", gemmLaunch(64), SyncAccepted, "", nil},
		{"gemm.ptx", gemmLaunch(256), SyncAccepted, "", nil},
		{"doublebuffer.ptx", ring, SyncAccepted, "", nil},
		{"doublebuffer.ptx", SyncLaunch{Args: map[string]int64{"ring_n": 1}}, SyncAccepted, "", nil},
		// MissingWait is well-synchronized; its race is outside CheckSync.
		{"missingwait.ptx", gemmLaunch(256), SyncAccepted, "", nil},
		{"statewait.ptx", SyncLaunch{}, SyncAccepted, "", nil},

		// The first copy can complete phase 0 of full alone.
		{"splittx.ptx", gemmLaunch(64), SyncRejected, SyncCheckCompletion, []int{64, 65}},
		{"splittx.ptx", gemmLaunch(256), SyncRejected, SyncCheckCompletion, []int{64, 65}},
		// The consumer's wait targets phase -1 but can issue after phase 0.
		{"wrongparity.ptx", gemmLaunch(64), SyncRejected, SyncCheckWait, []int{74, 62, 65, 66}},
		// With more tiles, the reference schedule itself over-arrives.
		{"wrongparity.ptx", gemmLaunch(256), SyncRejected, SyncCheckSimulate, []int{62}},
		{"producerahead.ptx", SyncLaunch{}, SyncRejected, SyncCheckWait, []int{30, 26}},
		{"earlywait.ptx", SyncLaunch{}, SyncRejected, SyncCheckWait, []int{28, 34}},
		// The state wait can return after thread 64 completes phase 1.
		{"stalestate.ptx", SyncLaunch{}, SyncRejected, SyncCheckWait, []int{37, 45}},
		{"unordered.ptx", SyncLaunch{}, SyncRejected, SyncCheckSeparation, []int{24, 24}},
		{"nosync.ptx", SyncLaunch{}, SyncRejected, SyncCheckInit, []int{17, 21}},
		{"earlyinval.ptx", SyncLaunch{}, SyncRejected, SyncCheckInval, []int{23, 26}},
		{"openzero.ptx", SyncLaunch{}, SyncRejected, SyncCheckCompletion, []int{27, 33}},
		{"txoverflow.ptx", SyncLaunch{}, SyncRejected, SyncCheckCounter, []int{29, 32}},

		{"databranch.ptx", SyncLaunch{}, SyncUnsupported, SyncCheckSpecialize, []int{22}},
		{"gemm.ptx", SyncLaunch{Args: map[string]int64{"gemm_K": 256}}, SyncUnsupported, SyncCheckSpecialize, []int{61}},
		{"gemm.ptx", SyncLaunch{TensorBytes: gemmLaunch(0).TensorBytes}, SyncUnsupported, SyncCheckSpecialize, []int{50}},
	}
	for _, tt := range tests {
		k := syncKernel(t, filepath.Join("testdata", "wellsync", tt.file))
		r, err := CheckSync(k, tt.launch)
		if err != nil {
			t.Fatalf("%s: %v", tt.file, err)
		}
		if r.Verdict != tt.want {
			t.Errorf("%s %v: verdict %s, want %s; witness %+v", tt.file, tt.launch.Args, r.Verdict, tt.want, r.Witness)
			continue
		}
		if tt.want == SyncAccepted {
			if r.Witness != nil {
				t.Errorf("%s: accepted with witness %+v", tt.file, r.Witness)
			}
			continue
		}
		if r.Witness == nil {
			t.Errorf("%s: %s without witness", tt.file, r.Verdict)
			continue
		}
		if r.Witness.Check != tt.check || !slices.Equal(r.Witness.Lines, tt.lines) {
			t.Errorf("%s %v: witness %s at lines %v, want %s at %v: %s", tt.file, tt.launch.Args, r.Witness.Check, r.Witness.Lines, tt.check, tt.lines, r.Witness.Message)
		}
	}
}

// An accepted kernel must have been checked against real phases, not
// accepted for want of any.
func TestCheckSyncPhases(t *testing.T) {
	k := syncKernel(t, "testdata/wellsync/gemm.ptx")
	r, err := CheckSync(k, gemmLaunch(256))
	if err != nil {
		t.Fatal(err)
	}
	ends := make(map[string]int)
	contrib := make(map[string]int)
	for _, e := range r.Events {
		switch e.Kind {
		case SyncEventPhaseEnd:
			ends[e.Barrier]++
		case SyncEventUpdate, SyncEventAsyncUpdate:
			contrib[e.Barrier]++
		}
	}
	// Four tiles: full completes four times with three updates each; the
	// first three MMAs release empty and the last completes mma_done.
	want := map[string]int{"full": 4, "empty": 3, "mma_done": 1}
	wantContrib := map[string]int{"full": 12, "empty": 3, "mma_done": 1}
	for b, n := range want {
		if ends[b] != n || contrib[b] != wantContrib[b] {
			t.Errorf("%s: %d phase ends and %d updates, want %d and %d", b, ends[b], contrib[b], n, wantContrib[b])
		}
	}
}

func TestCheckSyncRoles(t *testing.T) {
	k := syncKernel(t, "testdata/wellsync/gemm.ptx")
	r, err := CheckSync(k, gemmLaunch(256))
	if err != nil {
		t.Fatal(err)
	}
	// The producer, the consumer and the other 126 threads take three
	// paths. The 126 stay one role until the epilogue wait, where each
	// thread waits on its own.
	var others []int
	for i := 1; i < 128; i++ {
		if i != 32 {
			others = append(others, i)
		}
	}
	var group []int
	leaves := 0
	for i, ro := range r.Roles {
		if slices.Equal(ro.Threads, others) {
			group = append(group, i)
		}
		child := false
		for _, other := range r.Roles {
			if other.Parent == i {
				child = true
			}
		}
		if !child {
			leaves++
			if len(ro.Threads) != 1 {
				t.Errorf("leaf role %d has threads %v, want one", i, ro.Threads)
			}
		}
		for _, e := range ro.Events {
			if r.Events[e].Kind == SyncEventWaitIssue && len(ro.Threads) != 1 {
				t.Errorf("wait at line %d is shared by threads %v", r.Events[e].Line, ro.Threads)
			}
		}
	}
	if len(group) != 1 {
		t.Errorf("%d roles with threads 1-127 but 32, want 1", len(group))
	}
	if leaves != 128 {
		t.Errorf("%d leaf roles, want 128", leaves)
	}
}

func TestCheckSyncHappensBefore(t *testing.T) {
	k := syncKernel(t, "testdata/wellsync/gemm.ptx")
	r, err := CheckSync(k, gemmLaunch(64))
	if err != nil || r.Verdict != SyncAccepted {
		t.Fatalf("%v %v", err, r.Witness)
	}
	find := func(kind SyncEventKind, line int) int {
		for i, e := range r.Events {
			if e.Kind == kind && e.Line == line {
				return i
			}
		}
		t.Fatalf("no %s event at line %d", kind, line)
		return -1
	}
	copyA := find(SyncEventAsyncExec, 61) // writes sA
	mma := find(SyncEventAsyncExec, 72)   // reads sA
	commit := find(SyncEventAsyncUpdate, 78)
	if !r.HappensBefore(copyA, mma) {
		t.Error("copy of A does not happen before the MMA reading it")
	}
	if r.HappensBefore(mma, copyA) {
		t.Error("MMA happens before the copy it reads")
	}
	if !r.HappensBefore(mma, commit) {
		t.Error("MMA does not happen before the commit that tracks it")
	}
}

func TestCheckSyncUnsupported(t *testing.T) {
	const head = `.version 8.8
.target sm_90a
.address_size 64
.visible .entry k()
.reqntid 64, 1, 1
{
	.reg .pred %p<4>;
	.reg .b32 %r<8>;
	.shared .align 8 .b64 bar;
	mov.u32 %r1, %tid.x;
	setp.ne.u32 %p1, %r1, 0;
	@%p1 bra $L_done;
	mbarrier.init.shared::cta.b64 [bar], 1;
`
	tests := []struct {
		name, body string
		launch     SyncLaunch
		reason     string
	}{
		{"elect", `	elect.sync %r2|%p2, 0xffffffff;
	@%p2 mbarrier.arrive.shared::cta.b64 _, [bar];
`, SyncLaunch{}, "ElectLowest"},
		{"one-shot probe", `	mbarrier.arrive.shared::cta.b64 _, [bar];
	mbarrier.test_wait.parity.shared::cta.b64 %p2, [bar], 0;
	selp.u32 %r2, 1, 0, %p2;
	st.shared.u32 [bar], %r2;
`, SyncLaunch{}, "between try_wait"},
		{"retry changes parity", `	mbarrier.arrive.shared::cta.b64 _, [bar];
	mov.u32 %r3, 0;
$L_w:
	mbarrier.try_wait.parity.shared::cta.b64 %p2, [bar], %r3;
	xor.b32 %r3, %r3, 1;
	@!%p2 bra $L_w;
`, SyncLaunch{}, "changes its operands"},
		{"loop bound", `	mov.u32 %r2, 0;
$L_loop:
	add.u32 %r2, %r2, 1;
	setp.lt.u32 %p2, %r2, 100;
	@%p2 bra $L_loop;
`, SyncLaunch{MaxLoopIterations: 10}, "exceeds 10 iterations"},
		{"noComplete", `	mbarrier.arrive.noComplete.shared::cta.b64 _, [bar], 1;
`, SyncLaunch{}, "noComplete"},
		{"remote address", `	mapa.shared::cluster.u32 %r2, bar, 1;
	mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%r2];
`, SyncLaunch{}, "not a resolved shared symbol"},
		{"named barrier count", `$L_done:
	bar.sync 1, 64;
	ret;
}
`, SyncLaunch{Block: [3]int{96, 1, 1}}, "expected 64"},
	}
	for _, tt := range tests {
		src := head + tt.body
		if !strings.Contains(tt.body, "ret;") {
			src += "$L_done:\n\tret;\n}\n"
		}
		m, err := ptx.ParseString(src)
		if err != nil {
			t.Fatalf("%s: %v", tt.name, err)
		}
		r, err := CheckSync(m.Kernels[0], tt.launch)
		if err != nil {
			t.Fatalf("%s: %v", tt.name, err)
		}
		if r.Verdict != SyncUnsupported || r.Witness == nil || !strings.Contains(r.Witness.Message, tt.reason) {
			t.Errorf("%s: %s %+v, want unsupported: %s", tt.name, r.Verdict, r.Witness, tt.reason)
		}
	}
}

func TestCheckSyncInvalidLaunch(t *testing.T) {
	k := syncKernel(t, "testdata/wellsync/gemm.ptx")
	for _, l := range []SyncLaunch{
		{Block: [3]int{2048, 1, 1}},
		{Grid: [3]int{2, 1, 1}, CTA: [3]int{2, 0, 0}},
	} {
		if _, err := CheckSync(k, l); err == nil {
			t.Errorf("%+v: no error", l)
		}
	}
	if _, err := CheckSync(nil, SyncLaunch{}); err == nil {
		t.Error("nil kernel: no error")
	}
}

func TestCheckSyncCLCAndCTA2(t *testing.T) {
	// Well-synchronized CLC try_cancel loop: thread 0 issues expect_tx(16) and
	// try_cancel, waits on parity, flips parity, and bar.sync 0 separates
	// iterations so the next try_cancel cannot race with the previous wait.
	clcGood := `.version 9.4
.target sm_100a
.address_size 64
.visible .entry clc_loop(.param .u32 iters)
{
	.reg .pred %p<4>;
	.reg .b32 %r<8>;
	.reg .b64 %rd<4>;
	.reg .b128 %q<2>;
	.shared .align 8 .u64 mbar;
	.shared .align 16 .b8 resp[16];
	ld.param.u32 %r1, [iters];
	mov.u32 %r2, %tid.x;
	setp.eq.u32 %p1, %r2, 0;
	@!%p1 bra $L_init_done;
	mbarrier.init.shared::cta.b64 [mbar], 1;
$L_init_done:
	bar.sync 0;
	mov.u32 %r3, 0;
	mov.u32 %r4, 0;
$L_loop:
	setp.ge.s32 %p2, %r3, %r1;
	@%p2 bra $L_done;
	@!%p1 bra $L_after_issue;
	mbarrier.arrive.expect_tx.shared::cta.b64 _, [mbar], 16;
	clusterlaunchcontrol.try_cancel.async.shared::cta.mbarrier::complete_tx::bytes.b128 [resp], [mbar];
$L_after_issue:
	@!%p1 bra $L_after_wait;
$L_wait:
	mbarrier.try_wait.parity.shared::cta.b64 %p3, [mbar], %r4;
	@!%p3 bra $L_wait;
	clusterlaunchcontrol.query_cancel.is_canceled.pred.b128 %p3, %q1;
	xor.b32 %r4, %r4, 1;
$L_after_wait:
	bar.sync 0;
	add.s32 %r3, %r3, 1;
	bra $L_loop;
$L_done:
	ret;
}
`
	m, err := ptx.ParseString(clcGood)
	if err != nil {
		t.Fatal(err)
	}
	r, err := CheckSync(m.Kernels[0], SyncLaunch{Block: [3]int{64, 1, 1}, Args: map[string]int64{"iters": 3}})
	if err != nil {
		t.Fatal(err)
	}
	if r.Verdict != SyncAccepted {
		t.Fatalf("clcGood: %s %+v, want accepted", r.Verdict, r.Witness)
	}

	// Negative CLC test: missing expect_tx (16 bytes completed without expect_tx)
	// drives the transaction counter out of bounds / fails simulation.
	clcNoExpect := strings.Replace(clcGood, "\tmbarrier.arrive.expect_tx.shared::cta.b64 _, [mbar], 16;\n", "\tmbarrier.arrive.shared::cta.b64 _, [mbar];\n", 1)
	m, err = ptx.ParseString(clcNoExpect)
	if err != nil {
		t.Fatal(err)
	}
	r, err = CheckSync(m.Kernels[0], SyncLaunch{Block: [3]int{64, 1, 1}, Args: map[string]int64{"iters": 2}})
	if err != nil {
		t.Fatal(err)
	}
	if r.Verdict != SyncRejected {
		t.Fatalf("clcNoExpect: %s %+v, want rejected", r.Verdict, r.Witness)
	}

	// Well-synchronized cta_group::2 + TMA multicast::cluster + tcgen05.commit
	// with barrier.cluster.{arrive,wait} and bar.warp.sync before commit.
	cta2Good := `.version 9.4
.target sm_100a
.address_size 64
.visible .entry cta2_umma(.param .u64 tmap_b)
{
	.reg .pred %p<5>;
	.reg .b16 %rs<2>;
	.reg .b32 %r<8>;
	.reg .b64 %rd<4>;
	.shared .align 8 .u64 full;
	.shared .align 8 .u64 done;
	.shared .align 128 .b8 smem_b[16384];
	mov.u32 %r1, %tid.x;
	setp.eq.u32 %p1, %r1, 0;
	@!%p1 bra $L_init_done;
	mbarrier.init.shared::cta.b64 [full], 1;
	mbarrier.init.shared::cta.b64 [done], 1;
$L_init_done:
	barrier.cluster.arrive.aligned;
	barrier.cluster.wait.aligned;
	@!%p1 bra $L_after_tma;
	mbarrier.arrive.expect_tx.shared::cta.b64 _, [full], 16384;
	mov.u32 %r2, 0;
	mov.u16 %rs1, 3;
	cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [smem_b], [tmap_b, {%r2, %r2}], [full], %rs1;
$L_after_tma:
	setp.lt.u32 %p2, %r1, 32;
	@!%p2 bra $L_after_mma;
$L_wait_full:
	mbarrier.try_wait.parity.shared::cta.b64 %p3, [full], 0;
	@!%p3 bra $L_wait_full;
	bar.warp.sync 0xffffffff;
	@!%p1 bra $L_after_mma;
	tcgen05.mma.cta_group::2.kind::f16 [%r2], %rd1, %rd2, %r2, %p1;
	tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [done], %rs1;
$L_after_mma:
$L_wait_done:
	mbarrier.try_wait.parity.shared::cta.b64 %p4, [done], 0;
	@!%p4 bra $L_wait_done;
	barrier.cluster.arrive.aligned;
	barrier.cluster.wait.aligned;
	ret;
}
`
	m, err = ptx.ParseString(cta2Good)
	if err != nil {
		t.Fatal(err)
	}
	launch := SyncLaunch{
		Block:       [3]int{64, 1, 1},
		Grid:        [3]int{2, 1, 1},
		TensorBytes: map[string]int64{"tmap_b": 16384},
	}
	r, err = CheckSync(m.Kernels[0], launch)
	if err != nil {
		t.Fatal(err)
	}
	if r.Verdict != SyncAccepted {
		t.Fatalf("cta2Good: %s %+v, want accepted", r.Verdict, r.Witness)
	}
	if len(r.Assumptions) == 0 || !strings.Contains(r.Assumptions[0], "cta_group::2") {
		t.Fatalf("cta2Good: assumptions = %v, want cta_group::2 local-CTA assumption", r.Assumptions)
	}

	// Negative cta_group::2 test: missing mbarrier.init on done.
	cta2NoInit := strings.Replace(cta2Good, "\tmbarrier.init.shared::cta.b64 [done], 1;\n", "", 1)
	m, err = ptx.ParseString(cta2NoInit)
	if err != nil {
		t.Fatal(err)
	}
	r, err = CheckSync(m.Kernels[0], launch)
	if err != nil {
		t.Fatal(err)
	}
	if r.Verdict != SyncRejected || r.Witness == nil || !strings.Contains(r.Witness.Message, "used before mbarrier.init") {
		t.Fatalf("cta2NoInit: %s %+v, want rejected (used before mbarrier.init)", r.Verdict, r.Witness)
	}
}

// TestMinIdeal checks the minimum-cut search against enumeration of every
// ideal of random partial orders.
func TestMinIdeal(t *testing.T) {
	rng := rand.New(rand.NewSource(1))
	for iter := 0; iter < 2000; iter++ {
		n := 1 + rng.Intn(8)
		reach := make([][]bool, n)
		for i := range reach {
			reach[i] = make([]bool, n)
		}
		for i := 0; i < n; i++ {
			for j := i + 1; j < n; j++ {
				if rng.Intn(3) == 0 {
					reach[i][j] = true
				}
			}
		}
		for k := 0; k < n; k++ { // transitive closure
			for i := 0; i < n; i++ {
				for j := 0; j < n; j++ {
					if reach[i][k] && reach[k][j] {
						reach[i][j] = true
					}
				}
			}
		}
		da := make([]int64, n)
		dx := make([]int64, n)
		w := make([]int64, n)
		for i := range w {
			w[i] = rng.Int63n(41) - 20
			if rng.Intn(2) == 0 {
				da[i] = -1
			}
			dx[i] = rng.Int63n(21) - 10
		}
		isIdeal := func(set int) bool {
			for i := 0; i < n; i++ {
				for j := 0; j < n; j++ {
					if set&(1<<j) != 0 && reach[i][j] && set&(1<<i) == 0 {
						return false
					}
				}
			}
			return true
		}
		excl := rng.Intn(n+1) - 1
		var want int64 = 1 << 62
		for set := 0; set < 1<<n; set++ {
			if !isIdeal(set) || excl >= 0 && set&(1<<excl) != 0 {
				continue
			}
			var s int64
			for i := 0; i < n; i++ {
				if set&(1<<i) != 0 {
					s += w[i]
				}
			}
			want = min(want, s)
		}
		got, ideal := minIdeal(reach, w, excl)
		var set int
		var sum int64
		for i, in := range ideal {
			if in {
				set |= 1 << i
				sum += w[i]
			}
		}
		if got != want || sum != got || !isIdeal(set) || excl >= 0 && ideal[excl] {
			t.Fatalf("iter %d: minIdeal = %d (ideal %b, sum %d), want %d", iter, got, set, sum, want)
		}

		// minState over proper ideals (closed) and all ideals (open).
		n0 := int64(1 + rng.Intn(3))
		for _, closed := range []bool{true, false} {
			res := minState(n0, reach, da, dx, closed)
			bestA, bestX, found := int64(0), int64(0), false
			for set := 0; set < 1<<n; set++ {
				if !isIdeal(set) || closed && set == 1<<n-1 {
					continue
				}
				a, x := n0, int64(0)
				for i := 0; i < n; i++ {
					if set&(1<<i) != 0 {
						a += da[i]
						x += dx[i]
					}
				}
				if !found || a < bestA || a == bestA && x < bestX {
					bestA, bestX, found = a, x, true
				}
			}
			if res.found != found || found && (res.a != bestA || res.x != bestX) {
				t.Fatalf("iter %d closed=%v: minState = (%d, %d), want (%d, %d)", iter, closed, res.a, res.x, bestA, bestX)
			}
			if found && res.positive != (bestA > 0 || bestA == 0 && bestX > 0) {
				t.Fatalf("iter %d: positive = %v for (%d, %d)", iter, res.positive, bestA, bestX)
			}
		}
	}
}
