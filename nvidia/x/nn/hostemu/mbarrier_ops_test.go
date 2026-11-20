package hostemu

import (
	"encoding/binary"
	"fmt"
	"math"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/internal/testdeadline"
)

// The tests in this file check the mbarrier operations against the PTX ISA
// (section "Parallel Synchronization and Communication Instructions:
// mbarrier"), each with planted protocol mutants the emulator must reject.

// runSingle runs body on one thread with two mbarriers, b and c, and an
// int array f of 8 results, and returns f.
func runSingle(t *testing.T, body string) ([]uint32, error) {
	t.Helper()
	return runThreads(t, 1, body)
}

// runThreads is runSingle with a block of n threads.
func runThreads(t *testing.T, n int, body string) ([]uint32, error) {
	t.Helper()
	src := fmt.Sprintf(`
__global__ void k(int* f) {
    __shared__ uint64_t b, c;
    %s
}`, body)
	res, err := Run(testdeadline.Context(t), t.TempDir(), Program{
		Source:  src,
		Launch:  fmt.Sprintf("eg_emu_launch(dim3(1), dim3(%d), 0, k, f)", n),
		Buffers: []Buffer{{"f", "int", Poison(8 * 4)}},
	})
	if err != nil {
		return nil, err
	}
	return u32s(res["f"]), nil
}

// TestMBarrierSingleThread checks operations whose effect one thread can
// observe with test_wait, against the values the PTX ISA gives.
func TestMBarrierSingleThread(t *testing.T) {
	if _, err := Compiler(); err != nil {
		t.Skip(err)
	}
	tests := []struct {
		name string
		body string
		want []uint32
	}{
		{
			// "the pending arrival count is decremented by count", and the
			// expected count of the next phase is unchanged.
			"arrive count",
			`eg_emu_mbar_init(&b, 5);
    eg_emu_mbar_arrive(&b, 3);
    f[0] = eg_emu_mbar_test_wait(&b, 0);
    eg_emu_mbar_arrive(&b, 2);
    f[1] = eg_emu_mbar_test_wait(&b, 0);
    eg_emu_mbar_arrive(&b, 4);
    f[2] = eg_emu_mbar_test_wait(&b, 1);
    eg_emu_mbar_arrive(&b);
    f[3] = eg_emu_mbar_test_wait(&b, 1);`,
			[]uint32{0, 1, 0, 1},
		},
		{
			// arrive_drop decrements the expected count "for all the
			// subsequent phases" and arrives in the current one.
			"arrive_drop count",
			`eg_emu_mbar_init(&b, 6);
    eg_emu_mbar_arrive_drop(&b, 2);
    f[0] = eg_emu_mbar_test_wait(&b, 0);
    eg_emu_mbar_arrive(&b, 4);
    f[1] = eg_emu_mbar_test_wait(&b, 0);
    eg_emu_mbar_arrive(&b, 3);
    f[2] = eg_emu_mbar_test_wait(&b, 1);
    eg_emu_mbar_arrive(&b);
    f[3] = eg_emu_mbar_test_wait(&b, 1);
    eg_emu_mbar_init(&c, 2);
    eg_emu_mbar_arrive_drop_expect_tx(&c, 16);
    eg_emu_mbar_arrive(&c);
    f[4] = eg_emu_mbar_test_wait(&c, 0);
    eg_emu_mbar_complete_tx(&c, 16);
    f[5] = eg_emu_mbar_test_wait(&c, 0);
    eg_emu_mbar_arrive(&c);
    f[6] = eg_emu_mbar_test_wait(&c, 1);`,
			[]uint32{0, 1, 0, 1, 0, 1, 1},
		},
		{
			// pending_count is "the pending count of the mbarrier object
			// prior to the arrive-on operation".
			"noComplete and pending_count",
			`eg_emu_mbar_init(&b, 3);
    uint64_t s = eg_emu_mbar_arrive_no_complete(&b, 2);
    f[0] = eg_emu_mbar_pending_count(s);
    f[1] = eg_emu_mbar_test_wait(&b, 0);
    eg_emu_mbar_arrive(&b);
    f[2] = eg_emu_mbar_test_wait(&b, 0);
    eg_emu_mbar_init(&c, 4);
    eg_emu_mbar_arrive(&c);
    s = eg_emu_mbar_arrive_drop_no_complete(&c, 1);
    f[3] = eg_emu_mbar_pending_count(s);
    eg_emu_mbar_arrive(&c, 2);
    f[4] = eg_emu_mbar_test_wait(&c, 0);
    eg_emu_mbar_arrive(&c, 3);
    f[5] = eg_emu_mbar_test_wait(&c, 1);`,
			[]uint32{3, 0, 1, 3, 1, 1},
		},
		{
			// expect_tx "increases the tx-count", complete_tx decrements
			// it, and the phase completes when arrivals and tx-count are
			// both zero, the tx-count passing through negative values.
			"expect_tx and complete_tx",
			`eg_emu_mbar_init(&b, 1);
    eg_emu_mbar_expect_tx(&b, 64);
    eg_emu_mbar_arrive(&b);
    f[0] = eg_emu_mbar_test_wait(&b, 0);
    eg_emu_mbar_complete_tx(&b, 48);
    f[1] = eg_emu_mbar_test_wait(&b, 0);
    eg_emu_mbar_complete_tx(&b, 16);
    f[2] = eg_emu_mbar_test_wait(&b, 0);
    eg_emu_mbar_complete_tx(&b, 32);
    eg_emu_mbar_arrive(&b);
    f[3] = eg_emu_mbar_test_wait(&b, 1);
    eg_emu_mbar_expect_tx(&b, 32);
    f[4] = eg_emu_mbar_test_wait(&b, 1);
    eg_emu_mbar_init(&c, 1);
    eg_emu_mbar_expect_tx(&c, (1 << 20) - 1);
    eg_emu_mbar_complete_tx(&c, (1 << 20) - 1);
    eg_emu_mbar_complete_tx(&c, (1 << 20) - 1);
    eg_emu_mbar_expect_tx(&c, (1 << 20) - 1);
    eg_emu_mbar_arrive(&c);
    f[5] = eg_emu_mbar_test_wait(&c, 0);`,
			[]uint32{0, 0, 1, 0, 1, 1},
		},
		{
			// A state names "the current or the immediately preceding
			// phase".
			"state tokens",
			`eg_emu_mbar_init(&b, 2);
    uint64_t s0 = eg_emu_mbar_arrive(&b);
    f[0] = eg_emu_mbar_test_wait_state(&b, s0);
    eg_emu_mbar_arrive(&b);
    f[1] = eg_emu_mbar_test_wait_state(&b, s0);
    uint64_t s1 = eg_emu_mbar_arrive(&b);
    f[2] = eg_emu_mbar_test_wait_state(&b, s1);
    f[3] = eg_emu_mbar_test_wait_state(&b, s0);
    f[4] = eg_emu_mbar_try_wait_state(&b, s0, 100);
    eg_emu_mbar_wait_state(&b, s0);`,
			[]uint32{0, 1, 0, 1, 1},
		},
		{
			// inval makes the memory reusable for a new mbarrier, and the
			// count range is [1, 2^20 - 1].
			"inval and reinit",
			`eg_emu_mbar_init(&b, 1);
    eg_emu_mbar_init(&b, 1);
    eg_emu_mbar_arrive(&b);
    eg_emu_mbar_wait(&b, 0);
    eg_emu_mbar_inval(&b);
    eg_emu_mbar_init(&b, 2);
    eg_emu_mbar_arrive(&b);
    f[0] = eg_emu_mbar_test_wait(&b, 0);
    eg_emu_mbar_arrive(&b);
    f[1] = eg_emu_mbar_test_wait(&b, 0);
    eg_emu_mbar_inval(&b);
    eg_emu_mbar_init(&c, (1 << 20) - 1);
    eg_emu_mbar_arrive(&c, (1 << 20) - 1);
    f[2] = eg_emu_mbar_test_wait(&c, 0);`,
			[]uint32{0, 1, 1},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			got, err := runSingle(t, tt.body)
			if err != nil {
				t.Fatal(err)
			}
			for i, w := range tt.want {
				if got[i] != w {
					t.Errorf("f = %v, want %v", got[:len(tt.want)], tt.want)
					break
				}
			}
		})
	}
}

// TestMBarrierMisuse checks that misuses the PTX ISA leaves undefined, or
// whose counts leave the ranges it gives, fail the run.
func TestMBarrierMisuse(t *testing.T) {
	if _, err := Compiler(); err != nil {
		t.Skip(err)
	}
	tests := []struct {
		name    string
		body    string
		want    string
		threads int // 0 means 1
	}{
		{"init count range", "eg_emu_mbar_init(&b, 1 << 20);", "bad barrier address or count", 0},
		{"arrive count range", "eg_emu_mbar_init(&b, 1); eg_emu_mbar_arrive(&b, 1 << 20);", "arrival count 1048576 outside [1, 1048575]", 0},
		{"arrive count zero", "eg_emu_mbar_init(&b, 1); eg_emu_mbar_arrive(&b, 0);", "arrival count 0 outside", 0},
		{"arrive count over pending", "eg_emu_mbar_init(&b, 2); eg_emu_mbar_arrive(&b, 3);", "more than 2 arrivals", 0},
		{"tx range", "eg_emu_mbar_init(&b, 1); eg_emu_mbar_expect_tx(&b, 1 << 20);", "tx-count 1048576 outside", 0},
		{"tx range summed", "eg_emu_mbar_init(&b, 1); eg_emu_mbar_expect_tx(&b, 1 << 19); eg_emu_mbar_arrive_expect_tx(&b, 1 << 19);", "tx-count 1048576 outside", 0},
		{"tx range negative", "eg_emu_mbar_init(&b, 1); eg_emu_mbar_complete_tx(&b, 1 << 20);", "tx-count -1048576 outside", 0},
		{"complete_tx short", "eg_emu_mbar_init(&b, 1); eg_emu_mbar_expect_tx(&b, 32); eg_emu_mbar_arrive(&b); eg_emu_mbar_complete_tx(&b, 16);", "16 transaction bytes outstanding", 0},
		{"drop to zero", "eg_emu_mbar_init(&b, 1); eg_emu_mbar_arrive_drop(&b);", "expecting 0", 0},
		{"noComplete completes", "eg_emu_mbar_init(&b, 2); eg_emu_mbar_arrive_no_complete(&b, 2);", "noComplete arrival completes phase 0", 0},
		{"pending_count of plain state", "eg_emu_mbar_init(&b, 2); f[0] = eg_emu_mbar_pending_count(eg_emu_mbar_arrive(&b));", "not from a .noComplete arrival", 0},
		{"state of another barrier", "eg_emu_mbar_init(&b, 1); eg_emu_mbar_init(&c, 2); eg_emu_mbar_wait_state(&b, eg_emu_mbar_arrive(&c));", "is not from an arrival on mbarrier", 0},
		{"state across reinit", "eg_emu_mbar_init(&b, 2); uint64_t s = eg_emu_mbar_arrive(&b); eg_emu_mbar_inval(&b); eg_emu_mbar_init(&b, 2); f[0] = eg_emu_mbar_test_wait_state(&b, s);", "is not from an arrival on mbarrier", 0},
		{"stale state", "eg_emu_mbar_init(&b, 1); uint64_t s = eg_emu_mbar_arrive(&b); eg_emu_mbar_arrive(&b); eg_emu_mbar_arrive(&b); f[0] = eg_emu_mbar_try_wait_state(&b, s);", "immediately preceding phase", 0},
		{"arrive after inval", "eg_emu_mbar_init(&b, 1); eg_emu_mbar_inval(&b); eg_emu_mbar_arrive(&b);", "used after mbarrier.inval", 0},
		{"wait after inval", "eg_emu_mbar_init(&b, 1); eg_emu_mbar_inval(&b); eg_emu_mbar_wait(&b, 0);", "used after mbarrier.inval", 0},
		{"inval twice", "eg_emu_mbar_init(&b, 1); eg_emu_mbar_inval(&b); eg_emu_mbar_inval(&b);", "used after mbarrier.inval", 0},
		{"inval uninitialized", "eg_emu_mbar_inval(&b);", "uninitialized mbarrier", 0},
		{"inval with bytes outstanding", "eg_emu_mbar_init(&b, 1); eg_emu_mbar_arrive_expect_tx(&b, 32); eg_emu_mbar_inval(&b);", "invalidated in phase 0 with 32 transaction bytes outstanding", 0},
		{"reinit in use", "eg_emu_mbar_init(&b, 2); eg_emu_mbar_arrive(&b); eg_emu_mbar_init(&b, 2);", "reinitialized while in use", 0},
		{"reinit after a phase", "eg_emu_mbar_init(&b, 1); eg_emu_mbar_arrive(&b); eg_emu_mbar_init(&b, 1);", "reinitialized while in use", 0},
		{"try_wait parity", "eg_emu_mbar_init(&b, 1); f[0] = eg_emu_mbar_try_wait(&b, 2);", "not 0 or 1", 0},
		{"multicast outside a cluster", "eg_emu_mbar_init(&b, 1); eg_emu_mbar_arrive_multicast(&b, 1, 1);", "multicast outside a thread-block cluster", 0},
		{
			// Thread 0 invalidates b once thread 1 waits on it.
			"inval with threads waiting",
			`if (threadIdx.x == 0) eg_emu_mbar_init(&b, 1);
    __syncthreads();
    if (threadIdx.x == 1) {
        eg_emu_mbar_wait(&b, 0);
        return;
    }
    for (;;) {
        {
            std::lock_guard<std::mutex> l(eg_emu_cur_block->bar_mu);
            if (eg_emu_cur_block->waiting_mbar == 1) break;
        }
        __nanosleep(1000);
    }
    eg_emu_mbar_inval(&b);`,
			"invalidated with threads waiting", 2,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			_, err := runThreads(t, max(tt.threads, 1), tt.body)
			if err == nil || !strings.Contains(err.Error(), tt.want) {
				t.Errorf("err = %v, want %q", err, tt.want)
			}
		})
	}
}

// dropSrc runs three phases of an mbarrier of 4 threads, of which thread 3
// opts out after the first with arrive_drop. MUT selects a mutation.
const dropSrc = `
#ifndef MUT
#define MUT 0
#endif
__global__ void k(int* f) {
    __shared__ uint64_t b;
    const int t = threadIdx.x;
    if (t == 0) eg_emu_mbar_init(&b, 4);
    __syncthreads();
    if (t == 3) {
#if MUT == 1  // 1: leave with a plain arrive
        eg_emu_mbar_arrive(&b);
#else
        eg_emu_mbar_arrive_drop(&b);
#endif
        return;
    }
    for (int p = 0; p < 3; ++p) {
        eg_emu_mbar_arrive(&b);
        eg_emu_mbar_wait(&b, p & 1);
    }
    f[t] = 1;
}
`

// TestMBarrierArriveDrop checks that a thread that leaves with arrive_drop
// is not expected in later phases, and that one that leaves with a plain
// arrive deadlocks the others.
func TestMBarrierArriveDrop(t *testing.T) {
	if _, err := Compiler(); err != nil {
		t.Skip(err)
	}
	for _, tt := range []struct {
		mut  int
		want string // error, or "" for success
	}{
		{0, ""},
		{1, "deadlock"},
	} {
		t.Run(fmt.Sprint("mut", tt.mut), func(t *testing.T) {
			t.Parallel()
			res, err := Run(testdeadline.Context(t), t.TempDir(), Program{
				Source:  dropSrc,
				Flags:   []string{fmt.Sprintf("-DMUT=%d", tt.mut)},
				Launch:  "eg_emu_launch(dim3(1), dim3(4), 0, k, f)",
				Buffers: []Buffer{{"f", "int", zeros(4 * 4)}},
			})
			if tt.want != "" {
				if err == nil || !strings.Contains(err.Error(), tt.want) {
					t.Fatalf("err = %v, want %q", err, tt.want)
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			if f := u32s(res["f"]); f[0] != 1 || f[1] != 1 || f[2] != 1 {
				t.Errorf("f = %v, want threads 0-2 done", f)
			}
		})
	}
}

// tokenSrc has 32 threads each arrive on an mbarrier and wait with the
// state its arrival returned, for two rounds of a bulk copy that thread 0
// issues. MUT selects a mutation.
const tokenSrc = `
#ifndef MUT
#define MUT 0
#endif
__global__ void k(const float* in, float* out) {
    float* s = (float*)eg_emu_dynamic_smem();
    __shared__ uint64_t bar;
    const int t = threadIdx.x;
    if (t == 0) eg_emu_mbar_init(&bar, 32);
    __syncthreads();
    uint64_t first = 0;
    for (int k = 0; k < 2; ++k) {
        uint64_t st;
        if (t == 0) {
            st = eg_emu_mbar_arrive_expect_tx(&bar, 32 * 4);
            eg_emu_cp_async_bulk(s, in + 32 * k, 32 * 4, &bar);
        } else {
            st = eg_emu_mbar_arrive(&bar);
        }
        if (k == 0) first = st;
#if MUT == 1  // 1: wait in round 2 with the state of round 1
        if (k == 1) st = first;
#endif
        if (k == 0) eg_emu_mbar_wait_state(&bar, st);
        else while (!eg_emu_mbar_try_wait_state(&bar, st)) {}
        out[32 * k + t] = s[t];
        __syncthreads();
    }
}
`

// TestMBarrierStateWait checks waits on the state an arrival returns: each
// completes when that arrival's phase does. A state from the phase before
// returns at once, before the copy lands, or, once the barrier has moved
// on, names a phase too old to wait on; the mutant fails either way.
func TestMBarrierStateWait(t *testing.T) {
	if _, err := Compiler(); err != nil {
		t.Skip(err)
	}
	in := make([]byte, 64*4)
	for i := range 64 {
		binary.LittleEndian.PutUint32(in[4*i:], math.Float32bits(float32(i+1)))
	}
	for _, mut := range []int{0, 1} {
		t.Run(fmt.Sprint("mut", mut), func(t *testing.T) {
			t.Parallel()
			for range 3 {
				res, err := Run(testdeadline.Context(t), t.TempDir(), Program{
					Source:  tokenSrc,
					Flags:   []string{fmt.Sprintf("-DMUT=%d", mut)},
					Launch:  "eg_emu_launch(dim3(1), dim3(32), 32 * 4, k, in, out)",
					Buffers: []Buffer{{"in", "float", in}, {"out", "float", Poison(64 * 4)}},
				})
				ok := err == nil
				if ok {
					for i, v := range f32s(res["out"]) {
						ok = ok && v == float32(i+1)
					}
				}
				if mut == 0 && !ok {
					t.Fatalf("correct kernel: %s", outcome(ok, err))
				}
				if mut != 0 && ok {
					t.Fatal("mutant produced correct output")
				}
				t.Logf("%s", outcome(ok, err))
			}
		})
	}
}

// tryWaitSrc has thread 1 wait for a bulk copy that thread 0 issues once
// thread 1 has arrived on ready, with a loop on try_wait. MUT 1 takes one
// try_wait for the completed wait.
const tryWaitSrc = `
#ifndef MUT
#define MUT 0
#endif
__global__ void k(const float* in, float* out, int* f) {
    float* s = (float*)eg_emu_dynamic_smem();
    __shared__ uint64_t full, ready;
    const int t = threadIdx.x;
    if (t == 0) {
        eg_emu_mbar_init(&full, 1);
        eg_emu_mbar_init(&ready, 1);
    }
    __syncthreads();
    if (t == 0) {
        eg_emu_mbar_wait(&ready, 0);
        eg_emu_mbar_arrive_expect_tx(&full, 16 * 4);
        eg_emu_cp_async_bulk(s, in, 16 * 4, &full);
        return;
    }
    eg_emu_mbar_arrive(&ready);
#if MUT == 1
    f[0] = eg_emu_mbar_try_wait(&full, 0, 1000000);
#else
    int n = 0;
    while (!eg_emu_mbar_try_wait(&full, 0, 1000000)) ++n;
    f[0] = n;
#endif
    for (int i = 0; i < 16; ++i) out[i] = s[i];
}
`

// TestMBarrierTryWait checks that try_wait may return false before the
// phase completes ("following a system-dependent time limit"), so that a
// kernel that does not retry reads the copy before it lands.
func TestMBarrierTryWait(t *testing.T) {
	if _, err := Compiler(); err != nil {
		t.Skip(err)
	}
	in := make([]byte, 16*4)
	for i := range 16 {
		binary.LittleEndian.PutUint32(in[4*i:], math.Float32bits(float32(i+1)))
	}
	for _, mut := range []int{0, 1} {
		t.Run(fmt.Sprint("mut", mut), func(t *testing.T) {
			t.Parallel()
			for range 3 {
				res, err := Run(testdeadline.Context(t), t.TempDir(), Program{
					Source:  tryWaitSrc,
					Flags:   []string{fmt.Sprintf("-DMUT=%d", mut)},
					Launch:  "eg_emu_launch(dim3(1), dim3(2), 16 * 4, k, in, out, f)",
					Buffers: []Buffer{{"in", "float", in}, {"out", "float", Poison(16 * 4)}, {"f", "int", Poison(4)}},
				})
				if err != nil {
					t.Fatal(err)
				}
				ok := true
				for i, v := range f32s(res["out"]) {
					ok = ok && v == float32(i+1)
				}
				f := u32s(res["f"])[0]
				switch mut {
				case 0:
					if !ok || f != 1 {
						t.Errorf("retry loop: output correct %v after %d false results, want correct after 1", ok, f)
					}
				case 1:
					if ok || f != 0 {
						t.Errorf("single try_wait: output correct %v, result %d; want wrong output and false", ok, f)
					}
				}
			}
		})
	}
}

// TestMBarrierForms checks that each row of MBarrierForms names a function
// the header defines and a SYNCS instruction or a reason there is none.
func TestMBarrierForms(t *testing.T) {
	hdr, err := Source(Header)
	if err != nil {
		t.Fatal(err)
	}
	for _, f := range MBarrierForms {
		if !strings.Contains(string(hdr), " "+f.Func+"(") {
			t.Errorf("%s: %s is not a function of %s", f.PTX, f.Func, Header)
		}
		if f.SASS == "" && f.Note == "" || f.SASS != "" && !strings.HasPrefix(f.SASS, "SYNCS.") {
			t.Errorf("%s: SASS %q, note %q", f.PTX, f.SASS, f.Note)
		}
		if !strings.HasPrefix(f.PTX, "mbarrier.") {
			t.Errorf("%s: not an mbarrier instruction", f.PTX)
		}
	}
}

// TestMBarrierSemForms checks that under Run the _sem forms of mbarsem.h
// behave as the plain forms: a host thread sees every write after any
// wait, so the qualifiers change nothing there (CheckHazards models them).
func TestMBarrierSemForms(t *testing.T) {
	if _, err := Compiler(); err != nil {
		t.Skip(err)
	}
	const src = `
__global__ void k(unsigned* out) {
    __shared__ uint64_t bar;
    __shared__ unsigned v;
    if (threadIdx.x == 0) eg_emu_mbar_init(&bar, 1);
    __syncthreads();
    if (threadIdx.x == 32) {
        v = 7;
        eg_emu_fence_acq_rel(EG_EMU_SCOPE_CLUSTER);
        eg_emu_mbar_arrive_sem(&bar, 1, EG_EMU_RELAXED);
    }
    if (threadIdx.x == 0) {
        while (!eg_emu_mbar_try_wait_sem(&bar, 0, EG_EMU_RELAXED)) {}
        eg_emu_fence_acq_rel(0);
        out[0] = v;
    }
}`
	res, err := Run(testdeadline.Context(t), t.TempDir(), Program{
		Source:  src,
		Launch:  "eg_emu_launch(dim3(1), dim3(64), 0, k, out)",
		Buffers: []Buffer{{"out", "unsigned", Poison(4)}},
	})
	if err != nil {
		t.Fatal(err)
	}
	if got := binary.LittleEndian.Uint32(res["out"]); got != 7 {
		t.Fatalf("out = %d, want 7", got)
	}
}
