package stepwait

import (
	"encoding/binary"
	"fmt"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/internal/testdeadline"

	"github.com/tmc/lib/nvidia/x/cudahostemu"
	"github.com/tmc/lib/nvidia/x/stepdesc"
)

const emuKernels = `
extern "C" __global__ void wait_case(const unsigned long long* word, unsigned long long want,
                                     int past, unsigned* abort, unsigned long long spin_limit, unsigned* cause,
                                     unsigned long long* elapsed) {
    const unsigned long long t0 = eg_now_ns();
    const unsigned long long deadline = past ? 0ull : t0 + 60000000000ull;
    cause[0] = eg_wait_ge(word, want, deadline, abort, spin_limit);
    elapsed[0] = eg_now_ns() - t0;
}

// raise_twice raises 7 and then 9 into a clear abort word.
extern "C" __global__ void raise_twice(unsigned* abort, unsigned* got) {
    got[0] = eg_raise(abort, 7u);
    got[1] = eg_raise(abort, 9u);
    got[2] = eg_raise(nullptr, 9u);
}

// wait_mid has thread 1 store 9 into *word (publish) or raise 42 after
// 10 ms while thread 0 waits for 9.
extern "C" __global__ void wait_mid(unsigned long long* word, unsigned* abort, int publish, unsigned* cause) {
    if (threadIdx.x == 1u) {
        const unsigned long long t0 = eg_now_ns();
        while (eg_now_ns() - t0 < 10000000ull) {}
        if (publish) {
            atomicExch(word, 9ull);
        } else {
            eg_raise(abort, 42u);
        }
    } else {
        cause[0] = eg_wait_ge(word, 9ull, eg_now_ns() + 60000000000ull, abort, 0ull);
    }
}

// barrier_run runs up to three barriers in epochs 1 to 3 and records,
// per thread, the cause it stopped with and the barriers it passed.
// Mode 1 stalls CTA 3, which never arrives; mode 2 has CTA 0 raise 42
// before the second barrier.
extern "C" __global__ void barrier_run(unsigned long long* slot, unsigned* abort, int mode,
                                       unsigned long long budget_ns, unsigned* cause, unsigned* passed) {
    const unsigned t = blockIdx.x * blockDim.x + threadIdx.x;
    cause[t] = 0xffffffffu;
    passed[t] = 0u;
    if (mode == 1 && blockIdx.x == 3u) {
        return;
    }
    for (unsigned e = 1u; e <= 3u; ++e) {
        if (mode == 2 && e == 2u && blockIdx.x == 0u && threadIdx.x == 0u) {
            eg_raise(abort, 42u);
        }
        const unsigned c = eg_grid_barrier(slot, e, eg_now_ns() + budget_ns, abort, 0ull);
        if (c != 0u) {
            cause[t] = c;
            return;
        }
        passed[t] = e;
    }
    cause[t] = 0u;
}
`

const emuLaunch = `
    for (int i = 0; i < %d; ++i) {
        eg_emu_launch(dim3(1), dim3(1), 0, wait_case, &words[i], wants[i], (int)(flags[i] & 2u),
                      (flags[i] & 1u) ? nullptr : &aborts[i], spins[i], &causes[i], &elapsed[i]);
    }
    eg_emu_launch(dim3(1), dim3(1), 0, raise_twice, &raise_word[0], raised);
    for (int i = 0; i < 2; ++i) {
        eg_emu_launch(dim3(1), dim3(2), 0, wait_mid, &mid_word[i], &mid_abort[i], 1 - i, &mid_cause[i]);
    }
    const unsigned long long budgets[4] = {60000000000ull, 50000000ull, 60000000000ull, 60000000000ull};
    for (int m = 0; m < 4; ++m) {
        eg_emu_launch_cluster(dim3(4), dim3(32), 0, 4, barrier_run, &slots[m], &bar_abort[m], m, budgets[m],
                              &bar_cause[m * 128], &bar_passed[m * 128]);
    }
`

func le32(b []byte, i int) uint32 { return binary.LittleEndian.Uint32(b[4*i:]) }

func u64s(v ...uint64) []byte {
	b := make([]byte, 8*len(v))
	for i, x := range v {
		binary.LittleEndian.PutUint64(b[8*i:], x)
	}
	return b
}

func u32s(v ...uint32) []byte {
	b := make([]byte, 4*len(v))
	for i, x := range v {
		binary.LittleEndian.PutUint32(b[4*i:], x)
	}
	return b
}

// TestHeaderHostEmu runs Header's device code under cudahostemu: every
// case of waitCases must give the Go twin's cause and abort word, and the
// grid barrier must pass a healthy grid and stop a stalled or aborted one
// with the right cause in every thread.
func TestHeaderHostEmu(t *testing.T) {
	if _, err := cudahostemu.Compiler(); err != nil {
		t.Skip(err)
	}
	n := len(waitCases)
	var words, wants, spins []uint64
	var aborts, flags []uint32
	for _, c := range waitCases {
		words, wants, spins = append(words, c.word), append(wants, c.want), append(spins, c.spinLimit)
		aborts = append(aborts, c.abort)
		f := uint32(0)
		if c.noAbort {
			f |= 1
		}
		if c.past {
			f |= 2
		}
		flags = append(flags, f)
	}
	ctx := testdeadline.Context(t)
	out, err := cudahostemu.Run(ctx, t.TempDir(), cudahostemu.Program{
		Source: Header() + Header() + emuKernels,
		Launch: fmt.Sprintf(emuLaunch, n),
		Buffers: []cudahostemu.Buffer{
			{Name: "words", CType: "unsigned long long", Data: u64s(words...)},
			{Name: "wants", CType: "unsigned long long", Data: u64s(wants...)},
			{Name: "spins", CType: "unsigned long long", Data: u64s(spins...)},
			{Name: "aborts", CType: "unsigned", Data: u32s(aborts...)},
			{Name: "flags", CType: "unsigned", Data: u32s(flags...)},
			{Name: "causes", CType: "unsigned", Data: cudahostemu.Poison(4 * n)},
			{Name: "elapsed", CType: "unsigned long long", Data: cudahostemu.Poison(8 * n)},
			{Name: "raise_word", CType: "unsigned", Data: make([]byte, 4)},
			{Name: "raised", CType: "unsigned", Data: cudahostemu.Poison(12)},
			{Name: "mid_word", CType: "unsigned long long", Data: make([]byte, 16)},
			{Name: "mid_abort", CType: "unsigned", Data: make([]byte, 8)},
			{Name: "mid_cause", CType: "unsigned", Data: cudahostemu.Poison(8)},
			{Name: "slots", CType: "unsigned long long", Data: make([]byte, 32)},
			{Name: "bar_abort", CType: "unsigned", Data: u32s(0, 0, 0, 42)},
			{Name: "bar_cause", CType: "unsigned", Data: cudahostemu.Poison(4 * 4 * 128)},
			{Name: "bar_passed", CType: "unsigned", Data: cudahostemu.Poison(4 * 4 * 128)},
		},
	})
	if err != nil {
		t.Fatalf("host emulation: %v", testdeadline.Err(ctx, err))
	}
	for i, c := range waitCases {
		if got := le32(out["causes"], i); got != c.wantCause {
			t.Errorf("%s: eg_wait_ge cause %s, want %s", c.name, stepdesc.AbortName(got), stepdesc.AbortName(c.wantCause))
		}
		if got := le32(out["aborts"], i); got != c.abortAfter {
			t.Errorf("%s: abort word %s after eg_wait_ge, want %s", c.name, stepdesc.AbortName(got), stepdesc.AbortName(c.abortAfter))
		}
		// Every case ends at once; none may wait out its 60s deadline.
		if el := time.Duration(binary.LittleEndian.Uint64(out["elapsed"][8*i:])); el > 10*time.Second {
			t.Errorf("%s: eg_wait_ge took %v, want it to end without waiting for the deadline", c.name, el)
		}
	}
	for i, want := range []uint32{7, 7, 9} {
		if got := le32(out["raised"], i); got != want {
			t.Errorf("eg_raise call %d returned %d, want %d (the first cause wins)", i, got, want)
		}
	}
	if got := le32(out["raise_word"], 0); got != 7 {
		t.Errorf("abort word %d after eg_raise of 7 then 9, want 7", got)
	}
	for i, want := range []uint32{stepdesc.AbortNone, 42} {
		if got := le32(out["mid_cause"], i); got != want {
			t.Errorf("mid-wait case %d: cause %s, want %s", i, stepdesc.AbortName(got), stepdesc.AbortName(want))
		}
	}

	// In "abort mid-run" CTA 0 raises 42 after passing barrier 1. A CTA
	// still finishing barrier 1 may see it there, so the other CTAs pass
	// 0 or 1 barriers; CTA 0 passes exactly 1.
	barriers := []struct {
		name      string
		cause     uint32 // in CTAs 0 to 2; CTA 3 too, unless stalled
		minPassed uint32
		passed    uint32
		slot      uint64
		slotMask  uint64
	}{
		{"healthy", stepdesc.AbortNone, 3, 3, 3<<32 | 4, ^uint64(0)},
		{"stalled peer", stepdesc.AbortDeadline, 0, 0, 1<<32 | 3, ^uint64(0)},
		{"abort mid-run", 42, 0, 1, 2 << 32, 0xffffffff00000000},
		{"abort before launch", 42, 0, 0, 1<<32 | 4, ^uint64(0)},
	}
	for m, b := range barriers {
		if got := binary.LittleEndian.Uint64(out["slots"][8*m:]); got&b.slotMask != b.slot {
			t.Errorf("%s: slot %#x, want %#x under mask %#x", b.name, got, b.slot, b.slotMask)
		}
		for th := range 128 {
			if m == 1 && th >= 96 {
				continue
			}
			c, p := le32(out["bar_cause"], m*128+th), le32(out["bar_passed"], m*128+th)
			cta0 := le32(out["bar_passed"], m*128+th/32*32)
			lo := b.minPassed
			if th < 32 {
				lo = b.passed
			}
			if c != b.cause || p < lo || p > b.passed || p != cta0 {
				t.Errorf("%s: CTA %d thread %d stopped with %s after %d barriers (its thread 0 after %d), want %s after %d to %d",
					b.name, th/32, th%32, stepdesc.AbortName(c), p, cta0, stepdesc.AbortName(b.cause), lo, b.passed)
				break
			}
		}
	}
	if got := le32(out["bar_abort"], 1); got != stepdesc.AbortDeadline {
		t.Errorf("stalled peer: abort word %s, want deadline", stepdesc.AbortName(got))
	}
}
