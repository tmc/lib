package hostemu

import (
	"context"
	"fmt"
	"slices"
	"testing"
	"time"
)

// detschedDiffSrc holds kernels written once against a shim that both
// race detectors define: LD and ST are tracked shared memory accesses,
// POST and WAIT order two threads in real time through an untracked
// flag in global memory, which is no GPU synchronization, and SPIN(c)
// waits for c, yielding. Case c selects the kernel.
const detschedDiffSrc = `
__global__ void k(float* out, int* flag, int c) {
    float* s = (float*)eg_emu_dynamic_smem();
    const int t = threadIdx.x;
    switch (c) {
    case 0: // two writes, no barrier
        if (t == 0) ST(s, 3, 1.0f);
        if (t == 32) ST(s, 3, 2.0f);
        break;
    case 1: // two writes, barrier
        if (t == 0) ST(s, 3, 1.0f);
        __syncthreads();
        if (t == 32) ST(s, 3, 2.0f);
        break;
    case 2: // write then read, no barrier
        if (t == 0) { ST(s, 3, 1.0f); POST(flag, 0); }
        if (t == 32) { WAIT(flag, 0); out[0] = LD(s, 3); }
        break;
    case 3: // write then read, barrier
        if (t == 0) ST(s, 3, 1.0f);
        __syncthreads();
        if (t == 32) out[0] = LD(s, 3);
        break;
    case 4: // read then write, no barrier
        if (t == 32) { out[0] = LD(s, 3); POST(flag, 0); }
        if (t == 0) { WAIT(flag, 0); ST(s, 3, 1.0f); }
        break;
    case 5: // read then write, barrier
        if (t == 32) out[0] = LD(s, 3);
        __syncthreads();
        if (t == 0) ST(s, 3, 1.0f);
        break;
    case 6: // every thread writes, reads its neighbor's, writes again
        ST(s, t, (float)t);
        __syncthreads();
        out[t] = LD(s, (t + 1) % 64);
        __syncthreads();
        ST(s, t, 0.0f);
        break;
    case 7: // case 6 without its second barrier
        ST(s, t, (float)t);
        __syncthreads();
        out[t] = LD(s, (t + 1) % 64);
        ST(s, t, 0.0f);
        break;
    case 8: // two writes to different words
        if (t == 0) ST(s, 0, 1.0f);
        if (t == 32) ST(s, 1, 2.0f);
        break;
    case 9: // two reads
        if (t == 0) out[0] = LD(s, 3);
        if (t == 32) out[1] = LD(s, 3);
        break;
    case 10: // one thread writes then reads
        if (t == 0) { ST(s, 3, 1.0f); out[0] = LD(s, 3); }
        break;
    case 11: // each CTA's thread 0 writes the same offset of its own shared memory
        if (t == 0) ST(s, 3, (float)blockIdx.x);
        break;
    case 12: // write, barrier, read, write with no second barrier, ordered in real time
        if (t == 0) ST(s, 3, 1.0f);
        __syncthreads();
        if (t == 32) { out[0] = LD(s, 3); POST(flag, 1); }
        if (t == 0) { WAIT(flag, 1); ST(s, 3, 2.0f); }
        break;
    case 13: { // writes to adjacent bytes of one word
        unsigned char* b = (unsigned char*)eg_emu_dynamic_smem();
        if (t == 0) ST(b, 0, (unsigned char)1);
        if (t == 32) ST(b, 1, (unsigned char)2);
        break; }
    case 14: // an atomicAdd and a plain store
        if (t == 0) atomicAdd(&s[3], 1.0f);
        if (t == 32) ST(s, 3, 2.0f);
        break;
    case 15: // two atomicAdds
        if (t == 0) atomicAdd(&s[3], 1.0f);
        if (t == 32) atomicAdd(&s[3], 2.0f);
        break;
    case 16: // a plain read, then an atomicAdd
        if (t == 32) { out[0] = LD(s, 3); POST(flag, 0); }
        if (t == 0) { WAIT(flag, 0); atomicAdd(&s[3], 1.0f); }
        break;
    case 17: // an atomicExch, then a plain read
        if (t == 0) { atomicExch(&s[3], 1.0f); POST(flag, 0); }
        if (t == 32) { WAIT(flag, 0); out[0] = LD(s, 3); }
        break;
    case 18: // a shared memory histogram
        if (t < 4) ST(s, t, 0.0f);
        __syncthreads();
        atomicAdd(&s[t % 4], 1.0f);
        __syncthreads();
        out[t] = LD(s, t % 4);
        break;
    case 19: // case 18 without its second barrier
        if (t < 4) ST(s, t, 0.0f);
        __syncthreads();
        atomicAdd(&s[t % 4], 1.0f);
        out[t] = LD(s, t % 4);
        break;
    case 20: { // an atomicCAS that writes, then a plain read
        unsigned* u = (unsigned*)eg_emu_dynamic_smem();
        if (t == 1) ST(u, 3, 5u);
        __syncthreads();
        if (t == 0) { atomicCAS(&u[3], 5u, 1u); POST(flag, 0); }
        if (t == 32) { WAIT(flag, 0); out[0] = (float)LD(u, 3); }
        break; }
    case 21: { // an atomicCAS that fails, a read alone, and a plain read
        unsigned* u = (unsigned*)eg_emu_dynamic_smem();
        if (t == 1) ST(u, 3, 5u);
        __syncthreads();
        if (t == 0) { atomicCAS(&u[3], 0u, 1u); POST(flag, 0); }
        if (t == 32) { WAIT(flag, 0); out[0] = (float)LD(u, 3); }
        break; }
    case 22: { // a flag handoff with __threadfence on both sides
        unsigned* u = (unsigned*)eg_emu_dynamic_smem();
        if (t == 1) ST(u, 8, 0u);
        __syncthreads();
        if (t == 0) { ST(s, 3, 1.0f); __threadfence(); atomicExch(&u[8], 1u); }
        if (t == 32) { SPIN(atomicAdd(&u[8], 0u) != 0); __threadfence(); out[0] = LD(s, 3); }
        break; }
    case 23: { // case 22 without the producer's fence
        unsigned* u = (unsigned*)eg_emu_dynamic_smem();
        if (t == 1) ST(u, 8, 0u);
        __syncthreads();
        if (t == 0) { ST(s, 3, 1.0f); atomicExch(&u[8], 1u); }
        if (t == 32) { SPIN(atomicAdd(&u[8], 0u) != 0); __threadfence(); out[0] = LD(s, 3); }
        break; }
    case 24: { // case 22 without the consumer's fence
        unsigned* u = (unsigned*)eg_emu_dynamic_smem();
        if (t == 1) ST(u, 8, 0u);
        __syncthreads();
        if (t == 0) { ST(s, 3, 1.0f); __threadfence(); atomicExch(&u[8], 1u); }
        if (t == 32) { SPIN(atomicAdd(&u[8], 0u) != 0); out[0] = LD(s, 3); }
        break; }
    case 25: { // case 22 with the producer's fence after the flag
        unsigned* u = (unsigned*)eg_emu_dynamic_smem();
        if (t == 1) ST(u, 8, 0u);
        __syncthreads();
        if (t == 0) { ST(s, 3, 1.0f); atomicExch(&u[8], 1u); __threadfence(); }
        if (t == 32) { SPIN(atomicAdd(&u[8], 0u) != 0); __threadfence(); out[0] = LD(s, 3); }
        break; }
    case 26: { // case 22 with the consumer's fence before the spin
        unsigned* u = (unsigned*)eg_emu_dynamic_smem();
        if (t == 1) ST(u, 8, 0u);
        __syncthreads();
        if (t == 0) { ST(s, 3, 1.0f); __threadfence(); atomicExch(&u[8], 1u); }
        if (t == 32) { __threadfence(); SPIN(atomicAdd(&u[8], 0u) != 0); out[0] = LD(s, 3); }
        break; }
    case 27: { // two producers' fenced atomicAdds, one consumer
        unsigned* u = (unsigned*)eg_emu_dynamic_smem();
        if (t == 1) ST(u, 8, 0u);
        __syncthreads();
        if (t == 0) { ST(s, 3, 1.0f); __threadfence(); atomicAdd(&u[8], 1u); }
        if (t == 32) { ST(s, 4, 1.0f); __threadfence(); atomicAdd(&u[8], 1u); }
        if (t == 63) { SPIN(atomicAdd(&u[8], 0u) == 2); __threadfence(); out[0] = LD(s, 3) + LD(s, 4); }
        break; }
    }
}
`

// detschedShim and hazardShim define the accesses and real-time ordering
// for detsched.h and for CheckHazards.
const (
	detschedShim = `
#define LD(a, i) eg_det_load(&(a)[i])
#define ST(a, i, v) eg_det_store(&(a)[i], (v))
#define POST(f, i) (((volatile int*)(f))[i] = 1)
#define WAIT(f, i) eg_det_spin_until([&] { return ((volatile int*)(f))[i] != 0; })
#define SPIN(c) do { while (!(c)) eg_det_yield(); } while (0)
`
	hazardShim = `
#define LD(a, i) ((a)[i])
#define ST(a, i, v) ((a)[i] = (v))
#define POST(f, i) std::atomic_ref<int>((f)[i]).store(1)
#define WAIT(f, i) do { while (std::atomic_ref<int>((f)[i]).load() == 0) std::this_thread::yield(); } while (0)
#define SPIN(c) do { while (!(c)) std::this_thread::yield(); } while (0)
`
)

// diffVerdict is one detector's account of a differential kernel: the
// conflict kinds of its shared memory races, and the threads of its first.
type diffVerdict struct {
	kinds []string // sorted, distinct
	pair  [2]int   // lower thread first; zero when there is no race
}

// TestHazardMatchesDetsched runs the same kernels under detsched.h and
// CheckHazards, in both of CheckHazards' modes, and checks that the two
// detectors agree on whether shared memory races and on its conflict
// kinds and threads. It is what keeps hazard.h's happens-before rules the
// ones detsched.h states, for the operations both model: shared memory
// loads and stores, atomics, __threadfence and __syncthreads. detsched runs each kernel under
// several seeds, which must not change its verdict.
func TestHazardMatchesDetsched(t *testing.T) {
	tests := []struct {
		c     int
		grid  int
		want  []string // conflict kinds both must report; nil for no race
		pair  [2]int   // the first race's threads; zero to skip the check
		blind bool     // the order of the racing accesses is not fixed, so only the verdict is compared
	}{
		{c: 0, want: []string{"write-after-write"}, pair: [2]int{0, 32}},
		{c: 1},
		{c: 2, want: []string{"read-after-write"}, pair: [2]int{0, 32}},
		{c: 3},
		{c: 4, want: []string{"write-after-read"}, pair: [2]int{0, 32}},
		{c: 5},
		{c: 6},
		{c: 7, want: []string{"any"}, blind: true},
		{c: 8},
		{c: 9},
		{c: 10},
		{c: 11, grid: 2},
		{c: 12, want: []string{"write-after-read"}, pair: [2]int{0, 32}},
		{c: 13},
		{c: 14, want: []string{"write-after-write"}, pair: [2]int{0, 32}},
		{c: 15},
		{c: 16, want: []string{"write-after-read"}, pair: [2]int{0, 32}},
		{c: 17, want: []string{"read-after-write"}, pair: [2]int{0, 32}},
		{c: 18},
		{c: 19, want: []string{"any"}, blind: true},
		{c: 20, want: []string{"read-after-write"}, pair: [2]int{0, 32}},
		{c: 21},
		{c: 22},
		{c: 23, want: []string{"read-after-write"}, pair: [2]int{0, 32}},
		{c: 24, want: []string{"read-after-write"}, pair: [2]int{0, 32}},
		{c: 25, want: []string{"read-after-write"}, pair: [2]int{0, 32}},
		{c: 26, want: []string{"read-after-write"}, pair: [2]int{0, 32}},
		{c: 27},
	}

	cxx, err := Compiler()
	if err != nil {
		t.Skip(err)
	}
	fam, err := CompilerFamily(cxx)
	if err != nil {
		t.Fatal(err)
	}
	modes := []bool{true}
	if fam == "clang" {
		modes = append(modes, false)
	}

	w := compileDetOrSkip(t, DetKernel{
		Source:     detschedShim + detschedDiffSrc,
		KernelName: "k",
		Buffers: []DetBufferSpec{
			{Name: "out", CType: "float"},
			{Name: "flag", CType: "int"},
		},
		Scalars: []DetScalarSpec{{Name: "c", CType: "int"}},
	})
	t.Cleanup(func() { w.Close() })

	for _, tt := range tests {
		grid := max(tt.grid, 1)
		det, err := detschedVerdict(w, tt.c, grid)
		if err != nil {
			t.Fatalf("case %d: %v", tt.c, err)
		}
		checkDiffVerdict(t, fmt.Sprintf("case %d: detsched", tt.c), det, tt.want, tt.pair, tt.blind)
		for _, no := range modes {
			t.Run(fmt.Sprintf("case=%d/NoRawPointers=%v", tt.c, no), func(t *testing.T) {
				t.Parallel()
				rep := checkHazards(t, hazardShim+detschedDiffSrc, Launch{
					Grid:          Dim3{X: grid},
					Block:         Dim3{X: 64},
					SharedBytes:   1024,
					NoRawPointers: no,
				}, ZeroBufferArg("out", "float", 256), ZeroBufferArg("flag", "int", 16), IntArg(tt.c))
				var v diffVerdict
				for i, r := range rep.Races() {
					if !slices.Contains(v.kinds, r.Conflict) {
						v.kinds = append(v.kinds, r.Conflict)
					}
					if i == 0 {
						v.pair = [2]int{min(r.Thread, r.Peer), max(r.Thread, r.Peer)}
					}
				}
				slices.Sort(v.kinds)
				if len(rep.Hazards) != len(rep.Races()) {
					t.Errorf("hazards other than races: %+v", rep.Hazards)
				}
				checkDiffVerdict(t, "CheckHazards", v, tt.want, tt.pair, tt.blind)
				if !tt.blind && (!slices.Equal(v.kinds, det.kinds) || v.pair != det.pair) {
					t.Errorf("CheckHazards %+v, detsched %+v", v, det)
				}
			})
		}
	}
}

// detschedVerdict runs case c of detschedDiffSrc under several detsched
// seeds and returns the verdict, which every seed must give.
func detschedVerdict(w *DetWorker, c, grid int) (diffVerdict, error) {
	var first diffVerdict
	for seed := uint64(1); seed <= 8; seed++ {
		ctx, cancel := context.WithTimeout(context.Background(), 60*time.Second)
		r, err := w.Run(ctx, DetLaunch{
			Grid:        Dim3{X: grid},
			Block:       Dim3{X: 64},
			SharedBytes: 1024,
			UseSeed:     true,
			Seed:        seed,
			Scalars:     []uint64{uint64(c)},
			Buffers:     [][]byte{make([]byte, 256), make([]byte, 16)},
		})
		cancel()
		if err != nil {
			return diffVerdict{}, fmt.Errorf("seed %d: %w", seed, err)
		}
		if r.Status != DetOK {
			return diffVerdict{}, fmt.Errorf("seed %d: status %v (hazards %+v)", seed, r.Status, r.Hazards)
		}
		var v diffVerdict
		for i, h := range r.Hazards {
			if h.Kind != HazardSharedRace {
				return diffVerdict{}, fmt.Errorf("seed %d: hazard %+v", seed, h)
			}
			k := detConflictName[h.ConflictKind]
			if !slices.Contains(v.kinds, k) {
				v.kinds = append(v.kinds, k)
			}
			if i == 0 {
				a, b := int(h.FiberA), int(h.FiberB)
				v.pair = [2]int{min(a, b), max(a, b)}
			}
		}
		slices.Sort(v.kinds)
		if seed == 1 {
			first = v
			continue
		}
		if !slices.Equal(v.kinds, first.kinds) || (len(v.kinds) == 0) != (len(first.kinds) == 0) {
			return diffVerdict{}, fmt.Errorf("seed %d gives %+v, seed 1 %+v", seed, v, first)
		}
	}
	return first, nil
}

var detConflictName = map[DetConflictKind]string{
	DetConflictRAW: "read-after-write",
	DetConflictWAR: "write-after-read",
	DetConflictWAW: "write-after-write",
}

func checkDiffVerdict(t *testing.T, who string, v diffVerdict, want []string, pair [2]int, blind bool) {
	t.Helper()
	switch {
	case want == nil:
		if len(v.kinds) != 0 {
			t.Errorf("%s: races %v between threads %v, want none", who, v.kinds, v.pair)
		}
	case blind:
		if len(v.kinds) == 0 {
			t.Errorf("%s: no race, want one", who)
		}
	default:
		if !slices.Equal(v.kinds, want) {
			t.Errorf("%s: races %v, want %v", who, v.kinds, want)
		}
		if pair != ([2]int{}) && v.pair != pair {
			t.Errorf("%s: first race between threads %v, want %v", who, v.pair, pair)
		}
	}
}
