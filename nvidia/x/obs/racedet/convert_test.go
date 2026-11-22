package racedet

import (
	"context"
	"errors"
	"fmt"
	"slices"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/nn/hostemu"
)

// pairedSrc is written once against a shim that both host engines
// define, in the style of hostemu's TestHazardMatchesDetsched: LD and ST
// are tracked shared memory accesses, and POST and WAIT order two
// threads in real time through an untracked flag, which is no GPU
// synchronization. Case c selects the kernel; only CTA cta runs it, so a
// converter that loses the CTA or the grid-wide fiber numbering is seen.
const pairedSrc = `
__global__ void k(float* out, int* flag, int c, int cta) {
    float* s = (float*)eg_emu_dynamic_smem();
    const int t = threadIdx.x;
    if ((int)blockIdx.x != cta) return;
    switch (c) {
    case 0: // two writes, no barrier, thread 0 first
        if (t == 0) { ST(s, 3, 1.0f); POST(flag, 0); }
        if (t == 32) { WAIT(flag, 0); ST(s, 3, 2.0f); }
        break;
    case 1: // case 0 fixed with __syncthreads
        if (t == 0) ST(s, 3, 1.0f);
        __syncthreads();
        if (t == 32) ST(s, 3, 2.0f);
        break;
    case 2: // write then read, no barrier
        if (t == 0) { ST(s, 3, 1.0f); POST(flag, 0); }
        if (t == 32) { WAIT(flag, 0); out[0] = LD(s, 3); }
        break;
    case 3: // case 2 fixed
        if (t == 0) ST(s, 3, 1.0f);
        __syncthreads();
        if (t == 32) out[0] = LD(s, 3);
        break;
    case 4: // read by thread 32, then write by thread 0, no barrier
        if (t == 32) { out[0] = LD(s, 3); POST(flag, 0); }
        if (t == 0) { WAIT(flag, 0); ST(s, 3, 1.0f); }
        break;
    case 5: // case 4 fixed
        if (t == 32) out[0] = LD(s, 3);
        __syncthreads();
        if (t == 0) ST(s, 3, 1.0f);
        break;
    }
}
`

const (
	detShim = `
#define LD(a, i) eg_det_load(&(a)[i])
#define ST(a, i, v) eg_det_store(&(a)[i], (v))
#define POST(f, i) (((volatile int*)(f))[i] = 1)
#define WAIT(f, i) eg_det_spin_until([&] { return ((volatile int*)(f))[i] != 0; })
`
	hazardShim = `
#define LD(a, i) ((a)[i])
#define ST(a, i, v) ((a)[i] = (v))
#define POST(f, i) std::atomic_ref<int>((f)[i]).store(1)
#define WAIT(f, i) do { while (std::atomic_ref<int>((f)[i]).load() == 0) std::this_thread::yield(); } while (0)
`
)

const pairedBlock = 64

// raceKey is the part of a Race that every engine reports.
type raceKey struct {
	Conflict     Conflict
	CTA          int
	Thread, Peer int
}

func keys(rs []Race) []raceKey {
	var ks []raceKey
	for _, r := range rs {
		k := raceKey{r.Conflict, r.CTA, r.Thread, r.Peer}
		if !slices.Contains(ks, k) {
			ks = append(ks, k)
		}
	}
	slices.SortFunc(ks, func(a, b raceKey) int {
		return cmpKey(a) - cmpKey(b)
	})
	return ks
}

func cmpKey(k raceKey) int {
	return ((int(k.Conflict)*4096+k.CTA)*4096+k.Thread)*4096 + k.Peer
}

func hazardRaces(t *testing.T, c, cta, grid int) []Race {
	t.Helper()
	return checkHazardRaces(t, hazardShim+pairedSrc, grid, hostemu.ZeroBufferArg("out", "float", 64),
		hostemu.ZeroBufferArg("flag", "int", 16), hostemu.IntArg(c), hostemu.IntArg(cta))
}

// checkHazardRaces runs src's kernel under CheckHazards with pairedBlock
// threads per block and returns its races.
func checkHazardRaces(t *testing.T, src string, grid int, args ...hostemu.Arg) []Race {
	t.Helper()
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Minute)
	defer cancel()
	rep, err := hostemu.CheckHazards(ctx, src, hostemu.Launch{
		Grid:          hostemu.Dim3{X: grid},
		Block:         hostemu.Dim3{X: pairedBlock},
		SharedBytes:   256,
		NoRawPointers: true,
	}, args...)
	if errors.Is(err, hostemu.ErrNoCompiler) {
		t.Skip(err)
	}
	if err != nil {
		t.Fatalf("CheckHazards: %v", err)
	}
	if len(rep.Hazards) != len(rep.Races()) {
		t.Fatalf("hazards other than races: %+v", rep.Hazards)
	}
	if rep.Coverage.SharedWriteBytes == 0 {
		t.Fatalf("CheckHazards tracked no shared memory writes: %+v", rep.Coverage)
	}
	var out []Race
	for _, h := range rep.Races() {
		r, err := FromHazard(h)
		if err != nil {
			t.Fatal(err)
		}
		out = append(out, r)
	}
	return out
}

// hostCompile marks a test that compiles host C++ through hostemu,
// which takes seconds per kernel: it is skipped under -short and runs in
// parallel with the others.
func hostCompile(t *testing.T) {
	t.Helper()
	if testing.Short() {
		t.Skip("compiles host C++; skipped in -short mode")
	}
	t.Parallel()
}

func compileDet(t *testing.T, src string) *hostemu.DetWorker {
	t.Helper()
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Minute)
	defer cancel()
	w, err := hostemu.CompileDetWorker(ctx, t.TempDir(), hostemu.DetKernel{
		Source:     src,
		KernelName: "k",
		Buffers:    []hostemu.DetBufferSpec{{Name: "out", CType: "float"}, {Name: "flag", CType: "int"}},
		Scalars:    []hostemu.DetScalarSpec{{Name: "c", CType: "int"}, {Name: "cta", CType: "int"}},
	})
	if errors.Is(err, hostemu.ErrNoCompiler) {
		t.Skip(err)
	}
	if err != nil {
		t.Fatalf("CompileDetWorker: %v", err)
	}
	t.Cleanup(func() { w.Close() })
	return w
}

// detHazards runs case c under several seeds and returns the first seed's
// hazards; every seed must give the same races.
func detHazards(t *testing.T, w *hostemu.DetWorker, c, cta, grid int) []hostemu.DetHazard {
	t.Helper()
	var first []hostemu.DetHazard
	for seed := uint64(1); seed <= 5; seed++ {
		ctx, cancel := context.WithTimeout(context.Background(), time.Minute)
		r, err := w.Run(ctx, hostemu.DetLaunch{
			Grid:        hostemu.Dim3{X: grid},
			Block:       hostemu.Dim3{X: pairedBlock},
			SharedBytes: 256,
			UseSeed:     true,
			Seed:        seed,
			Scalars:     []uint64{uint64(c), uint64(cta)},
			Buffers:     [][]byte{make([]byte, 256), make([]byte, 64)},
		})
		cancel()
		if err != nil {
			t.Fatalf("seed %d: %v", seed, err)
		}
		if r.Status != hostemu.DetOK {
			t.Fatalf("seed %d: status %v", seed, r.Status)
		}
		if seed == 1 {
			first = r.Hazards
			continue
		}
		if fmt.Sprint(r.Hazards) != fmt.Sprint(first) {
			t.Fatalf("seed %d hazards %+v, seed 1 %+v", seed, r.Hazards, first)
		}
	}
	return first
}

func fromDetAll(t *testing.T, hs []hostemu.DetHazard, conv func(hostemu.DetHazard, int) (Race, error)) []Race {
	t.Helper()
	var out []Race
	for _, h := range hs {
		r, err := conv(h, pairedBlock)
		if err != nil {
			t.Fatal(err)
		}
		out = append(out, r)
	}
	return out
}

var convertCases = []struct {
	c         int
	cta, grid int
	want      []raceKey
}{
	{c: 0, cta: 0, grid: 1, want: []raceKey{{WAW, 0, 32, 0}}},
	{c: 0, cta: 1, grid: 2, want: []raceKey{{WAW, 1, 32, 0}}},
	{c: 1, cta: 1, grid: 2},
	{c: 2, cta: 1, grid: 2, want: []raceKey{{RAW, 1, 32, 0}}},
	{c: 3, cta: 1, grid: 2},
	{c: 4, cta: 1, grid: 2, want: []raceKey{{WAR, 1, 0, 32}}},
	{c: 5, cta: 1, grid: 2},
}

// TestConverters runs each paired kernel under CheckHazards and
// detsched and requires FromHazard and FromDet to give the same races,
// apart from Engine, Site and the fields detsched does not report. It then
// checks that the comparison can fail: a FromDet that swaps Thread and
// Peer, drops the conflict, or ignores the block must disagree with
// FromHazard on some racy case.
func TestConverters(t *testing.T) {
	hostCompile(t)
	w := compileDet(t, detShim+pairedSrc)
	hz := make([][]raceKey, len(convertCases))
	det := make([][]hostemu.DetHazard, len(convertCases))
	t.Run("cases", func(t *testing.T) {
		for i, tt := range convertCases {
			t.Run(fmt.Sprintf("case=%d/cta=%d", tt.c, tt.cta), func(t *testing.T) {
				t.Parallel()
				hz[i] = keys(hazardRaces(t, tt.c, tt.cta, tt.grid))
				det[i] = detHazards(t, w, tt.c, tt.cta, tt.grid)
				if !slices.Equal(hz[i], tt.want) {
					t.Errorf("FromHazard races %v, want %v", hz[i], tt.want)
				}
				if got := keys(fromDetAll(t, det[i], FromDet)); !slices.Equal(got, tt.want) {
					t.Errorf("FromDet races %v, want %v", got, tt.want)
				}
			})
		}
	})
	if t.Failed() {
		return
	}
	mutants := map[string]func(hostemu.DetHazard, int) (Race, error){
		"swap thread and peer": func(h hostemu.DetHazard, n int) (Race, error) {
			r, err := FromDet(h, n)
			r.Thread, r.Peer = r.Peer, r.Thread
			return r, err
		},
		"drop conflict": func(h hostemu.DetHazard, n int) (Race, error) {
			r, err := FromDet(h, n)
			r.Conflict = 0
			return r, err
		},
		"global fiber as thread": func(h hostemu.DetHazard, n int) (Race, error) {
			r, err := FromDet(h, n)
			r.Thread, r.Peer, r.CTA = int(h.FiberB), int(h.FiberA), 0
			return r, err
		},
	}
	for name, conv := range mutants {
		caught := false
		for i := range convertCases {
			if !slices.Equal(keys(fromDetAll(t, det[i], conv)), hz[i]) {
				caught = true
			}
		}
		if !caught {
			t.Errorf("mutant %q agrees with CheckHazards on every case", name)
		}
	}
}

func TestFromDetRefuses(t *testing.T) {
	tests := []struct {
		name string
		h    hostemu.DetHazard
		n    int
	}{
		{"global race", hostemu.DetHazard{Kind: hostemu.HazardGlobalRace, ConflictKind: hostemu.DetConflictWAW}, 64},
		{"deadlock", hostemu.DetHazard{Kind: hostemu.HazardDeadlock}, 64},
		{"zero block", hostemu.DetHazard{Kind: hostemu.HazardSharedRace, ConflictKind: hostemu.DetConflictWAW}, 0},
		{"unknown conflict", hostemu.DetHazard{Kind: hostemu.HazardSharedRace}, 64},
		{"cross block", hostemu.DetHazard{Kind: hostemu.HazardSharedRace, ConflictKind: hostemu.DetConflictWAW, BlockA: 0, BlockB: 1, FiberB: 64}, 64},
		{"fiber outside block", hostemu.DetHazard{Kind: hostemu.HazardSharedRace, ConflictKind: hostemu.DetConflictWAW, BlockA: 1, BlockB: 1, FiberA: 3, FiberB: 70}, 64},
	}
	for _, tt := range tests {
		if r, err := FromDet(tt.h, tt.n); err == nil {
			t.Errorf("%s: FromDet = %+v, want error", tt.name, r)
		}
	}
}

func TestFromHazardRefuses(t *testing.T) {
	if r, err := FromHazard(hostemu.Race{Conflict: "racy"}); err == nil {
		t.Errorf("FromHazard = %+v, want error", r)
	}
}
