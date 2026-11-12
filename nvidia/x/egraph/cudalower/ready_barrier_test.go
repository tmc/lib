package cudalower

import (
	"regexp"
	"slices"
	"strings"
	"testing"
)

// readySignalCall matches the call every producer publish site in emitted
// megakernel source makes, at device or system scope.
var readySignalCall = regexp.MustCompile(`\beg_ready_signal(_sys)?\(`)

// The publish sites below are written by hand in CUDA outside this
// package's generators, so TestReadySignalFollowsBarrier cannot see them.
// Each one was checked by reading the code; a new hand-written publish
// site must be checked the same way and added here.
//
//	site                                                       barrier before the fenced publish
//	nvidia/x/cudalayer/llama1b_megakernel.go:mega_grid_sync    eg_grid_barrier's leading __syncthreads, before thread 0's eg_grid_arrive
//	nvidia/x/stepwait/stepwait.go:eg_grid_barrier              leading __syncthreads, before thread 0's eg_grid_arrive
//	examples/llama-infer/megakernel_decode_source.go:serve_mega_grid_sync
//	                                                           leading __syncthreads, before thread 0's __threadfence and atomicAdd
//	nvidia/x/cudaready/ready.cuh:ready::signal                 none: the header comment requires the caller to barrier
//	                                                           over the writing threads before the one-thread signal

// TestReadySignalFollowsBarrier checks that every eg_ready_signal call in
// emitted megakernel source follows a CTA barrier. eg_ready_signal's
// __threadfence orders only the calling thread's writes; without the
// barrier other threads' writes can be seen stale after the publish (on
// GB10, 35-46% of slots).
//
// Walking up from the signal, only blank lines, the thread-0 guard and
// EG_READY_STAGE annotations may come before the barrier.
func TestReadySignalFollowsBarrier(t *testing.T) {
	post, nextAttnIn := buildTestCrossLayerPlans(t, 1, 256, 256, 64, 256, true, false)
	_, mega, err := BuildCrossLayerMegakernel(post, nextAttnIn, CrossLayerGlue{
		Name:            "ready_barrier_mega",
		LayerLPrefix:    "l0_",
		LayerNextPrefix: "l1_",
		BridgeInput:     "xn",
	})
	if err != nil {
		t.Fatalf("BuildCrossLayerMegakernel: %v", err)
	}
	wm, err := BuildWarpSpecializedMegakernel(&mega, DefaultWarpSpecializedConfig())
	if err != nil {
		t.Fatalf("BuildWarpSpecializedMegakernel: %v", err)
	}

	type gen struct {
		name string
		src  func() (string, error)
	}
	noSpans := func(f func() (string, []StageLineSpan, error)) func() (string, error) {
		return func() (string, error) {
			src, _, err := f()
			return src, err
		}
	}
	gens := []gen{
		{"Megakernel.CUDA", mega.CUDA},
		{"Megakernel.LineInfoCUDA", noSpans(mega.LineInfoCUDA)},
		{"Megakernel.TracedCUDA", mega.TracedCUDA},
		{"Megakernel.TracedLineInfoCUDA", noSpans(mega.TracedLineInfoCUDA)},
		{"WarpSpecializedMegakernel.CUDA", func() (string, error) { return wm.CUDA(), nil }},
	}
	for _, target := range AllMegakernelArchTargets {
		m := MultiArchMegakernel{Target: target}
		gens = append(gens, gen{"MultiArchMegakernel.CUDA/" + target, m.CUDA})
	}
	for _, mode := range []SysBarrierMode{SysBarrierPeerAtomic, SysBarrierMultimem} {
		cfg := SysEpochBarrierConfig{WorldSize: 2, BlocksPerRank: 4, Slot: 1, Mode: mode}
		gens = append(gens, gen{"EmitSysEpochBarrierSource/" + mode.String(), func() (string, error) { return EmitSysEpochBarrierSource(cfg) }})
	}

	for _, g := range gens {
		t.Run(g.name, func(t *testing.T) {
			src, err := g.src()
			if err != nil {
				t.Fatalf("%s: %v", g.name, err)
			}
			n, bad := unbarrieredSignals(src)
			for _, line := range bad {
				t.Errorf("%s: line %d: ready signal without a preceding CTA barrier", g.name, line)
			}
			if n == 0 {
				t.Fatalf("%s: emitted no ready signal calls; the scan checked nothing", g.name)
			}
			t.Logf("%s: %d signals", g.name, n)
		})
	}
}

// unbarrieredSignals returns the number of ready signal calls in src and
// the 1-based line numbers of those not preceded by a CTA barrier.
// Comment lines and the functions' definitions are not calls.
func unbarrieredSignals(src string) (n int, bad []int) {
	lines := strings.Split(src, "\n")
	for i, line := range lines {
		s := strings.TrimSpace(line)
		if !readySignalCall.MatchString(s) ||
			strings.HasPrefix(s, "//") ||
			strings.HasPrefix(s, "EG_DEV void ") {
			continue
		}
		n++
		j := i - 1
		for j >= 0 && skippableBeforeSignal(strings.TrimSpace(lines[j])) {
			j--
		}
		if j < 0 || !isCTABarrier(strings.TrimSpace(lines[j])) {
			bad = append(bad, i+1)
		}
	}
	return n, bad
}

// skippableBeforeSignal reports whether s may lie between a barrier and
// the signal it guards: it writes no memory the signal publishes. The
// system-scope barrier helper declares its result register there.
func skippableBeforeSignal(s string) bool {
	return s == "" ||
		s == "unsigned eg_cause = 0u;" ||
		s == "if (threadIdx.x == 0) {" ||
		s == "if (tid == 0) {" ||
		strings.HasPrefix(s, "EG_READY_STAGE(")
}

// isCTABarrier reports whether s is a barrier over the whole CTA.
func isCTABarrier(s string) bool {
	return s == "__syncthreads();" ||
		strings.HasPrefix(s, "__barrier_sync(") ||
		strings.HasPrefix(s, `asm volatile("bar.sync`)
}

func TestUnbarrieredSignals(t *testing.T) {
	tests := []struct {
		name string
		src  string
		n    int
		bad  []int
	}{
		{"barrier", "__syncthreads();\nif (threadIdx.x == 0) {\n  EG_READY_STAGE(a);\n  eg_ready_signal(&r[0], e, 1);\n}", 1, nil},
		{"tid guard", "__syncthreads();\nif (tid == 0) {\n  eg_ready_signal(&r[0], e, 1u);\n}", 1, nil},
		{"named barrier", "asm volatile(\"bar.sync 1, 128;\");\neg_ready_signal(&r[0], e, 1);", 1, nil},
		{"no barrier", "x[0] = 1;\nif (threadIdx.x == 0) {\n  eg_ready_signal(&r[0], e, 1);\n}", 1, []int{3}},
		{"store after barrier", "__syncthreads();\nx[0] = 1;\neg_ready_signal(&r[0], e, 1);", 1, []int{3}},
		{"first line", "eg_ready_signal(&r[0], e, 1);", 1, []int{1}},
		{"definition and comment", "// eg_ready_signal(&r[0], e, 1)\nEG_DEV void eg_ready_signal(unsigned long long* slot) {", 0, nil},
		{"sys variant", "eg_ready_signal_sys(&r[0], e, 1);", 1, []int{1}},
		{"sys after barrier", "__syncthreads();\nunsigned eg_cause = 0u;\nif (threadIdx.x == 0) {\n  eg_ready_signal_sys(&r[1], e, 1);\n}", 1, nil},
		{"sys definition", "EG_DEV void eg_ready_signal_sys(unsigned long long* slot) {", 0, nil},
		{"other name", "my_eg_ready_signal(&r[0], e, 1);", 0, nil},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			n, bad := unbarrieredSignals(tt.src)
			if n != tt.n || !slices.Equal(bad, tt.bad) {
				t.Errorf("unbarrieredSignals = %d, %v; want %d, %v", n, bad, tt.n, tt.bad)
			}
		})
	}
}
