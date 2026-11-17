//go:build linux && !tpu

package main

import (
	"context"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"testing"
	"unsafe"

	"github.com/tmc/lib/nvidia/cupti"
	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/nvrtc"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cuda/lock"
	"github.com/tmc/lib/nvidia/x/obs/cuptix"
)

// TestServeMegakernelLaunchBoundsAB times ServePersistentDecodeMegakernel
// as shipped, under __launch_bounds__(256, 1), against copies compiled
// under (256, 2) and (256, 3), a copy with plain weight loads, and an A/A
// copy of the shipped source, on the same weights and inputs, in forward
// then reverse order, with each launch's device duration taken from CUPTI. It also reports whether every
// arm decodes the same tokens and head keys as the shipped one.
func TestServeMegakernelLaunchBoundsAB(t *testing.T) {
	if os.Getenv("LLAMA_MEGAKERNEL_BOUNDS_AB") != "1" {
		t.Skip("LLAMA_MEGAKERNEL_BOUNDS_AB=1 required")
	}
	if _, err := lock.Inherited(os.Getenv); err != nil {
		t.Fatalf("native gate enabled without inherited GPU lock: %v", err)
	}
	if os.Getenv("LLAMA_MODEL_PATH") == "" {
		t.Fatal("LLAMA_MODEL_PATH must name Llama-3.2-1B-Instruct")
	}
	const (
		bound     = "__launch_bounds__(256, 1)"
		steps     = 16
		prefill   = 32
		kernel    = "ServePersistentDecodeMegakernel"
		batchRows = 16
	)
	// LLAMA_MEGAKERNEL_AB_REPS sets the number of repetitions.
	reps := 20
	if v := os.Getenv("LLAMA_MEGAKERNEL_AB_REPS"); v != "" {
		n, err := strconv.Atoi(v)
		if err != nil || n < 1 {
			t.Fatalf("LLAMA_MEGAKERNEL_AB_REPS: bad count %q", v)
		}
		reps = n
	}
	dev, tracker, w, cfg, cleanup := loadOrBuildServeTestModel(t)
	defer cleanup()
	// Each arm is its own step. With autotuning each may pick different
	// cuBLASLt algorithms and so compute different bits, which would hide
	// whether the megakernels agree (see TestServeMegakernelDeterministic).
	t.Setenv("LLAMA_SERVE_AUTOTUNE", "false")

	major, minor, err := nvrtc.Version()
	if err != nil {
		t.Fatalf("nvrtc.Version: %v", err)
	}
	t.Logf("AB_STATE nvrtc=%d.%d NVRTC_LIB_PATH=%q", major, minor, os.Getenv("NVRTC_LIB_PATH"))

	orig := serveMegakernelSource
	defer func() { serveMegakernelSource = orig }()
	type arm struct {
		name string
		step *serveStep
	}
	var arms []arm
	arms0 := []struct {
		name string
		lb   int
		cs   bool   // plain weight loads instead of the shipped __ldcs
		ref  string // source read from this file as is, not derived from the shipped one
	}{
		{"LB1", 1, false, ""},
		{"LB1b", 1, false, ""}, // A/A: the same source, its own step
		{"LB2", 2, false, ""},
		{"LB3", 3, false, ""},
		{"PLAIN", 1, true, ""},
	}
	if os.Getenv("LLAMA_MEGAKERNEL_AB_LOADS") == "1" {
		arms0 = []struct {
			name string
			lb   int
			cs   bool
			ref  string
		}{arms0[0], arms0[1], arms0[4]}
	}
	// LLAMA_MEGAKERNEL_AB_ARMS=aa keeps only the shipped arm and its A/A
	// copy, for runs that compare other builds through
	// LLAMA_MEGAKERNEL_AB_REF.
	if os.Getenv("LLAMA_MEGAKERNEL_AB_ARMS") == "aa" {
		arms0 = arms0[:2]
	}
	// LLAMA_MEGAKERNEL_AB_REF is a comma-separated list of files, each
	// holding another build's complete megakernel source, such as the one
	// before this change. An entry NAME=FILE runs as arm NAME, a bare FILE
	// as arm OLD, each under its own launch bound and grid.
	if v := os.Getenv("LLAMA_MEGAKERNEL_AB_REF"); v != "" {
		for _, ref := range strings.Split(v, ",") {
			name, file, ok := strings.Cut(ref, "=")
			if !ok {
				name, file = "OLD", ref
			}
			arms0 = append(arms0, struct {
				name string
				lb   int
				cs   bool
				ref  string
			}{name, 0, false, file})
		}
	}
	var baseRegs int32
	for _, spec := range arms0 {
		src := strings.Replace(orig, bound, fmt.Sprintf("__launch_bounds__(256, %d)", spec.lb), 1)
		if spec.ref != "" {
			b, err := os.ReadFile(spec.ref)
			if err != nil {
				t.Fatalf("%s: %v", spec.name, err)
			}
			src = string(b)
		} else if (spec.lb != 1) != (src != orig) {
			t.Fatalf("%s: replacing %q: changed=%v", spec.name, bound, src != orig)
		}
		if spec.cs {
			// The streaming weight loads of the linear, gate/up
			// and head loops, back to plain loads.
			for _, r := range [][2]string{
				{"uint4 wv = __ldcs(wr4 + v);", "uint4 wv = wr4[v];"},
				{"uint4 wgv = __ldcs(wg4 + v);", "uint4 wgv = wg4[v];"},
				{"uint4 wuv = __ldcs(wu4 + v);", "uint4 wuv = wu4[v];"},
				{"uint4 wv = __ldcs(w4 + v);", "uint4 wv = w4[v];"},
			} {
				if strings.Count(src, r[0]) != 1 {
					t.Fatalf("%s: %d matches for %q", spec.name, strings.Count(src, r[0]), r[0])
				}
				src = strings.Replace(src, r[0], r[1], 1)
			}
		}
		// Every arm records the SM each CTA ran on, so placement can be
		// compared between arms and runs.
		k := strings.Index(src, " "+kernel+"(")
		b := strings.Index(src[max(k, 0):], "\n) {\n")
		if k < 0 || b < 0 || strings.Count(src, " "+kernel+"(") != 1 {
			t.Fatalf("%s: no single body for %s", spec.name, kernel)
		}
		b += k + len("\n) {\n")
		src = src[:b] + "    if (threadIdx.x == 0u) { unsigned int sm; asm volatile(\"mov.u32 %0, %%smid;\" : \"=r\"(sm)); serve_ab_smid[blockIdx.x] = sm; }\n" + src[b:]
		const entry = "extern \"C\" __global__ void __launch_bounds__("
		src = strings.Replace(src, entry, "__device__ unsigned int serve_ab_smid[1024];\n"+entry, 1)
		if dir := os.Getenv("LLAMA_MEGAKERNEL_AB_DUMP"); dir != "" {
			if err := os.WriteFile(filepath.Join(dir, spec.name+".cu"), []byte(src), 0o644); err != nil {
				t.Fatalf("%s: dump source: %v", spec.name, err)
			}
		}
		serveMegakernelSource = src
		t.Setenv("LLAMA_SERVE_MEGAKERNEL", "1")
		step, err := newTestServeStep(t, dev, tracker, w, cfg, batchRows)
		if err != nil {
			t.Fatalf("%s newTestServeStep: %v", spec.name, err)
		}
		defer step.close()
		m := step.mega
		if m == nil {
			t.Fatalf("%s: step.mega is nil", spec.name)
		}
		var regs, local int32
		if err := dev.WithContext(func() error {
			var err error
			if regs, err = m.fn.Raw().Attribute(driver.FuncAttributeNumRegs); err != nil {
				return err
			}
			local, err = m.fn.Raw().Attribute(driver.FuncAttributeLocalSizeBytes)
			return err
		}); err != nil {
			t.Fatalf("%s function attributes: %v", spec.name, err)
		}
		t.Logf("AB_ARM %s regs=%d local_bytes=%d max_active_per_sm=%d sms=%d grid_ctas=%d grid_m1=%d head=%v",
			spec.name, regs, local, m.grid.MaxActivePerSM, m.grid.MultiProcessorCount, m.grid.CTAs, m.gridCTAs(1), m.head)
		if spec.lb == 1 {
			if baseRegs == 0 {
				baseRegs = regs
			} else if regs != baseRegs {
				t.Errorf("%s: %d registers, want %d as in %s: a load hint must not change them", spec.name, regs, baseRegs, arms0[0].name)
			}
		}
		arms = append(arms, arm{spec.name, step})
	}
	serveMegakernelSource = orig

	ctx := context.Background()
	prefillAll := func(step *serveStep) {
		for slot := 0; slot < batchRows; slot++ {
			rows := make([]serveRow, prefill)
			for j := range rows {
				rows[j] = serveRow{token: int32((slot*131 + j*17 + 11) % cfg.VocabSize), slot: slot, pos: j}
			}
			if _, err := step.run(ctx, rows, []int{prefill - 1}); err != nil {
				t.Fatalf("prefill slot %d: %v", slot, err)
			}
		}
	}
	for _, a := range arms {
		prefillAll(a.step)
	}

	// leg runs the same steps teacher-forced decode steps at positions
	// prefill..prefill+steps-1 and returns each step's tokens and the
	// event span over the leg.
	leg := func(step *serveStep, m int, evS, evE *cuda.Event) ([]int32, []uint64, []uint16, float64) {
		rows := make([]serveRow, m)
		outs := make([]int, m)
		for r := range outs {
			outs[r] = r
		}
		var toks []int32
		var keys []uint64
		var norms []uint16
		if err := dev.WithContext(func() error {
			if err := step.stream.Synchronize(ctx); err != nil {
				return err
			}
			return evS.Record(step.stream)
		}); err != nil {
			t.Fatalf("record start: %v", err)
		}
		for i := 0; i < steps; i++ {
			for r := range rows {
				rows[r] = serveRow{token: int32((r*37 + i*101 + 5) % cfg.VocabSize), slot: r, pos: prefill + i}
			}
			got, err := step.run(ctx, rows, outs)
			if err != nil {
				t.Fatalf("decode m=%d step %d: %v", m, i, err)
			}
			toks = append(toks, got...)
			nx := make([]uint16, m*cfg.HiddenSize)
			if err := dev.WithContext(func() error { return step.normX.Slice(0, len(nx)).CopyToHost(nx) }); err != nil {
				t.Fatalf("read final norm: %v", err)
			}
			norms = append(norms, nx...)
			if step.mega.head {
				k := make([]uint64, m)
				if err := dev.WithContext(func() error { return step.mega.headBest.Slice(0, m).CopyToHost(k) }); err != nil {
					t.Fatalf("read head_best: %v", err)
				}
				keys = append(keys, k...)
			}
		}
		if err := dev.WithContext(func() error {
			if err := evE.Record(step.stream); err != nil {
				return err
			}
			return step.stream.Synchronize(ctx)
		}); err != nil {
			t.Fatalf("record end: %v", err)
		}
		d, err := evE.ElapsedSince(evS)
		if err != nil {
			t.Fatalf("event span: %v", err)
		}
		return toks, keys, norms, float64(d.Nanoseconds())
	}

	evS, err := dev.NewEvent()
	if err != nil {
		t.Fatal(err)
	}
	defer evS.Close()
	evE, err := dev.NewEvent()
	if err != nil {
		t.Fatal(err)
	}
	defer evE.Close()

	// Each rep runs every arm forward, then in reverse. With
	// LLAMA_MEGAKERNEL_AB_ROTATE=1 rep r starts the forward pass at arm
	// r mod len(arms), so over the reps every arm takes every position
	// and a cost that depends on position falls on all arms alike.
	rotate := os.Getenv("LLAMA_MEGAKERNEL_AB_ROTATE") == "1"
	orderFor := func(rep int) []int {
		var order []int
		for i := range arms {
			k := i
			if rotate {
				k = (i + rep) % len(arms)
			}
			order = append(order, k)
		}
		for i := len(arms) - 1; i >= 0; i-- {
			order = append(order, order[i])
		}
		return order
	}
	// LLAMA_MEGAKERNEL_AB_ROWS lists the decode row counts,
	// comma-separated. Prefill chunks run as attention tiles, which the
	// megakernel does not serve, so only decode rows share its grid.
	shapes := []string{"1", "2", "3", "4", "8", "16"}
	if v := os.Getenv("LLAMA_MEGAKERNEL_AB_ROWS"); v != "" {
		shapes = strings.Split(v, ",")
	}
	for _, shape := range shapes {
		m, err := strconv.Atoi(shape)
		if err != nil || m < 1 || m > serveMegaMaxRows {
			t.Fatalf("LLAMA_MEGAKERNEL_AB_ROWS: bad row count %q", shape)
		}
		// Bit identity, and warm-up.
		var refToks []int32
		var refKeys []uint64
		var refNorms []uint16
		var refSMs []uint32
		for i, a := range arms {
			toks, keys, norms, _ := leg(a.step, m, evS, evE)
			sms := make([]uint32, a.step.mega.gridCTAs(m))
			if err := a.step.mega.mod.WithGlobal("serve_ab_smid", func(p driver.DevicePtr, _ uint) error {
				return p.CopyToHostPtr(unsafe.Pointer(&sms[0]), uint(4*len(sms)))
			}); err != nil {
				t.Fatalf("read smid: %v", err)
			}
			t.Logf("AB_SMID m=%s %s %v", shape, a.name, sms)
			if i == 0 {
				refSMs = sms
			} else {
				t.Logf("AB_PLACEMENT m=%s %s_vs_LB1 ctas=%d/%d equal=%v", shape, a.name, len(sms), len(refSMs), slices.Equal(sms, refSMs))
			}
			if i == 0 {
				refToks, refKeys, refNorms = toks, keys, norms
				continue
			}
			tokEq := slices.Equal(toks, refToks)
			keyEq := slices.Equal(keys, refKeys)
			normEq := slices.Equal(norms, refNorms)
			t.Logf("AB_IDENTITY m=%s %s_vs_LB1 tokens_equal=%v head_keys_equal=%v keys=%d final_norm_bits_equal=%v", shape, a.name, tokEq, keyEq, len(keys), normEq)
		}

		mega := make([][]float64, len(arms))  // per arm, per rep: mean of two legs' median launch ns
		total := make([][]float64, len(arms)) // per arm, per rep: mean of two legs' kernel ns per step
		noise := make([][]float64, len(arms)) // per arm, per rep: |leg1-leg2|/mean
		for rep := 0; rep < reps; rep++ {
			if err := dev.WithContext(driver.CtxSynchronize); err != nil {
				t.Fatalf("pre-CUPTI sync: %v", err)
			}
			sess, err := cuptix.StartActivity(cuptix.ActivityConfig{
				Kinds:       []cupti.ActivityKind{cupti.ActivityKindConcurrentKernel},
				BufferBytes: 4 << 20,
				MaxBuffers:  32,
				MaxRecords:  200000,
			})
			if err != nil {
				if sess != nil {
					sess.Close()
				}
				t.Fatalf("cuptiactivity.Start: %v", err)
			}
			order := orderFor(rep)
			spans := make([]float64, len(order))
			for i, ai := range order {
				_, _, _, spans[i] = leg(arms[ai].step, m, evS, evE)
			}
			if err := dev.WithContext(driver.CtxSynchronize); err != nil {
				t.Fatalf("post-CUPTI sync: %v", err)
			}
			if err := sess.Close(); err != nil {
				t.Fatalf("cuptiactivity.Close: %v", err)
			}
			res := sess.Result()
			if !res.Closed || res.PendingBuffers != 0 || res.DroppedRecords != 0 || res.IncompleteRecords != 0 || res.FirstError != nil {
				t.Fatalf("unclean CUPTI result: closed=%v pending=%d dropped=%d incomplete=%d err=%v",
					res.Closed, res.PendingBuffers, res.DroppedRecords, res.IncompleteRecords, res.FirstError)
			}
			var recs []cuptix.ActivityRecord
			for _, r := range res.Records {
				if r.Kind == cupti.ActivityKindConcurrentKernel {
					if !r.Complete || r.End < r.Start {
						t.Fatalf("incomplete kernel record %q", r.Name)
					}
					recs = append(recs, r)
				}
			}
			slices.SortFunc(recs, func(a, b cuptix.ActivityRecord) int {
				switch {
				case a.Start < b.Start:
					return -1
				case a.Start > b.Start:
					return 1
				}
				return 0
			})
			// Legs run synchronously one after another, so launch order
			// assigns records to legs: the n-th megakernel launch is in
			// leg n/steps, and other kernels belong to the leg of the
			// megakernel launch that precedes or follows them.
			var megaIdx []int
			for i, r := range recs {
				if r.Name == kernel {
					megaIdx = append(megaIdx, i)
				}
			}
			if len(megaIdx) != len(order)*steps {
				t.Fatalf("m=%s rep %d: %d %s records, want %d", shape, rep, len(megaIdx), kernel, len(order)*steps)
			}
			legMed := make([]float64, len(order))
			legSum := make([]float64, len(order))
			for l := range order {
				// Each leg holds the records from its first megakernel
				// launch to the next leg's first, so every leg is offset
				// by the same kernels at a boundary.
				lo, hi := 0, len(recs)
				if l > 0 {
					lo = megaIdx[l*steps]
				}
				if l < len(order)-1 {
					hi = megaIdx[(l+1)*steps]
				}
				var durs []float64
				for _, i := range megaIdx[l*steps : (l+1)*steps] {
					durs = append(durs, float64(recs[i].End-recs[i].Start))
				}
				legMed[l] = medianOf(durs)
				for i := lo; i < hi; i++ {
					legSum[l] += float64(recs[i].End - recs[i].Start)
				}
				if legSum[l] > spans[l] || legSum[l] < 0.5*spans[l] {
					t.Errorf("m=%s rep %d leg %d: kernel sum %.0f ns outside (50%%, 100%%] of event span %.0f ns", shape, rep, l, legSum[l], spans[l])
				}
				legSum[l] /= steps
			}
			for ai := range arms {
				var idx []int
				for l, o := range order {
					if o == ai {
						idx = append(idx, l)
					}
				}
				a, b := legMed[idx[0]], legMed[idx[1]]
				mega[ai] = append(mega[ai], (a+b)/2)
				total[ai] = append(total[ai], (legSum[idx[0]]+legSum[idx[1]])/2)
				noise[ai] = append(noise[ai], math.Abs(a-b)/((a+b)/2))
			}
		}
		for ai, a := range arms {
			t.Logf("AB_RAW m=%s %s mega_ns=%v", shape, a.name, mega[ai])
		}
		base := mega[0]
		// The A/A arm's median delta is the floor every other arm's delta
		// is read against.
		aaFloor := math.NaN()
		if ib := slices.IndexFunc(arms, func(a arm) bool { return a.name == "LB1b" }); ib >= 0 {
			rel := make([]float64, reps)
			for r := range rel {
				rel[r] = (mega[ib][r] - base[r]) / base[r]
			}
			aaFloor = 100 * medianOf(rel)
		}
		for ai, a := range arms {
			rel := make([]float64, reps)
			faster, slower := 0, 0
			for r := range rel {
				rel[r] = (mega[ai][r] - base[r]) / base[r]
				switch {
				case mega[ai][r] < base[r]:
					faster++
				case mega[ai][r] > base[r]:
					slower++
				}
			}
			relTot := make([]float64, reps)
			for r := range relTot {
				relTot[r] = (total[ai][r] - total[0][r]) / total[0][r]
			}
			t.Logf("AB_RESULT m=%s %s mega_med_us=%.2f us_per_row=%.3f delta_vs_LB1=%+.3f%% faster=%d slower=%d p_sign=%.4g step_kernels_us=%.2f step_delta=%+.3f%% aa_noise=%.3f%% aa_floor=%+.3f%%",
				shape, a.name, medianOf(mega[ai])/1e3, medianOf(mega[ai])/1e3/float64(m), 100*medianOf(rel), faster, slower, signTestP(faster, slower),
				medianOf(total[ai])/1e3, 100*medianOf(relTot), 100*medianOf(noise[ai]), aaFloor)
		}
	}
}

func medianOf(xs []float64) float64 {
	if len(xs) == 0 {
		return math.NaN()
	}
	c := slices.Clone(xs)
	slices.Sort(c)
	n := len(c)
	if n%2 == 1 {
		return c[n/2]
	}
	return (c[n/2-1] + c[n/2]) / 2
}

// signTestP returns the two-sided sign-test p-value for k successes and
// n-k failures, ties dropped.
func signTestP(a, b int) float64 {
	n := a + b
	if n == 0 {
		return 1
	}
	k := min(a, b)
	p := 0.0
	for i := 0; i <= k; i++ {
		p += math.Exp(lgammaInt(n+1) - lgammaInt(i+1) - lgammaInt(n-i+1) - float64(n)*math.Ln2)
	}
	return min(1, 2*p)
}

func lgammaInt(n int) float64 {
	v, _ := math.Lgamma(float64(n))
	return v
}
