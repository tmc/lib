//go:build linux && !tpu

package main

import (
	"context"
	"crypto/sha256"
	"encoding/binary"
	"fmt"
	"math"
	"math/rand/v2"
	"os"
	"slices"
	"strconv"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/cublaslt"
	"github.com/tmc/lib/nvidia/cupti"
	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cudalock"
	"github.com/tmc/lib/nvidia/x/cudamem"
	"github.com/tmc/lib/nvidia/x/cuptiactivity"
	"github.com/tmc/lib/nvidia/x/stepdesc"
)

// TestServeTuneExactAB measures what the default bit-exact autotuning rule
// costs against serve.cublaslt_autotune_tolerance.
//
// Its census builds LLAMA_SERVE_TUNE_EXACT_TUNES steps (default 5) under
// each tuning rule, each tuning from an empty cache, and logs per plan the
// candidate count, the pick, and whether the pick's output has the
// default algorithm's bits on the tuning input and on a second input.
//
// It then builds megakernel steps under the tolerance rule (T, twice),
// the default exact rule (A, twice) and without autotuning (B, twice), and
// times teacher-forced decode legs of each in forward then reverse order,
// 20 times, by an event span around each leg and by the sum of the leg's
// CUPTI kernel durations. A second step of the same rule is an A/A arm:
// steps that run the same algorithms can still differ in time. It reports
// whether the two steps of each rule decode the same final-norm and logit
// bits. LLAMA_SERVE_TUNE_EXACT_ARMS, a comma-separated subset of
// T,T2,A,A2,B,B2, selects the timed arms; deltas are against the first.
// LLAMA_SERVE_TUNE_EXACT_CENSUS_ONLY=1 stops after the census.
func TestServeTuneExactAB(t *testing.T) {
	if os.Getenv("LLAMA_SERVE_TUNE_EXACT_AB") != "1" {
		t.Skip("LLAMA_SERVE_TUNE_EXACT_AB=1 required")
	}
	if _, err := cudalock.Inherited(os.Getenv); err != nil {
		t.Fatalf("native gate enabled without inherited GPU lock: %v", err)
	}
	if os.Getenv("LLAMA_MODEL_PATH") == "" {
		t.Fatal("LLAMA_MODEL_PATH must name Llama-3.2-1B-Instruct")
	}
	tunes := 5
	if v := os.Getenv("LLAMA_SERVE_TUNE_EXACT_TUNES"); v != "" {
		n, err := strconv.Atoi(v)
		if err != nil || n < 0 {
			t.Fatalf("LLAMA_SERVE_TUNE_EXACT_TUNES=%q", v)
		}
		tunes = n
	}
	const (
		reps      = 20
		steps     = 16
		prefill   = 32
		batchRows = 16
		kernel    = "ServePersistentDecodeMegakernel"
	)
	dev, tracker, w, cfg, cleanup := loadOrBuildServeTestModel(t)
	defer cleanup()
	t.Setenv("LLAMA_SERVE_MEGAKERNEL_HEAD", "0")

	// build returns a step tuned under rule, T (tolerance), A (the default,
	// exact) or B (no autotuning), from an empty tuning cache.
	build := func(rule string, mega bool) *serveStep {
		t.Helper()
		t.Setenv("LLAMA_SERVE_TUNE_CACHE_DIR", t.TempDir())
		t.Setenv("LLAMA_SERVE_AUTOTUNE", strconv.FormatBool(rule != "B"))
		t.Setenv("LLAMA_SERVE_AUTOTUNE_TOLERANCE", strconv.FormatBool(rule == "T"))
		t.Setenv("LLAMA_SERVE_MEGAKERNEL", map[bool]string{false: "0", true: "1"}[mega])
		s, err := newTestServeStep(t, dev, tracker, w, cfg, batchRows)
		if err != nil {
			t.Fatalf("rule %s: newTestServeStep: %v", rule, err)
		}
		if s.fp8 {
			s.close()
			t.Skip("the census compares bfloat16 plans")
		}
		if mega && s.mega == nil {
			s.close()
			t.Fatalf("rule %s: no megakernel", rule)
		}
		if got := s.runtimeSnapshot.Compiler.CUBLASLtAutotuneTolerance; got != (rule == "T") {
			s.close()
			t.Fatalf("rule %s: serve.cublaslt_autotune_tolerance = %v", rule, got)
		}
		return s
	}

	type shape struct {
		rule, op  string
		m, n, k   int
		cands     int
		tunes     int
		nondef    int         // the pick is not the default
		exact     int         // a non-default pick has the default's bits on the tuning input
		exactElse int         // ... and on a second input
		picks     map[int]int // candidate index; algorithm data differs between steps
	}
	census := map[string]*shape{}
	var order []string
	for _, rule := range []string{"T", "A"} {
		for tune := range tunes {
			s := build(rule, false)
			type plan struct {
				op   string
				m    int
				p    *servePlan
				x    driver.DevicePtr
				d    cudamem.Slice[float32]
				w    driver.DevicePtr
				pick int
				same [2]bool
			}
			var plans []*plan
			l := s.layers[0]
			for _, m := range stepdesc.PadWidths(servePrefillRows) {
				plans = append(plans,
					&plan{op: "qkv", m: m, p: s.qkvP[m], x: s.normX.Ptr(), d: s.qkv, w: l.qkv},
					&plan{op: "o", m: m, p: s.oP[m], x: s.attn.Ptr(), d: s.x, w: l.o},
					&plan{op: "gu", m: m, p: s.guP[m], x: s.normX.Ptr(), d: s.gu, w: l.gateUp},
					&plan{op: "down", m: m, p: s.downP[m], x: s.act.Ptr(), d: s.x, w: l.down})
			}
			for _, m := range stepdesc.PadWidths(serveOutputRows) {
				plans = append(plans, &plan{op: "head", m: m, p: s.headP[m], x: s.normX.Ptr(), d: s.logits, w: s.lmHead})
			}
			err := dev.WithContext(func() error {
				// output runs p with algorithm c into d and returns D.
				output := func(p *servePlan, c cublaslt.MatmulHeuristicResult, x, w driver.DevicePtr, d cudamem.Slice[float32]) ([]float32, error) {
					algo, ws := p.algo, p.workspace
					defer func() { p.algo, p.workspace = algo, ws }()
					p.algo, p.workspace = c.Algo, c.WorkspaceSize
					d = d.Slice(0, p.m*p.n)
					if err := d.MemsetAsync(0, s.stream); err != nil {
						return nil, err
					}
					if err := s.gemm(p, x, w, d.Ptr()); err != nil {
						return nil, err
					}
					out := make([]float32, p.m*p.n)
					if err := s.stream.Synchronize(context.Background()); err != nil {
						return nil, err
					}
					return out, d.CopyToHost(out)
				}
				for _, pl := range plans {
					if pl.p == nil {
						return fmt.Errorf("%s m=%d: no plan", pl.op, pl.m)
					}
					pl.pick = slices.IndexFunc(pl.p.candidates, func(c cublaslt.MatmulHeuristicResult) bool { return c.Algo.Data == pl.p.algo.Data })
					if pl.pick < 0 {
						return fmt.Errorf("%s m=%d: the plan's algorithm is not a candidate", pl.op, pl.m)
					}
				}
				// Input 0 is tunePlans's: the same generator, buffers
				// and order. Input 1 is another draw.
				for in, seed := range [][2]uint64{{1, 2}, {3, 4}} {
					r := rand.New(rand.NewPCG(seed[0], seed[1]))
					for _, b := range []cudamem.Slice[uint16]{s.normX, s.attn, s.act} {
						if err := b.CopyFromHostAsync(serveTuneInputBF16(b.Len(), r), s.stream); err != nil {
							return err
						}
					}
					for _, pl := range plans {
						if pl.pick == 0 {
							pl.same[in] = true
							continue
						}
						ref, err := output(pl.p, pl.p.candidates[0], pl.x, pl.w, pl.d)
						if err != nil {
							return fmt.Errorf("%s m=%d default: %w", pl.op, pl.m, err)
						}
						got, err := output(pl.p, pl.p.candidates[pl.pick], pl.x, pl.w, pl.d)
						if err != nil {
							return fmt.Errorf("%s m=%d pick: %w", pl.op, pl.m, err)
						}
						pl.same[in] = serveTuneBitsEqual(ref, got)
					}
				}
				return nil
			})
			s.close()
			if err != nil {
				t.Fatalf("rule %s tune %d: %v", rule, tune, err)
			}
			for _, pl := range plans {
				t.Logf("TUNE_PLAN rule=%s tune=%d op=%s m=%d n=%d k=%d cands=%d pick=%d exact_tune=%v exact_other=%v",
					rule, tune, pl.op, pl.m, pl.p.n, pl.p.k, len(pl.p.candidates), pl.pick, pl.same[0], pl.same[1])
				id := fmt.Sprintf("%s/%s/%d", rule, pl.op, pl.m)
				sh := census[id]
				if sh == nil {
					sh = &shape{rule: rule, op: pl.op, m: pl.m, n: pl.p.n, k: pl.p.k, cands: len(pl.p.candidates), picks: map[int]int{}}
					census[id] = sh
					order = append(order, id)
				}
				if sh.cands != len(pl.p.candidates) {
					t.Errorf("%s: %d candidates, earlier %d", id, len(pl.p.candidates), sh.cands)
				}
				sh.tunes++
				sh.picks[pl.pick]++
				if pl.pick != 0 {
					sh.nondef++
					if pl.same[0] {
						sh.exact++
						if pl.same[1] {
							sh.exactElse++
						}
					}
				}
				if rule == "A" && !pl.same[0] {
					t.Errorf("rule A tune %d: %s m=%d picked candidate %d, whose bits differ from the default's", tune, pl.op, pl.m, pl.pick)
				}
			}
		}
	}
	tot := map[string][4]int{}
	for _, id := range order {
		sh := census[id]
		t.Logf("TUNE_SHAPE rule=%s op=%s m=%d n=%d k=%d cands=%d tunes=%d nondefault=%d nondefault_exact=%d nondefault_exact_other=%d distinct_picks=%d",
			sh.rule, sh.op, sh.m, sh.n, sh.k, sh.cands, sh.tunes, sh.nondef, sh.exact, sh.exactElse, len(sh.picks))
		v := tot[sh.rule]
		v[0] += sh.tunes
		v[1] += sh.nondef
		v[2] += sh.exact
		if len(sh.picks) > 1 {
			v[3]++
		}
		tot[sh.rule] = v
	}
	for _, rule := range []string{"T", "A"} {
		v := tot[rule]
		t.Logf("TUNE_TOTAL rule=%s tunes=%d plan_tunes=%d nondefault=%d nondefault_exact=%d shapes_with_varying_pick=%d", rule, tunes, v[0], v[1], v[2], v[3])
	}

	if os.Getenv("LLAMA_SERVE_TUNE_EXACT_CENSUS_ONLY") == "1" {
		return
	}

	// Step cost.
	type arm struct {
		name string
		step *serveStep
	}
	names := []string{"T", "T2", "A", "A2", "B", "B2"}
	if v := os.Getenv("LLAMA_SERVE_TUNE_EXACT_ARMS"); v != "" {
		names = strings.Split(v, ",")
	}
	var arms []arm
	armIndex := map[string]int{}
	for _, name := range names {
		_, dup := armIndex[name]
		if dup || !slices.Contains([]string{"T", "T2", "A", "A2", "B", "B2"}, name) {
			t.Fatalf("LLAMA_SERVE_TUNE_EXACT_ARMS: bad or repeated arm %q", name)
		}
		armIndex[name] = len(arms)
		arms = append(arms, arm{name: name})
	}
	for i, a := range arms {
		rule := a.name[:1]
		s := build(rule, true)
		defer s.close()
		if err := s.setScaleLogits(true); err != nil {
			t.Fatalf("%s: setScaleLogits: %v", a.name, err)
		}
		var picks []string
		for _, m := range []int{1, 4, 8, 16} {
			p := s.headP[stepdesc.PadRows(m)]
			picks = append(picks, fmt.Sprintf("head%d=%d", m, slices.IndexFunc(p.candidates, func(c cublaslt.MatmulHeuristicResult) bool { return c.Algo.Data == p.algo.Data })))
		}
		t.Logf("STEP_ARM %s rule=%s mega_head=%v picks=%v", a.name, rule, s.mega.head, picks)
		arms[i].step = s
	}
	// pairs are the comparisons STEP_PAIR reports: the A/A floors, then
	// each rule against the tolerance rule.
	var pairs [][2]int
	for _, p := range [][2]string{{"T2", "T"}, {"A2", "A"}, {"B2", "B"}, {"A", "T"}, {"B", "T"}, {"A2", "T2"}, {"B2", "T2"}} {
		x, okx := armIndex[p[0]]
		y, oky := armIndex[p[1]]
		if okx && oky {
			pairs = append(pairs, [2]int{x, y})
		}
	}
	timed := make([]int, len(arms))
	for i := range timed {
		timed[i] = i
	}
	ctx := context.Background()
	for _, a := range arms {
		for slot := 0; slot < batchRows; slot++ {
			rows := make([]serveRow, prefill)
			for j := range rows {
				rows[j] = serveRow{token: int32((slot*131 + j*17 + 11) % cfg.VocabSize), slot: slot, pos: j}
			}
			if _, err := a.step.run(ctx, rows, []int{prefill - 1}); err != nil {
				t.Fatalf("%s prefill slot %d: %v", a.name, slot, err)
			}
		}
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

	type outputs struct {
		toks   []int32
		norms  []uint16
		logits []uint32
	}
	// leg runs steps teacher-forced decode steps of m rows and returns
	// the event span over them; with read set it also returns each
	// step's tokens, final norm and logit bits.
	leg := func(s *serveStep, m int, read bool, evS, evE *cuda.Event) (outputs, float64) {
		var o outputs
		rows := make([]serveRow, m)
		outs := make([]int, m)
		for r := range outs {
			outs[r] = r
		}
		if err := dev.WithContext(func() error {
			if err := s.stream.Synchronize(ctx); err != nil {
				return err
			}
			return evS.Record(s.stream)
		}); err != nil {
			t.Fatalf("record start: %v", err)
		}
		for i := 0; i < steps; i++ {
			for r := range rows {
				rows[r] = serveRow{token: int32((r*37 + i*101 + 5) % cfg.VocabSize), slot: r, pos: prefill + i}
			}
			got, err := s.run(ctx, rows, outs)
			if err != nil {
				t.Fatalf("decode m=%d step %d: %v", m, i, err)
			}
			if !read {
				continue
			}
			o.toks = append(o.toks, got...)
			nx := make([]uint16, m*cfg.HiddenSize)
			lg := make([]float32, m*cfg.VocabSize)
			if err := dev.WithContext(func() error {
				if err := s.normX.Slice(0, len(nx)).CopyToHost(nx); err != nil {
					return err
				}
				return s.logits.Slice(0, len(lg)).CopyToHost(lg)
			}); err != nil {
				t.Fatalf("read step %d outputs: %v", i, err)
			}
			o.norms = append(o.norms, nx...)
			for _, v := range lg {
				o.logits = append(o.logits, math.Float32bits(v))
			}
		}
		if err := dev.WithContext(func() error {
			if err := evE.Record(s.stream); err != nil {
				return err
			}
			return s.stream.Synchronize(ctx)
		}); err != nil {
			t.Fatalf("record end: %v", err)
		}
		d, err := evE.ElapsedSince(evS)
		if err != nil {
			t.Fatalf("event span: %v", err)
		}
		return o, float64(d.Nanoseconds())
	}
	diff := func(a, b []uint32) int {
		n := 0
		for i := range a {
			if a[i] != b[i] {
				n++
			}
		}
		return n
	}

	var legs []int // timed arms forward, then in reverse
	legs = append(legs, timed...)
	for i := len(timed) - 1; i >= 0; i-- {
		legs = append(legs, timed[i])
	}
	for _, m := range []int{1, 4, 8, 16} {
		// Bit identity between the two steps of each rule, and warm-up.
		got := make([]outputs, len(arms))
		for i, a := range arms {
			got[i], _ = leg(a.step, m, true, evS, evE)
		}
		for _, p := range [][2]string{{"T", "T2"}, {"A", "A2"}, {"B", "B2"}} {
			i, oki := armIndex[p[0]]
			j, okj := armIndex[p[1]]
			if !oki || !okj {
				continue
			}
			a, b := got[i], got[j]
			nd := 0
			for k := range a.norms {
				if a.norms[k] != b.norms[k] {
					nd++
				}
			}
			ld := diff(a.logits, b.logits)
			t.Logf("STEP_IDENTITY m=%d %s_vs_%s tokens_equal=%v norm_diff=%d/%d logit_diff=%d/%d",
				m, arms[i].name, arms[j].name, slices.Equal(a.toks, b.toks), nd, len(a.norms), ld, len(a.logits))
			if arms[i].name != "T" && (nd != 0 || ld != 0 || !slices.Equal(a.toks, b.toks)) {
				t.Errorf("m=%d: steps %s and %s compute different bits", m, arms[i].name, arms[j].name)
			}
		}

		span := make([][]float64, len(arms)) // per arm, per rep: mean of two legs' event span per step
		kern := make([][]float64, len(arms)) // per arm, per rep: mean of two legs' kernel ns per step
		for rep := 0; rep < reps; rep++ {
			if err := dev.WithContext(driver.CtxSynchronize); err != nil {
				t.Fatalf("pre-CUPTI sync: %v", err)
			}
			sess, err := cuptiactivity.Start(cuptiactivity.Config{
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
			spans := make([]float64, len(legs))
			for l, ai := range legs {
				_, spans[l] = leg(arms[ai].step, m, false, evS, evE)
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
			var recs []cuptiactivity.Record
			for _, r := range res.Records {
				if r.Kind == cupti.ActivityKindConcurrentKernel {
					if !r.Complete || r.End < r.Start {
						t.Fatalf("incomplete kernel record %q", r.Name)
					}
					recs = append(recs, r)
				}
			}
			slices.SortFunc(recs, func(a, b cuptiactivity.Record) int {
				switch {
				case a.Start < b.Start:
					return -1
				case a.Start > b.Start:
					return 1
				}
				return 0
			})
			// Legs run one after another, so the n-th megakernel launch
			// is in leg n/steps; a leg holds the records from its first
			// megakernel launch to the next leg's first.
			var megaIdx []int
			for i, r := range recs {
				if r.Name == kernel {
					megaIdx = append(megaIdx, i)
				}
			}
			if len(megaIdx) != len(legs)*steps {
				t.Fatalf("m=%d rep %d: %d %s records, want %d", m, rep, len(megaIdx), kernel, len(legs)*steps)
			}
			legSum := make([]float64, len(legs))
			for l := range legs {
				lo, hi := 0, len(recs)
				if l > 0 {
					lo = megaIdx[l*steps]
				}
				if l < len(legs)-1 {
					hi = megaIdx[(l+1)*steps]
				}
				for i := lo; i < hi; i++ {
					legSum[l] += float64(recs[i].End - recs[i].Start)
				}
			}
			for _, ai := range timed {
				var idx []int
				for l, o := range legs {
					if o == ai {
						idx = append(idx, l)
					}
				}
				span[ai] = append(span[ai], (spans[idx[0]]+spans[idx[1]])/2/steps)
				kern[ai] = append(kern[ai], (legSum[idx[0]]+legSum[idx[1]])/2/steps)
			}
		}
		for _, ai := range timed {
			t.Logf("STEP_RAW m=%d %s span_ns=%.0f kernel_ns=%.0f", m, arms[ai].name, span[ai], kern[ai])
		}
		for _, ai := range timed {
			var line string
			for _, metric := range []struct {
				name string
				v    [][]float64
			}{{"span", span}, {"kernel", kern}} {
				base, x := metric.v[0], metric.v[ai]
				rel := make([]float64, reps)
				faster, slower := 0, 0
				for r := range rel {
					rel[r] = (x[r] - base[r]) / base[r]
					switch {
					case x[r] < base[r]:
						faster++
					case x[r] > base[r]:
						slower++
					}
				}
				line += fmt.Sprintf(" %s_med_us=%.2f %s_delta_vs_%s=%+.3f%% %s_faster=%d %s_slower=%d %s_p_sign=%.4g",
					metric.name, medianOf(x)/1e3, metric.name, arms[0].name, 100*medianOf(rel), metric.name, faster, metric.name, slower, metric.name, signTestP(faster, slower))
			}
			t.Logf("STEP_RESULT m=%d %s%s", m, arms[ai].name, line)
		}
		for _, p := range pairs {
			x, y := kern[p[0]], kern[p[1]]
			rel := make([]float64, reps)
			faster, slower := 0, 0
			for r := range rel {
				rel[r] = (x[r] - y[r]) / y[r]
				switch {
				case x[r] < y[r]:
					faster++
				case x[r] > y[r]:
					slower++
				}
			}
			t.Logf("STEP_PAIR m=%d %s_vs_%s kernel_delta=%+.3f%% faster=%d slower=%d p_sign=%.4g",
				m, arms[p[0]].name, arms[p[1]].name, 100*medianOf(rel), faster, slower, signTestP(faster, slower))
		}
	}
}

// TestServeTuneDecodeHashes writes, to the file LLAMA_SERVE_TUNE_DECODE_HASHES
// names, the tokens and the SHA-256 of the logit bits of each step of
// teacher-forced decode at 1, 4, 8 and 16 rows, from a step tuned under
// the settings in the environment. Run in separate processes with empty
// tuning caches, it shows whether two cold tunes decode the same bits.
func TestServeTuneDecodeHashes(t *testing.T) {
	out := os.Getenv("LLAMA_SERVE_TUNE_DECODE_HASHES")
	if out == "" {
		t.Skip("LLAMA_SERVE_TUNE_DECODE_HASHES=path required")
	}
	if _, err := cudalock.Inherited(os.Getenv); err != nil {
		t.Fatalf("native gate enabled without inherited GPU lock: %v", err)
	}
	dir := os.Getenv("LLAMA_SERVE_TUNE_CACHE_DIR")
	if dir == "" {
		t.Fatal("LLAMA_SERVE_TUNE_CACHE_DIR must name an empty directory")
	}
	if ents, err := os.ReadDir(dir); err != nil || len(ents) != 0 {
		t.Fatalf("tuning cache %s is not an empty directory: %d entries, %v", dir, len(ents), err)
	}
	const (
		steps     = 16
		prefill   = 32
		batchRows = 16
	)
	dev, tracker, w, cfg, cleanup := loadOrBuildServeTestModel(t)
	defer cleanup()
	s, err := newTestServeStep(t, dev, tracker, w, cfg, batchRows)
	if err != nil {
		t.Fatalf("newTestServeStep: %v", err)
	}
	defer s.close()
	if err := s.setScaleLogits(true); err != nil {
		t.Fatalf("setScaleLogits: %v", err)
	}
	c := s.runtimeSnapshot.Compiler
	var b strings.Builder
	fmt.Fprintf(&b, "autotune=%v tolerance=%v megakernel=%v fp8=%v\n", c.CUBLASLtAutotune, c.CUBLASLtAutotuneTolerance, s.mega != nil, s.fp8)
	for _, m := range []int{1, 4, 8, 16} {
		p := s.headP[stepdesc.PadRows(m)]
		t.Logf("HEAD_PICK m=%d pick=%d", m, slices.IndexFunc(p.candidates, func(c cublaslt.MatmulHeuristicResult) bool { return c.Algo.Data == p.algo.Data }))
	}
	ctx := context.Background()
	for slot := 0; slot < batchRows; slot++ {
		rows := make([]serveRow, prefill)
		for j := range rows {
			rows[j] = serveRow{token: int32((slot*131 + j*17 + 11) % cfg.VocabSize), slot: slot, pos: j}
		}
		if _, err := s.run(ctx, rows, []int{prefill - 1}); err != nil {
			t.Fatalf("prefill slot %d: %v", slot, err)
		}
	}
	for _, m := range []int{1, 4, 8, 16} {
		rows := make([]serveRow, m)
		outs := make([]int, m)
		for r := range outs {
			outs[r] = r
		}
		lg := make([]float32, m*cfg.VocabSize)
		for i := 0; i < steps; i++ {
			for r := range rows {
				rows[r] = serveRow{token: int32((r*37 + i*101 + 5) % cfg.VocabSize), slot: r, pos: prefill + i}
			}
			toks, err := s.run(ctx, rows, outs)
			if err != nil {
				t.Fatalf("decode m=%d step %d: %v", m, i, err)
			}
			if err := dev.WithContext(func() error { return s.logits.Slice(0, len(lg)).CopyToHost(lg) }); err != nil {
				t.Fatalf("read m=%d step %d logits: %v", m, i, err)
			}
			bits := make([]byte, 0, 4*len(lg))
			for _, v := range lg {
				bits = binary.LittleEndian.AppendUint32(bits, math.Float32bits(v))
			}
			fmt.Fprintf(&b, "m=%d step=%d tokens=%v logits_sha256=%x\n", m, i, toks, sha256.Sum256(bits))
		}
	}
	if err := os.WriteFile(out, []byte(b.String()), 0o644); err != nil {
		t.Fatal(err)
	}
}
