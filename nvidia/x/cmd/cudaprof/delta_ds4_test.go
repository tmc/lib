package main

import (
	"bufio"
	"bytes"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/google/pprof/profile"
	"github.com/tmc/lib/nvidia/x/cudacapture"
	"github.com/tmc/lib/nvidia/x/cudaprof/advise"
)

func TestDS4OpRules(t *testing.T) {
	ds4, err := loadDeltaOpRules(ds4Ops)
	if err != nil {
		t.Fatal(err)
	}
	def, err := loadDeltaOpRules("")
	if err != nil {
		t.Fatal(err)
	}

	// Every kernel the ds4 sources define for the V4 Flash path maps to an
	// op, so the ops_unmatched gate can pass on a ds4 capture.
	f, err := os.Open(filepath.Join("testdata", "ops", "ds4-kernels.txt"))
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	sc := bufio.NewScanner(f)
	n := 0
	for sc.Scan() {
		name := strings.TrimSpace(sc.Text())
		if name == "" || strings.HasPrefix(name, "#") {
			continue
		}
		n++
		if op, idx := ds4.kernelOp(deltaKernelKey(name)); idx < 0 || op == unmatchedOp {
			t.Errorf("ds4 kernel %q maps to no op", name)
		}
	}
	if err := sc.Err(); err != nil {
		t.Fatal(err)
	}
	if n < 400 {
		t.Fatalf("read %d ds4 kernel names, want the full list", n)
	}

	tests := []struct {
		kernel string
		want   string
	}{
		{"embed_token_hc_kernel", "embedding"},
		{"embed_tokens_hc_kernel", "embedding"},
		{"hc_pre_mix_dots_kernel", "hc"},
		{"hc_split_weighted_sum_norm_fused_kernel", "hc"},
		{"output_hc_weights_kernel", "hc"},
		{"rms_norm_plain_kernel", "rmsnorm"},
		{"head_rms_norm_rope_tail_kernel", "rope"},
		{"f32_to_f16_kernel", "quantize"},
		{"void indexer_topk_cub_kernel<512u, 4u, 11u>(unsigned int*, float const*, unsigned int, unsigned int)", "indexer_topk"},
		{"indexer_topk_1024_kernel", "indexer_topk"},
		{"indexer_score_one_direct_kernel", "indexer_score"},
		{"attention_indexed_mixed_kernel", "indexed_attention"},
		{"attention_indexed_one_scores_kernel", "indexed_attention"},
		{"attention_decode_mixed_kernel", "attention_decode"},
		{"attention_prefill_mixed_kernel", "attention_prefill"},
		{"compressor_update_pool_kernel", "compressor"},
		{"fp8_kv_quantize_kernel", "kv_cache"},
		{"matmul_q8_0_preq_warp8_kernel", "matmul_q8"},
		{"matmul_f16_pair_ordered_chunks_kernel", "matmul_f16"},
		{"void mul_mat_q<(ggml_type)8, 64, false>(char const*, int const*)", "mmq"},
		{"void cutlass::Kernel2<cutlass_80_wmma_tensorop_f16_s161616gemm_f16_16x16_128x1_tn_align8>(cutlass_80_wmma_tensorop_f16_s161616gemm_f16_16x16_128x1_tn_align8::Params)", "cublas"},
		{"moe_gate_up_mid_decode_q4K_warp32_kernel", "moe"},
		{"router_select_parallel_kernel", "moe"},
		{"copy_spans_kernel", "copy"},
		{"some_other_kernel", unmatchedOp},
	}
	for _, tt := range tests {
		op, idx := ds4.kernelOp(deltaKernelKey(tt.kernel))
		if idx < 0 {
			op = unmatchedOp
		}
		if op != tt.want {
			t.Errorf("ds4 op of %q = %q, want %q", tt.kernel, op, tt.want)
		}
	}
	// The serving rules file a top-k sort under sampling; the ds4 rules
	// must not inherit that.
	if op, _ := def.kernelOp("indexer_topk_1024_kernel"); op != "sampling" {
		t.Errorf("default op of indexer_topk_1024_kernel = %q; this test assumes the serving rules call it sampling", op)
	}
}

// ds4Fixture describes a synthetic ds4-bench capture: one prefill chunk from
// empty, then teacher-forced decode.
type ds4Fixture struct {
	prefill  int    // tokens of the prefill chunk
	decode   int    // decode tokens after it
	sparseAt int    // first position that runs the indexer path
	hcFused  bool   // fused HC pre (43a91aa) instead of the four-kernel chain
	sites    int    // HC pre sites per token
	digest   string // output digest recorded in capture-status.json
	attnUS   int64  // dense decode attention per launch
}

func writeDS4Capture(t *testing.T, dir, name string, fx ds4Fixture) string {
	t.Helper()
	var recs []rec
	cur := uint64(1_000_000_000)
	add := func(kernel string, us int64, grid ...uint32) {
		g := [3]uint32{1, 1, 1}
		copy(g[:], grid)
		d := uint64(us * 1000)
		recs = append(recs, rec{subtype: "kernel", name: kernel, stream: 7, start: cur, end: cur + d,
			config: &LaunchConfig{Grid: g, Block: [3]uint32{256, 1, 1}}})
		cur += d + 500
	}
	if fx.prefill > 0 {
		add("embed_tokens_hc_kernel", 40, 512)
		add("fp8_kv_quantize_kernel", 20, uint32(fx.prefill))
		add("_Z9mul_mat_qILi8ELi64ELb0EEvPKcPKi", 900, 64, 16)
		add("attention_prefill_mixed_kernel", 600, 64, 32)
		add("moe_gate_up_mid_expert_tile8_kernel", 700, 256)
		cur += 50_000
	}
	for i := range fx.decode {
		pos := fx.prefill + i
		add("embed_token_hc_kernel", 2, 64)
		add("fp8_kv_quantize_kernel", 2, 1)
		for range fx.sites {
			if fx.hcFused {
				add("hc_pre_mix_dots_kernel", 4, 64)
				add("hc_pre_mix_split_norm_finish_kernel", 3, 1)
			} else {
				add("rms_norm_plain_kernel", 3, 1)
				add("f32_to_f16_kernel", 2, 16)
				add("void internal::gemvx::kernel<int, int>(int)", 4, 24)
				add("hc_split_weighted_sum_norm_fused_kernel", 3, 1)
			}
			add("matmul_q8_0_preq_warp8_kernel", 40, 512)
		}
		if pos%4 == 0 {
			// A ratio-4 compressor emits every fourth token: a count that
			// changes every step is no boundary.
			add("compressor_update_pool_kernel", 5, 8)
		}
		if fx.sparseAt >= 0 && pos >= fx.sparseAt {
			add("indexer_score_one_direct_kernel", 5+int64(pos-fx.prefill)/2, 128)
			add("indexer_topk_1024_kernel", 8, 1)
			add("attention_indexed_mixed_kernel", 10, 1, 64)
		} else {
			add("attention_decode_mixed_kernel", fx.attnUS, 64)
		}
		add("moe_gate_up_mid_decode_q4K_warp32_kernel", 30, 256)
		add("moe_down_q4K_qwarp32_kernel", 20, 256)
		add("output_hc_weights_kernel", 2, 1)
		cur += 20_000
	}
	add("embed_token_hc_kernel", 2, 64) // closes the last step

	status := map[string]any{
		"transport_ready":     true,
		"collector_finalized": true,
		"capture_success":     true,
		"outcome":             captureOutcomeCollected,
		"run_completeness":    runComplete,
		"activity_records":    len(recs),
		"dropped_records":     0,
	}
	if fx.digest != "" {
		status["output_digest"] = fx.digest
	}
	statusBytes, err := json.Marshal(map[string]any{"status": status})
	if err != nil {
		t.Fatal(err)
	}
	// One kernel_time sample per kernel name, as the agent's projection
	// writes them; the launches themselves are in the journal.
	prof := &profile.Profile{SampleType: []*profile.ValueType{{Type: "kernel_time", Unit: "nanoseconds"}}}
	byName := make(map[string]*profile.Sample)
	for _, r := range recs {
		s := byName[r.name]
		if s == nil {
			id := uint64(len(prof.Function) + 1)
			fn := &profile.Function{ID: id, Name: r.name}
			loc := &profile.Location{ID: id, Line: []profile.Line{{Function: fn}}}
			g := r.config.Grid
			s = &profile.Sample{Location: []*profile.Location{loc}, Value: []int64{0}, Label: map[string][]string{
				"name": {r.name}, "kernel": {r.name}, "subtype": {"kernel"}, "stream": {"7"},
				"grid":  {fmt.Sprintf("%d,%d,%d", g[0], g[1], g[2])},
				"block": {"256,1,1"},
			}}
			prof.Function = append(prof.Function, fn)
			prof.Location = append(prof.Location, loc)
			prof.Sample = append(prof.Sample, s)
			byName[r.name] = s
		}
		s.Value[0] += int64(r.end - r.start)
	}
	cap := &cudacapture.Capture{
		Profile:    prof,
		SystemInfo: &cudacapture.SystemInfo{GPUName: "NVIDIA GB10", SMArch: "sm_121", SMCount: 48},
		CodeUnavailable: map[string]string{
			"source": "fixture", "ptx": "fixture", "cubin": "fixture", "sass": "fixture",
		},
		Files: map[string][]byte{
			"capture-status.json":                statusBytes,
			"process-4242-gen-0-capture.journal": compareJournal(recs),
		},
	}
	path := filepath.Join(dir, name+".pprof")
	out, err := os.Create(path)
	if err != nil {
		t.Fatal(err)
	}
	if err := cudacapture.Write(out, cap); err != nil {
		out.Close()
		t.Fatal(err)
	}
	if err := out.Close(); err != nil {
		t.Fatal(err)
	}
	return path
}

func runDeltaJSON(t *testing.T, args ...string) (*DeltaReport, error) {
	t.Helper()
	var out, stderr bytes.Buffer
	err := runDeltaCommand(append([]string{"-json"}, args...), &out, &stderr)
	var rep DeltaReport
	if uErr := json.Unmarshal(out.Bytes(), &rep); uErr != nil {
		t.Fatalf("unmarshal delta report: %v\n%s%s", uErr, out.String(), stderr.String())
	}
	return &rep, err
}

func TestDeltaDS4(t *testing.T) {
	dir := t.TempDir()
	base := ds4Fixture{prefill: 2040, decode: 24, sparseAt: -1, sites: 43, attnUS: 25}
	a := writeDS4Capture(t, dir, "ds4-before", base)
	fused := base
	fused.hcFused = true
	b := writeDS4Capture(t, dir, "ds4-after", fused)

	t.Run("trusted_with_ds4_ops", func(t *testing.T) {
		rep, err := runDeltaJSON(t, a, b)
		if err != nil {
			t.Fatalf("delta: %v (failures %v)", err, rep.Validity.Failures)
		}
		for _, arm := range rep.Arms {
			if arm.Engine != "ds4" || arm.Marker != `^embed_tokens?_hc_kernel$` {
				t.Errorf("arm %s: engine %q marker %q, want ds4 defaults", arm.Name, arm.Engine, arm.Marker)
			}
			if arm.Window.DecodeTokenGrid != 1 || arm.Prefill == nil || arm.Prefill.TokenGrid != 2040 {
				t.Errorf("arm %s: decode grid %d, prefill %+v; want 1 and a 2040-token prefill", arm.Name, arm.Window.DecodeTokenGrid, arm.Prefill)
			}
			if arm.DecodeStep.Ops["indexer_topk"] != 0 || arm.DecodeStep.Ops["sampling"] != 0 {
				t.Errorf("arm %s: unexpected ops %v", arm.Name, arm.DecodeStep.Ops)
			}
		}
		if got := rep.Validity.Captures[0].GateSteps; got != "steady_decode" {
			t.Errorf("gate steps = %q, want steady_decode", got)
		}
	})

	t.Run("serving_ops_mutant_untrusted", func(t *testing.T) {
		rep, err := runDeltaJSON(t, "-ops", "default", a, b)
		if err == nil || rep.Trusted || rep.Validity.Captures[0].Checks["ops_unmatched"] {
			t.Fatalf("serving op rules on a ds4 capture passed the ops gate (err %v)", err)
		}
	})

	t.Run("prefill_only_gated_on_prefill", func(t *testing.T) {
		p := writeDS4Capture(t, dir, "ds4-prefill", ds4Fixture{prefill: 2048, decode: 1, sparseAt: -1, sites: 1, attnUS: 25})
		rep, err := runDeltaJSON(t, p, p)
		if err != nil {
			t.Fatalf("delta on a prefill-only ds4 capture: %v (failures %v)", err, rep.Validity.Failures)
		}
		if got := rep.Validity.Captures[0].GateSteps; got != "prefill" {
			t.Errorf("gate steps = %q, want prefill", got)
		}
		// Mutant: a marker that matches nothing still fails.
		if _, err := runDeltaJSON(t, "-marker", "^nothing$", p, p); err == nil {
			t.Errorf("a marker matching no kernel passed")
		}
	})

	t.Run("census", func(t *testing.T) {
		rep, _ := runDeltaJSON(t, "-census", a, b)
		if rep.Census == nil {
			t.Fatal("no census with -census")
		}
		want := map[string]float64{
			censusAll:                                 86,
			"rms_norm_plain_kernel":                   43,
			"f32_to_f16_kernel":                       43,
			"internal::gemvx::kernel":                 43,
			"hc_split_weighted_sum_norm_fused_kernel": 43,
			"hc_pre_mix_dots_kernel":                  -43,
			"hc_pre_mix_split_norm_finish_kernel":     -43,
			"matmul_q8_0_preq_warp8_kernel":           0,
		}
		got := make(map[string]float64)
		for _, row := range rep.Census.Rows {
			got[row.Kernel] = row.DeltasVsArm0["ds4-after"]
		}
		for k, w := range want {
			if got[k] != w {
				t.Errorf("census Δ %s = %v, want %v", k, got[k], w)
			}
		}
		if rep.Census.Rows[0].Kernel != censusAll {
			t.Errorf("first census row = %q, want the total", rep.Census.Rows[0].Kernel)
		}
	})
}

func TestDeltaDigest(t *testing.T) {
	dir := t.TempDir()
	fx := ds4Fixture{prefill: 2040, decode: 12, sparseAt: -1, sites: 2, attnUS: 25, digest: "logits:aaaa"}
	a := writeDS4Capture(t, dir, "ds4-a", fx)
	a2 := writeDS4Capture(t, dir, "ds4-a2", fx)
	fx.digest = "logits:bbbb"
	b := writeDS4Capture(t, dir, "ds4-b", fx)
	fx.digest = ""
	none := writeDS4Capture(t, dir, "ds4-none", fx)

	tests := []struct {
		name    string
		args    []string
		verdict string // "" means no computation block
		tag     bool   // text marks the Δ column
		trusted bool
	}{
		{"same", []string{a, a2}, computationSame, false, true},
		{"different", []string{a, b}, computationDifferent, true, true},
		{"unknown", []string{a, none}, computationUnknown, false, true},
		{"flag_supplies_digest", []string{"-digest", "ds4-none=logits:bbbb", a, none}, computationDifferent, true, true},
		{"no_digests", []string{none, none}, "", false, true},
		// Repeats of one arm that ran different computations are not
		// repeats: the comparison is untrusted.
		{"repeats_disagree", []string{a + "," + b, a2}, computationUnknown, false, false},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			rep, _ := runDeltaJSON(t, tt.args...)
			if rep.Trusted != tt.trusted {
				t.Fatalf("trusted = %v, want %v (failures %v)", rep.Trusted, tt.trusted, rep.Validity.Failures)
			}
			switch {
			case tt.verdict == "" && len(rep.Computation) != 0:
				t.Fatalf("computation = %+v, want none", rep.Computation)
			case tt.verdict != "" && (len(rep.Computation) != 1 || rep.Computation[0].Verdict != tt.verdict):
				t.Fatalf("computation = %+v, want verdict %q", rep.Computation, tt.verdict)
			}
			var out, stderr bytes.Buffer
			_ = runDeltaCommand(append([]string{"-allow-untrusted"}, tt.args...), &out, &stderr)
			text := out.String()
			if got := strings.Contains(text, "[different computation]"); got != tt.tag {
				t.Errorf("Δ column tagged = %v, want %v:\n%s", got, tt.tag, text)
			}
			if tt.tag && !strings.Contains(text, "not a speedup") {
				t.Errorf("text does not say the delta is not a speedup:\n%s", text)
			}
		})
	}
}

func TestDeltaPositionAxis(t *testing.T) {
	dir := t.TempDir()
	// New semantics: the indexer path from position 2051. Old: from 4099,
	// outside this window.
	after := writeDS4Capture(t, dir, "ds4-new", ds4Fixture{prefill: 2040, decode: 40, sparseAt: 2051, sites: 2, attnUS: 25})
	before := writeDS4Capture(t, dir, "ds4-old", ds4Fixture{prefill: 2040, decode: 40, sparseAt: 4099, sites: 2, attnUS: 25})

	t.Run("off_without_flag", func(t *testing.T) {
		rep, _ := runDeltaJSON(t, after, before)
		if rep.Positions != nil {
			t.Fatalf("positions without -position-start: %+v", rep.Positions)
		}
	})

	rep, err := runDeltaJSON(t, "-position-start", "0", after, before)
	if err != nil {
		t.Fatalf("delta: %v (failures %v)", err, rep.Validity.Failures)
	}
	p := rep.Positions
	if p == nil {
		t.Fatal("no positions with -position-start")
	}
	newAxis, oldAxis := p.Arms["ds4-new"], p.Arms["ds4-old"]
	if newAxis == nil || oldAxis == nil || newAxis.Error != "" || oldAxis.Error != "" {
		t.Fatalf("axes: new %+v old %+v", newAxis, oldAxis)
	}
	if got := newAxis.Steps[1].Position; got != 2040 {
		t.Errorf("first decode position = %d, want 2040", got)
	}

	t.Run("boundaries", func(t *testing.T) {
		got := make(map[string]DeltaPositionBoundary)
		for _, b := range newAxis.Boundaries {
			got[b.Kernel] = b
		}
		for kernel, kind := range map[string]string{
			"indexer_score_one_direct_kernel": "appears",
			"indexer_topk_1024_kernel":        "appears",
			"attention_indexed_mixed_kernel":  "appears",
			"attention_decode_mixed_kernel":   "disappears",
		} {
			b, ok := got[kernel]
			if !ok || b.Position != 2051 || b.Kind != kind {
				t.Errorf("boundary of %s = %+v, want %s at 2051", kernel, b, kind)
			}
		}
		if b, ok := got["compressor_update_pool_kernel"]; ok {
			t.Errorf("a kernel that runs every fourth token reported a boundary: %+v", b)
		}
		if len(oldAxis.Boundaries) != 0 {
			t.Errorf("old arm has boundaries inside a window it never crosses: %+v", oldAxis.Boundaries)
		}
	})

	t.Run("slopes", func(t *testing.T) {
		var found bool
		for _, s := range newAxis.Slopes {
			if s.Kernel == "indexer_score_one_direct_kernel" {
				found = true
				if s.NSPerPosition <= 0 {
					t.Errorf("indexer slope = %v ns/position, want positive", s.NSPerPosition)
				}
			}
		}
		if !found {
			t.Errorf("no slope for the indexer, whose cost grows with position: %+v", newAxis.Slopes)
		}
	})

	t.Run("matched_never_across_boundary", func(t *testing.T) {
		if len(p.Matched) != 2 {
			t.Fatalf("matched segments = %+v, want two: before and after 2051", p.Matched)
		}
		lo, hi := p.Matched[0], p.Matched[1]
		if lo.From != 2040 || lo.To != 2050 || hi.From != 2051 {
			t.Errorf("segments %d-%d and %d-%d, want 2040-2050 and 2051-", lo.From, lo.To, hi.From, hi.To)
		}
		if lo.DeltaBusyMS != 0 {
			t.Errorf("identical work before the boundary differs by %v ms", lo.DeltaBusyMS)
		}
		if hi.DeltaBusyMS == 0 {
			t.Errorf("different work after the boundary shows no difference")
		}
	})

	t.Run("token_kernel_missing", func(t *testing.T) {
		rep, _ := runDeltaJSON(t, "-allow-untrusted", "-position-start", "0", "-token-kernel", "^absent$", after, before)
		if ax := rep.Positions.Arms["ds4-new"]; ax == nil || ax.Error == "" {
			t.Errorf("positions assigned without a token count: %+v", ax)
		}
	})
}

// TestAdviseDS4Chain checks that advise names the HC pre chain on a ds4
// capture before 43a91aa, and not after it.
func TestAdviseDS4Chain(t *testing.T) {
	dir := t.TempDir()
	base := ds4Fixture{prefill: 2040, decode: 8, sparseAt: -1, sites: 43, attnUS: 25}
	before := writeDS4Capture(t, dir, "ds4-before", base)
	base.hcFused = true
	after := writeDS4Capture(t, dir, "ds4-after", base)
	for _, tt := range []struct {
		path string
		want bool
	}{{before, true}, {after, false}} {
		cap, err := readCapturePathLimits(tt.path, cudacapture.Limits{})
		if err != nil {
			t.Fatal(err)
		}
		rep, err := advise.Analyze(cap)
		if err != nil {
			t.Fatal(err)
		}
		var got bool
		for _, item := range rep.Items {
			if strings.HasPrefix(item.Finding, "Repeated chain of 4 short kernels") &&
				item.Location.Kernel == "rms_norm_plain_kernel -> f32_to_f16_kernel -> void internal::gemvx::kernel<int, int>(int) -> hc_split_weighted_sum_norm_fused_kernel" {
				got = true
			}
		}
		if got != tt.want {
			t.Errorf("%s: HC pre chain finding = %v, want %v", filepath.Base(tt.path), got, tt.want)
		}
	}
}
