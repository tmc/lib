package main

import (
	"bytes"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/internal/cudainject/wire"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/advise"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/timeline"
)

var rawMangledRe = regexp.MustCompile(`\b_Z[0-9A-Za-z_$.]+`)

func TestDemangleKernelName(t *testing.T) {
	cases := []struct {
		in      string
		wantSub string
	}{
		{
			in:      "_ZN7cutlass7Kernel2I32cutlass_80_tensorop_bf16_gemm_64EEvNT_6ParamsE",
			wantSub: "cutlass::Kernel2",
		},
		{
			in:      "_ZN10flashinfer30BatchDecodeWithPagedKVCacheRunILi128EEEvPv",
			wantSub: "flashinfer::BatchDecodeWithPagedKVCacheRun",
		},
		{
			in:      "_ZN7deep_ep12internode_ll8dispatchILi128EEEvPv",
			wantSub: "deep_ep::internode_ll::dispatch",
		},
		{
			in:      "_ZN2at6native29vectorized_elementwise_kernelILi4E10SiluKernelEEviT0_",
			wantSub: "at::native::vectorized_elementwise_kernel",
		},
		{
			in:      "_ZN10sgl_kernel18fused_add_rms_normIfEEvPT_S2_i",
			wantSub: "sgl_kernel::fused_add_rms_norm",
		},
		{
			in:      "_Z17apply_rotary_embIfEvPT_i",
			wantSub: "apply_rotary_emb",
		},
		{
			in:      "ncclDevKernel_AllReduce_SUM_f16_RING_LL",
			wantSub: "ncclDevKernel_AllReduce_SUM_f16_RING_LL",
		},
		{
			// Truncated/unusual mangled symbol that standard demangler may reject:
			// fallback must still strip _Z mangling cleanly.
			in:      "_ZN7cutlass4gemm6device14GemmUniversal",
			wantSub: "cutlass::gemm::device::GemmUniversal",
		},
	}
	for _, tc := range cases {
		got := demangleKernelName(tc.in)
		if !strings.Contains(got, tc.wantSub) {
			t.Errorf("demangleKernelName(%q) = %q, want substring %q", tc.in, got, tc.wantSub)
		}
		if rawMangledRe.MatchString(got) {
			t.Errorf("demangleKernelName(%q) leaked raw mangled symbol: %q", tc.in, got)
		}
	}

	prose := "Hot kernel _ZN7cutlass7Kernel2I32cutlass_80_tensorop_bf16_gemm_64EEvNT_6ParamsE ran 10 times."
	gotProse := demangleText(prose)
	if rawMangledRe.MatchString(gotProse) {
		t.Fatalf("demangleText leaked raw mangled symbol: %q", gotProse)
	}
	if !strings.Contains(gotProse, "cutlass::Kernel2") {
		t.Fatalf("demangleText missing demangled name: %q", gotProse)
	}
}

func TestClassifyKernelFamilyCorpus(t *testing.T) {
	cases := []struct {
		subtype string
		name    string
		want    string
	}{
		// attention (8)
		{"kernel", "_ZN10flashinfer30BatchDecodeWithPagedKVCacheRunILi128EEEvPv", "attention"},
		{"kernel", "flashinfer::BatchPrefillWithPagedKVCacheKernel<bf16>", "attention"},
		{"kernel", "flash_attn_varlen_fwd_bf16_sm90", "attention"},
		{"kernel", "fmha_cutlassF_bf16_aligned_64x128_rf_sm90", "attention"},
		{"kernel", "fa3_fwd_kernel_fp8_sm90", "attention"},
		{"kernel", "sdpa_flash_forward_kernel", "attention"},
		{"kernel", "paged_attention_v2_kernel_bf16", "attention"},
		{"kernel", "mla_decode_attention_kernel_sm100", "attention"},
		{"kernel", "chunked_prefill_cascade_tree_attn", "attention"},

		// gemm (9)
		{"kernel", "_ZN7cutlass7Kernel2I32cutlass_80_tensorop_bf16_gemm_64EEvNT_6ParamsE", "gemm"},
		{"kernel", "nvjet_tst_128x128_64x4_2x1_v_bz_TNT", "gemm"},
		{"kernel", "sm90_xmma_gemm_bf16bf16_bf16f32_f32_tn_n_tilesize128x128x64", "gemm"},
		{"kernel", "sm120_xmma_gemm_fp8_e4m3_tcgen05_128x256", "gemm"},
		{"kernel", "cublasLt_grouped_gemm_bf16_kernel", "gemm"},
		{"kernel", "marlin_gemm_int4_bf16_kernel", "gemm"},
		{"kernel", "deep_gemm_fp8_grouped_wgmma_kernel", "gemm"},
		{"kernel", "nvfp4_gemm_kernel_sm100", "gemm"},
		{"kernel", "ampere_hgemm_128x64_nn_splitk", "gemm"},
		{"kernel", "sgemm_batched_bmm_linear_kernel", "gemm"},

		// comm (8)
		{"kernel", "ncclDevKernel_AllReduce_SUM_f16_RING_LL", "comm"},
		{"kernel", "_ZN7deep_ep12internode_ll8dispatchILi128EEEvPv", "comm"},
		{"kernel", "_ZN7deep_ep12internode_ll7combineILi128EEEvPv", "comm"},
		{"kernel", "nvshmem_alltoall_kernel_bf16", "comm"},
		{"kernel", "sgl_kernel::custom_all_reduce_2shot_multimem", "comm"},
		{"kernel", "nvls_allgather_sm100_kernel", "comm"},
		{"kernel", "low_latency_dispatch_ep_kernel", "comm"},
		{"kernel", "reduce_scatter_bf16_ring_kernel", "comm"},
		{"memcpy", "peer copy DtoD", "comm"},

		// norm (5)
		{"kernel", "_ZN10sgl_kernel18fused_add_rms_normIfEEvPT_S2_i", "norm"},
		{"kernel", "rmsnorm_bf16_kernel", "norm"},
		{"kernel", "layer_norm_fwd_kernel_fp16", "norm"},
		{"kernel", "qk_norm_rmsnorm_kernel", "norm"},
		{"kernel", "group_norm_fwd_cuda", "norm"},

		// moe (6)
		{"kernel", "moe_align_block_size_kernel", "moe"},
		{"kernel", "fused_moe_kernel_bf16", "moe"},
		{"kernel", "topk_gating_router_kernel", "moe"},
		{"kernel", "moe_permute_tokens_kernel", "moe"},
		{"kernel", "moe_unpermute_scatter_add_kernel", "moe"},
		{"kernel", "finalize_moe_routing_sort_tokens_kernel", "moe"},

		// rope (4)
		{"kernel", "_Z17apply_rotary_embIfEvPT_i", "rope"},
		{"kernel", "apply_rotary_pos_emb_kernel", "rope"},
		{"kernel", "rope_neox_bf16_kernel", "rope"},
		{"kernel", "vocab_parallel_embedding_kernel", "rope"},

		// kv_cache (4)
		{"kernel", "reshape_and_cache_flash_kernel", "kv_cache"},
		{"kernel", "copy_blocks_kv_cache_kernel", "kv_cache"},
		{"kernel", "swap_blocks_paged_kv_kernel", "kv_cache"},
		{"kernel", "store_kv_cache_append_kernel", "kv_cache"},

		// activation (5)
		{"kernel", "silu_and_mul_kernel_bf16", "activation"},
		{"kernel", "swiglu_act_and_mul_kernel", "activation"},
		{"kernel", "gelu_tanh_fwd_kernel", "activation"},
		{"kernel", "top_k_top_p_sampling_from_probs_kernel", "activation"},
		{"kernel", "softmax_argmax_logit_kernel", "activation"},

		// quant (4)
		{"kernel", "per_token_quant_fp8_kernel", "quant"},
		{"kernel", "dynamic_quant_nvfp4_scale_cast_kernel", "quant"},
		{"kernel", "dequant_int4_to_bf16_kernel", "quant"},
		{"kernel", "per_tensor_quant_int8_kernel", "quant"},

		// memory (6)
		{"memcpy", "Memcpy DtoD", "memory"},
		{"memset", "Memset", "memory"},
		{"kernel", "_ZN2at6native29vectorized_elementwise_kernelILi4E10CopyKernelEEviT0_", "memory"},
		{"kernel", "_ZN2at6native26unrolled_elementwise_kernelILi4E10FillKernelEEviT0_", "memory"},
		{"kernel", "index_select_gather_transpose_kernel", "memory"},
		{"kernel", "cat_kernel_contiguous_reduce_kernel", "memory"},

		// cuda_graph (2)
		{"graph_trace", "", "cuda_graph"},
		{"graph_trace", "cuda_graph_42", "cuda_graph"},
	}

	if len(cases) < 40 {
		t.Fatalf("corpus too small: %d, want >= 40", len(cases))
	}
	otherCount := 0
	for _, tc := range cases {
		got := classifyKernelFamily(tc.subtype, tc.name)
		if got == "other" {
			otherCount++
		}
		if got != tc.want {
			t.Errorf("classifyKernelFamily(%q, %q) = %q, want %q", tc.subtype, tc.name, got, tc.want)
		}
	}
	otherPct := float64(otherCount) * 100 / float64(len(cases))
	if otherPct >= 10.0 {
		t.Fatalf("other share = %.1f%% (%d/%d), want < 10%%", otherPct, otherCount, len(cases))
	}
}

func TestOverviewHTMLDemanglingAndCoalescing(t *testing.T) {
	const base = int64(1_700_000_000_000_000_000)
	const us = int64(1_000)

	// Build > timelineMaxKernels heterogeneous kernels with mangled names so both
	// demangling and coalescing are exercised.
	mangledNames := []string{
		"_ZN7cutlass7Kernel2I32cutlass_80_tensorop_bf16_gemm_64EEvNT_6ParamsE",
		"_ZN10flashinfer30BatchDecodeWithPagedKVCacheRunILi128EEEvPv",
		"_ZN10sgl_kernel18fused_add_rms_normIfEEvPT_S2_i",
		"_ZN7deep_ep12internode_ll8dispatchILi128EEEvPv",
	}
	const n = timelineMaxKernels + 400
	acts := make([]timeline.Activity, n)
	for i := 0; i < n; i++ {
		start := base + int64(i)*10*us
		// Make GEMM longer so it dominates mixed coalesced bands.
		dur := 2 * us
		if i%len(mangledNames) == 0 {
			dur = 6 * us
		}
		acts[i] = timeline.Activity{
			Journal: "j0",
			Device:  0,
			Stream:  7,
			Subtype: "kernel",
			Name:    mangledNames[i%len(mangledNames)],
			Start:   start,
			End:     start + dur,
		}
	}
	records := timeline.Records{Activities: acts}
	report := cudaprof.AnalyzeOverview(records, "driver", nil)
	tl := buildOverviewTimeline(records, report, nil)

	otherBands := 0
	totalBands := 0
	for _, st := range tl.Streams {
		for _, k := range st.Kernels {
			totalBands++
			if k.Family == "other" {
				otherBands++
			}
			if rawMangledRe.MatchString(k.Name) {
				t.Fatalf("overview timeline kernel leaked raw mangled name: %q", k.Name)
			}
		}
	}
	if totalBands == 0 {
		t.Fatal("expected non-empty rendered kernel bands")
	}
	if float64(otherBands)*100/float64(totalBands) >= 10.0 {
		t.Fatalf("coalesced other bands = %d/%d (%.1f%%), want < 10%%", otherBands, totalBands, float64(otherBands)*100/float64(totalBands))
	}

	res := overviewResult{
		Capture:      "pl20_tp0.pprof",
		Completeness: "passed",
		Overview:     report,
		Raw:          overviewRaw(records, report),
		timeline:     &tl,
	}
	var buf bytes.Buffer
	if err := writeOverviewHTML(&buf, res); err != nil {
		t.Fatal(err)
	}
	html := buf.String()
	if m := rawMangledRe.FindString(html); m != "" {
		t.Fatalf("overview HTML leaked raw mangled symbol %q", m)
	}
	if !strings.Contains(html, "cutlass::Kernel2") {
		t.Fatalf("overview HTML missing demangled symbol cutlass::Kernel2")
	}
}

// buildSyntheticDecodeCapture constructs a realistic decode capture with 2 steps
// and 2 layers per step, optional clock offset, per-kernel duration scale, and
// optional collective arrival delay for testing multi-rank skew & wait attribution.
func buildSyntheticDecodeCapture(t *testing.T, pid uint64, baseNS int64, durScale float64, commDelayNS int64) *cudaprof.Capture {
	t.Helper()
	b := newJournalBuilder()
	scale := func(ns int64) int64 {
		v := int64(float64(ns) * durScale)
		if v < 1000 {
			v = 1000
		}
		return v
	}
	const us = int64(1_000)
	const ms = int64(1_000_000)

	cur := baseNS
	corr := uint32(1)
	markerID := uint32(1)

	emitKernel := func(stream uint32, name string, dur int64) {
		b.append(wire.KindActivity, map[string]any{
			"kind":        "activity",
			"subtype":     "kernel",
			"valid":       true,
			"device_id":   0,
			"stream_id":   stream,
			"name":        name,
			"correlation": corr,
			"start":       cur,
			"end":         cur + dur,
		})
		corr++
		cur += dur + 2*us
	}

	for step := 0; step < 2; step++ {
		stepStart := cur
		stepMarker := markerID
		markerID++
		b.append(wire.KindActivity, map[string]any{
			"kind":         "activity",
			"subtype":      "marker",
			"valid":        true,
			"name":         fmt.Sprintf(`cudaprof:v1 {"phase":"decode","token":%d}`, step),
			"marker_id":    stepMarker,
			"marker_flags": timeline.MarkerStart,
			"thread_id":    1,
			"process_id":   pid,
			"start":        stepStart,
			"end":          stepStart,
		})

		for layer := 0; layer < 2; layer++ {
			layerStart := cur
			layerMarker := markerID
			markerID++
			b.append(wire.KindActivity, map[string]any{
				"kind":         "activity",
				"subtype":      "marker",
				"valid":        true,
				"name":         fmt.Sprintf("layer_%d", layer),
				"marker_id":    layerMarker,
				"marker_flags": timeline.MarkerStart,
				"thread_id":    1,
				"process_id":   pid,
				"start":        layerStart,
				"end":          layerStart,
			})

			emitKernel(7, "_ZN10sgl_kernel18fused_add_rms_normIfEEvPT_S2_i", scale(80*us))
			emitKernel(7, "_ZN7cutlass7Kernel2I32cutlass_80_tensorop_bf16_gemm_64EEvNT_6ParamsE", scale(420*us))
			emitKernel(7, "_Z17apply_rotary_embIfEvPT_i", scale(60*us))
			emitKernel(7, "reshape_and_cache_flash_kernel", scale(50*us))
			emitKernel(7, "_ZN10flashinfer30BatchDecodeWithPagedKVCacheRunILi128EEEvPv", scale(350*us))

			// Collective: earlier rank starts earlier and waits for delayed rank; both end together.
			commStart := cur + commDelayNS
			commEnd := cur + commDelayNS + scale(300*us)
			if commDelayNS == 0 {
				// Earlier rank enters at cur and finishes at the same aligned end as delayed rank
				// when testing skew (handled by caller setting commDelayNS on straggler vs early).
			}
			b.append(wire.KindActivity, map[string]any{
				"kind":        "activity",
				"subtype":     "kernel",
				"valid":       true,
				"device_id":   0,
				"stream_id":   8,
				"name":        "ncclDevKernel_AllReduce_SUM_f16_RING_LL",
				"correlation": corr,
				"start":       commStart,
				"end":         commEnd,
			})
			corr++
			cur = commEnd + 2*us

			emitKernel(7, "moe_align_block_size_kernel", scale(70*us))
			emitKernel(7, "silu_and_mul_kernel_bf16", scale(60*us))

			b.append(wire.KindActivity, map[string]any{
				"kind":         "activity",
				"subtype":      "marker",
				"valid":        true,
				"name":         "",
				"marker_id":    layerMarker,
				"marker_flags": timeline.MarkerEnd,
				"thread_id":    1,
				"process_id":   pid,
				"start":        cur,
				"end":          cur,
			})
		}

		emitKernel(7, "top_k_top_p_sampling_from_probs_kernel", scale(90*us))

		b.append(wire.KindActivity, map[string]any{
			"kind":         "activity",
			"subtype":      "marker",
			"valid":        true,
			"name":         "",
			"marker_id":    stepMarker,
			"marker_flags": timeline.MarkerEnd,
			"thread_id":    1,
			"process_id":   pid,
			"start":        cur,
			"end":          cur,
		})
		// Inter-step idle gap.
		cur += 200 * us
	}
	_ = ms

	status := completeStatus()
	return testCapture(map[string][]byte{
		"capture.journal": b.finalize(),
	}, status)
}

func TestShareReportSingleSlice(t *testing.T) {
	const epochBase = int64(1_730_000_000_000_000_000) // 19-digit ns timestamp
	cap := buildSyntheticDecodeCapture(t, 1001, epochBase, 1.0, 0)

	rep, err := buildShareReport(shareReportInput{
		Ranks: []shareRankInput{{Name: "pl20_tp0_c32", Capture: cap}},
		Align: "clock",
	})
	if err != nil {
		t.Fatalf("buildShareReport: %v", err)
	}
	if rep.StepTimeNanos <= 0 {
		t.Fatalf("StepTimeNanos = %d, want > 0", rep.StepTimeNanos)
	}
	if rep.BusyPct <= 0 || rep.BusyPct > 100 {
		t.Fatalf("BusyPct = %.2f, want (0, 100]", rep.BusyPct)
	}
	if len(rep.TopFamilies) < 3 {
		t.Fatalf("TopFamilies = %d, want >= 3", len(rep.TopFamilies))
	}
	if len(rep.Timeline.Layers) < 2 {
		t.Fatalf("Timeline.Layers = %d, want >= 2", len(rep.Timeline.Layers))
	}
	if rep.GraphLevelNote != "" {
		t.Errorf("GraphLevelNote = %q, want empty for non-graph capture", rep.GraphLevelNote)
	}
	if strings.Contains(rep.Headline, "node-level capture") {
		t.Errorf("Headline = %q, must not mention node-level capture for non-graph capture", rep.Headline)
	}

	var buf bytes.Buffer
	if err := writeShareReportHTML(&buf, rep); err != nil {
		t.Fatalf("writeShareReportHTML: %v", err)
	}
	html := buf.String()

	// Zero raw mangled symbols anywhere in the HTML.
	if m := rawMangledRe.FindString(html); m != "" {
		t.Fatalf("share report HTML leaked raw mangled symbol %q", m)
	}

	// Verify exact 6-section order.
	sections := []string{
		`id="section-headline"`,
		`id="section-step-timeline"`,
		`id="section-families"`,
		`id="section-advise"`,
		`id="section-perfetto"`,
		`<details class="evidence-details"`,
	}
	lastIdx := -1
	for _, marker := range sections {
		idx := strings.Index(html, marker)
		if idx < 0 {
			t.Fatalf("share report HTML missing section %q", marker)
		}
		if idx <= lastIdx {
			t.Fatalf("section %q appeared out of order (idx=%d <= prev=%d)", marker, idx, lastIdx)
		}
		lastIdx = idx
	}

	// Headline and timeline must not contain raw 16+ digit ns timestamps or raw journal filenames.
	evidenceStart := strings.Index(html, `<details class="evidence-details"`)
	mainBody := html[:evidenceStart]
	rawEpochRe := regexp.MustCompile(`\b\d{15,}\b`)
	if m := rawEpochRe.FindString(mainBody); m != "" {
		t.Fatalf("main body leaked raw epoch timestamp %q", m)
	}
	if strings.Contains(mainBody, ".journal") {
		t.Fatalf("main body leaked raw journal filename")
	}

	// Check key content in main body.
	for _, want := range []string{
		"pl20_tp0_c32",
		"Step time",
		"GPU busy",
		"<svg",
		"L0",
		"L1",
		"gemm",
		"attention",
		"comm",
		"https://ui.perfetto.dev",
		"Evidence &amp; caveats",
	} {
		if !strings.Contains(html, want) {
			t.Errorf("share report HTML missing %q", want)
		}
	}
}

func TestShareReportMultiRankAndWaitAttribution(t *testing.T) {
	const epochBase = int64(1_730_000_000_000_000_000)
	const us = int64(1_000)

	// Build rank0 (early) and rank1 (delayed by 400us before collectives, so rank0 waits on rank1).
	// Make collectives end at the same aligned time so collective alignment aligns cleanly.
	makeRank := func(pid uint64, clockShift, preCommDelay, commDur int64) *cudaprof.Capture {
		b := newJournalBuilder()
		cur := epochBase + clockShift
		corr := uint32(1)
		addK := func(stream uint32, name string, start, end int64) {
			b.append(wire.KindActivity, map[string]any{
				"kind": "activity", "subtype": "kernel", "valid": true,
				"device_id": 0, "stream_id": stream, "name": name,
				"correlation": corr, "start": start, "end": end,
			})
			corr++
		}
		// 2 layers in 1 decode step.
		for layer := 0; layer < 2; layer++ {
			addK(7, "_ZN10sgl_kernel18fused_add_rms_normIfEEvPT_S2_i", cur, cur+60*us)
			cur += 62 * us
			addK(7, "_ZN7cutlass7Kernel2I32cutlass_80_tensorop_bf16_gemm_64EEvNT_6ParamsE", cur, cur+300*us+preCommDelay)
			cur += 302*us + preCommDelay
			addK(8, "ncclDevKernel_AllReduce_SUM_f16_RING_LL", cur, cur+commDur)
			cur += commDur + 5*us
			addK(7, "_ZN10flashinfer30BatchDecodeWithPagedKVCacheRunILi128EEEvPv", cur, cur+250*us)
			cur += 252 * us
		}
		return testCapture(map[string][]byte{
			"capture.journal": b.finalize(),
		}, completeStatus())
	}

	// rank0 finishes GEMM at +362us and enters AllReduce for 600us (ends at +962us).
	// rank1 finishes GEMM at +762us (+400us late) and enters AllReduce for 200us (ends at +962us).
	// rank1 also has a +500ms clock offset to test collective alignment.
	cap0 := makeRank(2000, 0, 0, 600*us)
	cap1 := makeRank(2001, 500_000*us, 400*us, 200*us)

	rep, err := buildShareReport(shareReportInput{
		Ranks: []shareRankInput{
			{Name: "rank0", Capture: cap0},
			{Name: "rank1", Capture: cap1},
		},
		Align: "collective",
	})
	if err != nil {
		t.Fatalf("buildShareReport multi-rank: %v", err)
	}
	if len(rep.Timeline.Ranks) != 2 {
		t.Fatalf("Timeline.Ranks = %d, want 2", len(rep.Timeline.Ranks))
	}
	if rep.MultiRank == nil || rep.MultiRank.Collectives == 0 {
		t.Fatalf("expected multi-rank collective analysis, got %+v", rep.MultiRank)
	}
	if rep.MultiRank.Straggler != "rank1" {
		t.Fatalf("Straggler = %q, want rank1", rep.MultiRank.Straggler)
	}
	if rep.MultiRank.MaxSkewNanos < 300*us {
		t.Fatalf("MaxSkewNanos = %d, want >= 300us", rep.MultiRank.MaxSkewNanos)
	}
	// Verify wait segments were attributed on rank0.
	waitSegs := 0
	for _, r := range rep.Timeline.Ranks {
		waitSegs += len(r.Waits)
	}
	if waitSegs == 0 {
		t.Fatal("expected attributed wait segments in multi-rank timeline")
	}

	var buf bytes.Buffer
	if err := writeShareReportHTML(&buf, rep); err != nil {
		t.Fatalf("writeShareReportHTML: %v", err)
	}
	html := buf.String()
	for _, want := range []string{"rank0", "rank1", "straggler", "Wait", "comm"} {
		if !strings.Contains(html, want) {
			t.Errorf("multi-rank HTML missing %q", want)
		}
	}
	if m := rawMangledRe.FindString(html); m != "" {
		t.Fatalf("multi-rank HTML leaked raw mangled symbol %q", m)
	}
}

func TestShareReportBaselineComparison(t *testing.T) {
	const epochBase = int64(1_730_000_000_000_000_000)
	baseCap := buildSyntheticDecodeCapture(t, 3000, epochBase, 1.4, 0)
	candCap := buildSyntheticDecodeCapture(t, 3001, epochBase, 1.0, 0)

	rep, err := buildShareReport(shareReportInput{
		Ranks: []shareRankInput{{Name: "candidate", Capture: candCap}},
		Base:  &shareRankInput{Name: "baseline", Capture: baseCap},
		Align: "clock",
	})
	if err != nil {
		t.Fatalf("buildShareReport with base: %v", err)
	}
	if !rep.HasBase {
		t.Fatal("expected HasBase=true")
	}
	if rep.StepTimeDeltaNanos >= 0 {
		t.Fatalf("expected negative StepTimeDeltaNanos (candidate faster than base), got %d", rep.StepTimeDeltaNanos)
	}

	var buf bytes.Buffer
	if err := writeShareReportHTML(&buf, rep); err != nil {
		t.Fatalf("writeShareReportHTML: %v", err)
	}
	html := buf.String()
	for _, want := range []string{"vs baseline", "Delta", "%"} {
		if !strings.Contains(html, want) {
			t.Errorf("baseline HTML missing %q", want)
		}
	}
}

func TestShareReportCLI(t *testing.T) {
	dir := t.TempDir()
	const epochBase = int64(1_730_000_000_000_000_000)

	basePath := filepath.Join(dir, "base.pprof")
	r0Path := filepath.Join(dir, "rank0.pprof")
	r1Path := filepath.Join(dir, "rank1.pprof")
	outHTML := filepath.Join(dir, "share.html")

	writeTestCaptureFile(t, basePath, buildSyntheticDecodeCapture(t, 4000, epochBase, 1.25, 0))
	writeTestCaptureFile(t, r0Path, buildSyntheticDecodeCapture(t, 4001, epochBase, 1.0, 0))
	writeTestCaptureFile(t, r1Path, buildSyntheticDecodeCapture(t, 4002, epochBase, 1.0, 150_000))

	var stdout, stderr bytes.Buffer
	err := runReportCommand([]string{
		"-share",
		"-base", basePath,
		"-align", "clock",
		"-perfetto", "https://ui.perfetto.dev/#!/?url=https://example.invalid/trace.pftrace",
		"-out", outHTML,
		r0Path, r1Path,
	}, &stdout, &stderr)
	if err != nil {
		t.Fatalf("runReportCommand failed: %v (stderr=%s)", err, stderr.String())
	}

	data, err := os.ReadFile(outHTML)
	if err != nil {
		t.Fatalf("read output HTML: %v", err)
	}
	html := string(data)
	for _, want := range []string{
		"<!doctype html>",
		"rank0",
		"rank1",
		"vs base",
		"https://ui.perfetto.dev/#!/?url=https://example.invalid/trace.pftrace",
		`<details class="evidence-details"`,
	} {
		if !strings.Contains(html, want) {
			t.Errorf("CLI HTML missing %q", want)
		}
	}
	if m := rawMangledRe.FindString(html); m != "" {
		t.Fatalf("CLI HTML leaked raw mangled symbol %q", m)
	}

	// Verify lookupCommand dispatches "report".
	if _, ok := lookupCommand("report"); !ok {
		t.Fatal(`lookupCommand("report") returned false`)
	}
}

func TestClassifyKernelFamilyFlashInferTRTLLMEP(t *testing.T) {
	tests := []struct {
		name string
		want string
	}{
		{
			name: "_ZN12tensorrt_llm7kernels7moe_a2a19moeA2ACombineKernelILNS1_22MoeA2ACombineQuantModeE1ELi128EEEvPv",
			want: "comm",
		},
		{
			name: "tensorrt_llm::kernels::moe_a2a::moeA2ACombineKernel<tensorrt_llm::kernels::moe_a2a::MoeA2ACombineQuantMode::FP8>",
			want: "comm",
		},
		{
			name: "moeA2ACombineKernel<MoeA2ACombineQuantMode::NONE>",
			want: "comm",
		},
		{
			name: "_ZN12tensorrt_llm7kernels7moe_a2a20moeA2ADispatchKernelILi128EEEvPv",
			want: "comm",
		},
		{
			name: "_ZN12tensorrt_llm7kernels7moe_a2a29moeA2ASanitizeExpertIdsKernelEv",
			want: "comm",
		},
		{
			name: "_ZN12tensorrt_llm7kernels7moe_a2a27moeA2APrepareDispatchKernelEv",
			want: "moe",
		},
		{
			name: "_ZN12tensorrt_llm7kernels7moe_a2a26moeA2APrepareCombineKernelEv",
			want: "moe",
		},
	}
	for _, tc := range tests {
		if got := classifyKernelFamily("kernel", tc.name); got != tc.want {
			t.Errorf("classifyKernelFamily(%q) = %q, want %q", tc.name, got, tc.want)
		}
	}
}

func TestShareReportGraphTraceOnlySlice(t *testing.T) {
	b := newJournalBuilder()
	const ms = int64(1_000_000)
	// 5 CUDA graph replay envelopes of 8 ms each across a 50 ms span (80% busy),
	// with no node-level kernel records (--graph-trace=graph).
	for i := int64(0); i < 5; i++ {
		st := (10 + i*10) * ms
		b.append(wire.KindActivity, map[string]any{
			"kind":        "activity",
			"subtype":     "graph_trace",
			"name":        "",
			"valid":       true,
			"device":      0,
			"context":     1,
			"stream":      7,
			"correlation": uint32(100 + i),
			"graph_id":    42,
			"start":       st,
			"end":         st + 8*ms,
		})
	}
	status := completeStatus()
	status["capability"] = map[string]any{"graph_traces": true, "graph_trace_mode": "graph"}
	cap := testCapture(map[string][]byte{
		"capture.journal": b.finalize(),
	}, status)

	advRep, err := advise.Analyze(cap)
	if err != nil {
		t.Fatalf("advise.Analyze(graph_trace-only): %v", err)
	}
	if advRep.SpanNanos <= 0 {
		t.Errorf("advise SpanNanos = %d, want > 0", advRep.SpanNanos)
	}

	rep, err := buildShareReport(shareReportInput{
		Ranks: []shareRankInput{{Name: "gb300-graph", Capture: cap}},
	})
	if err != nil {
		t.Fatalf("buildShareReport(graph_trace-only): %v", err)
	}
	if rep.BusyPct <= 50.0 {
		t.Errorf("share report BusyPct = %.2f%%, want > 50%%", rep.BusyPct)
	}
	if rep.StepTimeNanos <= 0 {
		t.Errorf("share report StepTimeNanos = %d, want > 0", rep.StepTimeNanos)
	}
	if rep.StepCount != 5 {
		t.Errorf("share report StepCount = %d, want 5", rep.StepCount)
	}
	if rep.Timeline.StepDurationNs <= 0 || len(rep.Timeline.Ranks) == 0 || len(rep.Timeline.Ranks[0].Bars) == 0 {
		t.Errorf("share report timeline missing graph_trace bars: dur=%d ranks=%d", rep.Timeline.StepDurationNs, len(rep.Timeline.Ranks))
	}
	if strings.Contains(rep.Headline, "led by other") {
		t.Errorf("Headline = %q, must not say led by other", rep.Headline)
	}
	if !strings.Contains(rep.Headline, "led by CUDA graph (100.0%)") {
		t.Errorf("Headline = %q, want CUDA graph (100.0%%)", rep.Headline)
	}
	if !strings.Contains(rep.Headline, "node-level capture") || !strings.Contains(rep.Headline, "--graph-trace=node") {
		t.Errorf("Headline = %q, want note that per-kernel families need a node-level capture (--graph-trace=node)", rep.Headline)
	}
}

func TestShareReportNearZeroBaselineDelta(t *testing.T) {
	const ms = int64(1_000_000)
	targetCap := buildSyntheticDecodeCapture(t, 1001, 100*ms, 1.0, 0)

	// Baseline 1: near-zero step time (1 us single kernel) must produce "n/a"
	// instead of an absurd percentage like +146,893%.
	nearZeroBuilder := newJournalBuilder()
	nearZeroBuilder.append(wire.KindActivity, map[string]any{
		"kind":        "activity",
		"subtype":     "kernel",
		"valid":       true,
		"device_id":   0,
		"stream_id":   7,
		"name":        "tiny_kernel",
		"correlation": uint32(1),
		"start":       int64(10_000),
		"end":         int64(11_000), // 1 us (< 0.01 ms guard)
	})
	nearZeroBase := testCapture(map[string][]byte{
		"capture.journal": nearZeroBuilder.finalize(),
	}, completeStatus())

	// Baseline 2: zero-duration activity (0 ns step time) must also produce "n/a".
	zeroBuilder := newJournalBuilder()
	zeroBuilder.append(wire.KindActivity, map[string]any{
		"kind":        "activity",
		"subtype":     "kernel",
		"name":        "zero_dur_kernel",
		"valid":       true,
		"device":      0,
		"context":     1,
		"stream":      7,
		"correlation": uint32(1),
		"start":       int64(10_000),
		"end":         int64(10_000),
	})
	emptyBase := testCapture(map[string][]byte{
		"capture.journal": zeroBuilder.finalize(),
	}, completeStatus())

	for _, tc := range []struct {
		name string
		base *cudaprof.Capture
	}{
		{name: "near_zero_1us", base: nearZeroBase},
		{name: "empty_0ns", base: emptyBase},
	} {
		t.Run(tc.name, func(t *testing.T) {
			rep, err := buildShareReport(shareReportInput{
				Ranks: []shareRankInput{{Name: "target", Capture: targetCap}},
				Base:  &shareRankInput{Name: "base", Capture: tc.base},
			})
			if err != nil {
				t.Fatalf("buildShareReport: %v", err)
			}
			if rep.StepTimeDeltaText != "n/a" {
				t.Errorf("StepTimeDeltaText = %q, want %q", rep.StepTimeDeltaText, "n/a")
			}
			if !strings.Contains(rep.Headline, "(n/a vs base)") {
				t.Errorf("Headline = %q, want substring %q", rep.Headline, "(n/a vs base)")
			}
		})
	}
}

func TestShareReportBaselineGraphTraceOnlySlices(t *testing.T) {
	const us = int64(1_000)
	const ms = int64(1_000_000)

	makeGraphTraceCapture := func(stepDurNs int64, withStraySampling bool) *cudaprof.Capture {
		b := newJournalBuilder()
		for i := int64(0); i < 5; i++ {
			st := 10*ms + i*3*ms
			b.append(wire.KindActivity, map[string]any{
				"kind":        "activity",
				"subtype":     "graph_trace",
				"name":        "",
				"valid":       true,
				"device":      0,
				"context":     1,
				"stream":      7,
				"correlation": uint32(100 + i),
				"graph_id":    42,
				"start":       st,
				"end":         st + stepDurNs,
			})
			if withStraySampling {
				// Simulate two eager sampling kernels 2 us apart outside the graph;
				// graph_trace envelopes must still govern step duration.
				for j := int64(0); j < 2; j++ {
					ks := st + stepDurNs + 5*us + j*2*us
					b.append(wire.KindActivity, map[string]any{
						"kind":        "activity",
						"subtype":     "kernel",
						"name":        "top_k_top_p_sampling_from_probs_kernel",
						"valid":       true,
						"device":      0,
						"context":     1,
						"stream":      7,
						"correlation": uint32(200 + i*2 + j),
						"start":       ks,
						"end":         ks + us,
					})
				}
			}
		}
		status := completeStatus()
		status["capability"] = map[string]any{"graph_traces": true, "graph_trace_mode": "graph"}
		return testCapture(map[string][]byte{
			"capture.journal": b.finalize(),
		}, status)
	}

	for _, tc := range []struct {
		name              string
		withStraySampling bool
	}{
		{name: "graph_trace_only", withStraySampling: false},
		{name: "graph_trace_with_eager_sampling", withStraySampling: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			baseCap := makeGraphTraceCapture(2_600*us, tc.withStraySampling)   // 2.60 ms/step
			targetCap := makeGraphTraceCapture(2_340*us, tc.withStraySampling) // 2.34 ms/step

			rep, err := buildShareReport(shareReportInput{
				Ranks: []shareRankInput{{Name: "target", Capture: targetCap}},
				Base:  &shareRankInput{Name: "base", Capture: baseCap},
			})
			if err != nil {
				t.Fatalf("buildShareReport: %v", err)
			}
			if !rep.HasBase {
				t.Fatal("expected HasBase=true")
			}
			if rep.StepTimeNanos != 2_340*us {
				t.Errorf("StepTimeNanos = %d, want %d", rep.StepTimeNanos, 2_340*us)
			}
			if rep.StepTimeDeltaNanos != -260*us {
				t.Errorf("StepTimeDeltaNanos = %d, want %d", rep.StepTimeDeltaNanos, -260*us)
			}
			if !strings.Contains(rep.StepTimeDeltaText, "-10.0%") {
				t.Errorf("StepTimeDeltaText = %q, want substring %q", rep.StepTimeDeltaText, "-10.0%")
			}
			if strings.Contains(rep.StepTimeDeltaText, "n/a") {
				t.Errorf("StepTimeDeltaText = %q, must not be n/a", rep.StepTimeDeltaText)
			}
			if !strings.Contains(rep.Headline, "-10.0%") || strings.Contains(rep.Headline, "(n/a vs base)") {
				t.Errorf("Headline = %q, want -10.0%% delta (not n/a)", rep.Headline)
			}
			if strings.Contains(rep.Headline, "led by other") {
				t.Errorf("Headline = %q, must not say led by other", rep.Headline)
			}
			if !strings.Contains(rep.Headline, "led by CUDA graph (") {
				t.Errorf("Headline = %q, want led by CUDA graph (...%%)", rep.Headline)
			}
			if !strings.Contains(rep.Headline, "node-level capture") || !strings.Contains(rep.Headline, "--graph-trace=node") {
				t.Errorf("Headline = %q, want node-level capture note", rep.Headline)
			}

			var buf bytes.Buffer
			if err := writeShareReportHTML(&buf, rep); err != nil {
				t.Fatalf("writeShareReportHTML: %v", err)
			}
			html := buf.String()
			if !strings.Contains(html, `-10.0%`) {
				t.Errorf("rendered HTML missing -10.0%% delta")
			}
			if strings.Contains(html, `>n/a</span> vs base`) {
				t.Errorf("rendered HTML KPI card printed n/a vs base")
			}
			if strings.Contains(html, "led by other") {
				t.Errorf("rendered HTML must not say led by other")
			}
			if !strings.Contains(html, "CUDA graph") {
				t.Errorf("rendered HTML missing CUDA graph label")
			}
			if !strings.Contains(html, "per-kernel families need a node-level capture (--graph-trace=node)") {
				t.Errorf("rendered HTML missing node-level capture note")
			}
		})
	}
}

func TestShareReportGraphLevelDecodeLabel(t *testing.T) {
	const us = int64(1_000)
	const ms = int64(1_000_000)

	makeDecodeGraphCapture := func(graphDurNs int64) *cudaprof.Capture {
		b := newJournalBuilder()
		for i := int64(0); i < 4; i++ {
			st := 10*ms + i*3*ms
			b.append(wire.KindActivity, map[string]any{
				"kind":        "activity",
				"subtype":     "graph_trace",
				"name":        "decode_graph_bs32",
				"valid":       true,
				"device":      0,
				"context":     1,
				"stream":      7,
				"correlation": uint32(100 + i),
				"graph_id":    7,
				"start":       st,
				"end":         st + graphDurNs,
			})
			// Small eager sampling kernel (~2.1% of total device time).
			ks := st + graphDurNs + 5*us
			b.append(wire.KindActivity, map[string]any{
				"kind":        "activity",
				"subtype":     "kernel",
				"name":        "top_k_top_p_sampling_from_probs_kernel",
				"valid":       true,
				"device":      0,
				"context":     1,
				"stream":      7,
				"correlation": uint32(200 + i),
				"start":       ks,
				"end":         ks + 50*us,
			})
		}
		status := completeStatus()
		status["capability"] = map[string]any{"graph_traces": true, "graph_trace_mode": "graph"}
		return testCapture(map[string][]byte{
			"capture.journal": b.finalize(),
		}, status)
	}

	// Standalone decode graph capture.
	targetCap := makeDecodeGraphCapture(2_340 * us)
	rep, err := buildShareReport(shareReportInput{
		Ranks: []shareRankInput{{Name: "fast", Capture: targetCap}},
	})
	if err != nil {
		t.Fatalf("buildShareReport standalone: %v", err)
	}
	if strings.Contains(rep.Headline, "led by other") {
		t.Errorf("standalone Headline = %q, must not say led by other", rep.Headline)
	}
	if !strings.Contains(rep.Headline, "led by decode graph (97.9%)") {
		t.Errorf("standalone Headline = %q, want led by decode graph (97.9%%)", rep.Headline)
	}
	if !strings.Contains(rep.Headline, "Per-kernel families need a node-level capture (--graph-trace=node).") {
		t.Errorf("standalone Headline = %q, want node-level capture note", rep.Headline)
	}

	// Comparison (-base) with decode graph captures.
	baseCap := makeDecodeGraphCapture(2_600 * us)
	cmpRep, err := buildShareReport(shareReportInput{
		Ranks: []shareRankInput{{Name: "fast", Capture: targetCap}},
		Base:  &shareRankInput{Name: "stock", Capture: baseCap},
	})
	if err != nil {
		t.Fatalf("buildShareReport comparison: %v", err)
	}
	if strings.Contains(cmpRep.Headline, "led by other") {
		t.Errorf("comparison Headline = %q, must not say led by other", cmpRep.Headline)
	}
	if !strings.Contains(cmpRep.Headline, "led by decode graph (97.9%)") {
		t.Errorf("comparison Headline = %q, want led by decode graph (97.9%%)", cmpRep.Headline)
	}
	if !strings.Contains(cmpRep.Headline, "-10.0%") {
		t.Errorf("comparison Headline = %q, want -10.0%% delta", cmpRep.Headline)
	}
	if !strings.Contains(cmpRep.Headline, "Per-kernel families need a node-level capture (--graph-trace=node).") {
		t.Errorf("comparison Headline = %q, want node-level capture note", cmpRep.Headline)
	}
	var buf bytes.Buffer
	if err := writeShareReportHTML(&buf, cmpRep); err != nil {
		t.Fatalf("writeShareReportHTML: %v", err)
	}
	html := buf.String()
	if strings.Contains(html, "led by other") {
		t.Errorf("comparison HTML must not say led by other")
	}
	if !strings.Contains(html, "decode graph") {
		t.Errorf("comparison HTML missing decode graph label")
	}
	if !strings.Contains(html, "per-kernel families need a node-level capture (--graph-trace=node)") {
		t.Errorf("comparison HTML missing node-level capture note")
	}
}

func TestShareReportInGraphIdle(t *testing.T) {
	b := newJournalBuilder()
	b.append(wire.KindCapability, map[string]any{"kind": "capability", "graph_trace_mode": "node"})
	for _, interval := range [][2]uint64{{100_000, 200_000}, {300_000, 400_000}} {
		b.append(wire.KindActivity, map[string]any{
			"kind": "activity", "subtype": "kernel", "name": "work",
			"valid": true, "graph_id": 7, "graph_node_id": 1,
			"correlation": 11, "start": interval[0], "end": interval[1],
		})
	}
	cap := testCapture(map[string][]byte{"capture.journal": b.finalize()}, completeStatus())
	rep, err := buildShareReport(shareReportInput{Ranks: []shareRankInput{{Name: "rank0", Capture: cap}}})
	if err != nil {
		t.Fatal(err)
	}
	for _, render := range []func(io.Writer, *shareReport) error{writeShareReportText, writeShareReportHTML} {
		var out bytes.Buffer
		if err := render(&out, rep); err != nil {
			t.Fatal(err)
		}
		if !strings.Contains(out.String(), "33.33%") || !strings.Contains(out.String(), "In-graph idle") {
			t.Fatalf("report missing graph idle measurement")
		}
	}
	adv, err := advise.Analyze(cap)
	if err != nil {
		t.Fatal(err)
	}
	for _, item := range adv.Items {
		if item.Rule == "ingraph-idle-ceiling" {
			if !strings.Contains(item.Finding, "0.100 ms") {
				t.Fatalf("idle finding = %q, want 0.100 ms", item.Finding)
			}
			return
		}
	}
	t.Fatal("missing ingraph-idle-ceiling finding")
}

func TestShareReportInGraphIdlePerStep(t *testing.T) {
	rank := decodedRank{
		stepNote: "NVTX token/step ranges (1 steps)",
		steps:    []decodeStepWindow{{start: 10, end: 1000}},
		records: timeline.Records{
			Journals: []timeline.Journal{{Name: "capture", GraphTraceMode: "node"}},
			Activities: []timeline.Activity{
				{Journal: "capture", GraphID: 1, Correlation: 1, Start: 10, End: 100},
				{Journal: "capture", GraphID: 1, Correlation: 1, Start: 200, End: 300},
				{Journal: "capture", GraphID: 1, Correlation: 2, Start: 500, End: 600},
				{Journal: "capture", GraphID: 1, Correlation: 2, Start: 750, End: 900},
			},
		},
	}
	got := graphIdleForRank(rank)
	if got.MeanStepMS == nil || *got.MeanStepMS != 250.0/1e6 {
		t.Fatalf("mean step idle = %+v, want 250 ns", got)
	}
	rank.steps = []decodeStepWindow{{start: 10, end: 700}, {start: 700, end: 1000}}
	got = graphIdleForRank(rank)
	if got.MeanStepMS != nil || !strings.Contains(got.Description(), "ms/replay") {
		t.Fatalf("split replay produced step measurement: %+v", got)
	}
}
