package advise

import (
	"math"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/cupti"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/timeline"
)

func TestClassifyKVKernelTaxonomy(t *testing.T) {
	tests := []struct {
		name     string
		subtype  string
		kernel   string
		copyKind uint8
		want     KVKernelClass
		fleet    string
	}{
		// kv_write: reshape_and_cache*, store_kv_cache*, MXFP8 KV quant/scale writes.
		{"reshape_and_cache_flash", "kernel", "void vllm::reshape_and_cache_flash_kernel<__nv_bfloat16>(int)", 0, KVClassWrite, "kv_write"},
		{"reshape_and_cache", "kernel", "reshape_and_cache_kernel", 0, KVClassWrite, "kv_write"},
		{"store_kv_cache", "kernel", "store_kv_cache_kernel_bf16", 0, KVClassWrite, "kv_write"},
		{"store_kvcache", "kernel", "sglang::store_kvcache_paged", 0, KVClassWrite, "kv_write"},
		{"kv_cache_quant", "kernel", "kv_cache_fp8_quant_kernel", 0, KVClassWrite, "kv_write"},
		{"kv_scale_write", "kernel", "fused_kv_scale_write_kernel", 0, KVClassWrite, "kv_write"},
		{"mxfp8_kv_write", "kernel", "mxfp8_kv_quant_store_kernel", 0, KVClassWrite, "kv_write"},
		{"kv_mxfp8_scale", "kernel", "kv_mxfp8_block_scale_kernel", 0, KVClassWrite, "kv_write"},

		// kv_meta: create_chunked_prefix_cache_kv_indices, MLA metadata / page-table builders.
		{"chunked_prefix_kv_indices", "kernel", "create_chunked_prefix_cache_kv_indices", 0, KVClassMeta, "kv_meta"},
		{"mla_metadata", "kernel", "get_mla_metadata_kernel", 0, KVClassMeta, "kv_meta"},
		{"build_mla_metadata", "kernel", "flashmla_build_mla_metadata", 0, KVClassMeta, "kv_meta"},
		{"page_table_builder", "kernel", "update_page_table_kernel", 0, KVClassMeta, "kv_meta"},
		{"kv_indices_builder", "kernel", "build_paged_kv_indices_kernel", 0, KVClassMeta, "kv_meta"},

		// kv_io: transfer_kv_per_layer*, HiCache H2D/D2H, async KV memcpy.
		{"transfer_kv_per_layer", "kernel", "transfer_kv_per_layer_pf_lf_kernel", 0, KVClassIO, "kv_io"},
		{"hicache_h2d_memcpy", "memcpy", "hicache_h2d_copy", uint8(cupti.ActivityMemcpyKindHtod), KVClassIO, "kv_io"},
		{"hicache_d2h_memcpy", "memcpy", "hicache_d2h_evict", uint8(cupti.ActivityMemcpyKindDtoh), KVClassIO, "kv_io"},
		{"kv_async_memcpy", "memcpy", "kv_cache_async_memcpy_htod", uint8(cupti.ActivityMemcpyKindHtod), KVClassIO, "kv_io"},
		{"hicache_transfer_kernel", "kernel", "hicache_transfer_d2h", 0, KVClassIO, "kv_io"},

		// Negative controls: non-KV kernels must stay in their canonical classes.
		{"decode_mla_attention", "kernel", "decode_mla_kernel", 0, KVClassNone, "attention"},
		{"flash_fwd_attention", "kernel", "flash_fwd_bf16_hd128", 0, KVClassNone, "attention"},
		{"gemm_cutlass", "kernel", "cutlass::gemm::device::GemmUniversal", 0, KVClassNone, "gemm"},
		{"generic_quant", "kernel", "per_token_quant_ue8m0_scatter_kernel", 0, KVClassNone, "elementwise"},
		{"generic_memcpy_htod", "memcpy", "memcpyHtoD", uint8(cupti.ActivityMemcpyKindHtod), KVClassNone, "other"},
		{"peer_memcpy_collective", "memcpy", "memcpyPtoP", uint8(cupti.ActivityMemcpyKindPtop), KVClassNone, "collective"},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			ev := timeline.Event{
				Subtype:  tt.subtype,
				Name:     tt.kernel,
				CopyKind: tt.copyKind,
			}
			gotKV := ClassifyKVEvent(ev)
			if gotKV != tt.want {
				t.Errorf("ClassifyKVEvent(%q, %q, %d) = %q, want %q", tt.subtype, tt.kernel, tt.copyKind, gotKV, tt.want)
			}
			gotFleet := fleetKernelClass(ev)
			if gotFleet != tt.fleet {
				t.Errorf("fleetKernelClass(%q, %q, %d) = %q, want %q", tt.subtype, tt.kernel, tt.copyKind, gotFleet, tt.fleet)
			}
		})
	}
}

func TestAnalyzeKVCacheHiCacheOverlapVsExposed(t *testing.T) {
	// Forward stream 1 runs compute during [0, 4ms] and [6ms, 10ms].
	// Side-stream (stream 2) HiCache H2D memcpy runs during [1ms, 3ms] (2ms, 100% overlapped, 64 MiB).
	// Forward-stream (stream 1) transfer_kv_per_layer runs during [4ms, 6ms] (2ms, 100% exposed, 32 MiB via memcpy in NVTX range).
	const ms = 1_000_000
	recs := timeline.Records{
		Ranges: []timeline.Range{
			{Name: "hicache_evict_d2h", Start: 4 * ms, End: 6 * ms},
		},
		Activities: []timeline.Activity{
			// Forward-stream compute.
			{Sequence: 1, Stream: 1, Subtype: "kernel", Name: "nvjet_gemm_bf16", Start: 0, End: 2 * ms},
			{Sequence: 2, Stream: 1, Subtype: "kernel", Name: "reshape_and_cache_flash_kernel", Start: 2 * ms, End: 3 * ms},
			{Sequence: 3, Stream: 1, Subtype: "kernel", Name: "flash_fwd_bf16_hd128", Start: 3 * ms, End: 4 * ms},
			// Exposed kv_io on forward stream (inside hicache NVTX range, unnamed memcpy D2H).
			{Sequence: 4, Stream: 1, Subtype: "memcpy", Name: "memcpyDtoH", CopyKind: uint8(cupti.ActivityMemcpyKindDtoh), Bytes: 32_000_000, Start: 4 * ms, End: 6 * ms},
			// Forward-stream compute resumes.
			{Sequence: 5, Stream: 1, Subtype: "kernel", Name: "nvjet_gemm_bf16", Start: 6 * ms, End: 10 * ms},
			// Side-stream overlapped HiCache H2D memcpy on stream 2 during [1ms, 3ms].
			{Sequence: 6, Stream: 2, Subtype: "memcpy", Name: "hicache_h2d_copy", CopyKind: uint8(cupti.ActivityMemcpyKindHtod), Bytes: 64_000_000, Start: 1 * ms, End: 3 * ms},
		},
	}

	got := AnalyzeKVCache(recs)
	if got.ForwardStream != 1 {
		t.Fatalf("ForwardStream = %d, want 1", got.ForwardStream)
	}
	if got.KVWrite.Count != 1 || math.Abs(got.KVWrite.TotalMS-1.0) > 1e-6 {
		t.Errorf("KVWrite = %+v, want count=1 total=1.0ms", got.KVWrite)
	}
	if got.HiCache == nil {
		t.Fatalf("HiCache = nil, want populated HiCacheLaneSummary")
	}
	lane := got.HiCache
	if lane.Transfers != 2 {
		t.Errorf("Transfers = %d, want 2", lane.Transfers)
	}
	if lane.SideStreamTransfers != 1 || lane.ForwardStreamTransfers != 1 {
		t.Errorf("SideStreamTransfers=%d ForwardStreamTransfers=%d, want 1, 1", lane.SideStreamTransfers, lane.ForwardStreamTransfers)
	}
	if lane.TotalBytes != 96_000_000 || lane.H2DBytes != 64_000_000 || lane.D2HBytes != 32_000_000 {
		t.Errorf("bytes total=%d h2d=%d d2h=%d, want 96M / 64M / 32M", lane.TotalBytes, lane.H2DBytes, lane.D2HBytes)
	}
	if math.Abs(lane.TotalTransferMS-4.0) > 1e-6 {
		t.Errorf("TotalTransferMS = %.6f, want 4.0", lane.TotalTransferMS)
	}
	if math.Abs(lane.OverlappedMS-2.0) > 1e-6 {
		t.Errorf("OverlappedMS = %.6f, want 2.0", lane.OverlappedMS)
	}
	if math.Abs(lane.ExposedWaitMS-2.0) > 1e-6 {
		t.Errorf("ExposedWaitMS = %.6f, want 2.0", lane.ExposedWaitMS)
	}
	// 96,000,000 bytes / 4,000,000 ns = 24.0 GB/s.
	if math.Abs(lane.EffectiveBandwidthGBps-24.0) > 1e-6 {
		t.Errorf("EffectiveBandwidthGBps = %.6f, want 24.0", lane.EffectiveBandwidthGBps)
	}
}

func TestAnalyzeKVCachePlanStreamOverlap(t *testing.T) {
	// Simulate SGLANG_ENABLE_OVERLAP_PLAN_STREAM:
	// Forward stream 1 executes GEMM + attention during [0, 5ms].
	// Plan stream 3 executes create_chunked_prefix_cache_kv_indices [1ms, 2ms] and
	// get_mla_metadata_kernel [2ms, 3ms] concurrently with forward compute -> 0ms exposed!
	// A final page_table kernel runs on stream 3 during [5ms, 5.5ms] -> 0.5ms exposed.
	const ms = 1_000_000
	recs := timeline.Records{
		Activities: []timeline.Activity{
			{Sequence: 10, Stream: 1, Subtype: "kernel", Name: "nvjet_gemm_bf16", Start: 0, End: 3 * ms},
			{Sequence: 11, Stream: 1, Subtype: "kernel", Name: "flash_fwd_bf16_hd128", Start: 3 * ms, End: 5 * ms},
			{Sequence: 20, Stream: 3, Subtype: "kernel", Name: "create_chunked_prefix_cache_kv_indices", Start: 1 * ms, End: 2 * ms},
			{Sequence: 21, Stream: 3, Subtype: "kernel", Name: "get_mla_metadata_kernel", Start: 2 * ms, End: 3 * ms},
			{Sequence: 22, Stream: 3, Subtype: "kernel", Name: "update_page_table_kernel", Start: 5 * ms, End: 5*ms + 500_000},
		},
	}

	got := AnalyzeKVCache(recs)
	if got.PlanStream == nil || !got.PlanStream.Detected {
		t.Fatalf("PlanStream = %+v, want Detected=true", got.PlanStream)
	}
	ps := got.PlanStream
	if ps.ForwardStream != 1 {
		t.Errorf("ForwardStream = %d, want 1", ps.ForwardStream)
	}
	if len(ps.PlanStreams) != 1 || ps.PlanStreams[0] != 3 {
		t.Errorf("PlanStreams = %v, want [3]", ps.PlanStreams)
	}
	if ps.PrepKernels != 3 {
		t.Errorf("PrepKernels = %d, want 3", ps.PrepKernels)
	}
	if math.Abs(ps.TotalPrepMS-2.5) > 1e-6 {
		t.Errorf("TotalPrepMS = %.6f, want 2.5", ps.TotalPrepMS)
	}
	if math.Abs(ps.OverlappedPrepMS-2.0) > 1e-6 {
		t.Errorf("OverlappedPrepMS = %.6f, want 2.0", ps.OverlappedPrepMS)
	}
	if math.Abs(ps.ExposedPrepMS-0.5) > 1e-6 {
		t.Errorf("ExposedPrepMS = %.6f, want 0.5", ps.ExposedPrepMS)
	}
	if len(got.OverlappedPlanSequences) != 2 || got.OverlappedPlanSequences[0] != 20 || got.OverlappedPlanSequences[1] != 21 {
		t.Errorf("OverlappedPlanSequences = %v, want [20 21]", got.OverlappedPlanSequences)
	}
}

func TestFleetPrefixCacheStratification(t *testing.T) {
	// Test ParsePrefixCacheMetrics with cached_tokens / total_seq_tokens.
	before := "sglang:cached_tokens_total 1000\nsglang:total_seq_tokens_total 10000\n"
	after := "sglang:cached_tokens_total 7000\nsglang:total_seq_tokens_total 20000\n"
	pc := ParsePrefixCacheMetrics(before, after)
	if pc == nil || !pc.Available {
		t.Fatalf("ParsePrefixCacheMetrics = %+v, want Available=true", pc)
	}
	// delta cached = 6000, delta total = 10000 => 60% ("hot (>=50%)").
	if math.Abs(pc.HitRate-0.60) > 1e-6 {
		t.Errorf("HitRate = %.4f, want 0.60", pc.HitRate)
	}
	if pc.Bucket != "hot (>=50%)" {
		t.Errorf("Bucket = %q, want hot (>=50%%)", pc.Bucket)
	}

	// Test A/B fleet comparison flags >10pp mismatch as incomparable.
	armA := []FleetSample{
		{Name: "a1", Ranks: 4, Collectives: 100, PrefixCache: &PrefixCacheTelemetry{Available: true, CachedTokens: 500, TotalSeqTokens: 10000, HitRate: 0.05, Bucket: PrefixCacheBucket(0.05)}},
		{Name: "a2", Ranks: 4, Collectives: 100, PrefixCache: &PrefixCacheTelemetry{Available: true, CachedTokens: 600, TotalSeqTokens: 10000, HitRate: 0.06, Bucket: PrefixCacheBucket(0.06)}},
	}
	armB := []FleetSample{
		{Name: "b1", Ranks: 4, Collectives: 100, PrefixCache: &PrefixCacheTelemetry{Available: true, CachedTokens: 6500, TotalSeqTokens: 10000, HitRate: 0.65, Bucket: PrefixCacheBucket(0.65)}},
		{Name: "b2", Ranks: 4, Collectives: 100, PrefixCache: &PrefixCacheTelemetry{Available: true, CachedTokens: 6700, TotalSeqTokens: 10000, HitRate: 0.67, Bucket: PrefixCacheBucket(0.67)}},
	}
	cmp := CompareFleets(armA, armB)
	if cmp.Comparable {
		t.Fatalf("CompareFleets.Comparable = true, want false for 60.5pp prefix-cache mismatch")
	}
	found := false
	for _, iss := range cmp.ComparabilityIssues {
		if iss.Kind == "prefix_cache_hit_rate" && iss.Scope == "A vs B" {
			found = true
			if !strings.Contains(iss.Detail, "stratify") {
				t.Errorf("issue detail %q should advise stratification", iss.Detail)
			}
		}
	}
	if !found {
		t.Errorf("expected prefix_cache_hit_rate comparability issue, got %+v", cmp.ComparabilityIssues)
	}

	// Matching hit rates (within 10pp) must stay comparable.
	armBMatched := []FleetSample{
		{Name: "b1", Ranks: 4, Collectives: 100, PrefixCache: &PrefixCacheTelemetry{Available: true, CachedTokens: 800, TotalSeqTokens: 10000, HitRate: 0.08, Bucket: PrefixCacheBucket(0.08)}},
		{Name: "b2", Ranks: 4, Collectives: 100, PrefixCache: &PrefixCacheTelemetry{Available: true, CachedTokens: 900, TotalSeqTokens: 10000, HitRate: 0.09, Bucket: PrefixCacheBucket(0.09)}},
	}
	cmpOK := CompareFleets(armA, armBMatched)
	if !cmpOK.Comparable {
		t.Errorf("CompareFleets.Comparable = false, want true when prefix-cache delta <= 10pp; issues=%+v", cmpOK.ComparabilityIssues)
	}

	// Replica set with >10pp spread must also be flagged.
	mixedReplicas := []FleetSample{armA[0], armB[0]}
	rep := AnalyzeReplicas(mixedReplicas)
	if rep.Comparable {
		t.Errorf("AnalyzeReplicas.Comparable = true, want false when replicas span 5%%..65%%")
	}
}
