package main

import (
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof/advise"
)

func TestDeltaPrefixCacheCachedTokensAndStratification(t *testing.T) {
	// 1. Per-step cached_tokens / total_seq_tokens extraction.
	rec := &rawServebenchFile{
		Steps: []rawPrefixCacheStep{
			{CachedTokens: 400, TotalSeqTokens: 1000},
			{CachedTokens: 600, TotalSeqTokens: 1000},
		},
	}
	pc := extractPrefixCache(rec, "", "")
	if pc == nil || !pc.Available {
		t.Fatalf("extractPrefixCache(steps) = %+v, want Available=true", pc)
	}
	if math.Abs(pc.HitRate-0.50) > 1e-6 {
		t.Errorf("HitRate = %.4f, want 0.50", pc.HitRate)
	}
	if pc.CachedTokens != 1000 || pc.TotalSeqTokens != 2000 {
		t.Errorf("CachedTokens=%.0f TotalSeqTokens=%.0f, want 1000, 2000", pc.CachedTokens, pc.TotalSeqTokens)
	}
	if pc.Bucket != advise.PrefixCacheBucket(0.50) {
		t.Errorf("Bucket = %q, want %q", pc.Bucket, advise.PrefixCacheBucket(0.50))
	}
	if checkPrefixCacheClean(pc, "sglang") {
		t.Errorf("checkPrefixCacheClean(50%% hit) = true, want false")
	}

	// 2. Clean cache (0.5% BOS token on sglang cached_tokens/total_seq_tokens) passes checkPrefixCacheClean.
	cleanPC := &DeltaPrefixCache{
		Available:      true,
		Metric:         "cached_tokens/total_seq_tokens",
		CachedTokens:   50,
		TotalSeqTokens: 10000,
	}
	if !checkPrefixCacheClean(cleanPC, "sglang") {
		t.Errorf("checkPrefixCacheClean(0.5%% BOS) = false, want true")
	}

	// 3. /metrics scrape with cached_tokens / total_seq_tokens.
	dir := t.TempDir()
	beforePath := filepath.Join(dir, "runA.metrics-before.txt")
	afterPath := filepath.Join(dir, "runA.metrics-after.txt")
	if err := os.WriteFile(beforePath, []byte("sglang:cached_tokens_total 100\nsglang:total_seq_tokens_total 1000\n"), 0644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(afterPath, []byte("sglang:cached_tokens_total 800\nsglang:total_seq_tokens_total 2000\n"), 0644); err != nil {
		t.Fatal(err)
	}
	scraped := scrapeMetricsPrefixCache(filepath.Join(dir, "sb.json"), "runA")
	if scraped == nil || !scraped.Available {
		t.Fatalf("scrapeMetricsPrefixCache = %+v, want Available=true", scraped)
	}
	if math.Abs(scraped.HitRate-0.70) > 1e-6 {
		t.Errorf("scraped.HitRate = %.4f, want 0.70", scraped.HitRate)
	}

	// 4. Cross-arm stratification warning/refusal when arms differ by >10 percentage points.
	armCold := &DeltaArm{
		Name: "baseline",
		RepeatRuns: []*DeltaCaptureRun{
			{Validity: DeltaCaptureValidity{PrefixCache: &DeltaPrefixCache{Available: true, CachedTokens: 500, TotalSeqTokens: 10000, HitRate: 0.05}}},
		},
	}
	armHot := &DeltaArm{
		Name: "candidate",
		RepeatRuns: []*DeltaCaptureRun{
			{Validity: DeltaCaptureValidity{PrefixCache: &DeltaPrefixCache{Available: true, CachedTokens: 7000, TotalSeqTokens: 10000, HitRate: 0.70}}},
		},
	}
	ok, note := checkPrefixCacheStratification([]*DeltaArm{armCold, armHot})
	if ok {
		t.Fatalf("checkPrefixCacheStratification(5%% vs 70%%) = true, want false")
	}
	if !strings.Contains(note, "stratify") {
		t.Errorf("note = %q, want stratification guidance", note)
	}

	// 5. Gate refuses (HOLD) when PrefixCacheComparable is false.
	gate := evaluateDeltaGate(&DeltaReport{
		WindowComparable:      true,
		PrefixCacheComparable: false,
		PrefixCacheNote:       note,
		Arms:                  []*DeltaArm{armCold, armHot},
	})
	if gate.Passed {
		t.Errorf("evaluateDeltaGate.Passed = true, want false on prefix-cache mismatch")
	}
	if !strings.Contains(gate.Summary, "HOLD") {
		t.Errorf("evaluateDeltaGate.Summary = %q, want HOLD", gate.Summary)
	}

	// 6. Matched arms within 10pp pass stratification check.
	armCold2 := &DeltaArm{
		Name: "candidate",
		RepeatRuns: []*DeltaCaptureRun{
			{Validity: DeltaCaptureValidity{PrefixCache: &DeltaPrefixCache{Available: true, CachedTokens: 900, TotalSeqTokens: 10000, HitRate: 0.09}}},
		},
	}
	if ok2, note2 := checkPrefixCacheStratification([]*DeltaArm{armCold, armCold2}); !ok2 {
		t.Errorf("checkPrefixCacheStratification(5%% vs 9%%) = false (%q), want true", note2)
	}
}
