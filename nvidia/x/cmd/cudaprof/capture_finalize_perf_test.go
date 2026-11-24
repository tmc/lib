package main

import (
	"fmt"
	"os"
	"path/filepath"
	"testing"
	"time"

	obs_cudaprof "github.com/tmc/lib/nvidia/x/obs/cudaprof"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/timeline"
)

// buildSyntheticMultiRankCapture creates a multi-rank captureResult with a
// scratch directory containing raw journals and corresponding in-memory
// activities, API records, and NVTX marker ranges.
func buildSyntheticMultiRankCapture(tb testing.TB, ranks, kernelsPerRank, nvtxRangesPerRank int) captureResult {
	tb.Helper()
	scratch := tb.TempDir()
	const session = "0123456789abcdef0123456789abcdef"
	const targetPID = 1000

	totalKernels := ranks * kernelsPerRank
	activities := make([]captureActivity, 0, totalKernels+ranks*nvtxRangesPerRank*2)
	apis := make([]captureAPI, 0, totalKernels)
	kernelNames := []string{
		"flash_attn_fwd_bf16",
		"gemm_cutlass_sm100_fp8",
		"rmsnorm_fused_kernel",
		"ncclDevKernel_AllReduce_Sum_bf16",
		"rope_apply_kernel",
		"swiglu_fused_kernel",
	}

	var corr uint32 = 1
	for r := range ranks {
		pid := uint64(targetPID + r)
		dir := scratch
		if r > 0 {
			dir = filepath.Join(scratch, fmt.Sprintf("process-%d-1", pid))
			if err := os.MkdirAll(dir, 0o755); err != nil {
				tb.Fatalf("mkdir %s: %v", dir, err)
			}
		}
		journalPath := filepath.Join(dir, "capture.journal")
		f, err := os.Create(journalPath)
		if err != nil {
			tb.Fatalf("create journal: %v", err)
		}

		// Write synthetic CDW1-like JSON lines to exercise journal compression
		// and attachment embedding at realistic multi-MB scale.
		baseTS := uint64(1_000_000_000) + uint64(r)*100_000_000
		if nvtxRangesPerRank > 0 {
			step := uint64(kernelsPerRank*1000) / uint64(nvtxRangesPerRank)
			if step < 10 {
				step = 10
			}
			for m := range nvtxRangesPerRank {
				mStart := baseTS + uint64(m)*step
				mEnd := mStart + step
				mid := uint32(m + 1)
				name := fmt.Sprintf("layer_%d_forward", m%32)
				activities = append(activities,
					captureActivity{
						Process:      pid,
						Subtype:      "marker",
						Name:         name,
						Valid:        true,
						Start:        mStart,
						End:          mStart,
						ProcessID:    uint32(pid),
						ThreadID:     1,
						MarkerDomain: "sglang",
						MarkerID:     mid,
						MarkerFlags:  1 << 1, // start
					},
					captureActivity{
						Process:      pid,
						Subtype:      "marker",
						Name:         name,
						Valid:        true,
						Start:        mEnd,
						End:          mEnd,
						ProcessID:    uint32(pid),
						ThreadID:     1,
						MarkerDomain: "sglang",
						MarkerID:     mid,
						MarkerFlags:  1 << 2, // end
					},
				)
			}
		}

		for k := range kernelsPerRank {
			kStart := baseTS + uint64(k)*1000
			kEnd := kStart + 400 + uint64(k%200)
			kName := kernelNames[k%len(kernelNames)]
			cID := corr
			corr++
			activities = append(activities, captureActivity{
				Process:             pid,
				Subtype:             "kernel",
				Name:                kName,
				Valid:               true,
				Start:               kStart,
				End:                 kEnd,
				Device:              uint32(r),
				Context:             1,
				Stream:              uint32(1 + k%4),
				Correlation:         cID,
				GridDim:             [3]uint32{128, 1, 1},
				BlockDim:            [3]uint32{256, 1, 1},
				RegistersPerThread:  64,
				DynamicSharedMemory: 16384,
				GraphID:             uint32(1 + k%8),
				GraphNodeID:         uint64(k + 1),
			})
			apis = append(apis, captureAPI{
				Domain:      "runtime",
				CallbackID:  211,
				Start:       kStart,
				End:         kStart + 50,
				ProcessID:   uint32(pid),
				ThreadID:    1,
				Correlation: cID,
			})
			// Write a realistic ~220-byte journal record line per kernel.
			fmt.Fprintf(f, `{"kind":"activity","subtype":"kernel","name":"%s","valid":true,"start":%d,"end":%d,"device":%d,"context":1,"stream":%d,"correlation":%d,"grid":[128,1,1],"block":[256,1,1],"registers":64,"smem":16384,"graph_id":%d,"graph_node_id":%d}`+"\n",
				kName, kStart, kEnd, r, 1+k%4, cID, 1+k%8, k+1)
		}
		if err := f.Close(); err != nil {
			tb.Fatalf("close journal: %v", err)
		}
	}

	return captureResult{
		Protocol:           captureProtocolVersion,
		Session:            session,
		State:              captureStateFinalized,
		Outcome:            captureOutcomeCollected,
		CaptureSuccess:     true,
		TargetPID:          targetPID,
		TransportReady:     true,
		BootstrapSeen:      true,
		CollectorFinalized: true,
		RunCompleteness:    runComplete,
		ChildrenFollowed:   true,
		ActivityRecords:    uint64(totalKernels),
		ActivityNanos:      uint64(totalKernels) * 500,
		Activities:         activities,
		APIRecords:         apis,
		ScratchDir:         scratch,
	}
}

func TestFinalizeLargeCapturePerformance(t *testing.T) {
	// 4 ranks x 25,000 kernels = 100,000 kernel records (~23 MB raw journals)
	// plus 2,000 NVTX ranges per rank (8,000 ranges total).
	const (
		ranks             = 4
		kernelsPerRank    = 25_000
		nvtxRangesPerRank = 2_000
	)
	result := buildSyntheticMultiRankCapture(t, ranks, kernelsPerRank, nvtxRangesPerRank)
	outPath := filepath.Join(t.TempDir(), "large-capture.pprof")
	budget := captureArtifactBudget{FileBytes: captureFileBytes, TotalBytes: captureTotalBytes}

	start := time.Now()
	omitted, err := writeCapture(outPath, result, budget)
	elapsed := time.Since(start)
	if err != nil {
		t.Fatalf("writeCapture: %v", err)
	}
	if len(omitted) != 0 {
		t.Fatalf("unexpected omitted files: %+v", omitted)
	}
	fi, err := os.Stat(outPath)
	if err != nil {
		t.Fatalf("stat output: %v", err)
	}
	t.Logf("writeCapture(ranks=%d, kernels=%d, nvtx=%d): elapsed=%s, output_bytes=%d",
		ranks, ranks*kernelsPerRank, ranks*nvtxRangesPerRank, elapsed, fi.Size())

	// Verify lossless round-trip through standard pprof/cudaprof reader.
	f, err := os.Open(outPath)
	if err != nil {
		t.Fatalf("open output: %v", err)
	}
	defer f.Close()
	cap, err := obs_cudaprof.ReadLimits(f, obs_cudaprof.Limits{FileBytes: captureFileBytes, TotalBytes: captureTotalBytes})
	if err != nil {
		t.Fatalf("ReadLimits: %v", err)
	}
	if got, want := len(cap.Profile.Sample), ranks*kernelsPerRank; got != want {
		t.Fatalf("round-trip samples = %d, want %d", got, want)
	}
	journals := cap.JournalNames()
	if got, want := len(journals), ranks; got != want {
		t.Fatalf("round-trip journals = %d (%v), want %d", got, journals, want)
	}
	for _, name := range journals {
		raw, err := cap.Journal(name)
		if err != nil {
			t.Fatalf("Journal(%q): %v", name, err)
		}
		if len(raw) == 0 {
			t.Fatalf("Journal(%q) is empty", name)
		}
	}
	// Spot-check NVTX attribution survived round-trip.
	nvtxCount := 0
	for _, s := range cap.Profile.Sample {
		if len(s.Label["nvtx"]) > 0 {
			nvtxCount++
		}
	}
	if nvtxCount != ranks*kernelsPerRank {
		t.Fatalf("nvtx-labelled samples = %d, want %d", nvtxCount, ranks*kernelsPerRank)
	}
}

func BenchmarkFinalizeWrite(b *testing.B) {
	result := buildSyntheticMultiRankCapture(b, 4, 5_000, 500)
	budget := captureArtifactBudget{FileBytes: captureFileBytes, TotalBytes: captureTotalBytes}
	b.ResetTimer()
	for i := range b.N {
		outPath := filepath.Join(b.TempDir(), fmt.Sprintf("bench-%d.pprof", i))
		if _, err := writeCapture(outPath, result, budget); err != nil {
			b.Fatalf("writeCapture: %v", err)
		}
	}
}

func buildSyntheticPMSamples(n int, baseTS int64) []timeline.PMSample {
	samples := make([]timeline.PMSample, n)
	for i := range n {
		start := baseTS + int64(i)*1000
		samples[i] = timeline.PMSample{
			Sequence: uint64(i + 1),
			Device:   uint32(i % 4),
			Start:    start,
			End:      start + 1000,
			Metrics: map[string]float64{
				"sm__cycles_active.avg.pct_of_peak_sustained_elapsed":             float64(40 + i%50),
				"sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed": float64(20 + i%60),
				"nvlrx__bytes.sum.per_second":                                     float64(1e10 + float64(i%10)*1e9),
				"nvltx__bytes.sum.per_second":                                     float64(1e10 + float64(i%10)*1e9),
			},
		}
	}
	return samples
}

func TestFinalizeHighVolumePMSamplingAndActivities(t *testing.T) {
	const (
		numActivities = 100_000
		numPMSamples  = 200_000
	)
	activities := make([]captureActivity, numActivities)
	const baseTS = uint64(1_000_000_000)
	for i := range numActivities {
		s := baseTS + uint64(i)*1000
		activities[i] = captureActivity{
			Subtype: "kernel",
			Name:    "gemm_cutlass_sm100_fp8",
			Valid:   true,
			Start:   s,
			End:     s + 500,
			Device:  uint32(i % 4),
		}
	}
	samples := buildSyntheticPMSamples(numPMSamples, int64(baseTS))
	ov := &timeline.PMSamplingOverhead{
		Requested:  true,
		Active:     true,
		IntervalUS: 50,
		Samples:    numPMSamples,
		Written:    numPMSamples,
	}

	start := time.Now()
	summary := summarizeCapturePMSamplingSlices(samples, ov, activities[:numActivities/2], activities[numActivities/2:])
	elapsed := time.Since(start)
	if summary == nil {
		t.Fatal("summary = nil")
	}
	if summary.Samples != numPMSamples {
		t.Fatalf("Samples = %d, want %d", summary.Samples, numPMSamples)
	}
	if summary.AlignedSamples != numActivities {
		t.Fatalf("AlignedSamples = %d, want %d", summary.AlignedSamples, numActivities)
	}
	if summary.SMActivePct == nil || summary.TensorPipePct == nil || summary.NVLinkThroughputGBps == nil {
		t.Fatalf("missing summary metrics: %+v", summary)
	}
	t.Logf("summarizeCapturePMSamplingSlices(activities=%d, pmSamples=%d): elapsed=%s", numActivities, numPMSamples, elapsed)
}

func BenchmarkSummarizePMSamplingHighVolume(b *testing.B) {
	activities := make([]captureActivity, 50_000)
	const baseTS = uint64(1_000_000_000)
	for i := range activities {
		s := baseTS + uint64(i)*1000
		activities[i] = captureActivity{
			Subtype: "kernel",
			Valid:   true,
			Start:   s,
			End:     s + 500,
		}
	}
	samples := buildSyntheticPMSamples(100_000, int64(baseTS))
	b.ReportAllocs()
	b.ResetTimer()
	for range b.N {
		if s := summarizeCapturePMSamplingSlices(samples, nil, activities); s == nil || s.Samples != len(samples) {
			b.Fatalf("unexpected summary: %+v", s)
		}
	}
}
