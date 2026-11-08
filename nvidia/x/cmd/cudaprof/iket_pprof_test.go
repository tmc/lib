package main

import (
	"bytes"
	"flag"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/google/pprof/profile"
	"github.com/tmc/lib/nvidia/x/cudacapture"
	"github.com/tmc/lib/nvidia/x/cudaprofile/iket"
)

func buildNestedIKETTrace() *iket.Trace {
	return &iket.Trace{
		StringTable: []string{
			"mainloop",     // 0
			"tma_load",     // 1
			"mma_compute",  // 2
			"wait_barrier", // 3
			"epilogue",     // 4
		},
		LocationTable: []iket.Location{
			{Rank: 0, CTAID: [3]int{1, 2, 0}, WarpID: 3},
			{Rank: 1, CTAID: [3]int{2, 0, 1}, WarpID: 4},
		},
		Launches: []iket.Launch{
			{
				ContextID:  1,
				GridID:     1,
				KernelName: "sm100_gemm",
				GridDimX:   4,
				GridDimY:   4,
				GridDimZ:   2,
				BlockDimX:  128,
				BlockDimY:  1,
				BlockDimZ:  1,
				Ranges: []iket.Range{
					// Top-level range on locIdx 0: [100, 900] (800ns total, 250ns self)
					{RangeID: 0, RangeNameIdx: 0, RangeType: iket.RangeStartEnd, StartTs: 100, EndTs: 900, InternalEvents: []iket.InternalEvent{}, WarpLocIdxs: []int{0}},
					// Child of mainloop on locIdx 0: [150, 350] (200ns total, 200ns self)
					{RangeID: 1, RangeNameIdx: 1, RangeType: iket.RangeStartEnd, StartTs: 150, EndTs: 350, InternalEvents: []iket.InternalEvent{}, WarpLocIdxs: []int{0}},
					// Child of mainloop on locIdx 0: [400, 750] (350ns total, 250ns self)
					{RangeID: 2, RangeNameIdx: 2, RangeType: iket.RangeStartEnd, StartTs: 400, EndTs: 750, InternalEvents: []iket.InternalEvent{}, WarpLocIdxs: []int{0}},
					// Grandchild inside mma_compute on locIdx 0: [450, 550] (100ns total, 100ns self)
					{RangeID: 3, RangeNameIdx: 3, RangeType: iket.RangeStartEnd, StartTs: 450, EndTs: 550, InternalEvents: []iket.InternalEvent{}, WarpLocIdxs: []int{0}},
					// Top-level range on locIdx 1: [200, 350] (150ns total, 150ns self)
					{RangeID: 4, RangeNameIdx: 4, RangeType: iket.RangeStartEnd, StartTs: 200, EndTs: 350, InternalEvents: []iket.InternalEvent{}, WarpLocIdxs: []int{1}},
				},
				Markers: []iket.Marker{},
				WarpLifetimes: []iket.WarpLifetime{
					{LocIdx: 0, StartTs: 100, EndTs: 900},
					{LocIdx: 1, StartTs: 200, EndTs: 350},
				},
			},
		},
	}
}

func runCudaprofTopInProcess(t *testing.T, args ...string) (string, error) {
	t.Helper()
	origArgs := os.Args
	origStdout := os.Stdout
	origStderr := os.Stderr
	origFlagSet := flag.CommandLine
	rOut, wOut, err := os.Pipe()
	if err != nil {
		t.Fatal(err)
	}
	rErr, wErr, err := os.Pipe()
	if err != nil {
		t.Fatal(err)
	}
	os.Stdout = wOut
	os.Stderr = wErr
	os.Args = append([]string{"cudaprof"}, args...)
	flag.CommandLine = flag.NewFlagSet(os.Args[0], flag.ContinueOnError)
	defer func() {
		os.Args = origArgs
		os.Stdout = origStdout
		os.Stderr = origStderr
		flag.CommandLine = origFlagSet
	}()

	var outBuf, errBuf bytes.Buffer
	outDone := make(chan struct{})
	errDone := make(chan struct{})
	go func() {
		_, _ = io.Copy(&outBuf, rOut)
		close(outDone)
	}()
	go func() {
		_, _ = io.Copy(&errBuf, rErr)
		close(errDone)
	}()

	runErr := run()
	_ = wOut.Close()
	_ = wErr.Close()
	<-outDone
	<-errDone
	_ = rOut.Close()
	_ = rErr.Close()
	return outBuf.String(), runErr
}

func TestIKETPProfProjection(t *testing.T) {
	it := buildNestedIKETTrace()
	prof, err := iketTraceToProfile(it)
	if err != nil {
		t.Fatalf("iketTraceToProfile: %v", err)
	}
	if err := prof.CheckValid(); err != nil {
		t.Fatalf("prof.CheckValid: %v", err)
	}

	// 1. Pass condition: sum of duration samples equals the sum of top-level range
	// durations in the trace (exact integer equality).
	var gotDurationSum int64
	for _, s := range prof.Sample {
		if len(s.Value) != 2 {
			t.Fatalf("sample has %d values, want 2 (ranges, duration)", len(s.Value))
		}
		gotDurationSum += s.Value[1]
	}
	wantTopLevelSum := int64((900 - 100) + (350 - 200)) // 800 + 150 = 950
	if gotDurationSum != wantTopLevelSum {
		t.Fatalf("sum of duration samples = %d, want top-level range duration sum %d", gotDurationSum, wantTopLevelSum)
	}

	// 2. Mutation condition: adding a nested range inside a top-level range must
	// not inflate the total profile duration.
	flatTrace := &iket.Trace{
		StringTable: []string{"mainloop", "tma_load"},
		LocationTable: []iket.Location{
			{Rank: 0, CTAID: [3]int{0, 0, 0}, WarpID: 0},
		},
		Launches: []iket.Launch{
			{
				ContextID:  1,
				GridID:     1,
				KernelName: "sm100_gemm",
				GridDimX:   1,
				GridDimY:   1,
				GridDimZ:   1,
				BlockDimX:  128,
				BlockDimY:  1,
				BlockDimZ:  1,
				Ranges: []iket.Range{
					{RangeID: 0, RangeNameIdx: 0, RangeType: iket.RangeStartEnd, StartTs: 100, EndTs: 900, InternalEvents: []iket.InternalEvent{}, WarpLocIdxs: []int{0}},
				},
				Markers:       []iket.Marker{},
				WarpLifetimes: []iket.WarpLifetime{{LocIdx: 0, StartTs: 100, EndTs: 900}},
			},
		},
	}
	flatProf, err := iketTraceToProfile(flatTrace)
	if err != nil {
		t.Fatalf("iketTraceToProfile(flatTrace): %v", err)
	}
	var flatSum int64
	for _, s := range flatProf.Sample {
		flatSum += s.Value[1]
	}

	nestedMutationTrace := *flatTrace
	nestedMutationLaunch := flatTrace.Launches[0]
	nestedMutationLaunch.Ranges = append([]iket.Range{}, flatTrace.Launches[0].Ranges...)
	nestedMutationLaunch.Ranges = append(nestedMutationLaunch.Ranges, iket.Range{
		RangeID: 1, RangeNameIdx: 1, RangeType: iket.RangeStartEnd, StartTs: 200, EndTs: 500, InternalEvents: []iket.InternalEvent{}, WarpLocIdxs: []int{0},
	})
	nestedMutationTrace.Launches = []iket.Launch{nestedMutationLaunch}

	nestedProf, err := iketTraceToProfile(&nestedMutationTrace)
	if err != nil {
		t.Fatalf("iketTraceToProfile(nestedMutationTrace): %v", err)
	}
	var nestedSum int64
	for _, s := range nestedProf.Sample {
		nestedSum += s.Value[1]
	}
	if nestedSum != flatSum {
		t.Fatalf("nested range mutation inflated total duration: got %d, want %d", nestedSum, flatSum)
	}

	// 3. Labels: every sample must carry block, warp, rank, and region labels.
	wantSelfByRegion := map[string]int64{
		"mainloop":     250,
		"tma_load":     200,
		"mma_compute":  250,
		"wait_barrier": 100,
		"epilogue":     150,
	}
	for _, s := range prof.Sample {
		regions := s.Label["region"]
		if len(regions) != 1 || regions[0] == "" {
			t.Fatalf("sample missing region label: %+v", s.Label)
		}
		region := regions[0]
		if got, want := s.Value[1], wantSelfByRegion[region]; got != want {
			t.Fatalf("region %q self duration = %d, want %d", region, got, want)
		}
		for _, key := range []string{"block", "warp", "rank", "region"} {
			if len(s.Label[key]) == 0 {
				t.Fatalf("region %q sample missing string label %q: %+v", region, key, s.Label)
			}
		}
		for _, key := range []string{"block", "warp", "rank"} {
			if len(s.NumLabel[key]) == 0 {
				t.Fatalf("region %q sample missing numeric label %q: %+v", region, key, s.NumLabel)
			}
		}
		if region == "epilogue" {
			if got := s.NumLabel["rank"][0]; got != 1 {
				t.Fatalf("epilogue rank = %d, want 1", got)
			}
			if got := s.NumLabel["warp"][0]; got != 4 {
				t.Fatalf("epilogue warp = %d, want 4", got)
			}
			if got := s.Label["block"][0]; got != "2,0,1" {
				t.Fatalf("epilogue block label = %q, want %q", got, "2,0,1")
			}
		} else {
			if got := s.NumLabel["rank"][0]; got != 0 {
				t.Fatalf("%s rank = %d, want 0", region, got)
			}
			if got := s.NumLabel["warp"][0]; got != 3 {
				t.Fatalf("%s warp = %d, want 3", region, got)
			}
			if got := s.Label["block"][0]; got != "1,2,0" {
				t.Fatalf("%s block label = %q, want %q", region, got, "1,2,0")
			}
		}
	}

	// 4. Pass condition: `cudaprof -top trace.iket.json` lists KernelName::Region
	// rows whose values match SummarizeRegions.
	dir := t.TempDir()
	tracePath := filepath.Join(dir, "trace.iket.json")
	f, err := os.Create(tracePath)
	if err != nil {
		t.Fatal(err)
	}
	if err := it.WriteJSON(f); err != nil {
		f.Close()
		t.Fatal(err)
	}
	f.Close()

	summaries, err := it.SummarizeRegions()
	if err != nil {
		t.Fatalf("SummarizeRegions: %v", err)
	}

	topOut, err := runCudaprofTopInProcess(t, "-top", tracePath)
	if err != nil {
		t.Fatalf("cudaprof -top %s: %v\noutput:\n%s", tracePath, err, topOut)
	}

	type topRow struct {
		flatNs uint64
		cumNs  uint64
	}
	gotRows := make(map[string]topRow)
	for _, line := range strings.Split(topOut, "\n") {
		fields := strings.Fields(line)
		if len(fields) < 6 {
			continue
		}
		name := fields[len(fields)-1]
		if !strings.Contains(name, "::") {
			continue
		}
		flatDur, err1 := time.ParseDuration(fields[0])
		cumDur, err2 := time.ParseDuration(fields[3])
		if err1 != nil || err2 != nil {
			t.Fatalf("parse durations in row %q: flatErr=%v cumErr=%v", line, err1, err2)
		}
		gotRows[name] = topRow{
			flatNs: uint64(flatDur.Nanoseconds()),
			cumNs:  uint64(cumDur.Nanoseconds()),
		}
	}

	for _, s := range summaries {
		wantName := fmt.Sprintf("sm100_gemm::%s", s.Name)
		row, ok := gotRows[wantName]
		if !ok {
			t.Fatalf("cudaprof -top output missing row %q:\n%s", wantName, topOut)
		}
		if row.cumNs != s.TotalDurNs {
			t.Fatalf("row %s cum = %dns, want SummarizeRegions.TotalDurNs = %dns\noutput:\n%s",
				wantName, row.cumNs, s.TotalDurNs, topOut)
		}
		if wantSelf := uint64(wantSelfByRegion[s.Name]); row.flatNs != wantSelf {
			t.Fatalf("row %s flat = %dns, want self time = %dns\noutput:\n%s",
				wantName, row.flatNs, wantSelf, topOut)
		}
	}

	// Verify -sample_index=ranges rows also match SummarizeRegions.Ranges.
	rangesOut, err := runCudaprofTopInProcess(t, "-top", "-sample_index=ranges", tracePath)
	if err != nil {
		t.Fatalf("cudaprof -top -sample_index=ranges %s: %v\noutput:\n%s", tracePath, err, rangesOut)
	}
	gotRangeCounts := make(map[string]int)
	for _, line := range strings.Split(rangesOut, "\n") {
		fields := strings.Fields(line)
		if len(fields) < 6 {
			continue
		}
		name := fields[len(fields)-1]
		if !strings.Contains(name, "::") {
			continue
		}
		cnt, err := strconv.Atoi(fields[0])
		if err != nil {
			t.Fatalf("parse range count in row %q: %v", line, err)
		}
		gotRangeCounts[name] = cnt
	}
	for _, s := range summaries {
		wantName := fmt.Sprintf("sm100_gemm::%s", s.Name)
		if got := gotRangeCounts[wantName]; got != s.Ranges {
			t.Fatalf("row %s ranges = %d, want SummarizeRegions.Ranges = %d\noutput:\n%s",
				wantName, got, s.Ranges, rangesOut)
		}
	}

	// 5. Verify fetcher.Fetch appends IKET comments and projects samples when
	// capturefiles.IKET(cap) is present.
	rawTraceBytes, err := os.ReadFile(tracePath)
	if err != nil {
		t.Fatal(err)
	}
	capWithIKET := &cudacapture.Capture{
		Profile: &profile.Profile{},
		Files: map[string][]byte{
			"iket.trace.json": rawTraceBytes,
		},
	}
	fetch := &fetcher{
		path: tracePath,
		dir:  dir,
		cap:  capWithIKET,
	}
	fetchedProf, _, err := fetch.Fetch(tracePath, 0, 0)
	if err != nil {
		t.Fatalf("fetcher.Fetch with embedded IKET: %v", err)
	}
	if len(fetchedProf.Sample) != len(prof.Sample) {
		t.Fatalf("fetchedProf has %d samples, want %d", len(fetchedProf.Sample), len(prof.Sample))
	}
	var foundComment bool
	for _, c := range fetchedProf.Comments {
		if strings.Contains(c, "IKET trace (iket.trace.json):") {
			foundComment = true
			break
		}
	}
	if !foundComment {
		t.Fatalf("fetchedProf.Comments missing IKET trace comment: %v", fetchedProf.Comments)
	}
}
