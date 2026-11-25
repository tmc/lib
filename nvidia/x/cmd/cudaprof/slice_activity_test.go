package main

import (
	obs_cudaprof "github.com/tmc/lib/nvidia/x/obs/cudaprof"
	"testing"
)

func TestSliceSyncOnlyWindow(t *testing.T) {
	raw := compareJournal([]rec{
		{subtype: "sync", start: 1000, end: 2000},
		{subtype: "sync", start: 4000, end: 5000},
	})
	sel := obs_cudaprof.Of("1000..2000", obs_cudaprof.LaunchWindow{Start: 1000, End: 2000})
	got, err := filterJournalRecords(raw, int64(len(raw)), 0, sel, nil, 1)
	if err != nil {
		t.Fatal(err)
	}
	if got.totalActivities != 2 || got.keptActivities != 1 || len(got.activities) != 1 {
		t.Fatalf("total=%d kept=%d activity records=%d, want 2, 1, 1",
			got.totalActivities, got.keptActivities, len(got.activities))
	}
}
