package cuptix_test

import (
	"bytes"
	"context"

	"github.com/tmc/lib/nvidia/x/obs/cuptix"
	"github.com/tmc/lib/nvidia/x/obs/internal/obsprofcore"
	"math"
	"strings"
	"testing"
)

func TestBridgeOverflowDoesNotRecordBatch(t *testing.T) {
	for _, tc := range []struct {
		name string
		set  func(*cuptix.ProfileBridge)
		want string
	}{
		{"total", func(b *cuptix.ProfileBridge) { b.TotalSamples = math.MaxInt64 }, "total sample count overflow"},
		{"reason", func(b *cuptix.ProfileBridge) { b.ReasonSamples = map[string]int64{"selected": math.MaxInt64} }, "reason sample count overflow"},
		{"unmapped", func(b *cuptix.ProfileBridge) { b.UnmappedStalls = map[string]int64{"unknown": math.MaxInt64} }, "unmapped sample count overflow"},
		{"denominator", func(b *cuptix.ProfileBridge) { b.DroppedSamples = math.MaxUint64 }, "coverage sample count overflow"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var out bytes.Buffer
			b := &cuptix.ProfileBridge{Session: obsprofcore.NewSession(&out), Inventory: cuptix.ReasonInventory{Reasons: []cuptix.StallReason{{Index: 1, Name: "selected"}, {Index: 2, Name: "unknown"}}}}
			tc.set(b)
			total, lost, other := b.TotalSamples, b.DroppedSamples, b.StallOther
			batch := cuptix.Batch{Valid: true, PCs: []cuptix.PC{{Name: "kernel", Reasons: []cuptix.StallSamples{{Index: 1, Samples: 1}, {Index: 2, Samples: 1}}}}}
			if err := b.RecordBatch(context.Background(), batch); err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("error = %v, want %s", err, tc.want)
			}
			if b.TotalSamples != total || b.DroppedSamples != lost || b.StallOther != other || b.StallCoverage != nil {
				t.Fatal("rejected batch changed accumulated accounting")
			}
		})
	}
}
