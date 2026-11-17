package cudaprof

import (
	"math"
	"testing"

	"github.com/tmc/lib/nvidia/cupti"
	"github.com/tmc/lib/nvidia/x/obs/cuptix"
)

func counterReceipt() CountersReceipt {
	value := 10.0
	return CountersReceipt{Identity: ShapeIdentity{Phase: "decode", Operation: "gemv", DType: "float32", Grid: [3]int{1, 1, 1}, Block: [3]int{32, 1, 1}}, CaptureSHA256: "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef", Journal: "j", RawSymbol: "kernel", Device: "uuid", Chip: "chip", DriverVersion: "driver", ToolVersion: "tool", Replay: "user; state restored", ReplayComplete: true, Overhead: "unmeasured", Properties: cuptix.RangeMetricProperties{Name: "metric", Description: "native definition", HardwareUnit: "unit", Dimension: "byte", CUPTIVersion: 130200}, Value: &value}
}

func TestCompareCounters(t *testing.T) {
	for _, tt := range []struct {
		name string
		edit func(*CountersReceipt)
		want bool
	}{
		{"compatible", func(r *CountersReceipt) { value := 20.0; r.Value = &value }, true},
		{"units", func(r *CountersReceipt) { r.Properties.Dimension = "cycle" }, false},
		{"description", func(r *CountersReceipt) { r.Properties.Description = "other definition" }, false},
		{"version", func(r *CountersReceipt) { r.Properties.CUPTIVersion++ }, false},
		{"device", func(r *CountersReceipt) { r.Device = "other" }, false},
		{"tool", func(r *CountersReceipt) { r.ToolVersion = "other" }, false},
		{"replay", func(r *CountersReceipt) { r.ReplayComplete = false }, false},
		{"error", func(r *CountersReceipt) { r.Failure = "permission denied" }, false},
		{"missing", func(r *CountersReceipt) { r.Value = nil }, false},
		{"invalid scope", func(r *CountersReceipt) { r.Properties.Scope = cupti.MetricCollectionScopeInvalid }, false},
		{"invalid type", func(r *CountersReceipt) { r.Properties.Type = cupti.MetricTypeCount }, false},
		{"negative layer", func(r *CountersReceipt) { v := -1; r.Identity.Layer = &v }, false},
		{"negative cache", func(r *CountersReceipt) { r.Identity.CacheLength = -1 }, false},
		{"invalid hash", func(r *CountersReceipt) { r.CaptureSHA256 = "bad" }, false},
		{"nonhex hash", func(r *CountersReceipt) {
			r.CaptureSHA256 = "z123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"
		}, false},
		{"nan", func(r *CountersReceipt) { v := math.NaN(); r.Value = &v }, false},
	} {
		t.Run(tt.name, func(t *testing.T) {
			b, r := counterReceipt(), counterReceipt()
			tt.edit(&r)
			got := CompareCounters(b, r)
			if got.Compatible != tt.want {
				t.Fatalf("got %+v", got)
			}
			if !tt.want && (got.Delta != nil || got.Reason == "") {
				t.Fatalf("unavailable comparison: %+v", got)
			}
		})
	}
}

func TestSelectCounters(t *testing.T) {
	id := ShapeIdentity{Phase: "decode", Operation: "gemv", DType: "float32", Grid: [3]int{1, 1, 1}, Block: [3]int{32, 1, 1}}
	launch := ShapeLaunch{Journal: "j", RawSymbol: "kernel", Start: 1, Duration: 2, Identity: &id, APIStatus: "matched", MetadataStatus: "matched"}
	report := ShapeReport{Version: 1, Pass: true, Groups: []Group{{Identity: id, Base: []ShapeLaunch{launch}, Target: []ShapeLaunch{launch}}}}
	if _, err := Select(report, id); err != nil {
		t.Fatal(err)
	}
	report.Pass = false
	if _, err := Select(report, id); err == nil {
		t.Fatal("accepted failed gate")
	}
	report.Pass = true
	report.Groups = append(report.Groups, report.Groups[0])
	if _, err := Select(report, id); err == nil {
		t.Fatal("accepted ambiguous selection")
	}
}

func TestSelectLaunchIdentity(t *testing.T) {
	for _, tt := range []struct {
		name string
		edit func(*ShapeLaunch)
	}{
		{"missing journal", func(l *ShapeLaunch) { l.Journal = "" }},
		{"missing raw symbol", func(l *ShapeLaunch) { l.RawSymbol = "" }},
		{"missing duration", func(l *ShapeLaunch) { l.Duration = 0 }},
		{"negative duration", func(l *ShapeLaunch) { l.Duration = -1 }},
		{"missing timestamp", func(l *ShapeLaunch) { l.Start = 0 }},
		{"negative activity", func(l *ShapeLaunch) { l.Activity = -1 }},
		{"overflow duration", func(l *ShapeLaunch) { l.Start = math.MaxInt64; l.Duration = 2 }},
	} {
		t.Run(tt.name, func(t *testing.T) {
			id := counterReceipt().Identity
			l := ShapeLaunch{Journal: "j", RawSymbol: "kernel", Start: 1, Duration: 2, Identity: &id, APIStatus: "matched", MetadataStatus: "matched"}
			target := l
			tt.edit(&l)
			report := ShapeReport{Version: 1, Pass: true, Groups: []Group{{Identity: id, Base: []ShapeLaunch{l}, Target: []ShapeLaunch{target}}}}
			if _, err := Select(report, id); err == nil {
				t.Fatal("accepted incomplete launch identity")
			}
		})
	}
}
