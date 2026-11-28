package advise

import (
	"encoding/json"
	"testing"
)

func TestAuditFabric(t *testing.T) {
	for _, tt := range []struct {
		name   string
		names  []string
		values []float64
		want   bool
	}{
		{"unavailable", []string{L2FabricRead, L2TotalSectors}, []float64{60, 100}, false},
		{"same-die", []string{L2FabricRead, L2FabricWrite, L2TotalSectors}, []float64{0, 0, 100}, false},
		{"below threshold", []string{L2FabricRead, L2FabricWrite, L2TotalSectors}, []float64{1000, 999, 10000}, false},
		{"above threshold", []string{L2FabricRead, L2FabricWrite, L2TotalSectors}, []float64{1000, 1001, 10000}, true},
		{"cross-die", []string{L2FabricRead, L2FabricWrite, L2TotalSectors}, []float64{30, 40, 100}, true},
		{"invalid denominator", []string{L2FabricRead, L2FabricWrite, L2TotalSectors}, []float64{30, 40, 50}, false},
	} {
		t.Run(tt.name, func(t *testing.T) {
			raw, err := json.Marshal(map[string]any{"status": map[string]any{"metrics": map[string]any{
				"names": tt.names, "kernels": []any{map[string]any{"name": "decode", "sets": []any{map[string]any{"values": tt.values}}}},
			}}})
			if err != nil {
				t.Fatal(err)
			}
			var report Report
			auditFabric(raw, &report)
			finalizeAndRankFindings(&report, map[string]int64{"decode": 1000000}, 1000000)
			if (len(report.Items) == 1) != tt.want {
				t.Fatalf("items = %+v, want finding %t", report.Items, tt.want)
			}
			if tt.want && (report.Items[0].Rule != "cross-die-fabric" || report.Items[0].DeviceTimeNanos != 1000000) {
				t.Fatalf("unexpected finding %+v", report.Items[0])
			}
		})
	}
}
