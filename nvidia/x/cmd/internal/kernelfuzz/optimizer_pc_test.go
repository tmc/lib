package kernelfuzz

import (
	"fmt"
	"strconv"
	"testing"

	"github.com/tmc/lib/nvidia/x/obs/cuptix/benchfmt"
)

func TestOptimizerPairedLoadPC(t *testing.T) {
	for _, tt := range []struct {
		name   string
		change func([]benchfmt.Sample)
	}{
		{name: "matched reduced share"},
		{"missing PC", func(rows []benchfmt.Sample) { delete(rows[1].Provenance, "pc_evidence") }},
		{"reused source", func(rows []benchfmt.Sample) {
			rows[1].Provenance["pc_capture_sha256"] = rows[0].Provenance["capture_sha256"]
		}},
		{"reused session", func(rows []benchfmt.Sample) {
			rows[1].Provenance["pc_session"] = rows[0].Provenance["diagnostic_session"]
		}},
		{"different period", func(rows []benchfmt.Sample) { rows[1].Provenance["pc_sampling_period"] = "15" }},
		{"different geometry", func(rows []benchfmt.Sample) { rows[1].Provenance["pc_block"] = "128,1,1" }},
		{"mislabeled reason", func(rows []benchfmt.Sample) {
			rows[1].Provenance["pc_reason_samples"] = `{"long_scoreboard":1,"selected":1,"wait":9}`
		}},
		{"duplicate reason", func(rows []benchfmt.Sample) {
			rows[1].Provenance["pc_reason_samples"] = `{"long_scoreboard":1,"long_scoreboard":5,"selected":1,"wait":5}`
		}},
		{"no strict relief", func(rows []benchfmt.Sample) {
			rows[1].Provenance["pc_long_scoreboard_samples"] = "8"
			rows[1].Provenance["pc_reason_samples"] = `{"long_scoreboard":8,"selected":1,"wait":2}`
		}},
	} {
		t.Run(tt.name, func(t *testing.T) {
			var run benchfmt.Run
			for j, arm := range []string{"A", "B", "B", "A"} {
				id := j*8 + 1
				long := 5
				if arm == "A" {
					long = 8
				}
				run.Samples = append(run.Samples, benchfmt.Sample{Provenance: map[string]string{
					"arm": arm, "pc_evidence": "raw-pc-sampling/v1",
					"capture_sha256": fmt.Sprintf("%064x", id), "diagnostic_capture_sha256": fmt.Sprintf("%064x", id+1),
					"pc_capture_sha256": fmt.Sprintf("%064x", id+2), "pc_journal_sha256": fmt.Sprintf("%064x", id+3),
					"timing_session": fmt.Sprintf("%032x", id), "diagnostic_session": fmt.Sprintf("%032x", id+1),
					"pc_session": fmt.Sprintf("%032x", id+2), "pc_sampling_period": "14", "pc_runtime_cupti": "130500",
					"pc_hardware_bytes": "536870912", "pc_launches": "2", "pc_grid": "1,1,1", "pc_block": "256,1,1",
					"pc_total_samples": "11", "pc_selected_samples": "1", "pc_stall_samples": "10",
					"pc_long_scoreboard_samples": strconv.Itoa(long),
					"pc_reason_samples":          fmt.Sprintf(`{"long_scoreboard":%d,"selected":1,"wait":%d}`, long, 10-long),
				}})
			}
			if tt.change != nil {
				tt.change(run.Samples)
			}
			got, err := comparePairedLoadPC(run)
			if tt.change != nil {
				if got != nil || err == nil {
					t.Fatalf("malformed proof accepted: %+v, %v", got, err)
				}
			} else if err != nil || !pairedLoadPCQualified(got) {
				t.Fatalf("valid proof rejected: %+v, %v", got, err)
			}
		})
	}
}
