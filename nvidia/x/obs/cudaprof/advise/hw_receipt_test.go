package advise

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

const testHealthyHWReceiptJSON = `{
  "version": 1,
  "timestamp": "2026-11-24T21:47:44Z",
  "runs": [
    {
      "device": {"node": "node0", "gpu": 0, "name": "NVIDIA GB10", "uuid": "GPU-0000"},
      "workload": "matmul",
      "windows": [{"window_index": 0, "duration_ms": 11.0, "rate": 99.6}]
    },
    {
      "device": {"node": "node0", "gpu": 2, "name": "NVIDIA GB10", "uuid": "GPU-0002"},
      "workload": "matmul",
      "windows": [{"window_index": 0, "duration_ms": 11.1, "rate": 99.1}]
    }
  ],
  "report": {
    "node_count": 1,
    "gpus": [
      {
        "device": {"node": "node0", "gpu": 0, "name": "NVIDIA GB10", "uuid": "GPU-0000"},
        "workloads": {
          "matmul": {"workload": "matmul", "window_count": 5, "median_rate": 99.6, "power_capped_pct": 0},
          "copy": {"workload": "copy", "window_count": 3, "median_rate": 223.4},
          "stream": {"workload": "stream", "window_count": 3, "median_rate": 214.3, "unsteady_pct": 1.54, "unsteady_z": 8.41}
        },
        "flags": [
          {"device": {"node": "node0", "gpu": 0}, "workload": "stream", "reason": "unsteady", "p90_pct": 1.54, "modified_z": 8.41, "detail": "p90 +1.54% vs own median"}
        ]
      },
      {
        "device": {"node": "node0", "gpu": 2, "name": "NVIDIA GB10", "uuid": "GPU-0002"},
        "workloads": {
          "matmul": {"workload": "matmul", "window_count": 5, "median_rate": 99.1, "power_capped_pct": 0},
          "copy": {"workload": "copy", "window_count": 3, "median_rate": 222.8},
          "stream": {"workload": "stream", "window_count": 3, "median_rate": 214.0}
        }
      }
    ]
  }
}`

const testSlowPowerCappedHWReceiptJSON = `{
  "version": 1,
  "timestamp": "2026-11-24T21:50:00Z",
  "runs": [
    {
      "device": {"node": "node0", "gpu": 0, "name": "NVIDIA H100"},
      "workload": "matmul",
      "windows": [{"window_index": 0, "duration_ms": 5.0, "rate": 820.0}]
    },
    {
      "device": {"node": "node0", "gpu": 2, "name": "NVIDIA H100"},
      "workload": "matmul",
      "windows": [{"window_index": 0, "duration_ms": 5.6, "rate": 730.0, "power_capped": true}]
    }
  ],
  "report": {
    "node_count": 1,
    "gpus": [
      {
        "device": {"node": "node0", "gpu": 0, "name": "NVIDIA H100"},
        "workloads": {
          "matmul": {"workload": "matmul", "window_count": 5, "median_rate": 820.0, "power_capped_pct": 0},
          "copy": {"workload": "copy", "window_count": 3, "median_rate": 2900.0},
          "stream": {"workload": "stream", "window_count": 3, "median_rate": 2850.0}
        }
      },
      {
        "device": {"node": "node0", "gpu": 2, "name": "NVIDIA H100"},
        "workloads": {
          "matmul": {"workload": "matmul", "window_count": 5, "median_rate": 730.0, "slow_pct": 11.2, "power_capped_pct": 60.0},
          "copy": {"workload": "copy", "window_count": 3, "median_rate": 2890.0},
          "stream": {"workload": "stream", "window_count": 3, "median_rate": 2840.0}
        },
        "flags": [
          {"device": {"node": "node0", "gpu": 2}, "workload": "matmul", "reason": "slow", "p90_pct": 11.2, "modified_z": 9.4, "detail": "p90 +11.2% slower than node median"}
        ]
      }
    ],
    "flagged_gpus": [
      {"device": {"node": "node0", "gpu": 2}, "workload": "matmul", "reason": "slow", "p90_pct": 11.2, "modified_z": 9.4}
    ]
  }
}`

const testRunsOnlyHWReceiptJSON = `{
  "version": 1,
  "runs": [
    {
      "device": {"node": "dgx0", "gpu": 0, "name": "NVIDIA GB10"},
      "workload": "matmul",
      "windows": [
        {"window_index": 0, "duration_ms": 11.0, "rate": 98.0, "power_capped": true},
        {"window_index": 1, "duration_ms": 11.0, "rate": 100.0, "power_capped": false}
      ]
    },
    {
      "device": {"node": "dgx0", "gpu": 0, "name": "NVIDIA GB10"},
      "workload": "copy",
      "windows": [{"window_index": 0, "duration_ms": 9.6, "rate": 220.0}]
    }
  ]
}`

func TestHWReceiptParseAndErrors(t *testing.T) {
	tests := []struct {
		name           string
		payload        string
		wantErr        string
		wantGPUs       int
		wantHealthy    bool
		wantSlow       int
		wantPowerCap   int
		wantUnsteady   int
		wantVerdict    string
		wantMatmulGPU0 float64
	}{
		{
			name:           "healthy with unsteady stream note",
			payload:        testHealthyHWReceiptJSON,
			wantGPUs:       2,
			wantHealthy:    true,
			wantSlow:       0,
			wantPowerCap:   0,
			wantUnsteady:   1,
			wantVerdict:    "healthy (unsteady)",
			wantMatmulGPU0: 99.6,
		},
		{
			name:           "slow and power-capped GPU",
			payload:        testSlowPowerCappedHWReceiptJSON,
			wantGPUs:       2,
			wantHealthy:    false,
			wantSlow:       1,
			wantPowerCap:   1,
			wantUnsteady:   0,
			wantVerdict:    "slow+power_capped",
			wantMatmulGPU0: 820.0,
		},
		{
			name:           "runs-only without report derives rates and power-cap",
			payload:        testRunsOnlyHWReceiptJSON,
			wantGPUs:       1,
			wantHealthy:    false,
			wantSlow:       0,
			wantPowerCap:   1,
			wantUnsteady:   0,
			wantVerdict:    "power_capped",
			wantMatmulGPU0: 99.0,
		},
		{
			name:    "empty receipt",
			payload: "   ",
			wantErr: "empty receipt",
		},
		{
			name:    "malformed json",
			payload: "{not json",
			wantErr: "invalid JSON",
		},
		{
			name:    "unsupported version",
			payload: `{"version": 2, "runs": []}`,
			wantErr: "unsupported version 2",
		},
		{
			name:    "no runs or gpus",
			payload: `{"version": 1, "runs": []}`,
			wantErr: "no runs or report GPUs",
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			gpus, err := ParseHWReceipt([]byte(tc.payload), tc.name+".json")
			if tc.wantErr != "" {
				if err == nil || !strings.Contains(err.Error(), tc.wantErr) {
					t.Fatalf("ParseHWReceipt error = %v, want substring %q", err, tc.wantErr)
				}
				return
			}
			if err != nil {
				t.Fatalf("ParseHWReceipt unexpected error: %v", err)
			}
			sum := SummarizeHWReceipts([]string{tc.name + ".json"}, gpus)
			if sum.GPUCount != tc.wantGPUs {
				t.Errorf("GPUCount = %d, want %d", sum.GPUCount, tc.wantGPUs)
			}
			if sum.Healthy != tc.wantHealthy {
				t.Errorf("Healthy = %t, want %t", sum.Healthy, tc.wantHealthy)
			}
			if sum.SlowCount != tc.wantSlow {
				t.Errorf("SlowCount = %d, want %d", sum.SlowCount, tc.wantSlow)
			}
			if sum.PowerCappedCount != tc.wantPowerCap {
				t.Errorf("PowerCappedCount = %d, want %d", sum.PowerCappedCount, tc.wantPowerCap)
			}
			if sum.UnsteadyCount != tc.wantUnsteady {
				t.Errorf("UnsteadyCount = %d, want %d", sum.UnsteadyCount, tc.wantUnsteady)
			}
			if sum.Verdict != tc.wantVerdict {
				t.Errorf("Verdict = %q, want %q", sum.Verdict, tc.wantVerdict)
			}
			if tc.wantMatmulGPU0 > 0 && sum.GPUs[0].MatmulTFLOPS != tc.wantMatmulGPU0 {
				t.Errorf("GPU[0].MatmulTFLOPS = %.1f, want %.1f", sum.GPUs[0].MatmulTFLOPS, tc.wantMatmulGPU0)
			}
		})
	}
}

func TestHWReceiptCorrelationAndTable(t *testing.T) {
	healthyGPUs, err := ParseHWReceipt([]byte(testHealthyHWReceiptJSON), "healthy.json")
	if err != nil {
		t.Fatal(err)
	}
	healthySum := SummarizeHWReceipts([]string{"healthy.json"}, healthyGPUs)

	slowGPUs, err := ParseHWReceipt([]byte(testSlowPowerCappedHWReceiptJSON), "slow.json")
	if err != nil {
		t.Fatal(err)
	}
	slowSum := SummarizeHWReceipts([]string{"slow.json"}, slowGPUs)

	tests := []struct {
		name        string
		base        *HWBaselineSummary
		stragglers  []StragglerCount
		wantStatus  string
		wantSubstr  string
	}{
		{
			name:       "straggler on healthy hardware -> software/host-straggler",
			base:       healthySum,
			stragglers: []StragglerCount{{Rank: "TP2", Count: 5, Share: 1.0}},
			wantStatus: "software/host-straggler (hardware healthy)",
			wantSubstr: "TP2",
		},
		{
			name:       "straggler TP2 matches slow GPU 2 -> hardware-correlated",
			base:       slowSum,
			stragglers: []StragglerCount{{Rank: "TP2", Count: 5, Share: 1.0}},
			wantStatus: "hardware-correlated",
			wantSubstr: "TP2 -> node0:2",
		},
		{
			name:       "straggler TP1 does not match slow GPU 2 -> hardware-degraded",
			base:       slowSum,
			stragglers: []StragglerCount{{Rank: "TP1", Count: 5, Share: 1.0}},
			wantStatus: "hardware-degraded",
			wantSubstr: "node0:2",
		},
		{
			name:       "no trace straggler on healthy hardware",
			base:       healthySum,
			stragglers: nil,
			wantStatus: "healthy",
			wantSubstr: "no slow/power-capped GPUs",
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got := tc.base.CorrelateStragglers(tc.stragglers)
			if got.Correlation == nil {
				t.Fatalf("expected Correlation to be populated")
			}
			if got.Correlation.Status != tc.wantStatus {
				t.Errorf("Correlation.Status = %q, want %q", got.Correlation.Status, tc.wantStatus)
			}
			if !strings.Contains(got.Correlation.Detail, tc.wantSubstr) {
				t.Errorf("Correlation.Detail = %q, want substring %q", got.Correlation.Detail, tc.wantSubstr)
			}
			tbl := got.Table()
			if !strings.Contains(tbl, "Hardware Baseline (gpustraggler):") || !strings.Contains(tbl, tc.wantStatus) {
				t.Errorf("Table() missing baseline or correlation:\n%s", tbl)
			}
		})
	}
}

func TestLoadHWBaselineFiles(t *testing.T) {
	dir := t.TempDir()
	p1 := filepath.Join(dir, "healthy.json")
	p2 := filepath.Join(dir, "slow.json")
	if err := os.WriteFile(p1, []byte(testHealthyHWReceiptJSON), 0600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(p2, []byte(testSlowPowerCappedHWReceiptJSON), 0600); err != nil {
		t.Fatal(err)
	}
	sum, err := LoadHWBaseline([]string{p1, p2})
	if err != nil {
		t.Fatalf("LoadHWBaseline: %v", err)
	}
	if sum.GPUCount != 4 || sum.SlowCount != 1 || sum.PowerCappedCount != 1 || sum.Healthy {
		t.Fatalf("unexpected combined summary: %+v", sum)
	}
}
