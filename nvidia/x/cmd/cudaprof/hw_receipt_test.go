package main

import (
	"bytes"
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof/advise"
)

const cliHealthyHWReceiptJSON = `{
  "version": 1,
  "timestamp": "2026-11-24T21:47:44Z",
  "runs": [
    {
      "device": {"node": "gpu-host-01", "gpu": 0, "name": "NVIDIA GB10"},
      "workload": "matmul",
      "windows": [{"window_index": 0, "duration_ms": 11.0, "rate": 99.6}]
    }
  ],
  "report": {
    "node_count": 1,
    "gpus": [
      {
        "device": {"node": "gpu-host-01", "gpu": 0, "name": "NVIDIA GB10"},
        "workloads": {
          "matmul": {"workload": "matmul", "window_count": 5, "median_rate": 99.6, "power_capped_pct": 0},
          "copy": {"workload": "copy", "window_count": 3, "median_rate": 223.4},
          "stream": {"workload": "stream", "window_count": 3, "median_rate": 214.3}
        }
      },
      {
        "device": {"node": "gpu-host-01", "gpu": 2, "name": "NVIDIA GB10"},
        "workloads": {
          "matmul": {"workload": "matmul", "window_count": 5, "median_rate": 99.2, "power_capped_pct": 0},
          "copy": {"workload": "copy", "window_count": 3, "median_rate": 222.9},
          "stream": {"workload": "stream", "window_count": 3, "median_rate": 213.8}
        }
      }
    ]
  }
}`

const cliSlowHWReceiptJSON = `{
  "version": 1,
  "timestamp": "2026-11-24T21:50:00Z",
  "runs": [
    {
      "device": {"node": "gpu-host-01", "gpu": 2, "name": "NVIDIA GB10"},
      "workload": "matmul",
      "windows": [{"window_index": 0, "duration_ms": 13.0, "rate": 84.0, "power_capped": true}]
    }
  ],
  "report": {
    "node_count": 1,
    "gpus": [
      {
        "device": {"node": "gpu-host-01", "gpu": 0, "name": "NVIDIA GB10"},
        "workloads": {
          "matmul": {"workload": "matmul", "window_count": 5, "median_rate": 99.6, "power_capped_pct": 0},
          "copy": {"workload": "copy", "window_count": 3, "median_rate": 223.4},
          "stream": {"workload": "stream", "window_count": 3, "median_rate": 214.3}
        }
      },
      {
        "device": {"node": "gpu-host-01", "gpu": 2, "name": "NVIDIA GB10"},
        "workloads": {
          "matmul": {"workload": "matmul", "window_count": 5, "median_rate": 84.0, "slow_pct": 15.6, "power_capped_pct": 50.0},
          "copy": {"workload": "copy", "window_count": 3, "median_rate": 222.0},
          "stream": {"workload": "stream", "window_count": 3, "median_rate": 213.0}
        },
        "flags": [
          {"device": {"node": "gpu-host-01", "gpu": 2}, "workload": "matmul", "reason": "slow", "p90_pct": 15.6, "modified_z": 10.2}
        ]
      }
    ],
    "flagged_gpus": [
      {"device": {"node": "gpu-host-01", "gpu": 2}, "workload": "matmul", "reason": "slow", "p90_pct": 15.6, "modified_z": 10.2}
    ]
  }
}`

func TestFleetHWReceiptTextJSONAndHTML(t *testing.T) {
	dir := t.TempDir()
	healthyReceipt := filepath.Join(dir, "healthy.json")
	slowReceipt := filepath.Join(dir, "slow.json")
	badReceipt := filepath.Join(dir, "bad.json")
	if err := os.WriteFile(healthyReceipt, []byte(cliHealthyHWReceiptJSON), 0600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(slowReceipt, []byte(cliSlowHWReceiptJSON), 0600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(badReceipt, []byte(`{"version": 99}`), 0600); err != nil {
		t.Fatal(err)
	}

	// Build 2 trays with TP2 as straggler (+50us).
	cap0 := writeFleetTestCapture(t, dir, "tray0.pprof", 1_000_000, 300_000, 50_000, 2)
	cap1 := writeFleetTestCapture(t, dir, "tray1.pprof", 1_000_000, 301_000, 50_000, 2)

	tests := []struct {
		name           string
		receipt        string
		wantErr        string
		wantStatus     string
		wantTextSubstr []string
		wantHTMLSubstr []string
	}{
		{
			name:       "healthy receipt classifies TP2 straggler as software/host",
			receipt:    healthyReceipt,
			wantStatus: "software/host-straggler (hardware healthy)",
			wantTextSubstr: []string{
				"Hardware Baseline (gpustraggler): healthy",
				"software/host-straggler (hardware healthy)",
				"gpu-host-01:0",
				"99.6",
				"223.4",
			},
			wantHTMLSubstr: []string{
				`id="hw-baseline"`,
				"Hardware Baseline (<code>gpustraggler</code>)",
				"software/host-straggler (hardware healthy)",
				"gpu-host-01:0",
			},
		},
		{
			name:       "slow receipt correlates TP2 straggler with GPU 2",
			receipt:    slowReceipt,
			wantStatus: "hardware-correlated",
			wantTextSubstr: []string{
				"Hardware Baseline (gpustraggler): slow+power_capped",
				"hardware-correlated",
				"TP2 -&gt; gpu-host-01:2", // checked separately in HTML; text uses ->
			},
			wantHTMLSubstr: []string{
				`id="hw-baseline"`,
				"hardware-correlated",
				"slow&#43;power_capped",
				"50.0%",
			},
		},
		{
			name:    "malformed receipt returns error",
			receipt: badReceipt,
			wantErr: "unsupported version 99",
		},
	}

	for i, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			htmlPath := filepath.Join(dir, "case_"+string(rune('0'+i))+".html")
			var out, errBuf bytes.Buffer
			err := runFleetCommand([]string{"-rank-pattern", `TP\d+`, "-hw-receipt", tc.receipt, "-html", htmlPath, cap0, cap1}, &out, &errBuf)
			if tc.wantErr != "" {
				if err == nil || !strings.Contains(err.Error(), tc.wantErr) {
					t.Fatalf("runFleetCommand err = %v, want %q", err, tc.wantErr)
				}
				return
			}
			if err != nil {
				t.Fatalf("runFleetCommand text+html: %v", err)
			}
			text := out.String()
			for _, sub := range tc.wantTextSubstr {
				sub = strings.ReplaceAll(sub, "-&gt;", "->")
				if !strings.Contains(text, sub) {
					t.Errorf("text output missing %q:\n%s", sub, text)
				}
			}
			htmlBytes, err := os.ReadFile(htmlPath)
			if err != nil {
				t.Fatal(err)
			}
			html := string(htmlBytes)
			for _, sub := range tc.wantHTMLSubstr {
				if !strings.Contains(html, sub) {
					t.Errorf("HTML output missing %q", sub)
				}
			}

			// Verify JSON mode.
			out.Reset()
			errBuf.Reset()
			if err := runFleetCommand([]string{"-rank-pattern", `TP\d+`, "-hw-receipt", tc.receipt, "-json", cap0, cap1}, &out, &errBuf); err != nil {
				t.Fatalf("runFleetCommand json: %v", err)
			}
			var rep advise.FleetReport
			if err := json.Unmarshal(out.Bytes(), &rep); err != nil {
				t.Fatalf("unmarshal fleet JSON: %v", err)
			}
			if rep.HardwareBaseline == nil || rep.HardwareBaseline.Correlation == nil {
				t.Fatalf("expected hardware_baseline and correlation in JSON: %+v", rep.HardwareBaseline)
			}
			if rep.HardwareBaseline.Correlation.Status != tc.wantStatus {
				t.Errorf("JSON correlation status = %q, want %q", rep.HardwareBaseline.Correlation.Status, tc.wantStatus)
			}
		})
	}
}

func TestGateHWReceiptCLI(t *testing.T) {
	dir := t.TempDir()
	basePath := filepath.Join(dir, "base.pprof")
	candPath := filepath.Join(dir, "cand.pprof")
	writeSingleProcessGateCapture(t, basePath, 100_000, 2, 4, false, false)
	writeSingleProcessGateCapture(t, candPath, 102_000, 2, 4, false, false)

	healthyReceipt := filepath.Join(dir, "healthy.json")
	slowReceipt := filepath.Join(dir, "slow.json")
	badReceipt := filepath.Join(dir, "bad.json")
	if err := os.WriteFile(healthyReceipt, []byte(cliHealthyHWReceiptJSON), 0600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(slowReceipt, []byte(cliSlowHWReceiptJSON), 0600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(badReceipt, []byte(`{invalid`), 0600); err != nil {
		t.Fatal(err)
	}

	tests := []struct {
		name         string
		args         []string
		wantCode     int
		wantHWStatus string
		wantSubstr   []string
	}{
		{
			name:         "omitted hw-receipt -> SKIP",
			args:         []string{"-base", basePath, "-cand", candPath, "-json"},
			wantCode:     0,
			wantHWStatus: "SKIP",
		},
		{
			name:         "healthy hw-receipt -> PASS",
			args:         []string{"-base", basePath, "-cand", candPath, "-hw-receipt", healthyReceipt, "-json"},
			wantCode:     0,
			wantHWStatus: "PASS",
			wantSubstr:   []string{`"hardware_baseline"`, `"healthy"`},
		},
		{
			name:         "slow/power-capped hw-receipt -> FAIL",
			args:         []string{"-base", basePath, "-cand", candPath, "-hw-receipt", slowReceipt, "-json"},
			wantCode:     1,
			wantHWStatus: "FAIL",
			wantSubstr:   []string{`"verdict": "FAIL"`, `"slow+power_capped"`},
		},
		{
			name:         "slow/power-capped with -allow-hw-straggler -> WARN & PASS",
			args:         []string{"-base", basePath, "-cand", candPath, "-hw-receipt", slowReceipt, "-allow-hw-straggler", "-json"},
			wantCode:     0,
			wantHWStatus: "WARN",
			wantSubstr:   []string{`"verdict": "PASS"`, `"pass": true`},
		},
		{
			name:     "malformed hw-receipt -> exit 2",
			args:     []string{"-base", basePath, "-cand", candPath, "-hw-receipt", badReceipt},
			wantCode: 2,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			var out, errBuf bytes.Buffer
			err := runGateCommand(tc.args, &out, &errBuf)
			gotCode := 0
			if err != nil {
				var ce *exitCodeError
				if errors.As(err, &ce) {
					gotCode = ce.Code
				} else {
					gotCode = 1
				}
			}
			if gotCode != tc.wantCode {
				t.Fatalf("exit code = %d (err=%v), want %d\nstdout:\n%s", gotCode, err, tc.wantCode, out.String())
			}
			if tc.wantHWStatus == "" {
				return
			}
			var rep gateReport
			if err := json.Unmarshal(out.Bytes(), &rep); err != nil {
				t.Fatalf("unmarshal gate JSON: %v\n%s", err, out.String())
			}
			var gotStatus string
			for _, c := range rep.Checks {
				if c.Name == "hw_baseline" {
					gotStatus = c.Status
					break
				}
			}
			if gotStatus != tc.wantHWStatus {
				t.Errorf("hw_baseline status = %q, want %q", gotStatus, tc.wantHWStatus)
			}
			for _, sub := range tc.wantSubstr {
				if !strings.Contains(out.String(), sub) {
					t.Errorf("JSON output missing %q", sub)
				}
			}
		})
	}
}
