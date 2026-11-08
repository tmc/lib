package main

import (
	"bytes"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cuptiactivity"
)

func TestCollectorConfigFlags(t *testing.T) {
	t.Run("export_default_yaml_roundtrips_through_validate_config", func(t *testing.T) {
		var exported bytes.Buffer
		if err := runCollectorConfigCLI([]string{"-export-default-config"}, strings.NewReader(""), &exported); err != nil {
			t.Fatalf("-export-default-config failed: %v", err)
		}
		if exported.Len() == 0 {
			t.Fatal("-export-default-config emitted empty output")
		}

		cfgPath := filepath.Join(t.TempDir(), "collector.yaml")
		if err := os.WriteFile(cfgPath, exported.Bytes(), 0o600); err != nil {
			t.Fatal(err)
		}
		var out bytes.Buffer
		if err := runCollectorConfigCLI([]string{"-validate-config", cfgPath}, strings.NewReader(""), &out); err != nil {
			t.Fatalf("-validate-config on default YAML failed: %v\nYAML:\n%s", err, exported.String())
		}
		if err := runCollectorConfigCLI([]string{"-config", cfgPath, "-validate-config"}, strings.NewReader(""), &out); err != nil {
			t.Fatalf("-config <path> -validate-config failed: %v", err)
		}
	})

	t.Run("export_default_json_roundtrips_through_validate_config", func(t *testing.T) {
		cfgPath := filepath.Join(t.TempDir(), "collector.json")
		var out bytes.Buffer
		if err := runCollectorConfigCLI([]string{"-export-default-config", cfgPath}, strings.NewReader(""), &out); err != nil {
			t.Fatalf("-export-default-config json failed: %v", err)
		}
		if err := runCollectorConfigCLI([]string{"-validate-config", cfgPath}, strings.NewReader(""), &out); err != nil {
			t.Fatalf("-validate-config on default JSON failed: %v", err)
		}
	})

	t.Run("corrupted_and_invalid_configs_fail_validate_config", func(t *testing.T) {
		cases := []struct {
			name    string
			content string
			wantSub string
		}{
			{
				name: "unknown_field_yaml",
				content: `version: 1
mode: activity
typo_field: 1
`,
				wantSub: `unknown field "typo_field"`,
			},
			{
				name: "unknown_nested_field_yaml",
				content: `version: 1
mode: activity
activity:
  buffer_bytes: 1048576
  typo_nested: 42
`,
				wantSub: `unknown field "typo_nested"`,
			},
			{
				name:    "unknown_field_json",
				content: `{"version": 1, "mode": "activity", "typo_field": 1}`,
				wantSub: `unknown field "typo_field"`,
			},
			{
				name: "negative_max_buffer_bytes_yaml",
				content: `version: 1
mode: activity
max_buffer_bytes: -1
`,
				wantSub: "max_buffer_bytes",
			},
			{
				name:    "negative_max_buffer_bytes_json",
				content: `{"version": 1, "mode": "activity", "max_buffer_bytes": -1}`,
				wantSub: "max_buffer_bytes",
			},
			{
				name: "negative_activity_buffer_bytes",
				content: `version: 1
mode: activity
activity:
  buffer_bytes: -8
`,
				wantSub: "activity.buffer_bytes",
			},
			{
				name: "non_multiple_of_eight_buffer_bytes",
				content: `version: 1
mode: activity
max_buffer_bytes: 1023
`,
				wantSub: "max_buffer_bytes",
			},
			{
				name: "non_positive_ring_slots",
				content: `version: 1
mode: activity
ring_slots: 0
`,
				wantSub: "ring_slots",
			},
			{
				name: "invalid_firewall_category",
				content: `version: 1
mode: activity
activity:
  driver_api_firewall:
    - op: exclude
      categories: [InvalidCategoryName]
`,
				wantSub: "unknown category",
			},
			{
				name: "blind_firewall_excludes_launches",
				content: `version: 1
mode: activity
activity:
  driver_api_firewall:
    - op: exclude
      categories: [Launch, Getters, Setters]
`,
				wantSub: "blind driver API firewall",
			},
			{
				name: "invalid_collector_mode",
				content: `version: 1
mode: bogus_mode
`,
				wantSub: "invalid collector mode",
			},
		}

		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				p := filepath.Join(t.TempDir(), "bad.yaml")
				if err := os.WriteFile(p, []byte(tc.content), 0o600); err != nil {
					t.Fatal(err)
				}
				var out bytes.Buffer
				err := runCollectorConfigCLI([]string{"-validate-config", p}, strings.NewReader(""), &out)
				if err == nil {
					t.Fatalf("expected -validate-config to fail for %s, but it succeeded", tc.name)
				}
				var exitErr *exitCodeError
				if !errors.As(err, &exitErr) || exitErr.Code == 0 {
					t.Fatalf("expected non-zero exitCodeError, got %T (%v)", err, err)
				}
				if !strings.Contains(err.Error(), tc.wantSub) {
					t.Fatalf("error %q does not contain expected substring %q", err.Error(), tc.wantSub)
				}
			})
		}
	})

	t.Run("capture_config_flag_and_firewall_integration", func(t *testing.T) {
		cfgYAML := `version: 1
mode: pcsampling
max_buffer_bytes: 33554432
ring_slots: 8192
activity:
  buffer_bytes: 2097152
  max_buffer_bytes: 33554432
  max_buffers: 32
  max_records: 250000
  flush_interval_ms: 25
  trace_runtime_api: true
  trace_driver_api: true
  graph_trace: envelope
  memsets: true
  driver_api_firewall:
    - op: exclude
      categories: [Getters, Setters]
    - op: include
      names: [cuStreamIsCapturing]
pc_sampling:
  enabled: true
  period: 12
limits:
  max_journal_records: 500000
  capture_file_bytes: 67108864
  capture_total_bytes: 268435456
`
		cfgPath := filepath.Join(t.TempDir(), "capture.yaml")
		if err := os.WriteFile(cfgPath, []byte(cfgYAML), 0o600); err != nil {
			t.Fatal(err)
		}

		opts, err := parseCaptureArgs([]string{"--no-inject", "--config", cfgPath, "--max-records", "750000", "--", "true"})
		if err != nil {
			t.Fatalf("parseCaptureArgs with --config failed: %v", err)
		}
		if !opts.PCSampling || opts.PCSamplingPeriod != 12 {
			t.Errorf("PCSampling=(%v, %d), want (true, 12)", opts.PCSampling, opts.PCSamplingPeriod)
		}
		if !opts.Memsets || opts.GraphTrace != "envelope" {
			t.Errorf("Memsets=%v GraphTrace=%q, want true, envelope", opts.Memsets, opts.GraphTrace)
		}
		// CLI flag --max-records 750000 overrides config's 500000.
		if opts.MaxJournalRecords != 750000 {
			t.Errorf("MaxJournalRecords = %d, want 750000 (CLI override)", opts.MaxJournalRecords)
		}
		if opts.APIFirewall == nil || !opts.APIFirewall.Allow("cuStreamIsCapturing") || opts.APIFirewall.Allow("cuCtxGetCurrent") {
			t.Errorf("unexpected APIFirewall behavior from config: %+v", opts.APIFirewall)
		}

		// Verify filterCaptureDriverAPIs accounting and blind control.
		res := captureResult{
			Activities: []captureActivity{
				{Subtype: "kernel", Name: "gemm", Correlation: 10},
			},
			APIRecords: []captureAPI{
				{Domain: "driver", CallbackID: 1, Correlation: 1},
				{Domain: "driver", CallbackID: 2, Correlation: 2},
				{Domain: "driver", CallbackID: 3, Correlation: 10},
			},
		}
		resolve := func(cbid uint32) (string, error) {
			switch cbid {
			case 1:
				return "cuCtxGetCurrent", nil
			case 2:
				return "cuStreamIsCapturing", nil
			case 3:
				return "cuLaunchKernel", nil
			default:
				return "", errors.New("unknown")
			}
		}
		filtered, err := filterCaptureDriverAPIs(res, opts.APIFirewall, resolve)
		if err != nil {
			t.Fatalf("filterCaptureDriverAPIs: %v", err)
		}
		if filtered.TotalDriverAPIs != 3 || filtered.KeptDriverAPIs != 2 || filtered.DroppedDriverAPIs != 1 {
			t.Fatalf("filtered stats: total=%d kept=%d dropped=%d", filtered.TotalDriverAPIs, filtered.KeptDriverAPIs, filtered.DroppedDriverAPIs)
		}

		blindFW, _, err := parseAPIFirewallSpec("exclude:all")
		if err != nil {
			t.Fatalf("parseAPIFirewallSpec: %v", err)
		}
		if _, err := filterCaptureDriverAPIs(res, blindFW, resolve); !errors.Is(err, cuptiactivity.ErrBlindAPIFirewall) {
			t.Fatalf("filterCaptureDriverAPIs(blind) = %v, want %v", err, cuptiactivity.ErrBlindAPIFirewall)
		}
	})
}
