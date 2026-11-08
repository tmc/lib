package main

import (
	"bytes"
	"context"
	"encoding/json"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cudacollective"
)

func TestGINCommand(t *testing.T) {
	tests := []struct {
		name       string
		args       []string
		wantErr    bool
		wantSubstr []string
	}{
		{
			name:       "help",
			args:       []string{"-h"},
			wantSubstr: []string{"usage: cudaprof gin"},
		},
		{
			name: "default_healthy_rails_text",
			args: []string{},
			wantSubstr: []string{
				"SelectedTransport",
				"ncclgin",
				"ActiveRails",
				"[0 1 2 3]",
				"DegradedRails",
				"[]",
				"EffectiveBwGBps",
				"200.0",
				"FallbackReason",
				"none",
				"RMASteps",
				"7",
			},
		},
		{
			name: "partial_degraded_and_stalled",
			args: []string{"-ranks", "4", "-op", "allreduce", "-rails", "4", "-stalled", "1", "-degraded", "1"},
			wantSubstr: []string{
				"SelectedTransport",
				"ncclgin",
				"ActiveRails",
				"[2 3]",
				"DegradedRails",
				"[1]",
				"EffectiveBwGBps",
				"100.0",
				"RMASteps",
				"3",
			},
		},
		{
			name: "degraded_only_fallback_reason",
			args: []string{"-ranks", "4", "-op", "reducescatter", "-rails", "3", "-stalled", "1", "-degraded", "2"},
			wantSubstr: []string{
				"SelectedTransport",
				"ncclgin",
				"ActiveRails",
				"[1 2]",
				"DegradedRails",
				"[1 2]",
				"EffectiveBwGBps",
				"25.0",
				"FallbackReason",
				"gin_degraded_rails_only",
				"RMASteps",
				"3",
			},
		},
		{
			name: "all_stalled_transport_fallback",
			args: []string{"-ranks", "4", "-op", "allgather", "-rails", "2", "-stalled", "2"},
			wantSubstr: []string{
				"SelectedTransport",
				"nvlshm",
				"EffectiveBwGBps",
				"0.0",
				"FallbackReason",
				"all_gin_rails_stalled",
				"RMASteps",
				"0",
			},
		},
		{
			name:    "invalid_op",
			args:    []string{"-op", "broadcast"},
			wantErr: true,
		},
		{
			name:    "invalid_ranks",
			args:    []string{"-ranks", "0"},
			wantErr: true,
		},
		{
			name:    "invalid_rail_counts",
			args:    []string{"-rails", "2", "-stalled", "2", "-degraded", "1"},
			wantErr: true,
		},
		{
			name:       "gin_type_gdaki",
			args:       []string{"-gin-type", "gdaki", "-ranks", "4", "-rails", "2"},
			wantSubstr: []string{"SelectedTransport", "ncclgin"},
		},
		{
			name:       "gin_type_proxy",
			args:       []string{"-gin-type", "proxy", "-ranks", "4", "-rails", "2"},
			wantSubstr: []string{"SelectedTransport", "ncclgin"},
		},
		{
			name:    "gin_type_none_unsupported",
			args:    []string{"-gin-type", "none"},
			wantErr: true,
		},
		{
			name:    "gin_type_invalid",
			args:    []string{"-gin-type", "unknown"},
			wantErr: true,
		},
		{
			name:    "unexpected_positional_arg",
			args:    []string{"extra"},
			wantErr: true,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			var out, errBuf bytes.Buffer
			err := cmdGIN(context.Background(), &out, &errBuf, tc.args)
			if (err != nil) != tc.wantErr {
				t.Fatalf("cmdGIN(%v) error = %v, wantErr %v (out=%s)", tc.args, err, tc.wantErr, out.String())
			}
			if tc.name == "gin_type_none_unsupported" {
				if !strings.Contains(err.Error(), "unsupported") || !strings.Contains(errBuf.String(), "unsupported") {
					t.Fatalf("cmdGIN(-gin-type none) err=%v stderr=%q, want 'unsupported' in both", err, errBuf.String())
				}
			}
			got := out.String()
			for _, sub := range tc.wantSubstr {
				if !strings.Contains(got, sub) {
					t.Errorf("output missing %q:\n%s", sub, got)
				}
			}
		})
	}

	// Verify -json output schema round-trip for healthy and stalled plans.
	var jsonBuf bytes.Buffer
	if err := cmdGIN(context.Background(), &jsonBuf, &bytes.Buffer{}, []string{"-ranks", "4", "-rails", "2", "-json"}); err != nil {
		t.Fatalf("cmdGIN -json: %v", err)
	}
	var rep GINReport
	if err := json.Unmarshal(jsonBuf.Bytes(), &rep); err != nil {
		t.Fatalf("unmarshal GINReport: %v", err)
	}
	if rep.SelectedTransport != cudacollective.TransportTypeGIN || len(rep.ActiveRails) != 2 || rep.EffectiveBwGBps != 100.0 || rep.RMASteps != 3 {
		t.Fatalf("unexpected GINReport: %+v", rep)
	}
}
