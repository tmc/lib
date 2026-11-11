package main

import (
	"strings"
	"testing"
)

func TestCollisions(t *testing.T) {
	for _, tt := range []struct {
		name string
		in   map[string]map[string]string
		want []string
	}{
		{
			name: "distinct argv",
			in: map[string]map[string]string{"gen": {
				"cudnn/provenance.json": "gen -api cudnn",
				"cupti/provenance.json": "gen -api cupti",
			}},
		},
		{
			name: "two packages",
			in: map[string]map[string]string{"gen": {
				"cudnn/provenance.json": "gen",
				"cupti/provenance.json": "gen",
			}},
			want: []string{"gen: 2 packages share one argv"},
		},
		{
			name: "one package",
			in: map[string]map[string]string{"gen": {
				"dcgm/provenance.json":        "gen",
				"dcgm/policy.provenance.json": "gen",
				"dcgm/fields.provenance.json": "gen",
				"nvml/provenance.json":        "gen -api nvml",
			}},
			want: []string{"gen: 3 records in one package share one argv"},
		},
		{
			name: "three records in two packages",
			in: map[string]map[string]string{"gen": {
				"dcgm/provenance.json":        "gen",
				"dcgm/policy.provenance.json": "gen",
				"nvml/provenance.json":        "gen",
			}},
			want: []string{"gen: 2 packages share one argv"},
		},
	} {
		t.Run(tt.name, func(t *testing.T) {
			got := collisions(tt.in)
			if len(got) != len(tt.want) {
				t.Fatalf("collisions = %q, want %d entries", got, len(tt.want))
			}
			for i, want := range tt.want {
				if !strings.HasPrefix(got[i], want) {
					t.Errorf("collisions[%d] = %q, want prefix %q", i, got[i], want)
				}
			}
		})
	}
}
