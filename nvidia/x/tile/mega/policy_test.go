package mega_test

import (
	"math"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/host/taskgraph"
	"github.com/tmc/lib/nvidia/x/tile/mega"
)

func TestPolicyFor(t *testing.T) {
	dev := taskgraph.ScopeDevice
	tests := []struct {
		name  string
		tasks []taskgraph.Task
		want  mega.Policy
	}{
		{"one-task", []taskgraph.Task{{ID: "a", Scope: dev}}, mega.WavePolicy},
		{"chain", []taskgraph.Task{
			{ID: "a", Scope: dev},
			{ID: "b", Deps: []string{"a"}, Rank: 1, Scope: dev},
			{ID: "c", Deps: []string{"b"}, Rank: 2, Scope: dev},
		}, mega.WavePolicy},
		// Rank gaps do not widen a rank.
		{"sparse-ranks", []taskgraph.Task{
			{ID: "a", Scope: dev},
			{ID: "b", Deps: []string{"a"}, Rank: 5, Scope: dev},
		}, mega.WavePolicy},
		{"two-sources", []taskgraph.Task{
			{ID: "a", Scope: dev},
			{ID: "b", Scope: dev},
		}, mega.CountedPolicy},
		{"fan-out-fan-in", []taskgraph.Task{
			{ID: "a", Scope: dev},
			{ID: "b", Deps: []string{"a"}, Rank: 1, Scope: dev},
			{ID: "c", Deps: []string{"a"}, Rank: 1, Scope: dev},
			{ID: "d", Deps: []string{"b", "c"}, Rank: 2, Scope: dev},
		}, mega.CountedPolicy},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			g, err := taskgraph.New(tt.tasks)
			if err != nil {
				t.Fatal(err)
			}
			got, err := mega.PolicyFor(g)
			if err != nil {
				t.Fatalf("PolicyFor: %v", err)
			}
			if got != tt.want {
				t.Fatalf("PolicyFor = %s, want %s", got, tt.want)
			}
		})
	}
}

// TestPolicyForEmptyGraph checks that a graph with no shape is refused
// rather than given the zero Policy, which is WavePolicy.
func TestPolicyForEmptyGraph(t *testing.T) {
	for name, g := range map[string]taskgraph.Graph{
		"zero": {},
		"new":  mustGraph(t, nil),
	} {
		if p, err := mega.PolicyFor(g); err == nil {
			t.Errorf("%s: PolicyFor(empty) = %s, want error", name, p)
		}
	}
}

func mustGraph(t *testing.T, tasks []taskgraph.Task) taskgraph.Graph {
	t.Helper()
	g, err := taskgraph.New(tasks)
	if err != nil {
		t.Fatal(err)
	}
	return g
}

func TestAdmissionFromOccupancy(t *testing.T) {
	ok := mega.Occupancy{BlocksPerMultiprocessor: 6, Multiprocessors: 48, WorkerThreads: 256, SharedBytes: 4096}
	with := func(f func(*mega.Occupancy)) mega.Occupancy {
		o := ok
		f(&o)
		return o
	}
	tests := []struct {
		name string
		in   mega.Occupancy
		want mega.Admission
		err  string // substring of the refusal; empty means admitted
	}{
		{name: "measured", in: ok, want: mega.Admission{ResidentCTAs: 288, WorkerThreads: 256, SharedBytes: 4096}},
		{name: "one-block", in: mega.Occupancy{BlocksPerMultiprocessor: 1, Multiprocessors: 1, WorkerThreads: 32, SharedBytes: 1},
			want: mega.Admission{ResidentCTAs: 1, WorkerThreads: 32, SharedBytes: 1}},
		// 65535 * 65537 is exactly 2^32-1, the largest product that fits.
		{name: "largest", in: with(func(o *mega.Occupancy) { o.BlocksPerMultiprocessor, o.Multiprocessors = 65535, 65537 }),
			want: mega.Admission{ResidentCTAs: math.MaxUint32, WorkerThreads: 256, SharedBytes: 4096}},
		{name: "overflow", in: with(func(o *mega.Occupancy) { o.BlocksPerMultiprocessor, o.Multiprocessors = 65536, 65536 }), err: "overflows"},
		{name: "no-blocks", in: with(func(o *mega.Occupancy) { o.BlocksPerMultiprocessor = 0 }), err: "blocks per multiprocessor is zero"},
		{name: "no-multiprocessors", in: with(func(o *mega.Occupancy) { o.Multiprocessors = 0 }), err: "multiprocessor count is zero"},
		{name: "no-threads", in: with(func(o *mega.Occupancy) { o.WorkerThreads = 0 }), err: "worker threads is zero"},
		{name: "no-shared", in: with(func(o *mega.Occupancy) { o.SharedBytes = 0 }), err: "shared bytes is zero"},
		{name: "too-many-threads", in: with(func(o *mega.Occupancy) { o.WorkerThreads = 2048 }), err: "block thread limit"},
		{name: "unmeasured", in: mega.Occupancy{}, err: "is zero"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := mega.AdmissionFromOccupancy(tt.in)
			switch {
			case tt.err == "" && err != nil:
				t.Fatalf("AdmissionFromOccupancy: %v", err)
			case tt.err != "" && err == nil:
				t.Fatalf("AdmissionFromOccupancy(%+v) = %+v, want refusal", tt.in, got)
			case tt.err != "" && !strings.Contains(err.Error(), tt.err):
				t.Fatalf("AdmissionFromOccupancy: %v, want error containing %q", err, tt.err)
			case tt.err != "" && got != (mega.Admission{}):
				t.Fatalf("refusal returned admission %+v, want zero", got)
			case tt.err == "" && got != tt.want:
				t.Fatalf("AdmissionFromOccupancy = %+v, want %+v", got, tt.want)
			}
		})
	}
}
