package nvtelemetry

import (
	"context"
	"reflect"
	"testing"

	"github.com/tmc/lib/nvidia/nvml"
)

// fitFabric is a fabricDevice reporting a set probe state and status.
type fitFabric struct {
	uuid   string
	state  nvml.GpuFabricState
	status nvml.Result
	err    error
}

func (d *fitFabric) UUID() (string, error) { return d.uuid, nil }
func (d *fitFabric) GpuFabricInfoVWithV3Buffer(p *nvml.GpuFabricInfoV) error {
	p.State, p.Status = d.state, d.status
	return d.err
}
func (d *fitFabric) TopologyCommonAncestor(nvml.Device, *nvml.GpuTopologyLevel) error { return nil }

func fitFabricSnapshot(t *testing.T, d *fitFabric) HealthSnapshot {
	t.Helper()
	r, err := newNVMLFabricReader(d, nil, NewFakeClock(1, 1), "node", "epoch", MIGScopeDisabled, "fixture-v1", 1e9)
	if err != nil {
		t.Fatal(err)
	}
	s, err := r.Read(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	return *s
}

// withMemory returns s with a measured memory_used_bytes observation.
func withMemory(s HealthSnapshot, used uint64) HealthSnapshot {
	uuid := s.Observations[0].Reading.DeviceUUID
	s.Observations = append(s.Observations, HealthObservation{SourceID: "nvml", Class: "raw", Reading: Reading{Name: MetricMemoryUsedBytes, Unit: UnitBytes, Backend: "nvml", DeviceUUID: uuid, Evidence: EvidenceMeasured, IsInt: true, IntValue: used, Value: float64(used)}})
	return s
}

func TestCheckFitness(t *testing.T) {
	fact := []NVMLProcessFact{{PID: 7}, {PID: 7}, {PID: 9}}
	tests := []struct {
		name        string
		dev         fitDevice
		fab         *fitFabric // nil: no fabric snapshot
		mem         uint64     // if not zero, a memory_used_bytes observation
		procs       map[string][]NVMLProcessFact
		want        FitnessWant
		unfit, unkn []string
	}{
		{name: "fit", fab: &fitFabric{state: nvml.GpuFabricStateCompleted}},
		{name: "uncorrected ecc", dev: fitDevice{ecc: 3}, fab: &fitFabric{state: nvml.GpuFabricStateCompleted},
			unfit: []string{"gpu G: 3 uncorrected ECC errors since the driver loaded"}},
		{name: "retired pages", dev: fitDevice{pages: 5}, fab: &fitFabric{state: nvml.GpuFabricStateCompleted}},
		{name: "retired pages query failed", dev: fitDevice{pagesErr: nvml.ErrUnknown}, fab: &fitFabric{state: nvml.GpuFabricStateCompleted},
			unfit: []string{"gpu G: retired_pages_multiple_single_bit_ecc query failed: query_failure", "gpu G: retired_pages_double_bit_ecc query failed: query_failure"}},
		{name: "retirement pending", dev: fitDevice{pending: nvml.FeatureEnabled}, fab: &fitFabric{state: nvml.GpuFabricStateCompleted},
			unfit: []string{"gpu G: page retirement pending; reset the GPU"}},
		{name: "retirement pending unsupported", dev: fitDevice{pendErr: nvml.ErrNotSupported}, fab: &fitFabric{state: nvml.GpuFabricStateCompleted},
			unkn: []string{"gpu G: retired_pages_pending not supported"}},
		{name: "row remap pending", dev: fitDevice{remapPending: 1}, fab: &fitFabric{state: nvml.GpuFabricStateCompleted},
			unfit: []string{"gpu G: row remap pending; reset the GPU"}},
		{name: "row remap failed", dev: fitDevice{remapFailure: 1}, fab: &fitFabric{state: nvml.GpuFabricStateCompleted},
			unfit: []string{"gpu G: row remap failed"}},
		{name: "fabric not started", fab: &fitFabric{state: nvml.GpuFabricStateNotStarted},
			unfit: []string{"gpu G: fabric probe not started"}},
		{name: "fabric in progress", fab: &fitFabric{state: nvml.GpuFabricStateInProgress},
			unfit: []string{"gpu G: fabric probe in progress"}},
		{name: "fabric failed", fab: &fitFabric{state: nvml.GpuFabricStateCompleted, status: nvml.ErrUnknown},
			unfit: []string{"gpu G: fabric status 999"}},
		{name: "no fabric", fab: &fitFabric{state: nvml.GpuFabricStateNotSupported}},
		{name: "fabric unsupported", fab: &fitFabric{err: nvml.ErrNotSupported},
			unkn: []string{"gpu G: fabric_state not supported"}},
		{name: "fabric not read",
			unkn: []string{"gpu G: fabric_state not observed"}},
		{name: "lost", dev: fitDevice{lostErr: nvml.ErrGpuIsLost}, fab: &fitFabric{state: nvml.GpuFabricStateCompleted},
			unfit: []string{"gpu G: device lost"}},
		{name: "busy", fab: &fitFabric{state: nvml.GpuFabricStateCompleted}, procs: map[string][]NVMLProcessFact{"G": fact}, want: FitnessWant{Free: true},
			unfit: []string{"gpu G: process count 2"}},
		{name: "free", fab: &fitFabric{state: nvml.GpuFabricStateCompleted}, procs: map[string][]NVMLProcessFact{"G": nil}, want: FitnessWant{Free: true}},
		{name: "processes not observed", fab: &fitFabric{state: nvml.GpuFabricStateCompleted}, want: FitnessWant{Free: true},
			unfit: []string{"gpu G: processes not observed"}},
		{name: "busy not asked", fab: &fitFabric{state: nvml.GpuFabricStateCompleted}, procs: map[string][]NVMLProcessFact{"G": fact}},
		{name: "memory over", fab: &fitFabric{state: nvml.GpuFabricStateCompleted}, mem: 2 << 30, want: FitnessWant{MaxMemoryUsed: 1 << 30},
			unfit: []string{"gpu G: 2147483648 bytes of memory used, more than 1073741824"}},
		{name: "memory under", fab: &fitFabric{state: nvml.GpuFabricStateCompleted}, mem: 1 << 20, want: FitnessWant{MaxMemoryUsed: 1 << 30}},
		{name: "memory unknown", fab: &fitFabric{state: nvml.GpuFabricStateCompleted}, want: FitnessWant{MaxMemoryUsed: 1 << 30},
			unfit: []string{"gpu G: memory used unknown"}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			tt.dev.uuid = "G"
			s := fitHealth(t, &tt.dev)
			if tt.mem != 0 {
				s = withMemory(s, tt.mem)
			}
			health := []HealthSnapshot{s}
			if tt.fab != nil {
				tt.fab.uuid = "G"
				health = append(health, fitFabricSnapshot(t, tt.fab))
			}
			got := CheckFitness(health, tt.procs, tt.want)
			want := Fitness{Unfit: tt.unfit, Unknown: tt.unkn}
			if !reflect.DeepEqual(got, want) {
				t.Errorf("CheckFitness = %#v, want %#v", got, want)
			}
			if got.Fit() != (len(tt.unfit) == 0) {
				t.Errorf("Fit() = %v with unfit %q", got.Fit(), got.Unfit)
			}
		})
	}
}

func TestCheckFitnessGPUs(t *testing.T) {
	if got := CheckFitness(nil, nil, FitnessWant{}); got.Fit() || !reflect.DeepEqual(got.Unfit, []string{"no GPUs"}) {
		t.Errorf("no snapshots: %#v", got)
	}
	good := fitHealth(t, &fitDevice{uuid: "A"})
	bad := fitHealth(t, &fitDevice{uuid: "B", pending: nvml.FeatureEnabled})
	fabA := fitFabricSnapshot(t, &fitFabric{uuid: "A", state: nvml.GpuFabricStateCompleted})
	fabB := fitFabricSnapshot(t, &fitFabric{uuid: "B", state: nvml.GpuFabricStateCompleted})
	got := CheckFitness([]HealthSnapshot{bad, fabB, good, fabA}, nil, FitnessWant{})
	want := Fitness{Unfit: []string{"gpu B: page retirement pending; reset the GPU"}}
	if !reflect.DeepEqual(got, want) {
		t.Errorf("two GPUs = %#v, want %#v", got, want)
	}
}
