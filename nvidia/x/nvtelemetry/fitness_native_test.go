package nvtelemetry

import (
	"context"
	"encoding/json"
	"os"
	"testing"

	"github.com/tmc/lib/nvidia/nvml"
)

// TestCheckFitnessNative reads every GPU through NVMLHealthReader and
// NVMLFabricReader, adds the compute processes and memory used, and logs the
// snapshots and verdict. It asserts only that each GPU yields a
// retired_pages_pending observation; the verdict depends on the host.
func TestCheckFitnessNative(t *testing.T) {
	if os.Getenv("NVTELEMETRY_NATIVE_TEST") != "1" {
		t.Skip("set NVTELEMETRY_NATIVE_TEST=1 under gpu-lock to read a real GPU")
	}
	if os.Getenv("GPU_LOCK_HELD") == "" && os.Getenv("NVTELEMETRY_ALLOW_UNLOCKED") != "1" {
		t.Fatal("NVTELEMETRY_NATIVE_TEST=1 requires running under gpu-lock (GPU_LOCK_HELD must be set)")
	}
	if err := nvml.Init(); err != nil {
		t.Fatal(err)
	}
	defer nvml.Shutdown()
	n, err := nvml.DeviceGetCount()
	if err != nil {
		t.Fatal(err)
	}
	ctx := context.Background()
	var health []HealthSnapshot
	procs := make(map[string][]NVMLProcessFact)
	for i := range n {
		d, err := nvml.NewDeviceByIndex(i)
		if err != nil {
			t.Fatal(err)
		}
		hr, err := NewNVMLHealthReader(d, RealClock{}, "node", "epoch", MIGScopeUnknown, nil)
		if err != nil {
			t.Fatal(err)
		}
		hs, err := hr.Read(ctx)
		if err != nil {
			t.Fatal(err)
		}
		found := false
		for _, o := range hs.Observations {
			found = found || o.Reading.Name == "retired_pages_pending"
		}
		if !found {
			t.Errorf("gpu %d: no retired_pages_pending observation", i)
		}
		uuid := hs.Observations[0].Reading.DeviceUUID
		if mem, err := d.MemoryInfo(); err != nil {
			t.Logf("gpu %d: memory info: %v", i, err)
		} else {
			hs.Observations = append(hs.Observations, HealthObservation{SourceID: "nvml", Class: "raw", Reading: Reading{Name: MetricMemoryUsedBytes, Unit: UnitBytes, Backend: "nvml", DeviceUUID: uuid, Evidence: EvidenceMeasured, IsInt: true, IntValue: mem.Used, Value: float64(mem.Used)}})
		}
		health = append(health, *hs)
		fr, err := NewNVMLFabricReader(d, nil, RealClock{}, "node", "epoch", MIGScopeUnknown, 1e9)
		if err != nil {
			t.Fatal(err)
		}
		fs, err := fr.Read(ctx)
		if err != nil {
			t.Fatal(err)
		}
		health = append(health, *fs)
		buf := make([]nvml.ProcessInfo, 256)
		if k, err := d.ComputeRunningProcessesInto(buf); err != nil {
			t.Logf("gpu %d: compute processes: %v", i, err)
		} else {
			procs[uuid] = []NVMLProcessFact{}
			for _, p := range buf[:k] {
				procs[uuid] = append(procs[uuid], NVMLProcessFact{PID: p.Pid})
			}
		}
	}
	for _, s := range health {
		for _, o := range s.Observations {
			r := o.Reading
			t.Logf("%s %s=%d evidence=%s unavailable=%q native=%q", o.Scope, r.Name, r.IntValue, r.Evidence, r.UnavailableReason, o.NativeError)
		}
	}
	f := CheckFitness(health, procs, FitnessWant{Free: true, MaxMemoryUsed: 1 << 40})
	b, _ := json.MarshalIndent(f, "", "  ")
	t.Logf("fit=%v\n%s", f.Fit(), b)
}
