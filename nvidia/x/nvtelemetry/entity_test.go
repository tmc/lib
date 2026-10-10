package nvtelemetry

import (
	"bytes"
	"fmt"
	"io"
	"os"
	"strings"
	"sync"
	"testing"

	"github.com/tmc/lib/nvidia/nvml"
	"github.com/tmc/lib/nvidia/x/cudaworkload"
)

func entityAssignment() EntityAssignment {
	return EntityAssignment{Process: EntityProcess{Process: cudaworkload.ProcessGenID{PID: 12, Generation: 400}, BootID: "boot", NodeID: "node", PIDNamespace: "pid:[1]", NamespacePIDs: []uint32{12, 2}, HasExecGeneration: true}, Device: DeviceMetadata{UUID: "GPU-a"}, Owner: EntityOwner{PodUID: "uid-a"}, Source: "allocation-authority", SourceRevision: "fixture-v1", Authoritative: true, State: "assigned", ClockDomain: "monotonic", ClockEpoch: "boot", StartNanos: 0, EndNanos: 100, Sharing: "time_slice"}
}

func TestEntityPublicConsumer(t *testing.T) {
	a := entityAssignment()
	b := a
	b.Owner.PodUID = "uid-b"
	var buf bytes.Buffer
	if err := WriteEntityExport(&buf, EntityExport{1, []EntityAssignment{a, b}}); err != nil {
		t.Fatal(err)
	}
	e, err := ReadEntityExport(&buf)
	if err != nil {
		t.Fatal(err)
	}
	r, err := EntityRelationships(e.Assignments, "GPU-a", "monotonic", "boot", 50)
	if err != nil || len(r) != 2 {
		t.Fatalf("overlapping relationships: %v %v", r, err)
	}
	for _, at := range []int64{-1, 100} {
		r, err := EntityRelationships(e.Assignments, "GPU-a", "monotonic", "boot", at)
		if err != nil || len(r) != 0 {
			t.Fatal("half-open interval")
		}
	}
	r, err = EntityRelationships(e.Assignments, "GPU-a", "monotonic", "other-boot", 50)
	if err != nil || len(r) != 0 {
		t.Fatal("cross epoch join")
	}
	a.Authoritative = false
	r, err = EntityRelationships([]EntityAssignment{a}, "GPU-a", "monotonic", "boot", 50)
	if err != nil || len(r) != 0 {
		t.Fatal("self report promoted")
	}
}

func TestEntityReaderNegativeControls(t *testing.T) {
	for _, s := range []string{`{"version":1,"version":1,"assignments":[]}`, `{"version":1,"Version":1,"assignments":[]}`, `{"version":2,"assignments":[]}`, `{"version":1,"assignments":[],"extra":true}`, `{"version":1,"assignments":[]} {}`, strings.Repeat("[", 33) + strings.Repeat("]", 33)} {
		if _, err := ReadEntityExport(strings.NewReader(s)); err == nil {
			t.Fatalf("accepted %s", s)
		}
	}
	a := entityAssignment()
	a.EndNanos = 0
	var b bytes.Buffer
	if err := WriteEntityExport(&b, EntityExport{1, []EntityAssignment{a}}); err == nil || b.Len() != 0 {
		t.Fatal("invalid assignment emitted")
	}
	if _, err := ReadEntityExport(io.LimitReader(strings.NewReader(strings.Repeat(" ", entityMaxBytes+1)), entityMaxBytes+1)); err == nil {
		t.Fatal("oversize accepted")
	}
}

func TestEntityValidation(t *testing.T) {
	for _, tt := range []struct {
		name   string
		mutate func(*EntityAssignment)
	}{
		{"zero-start containment", func(a *EntityAssignment) { a.EndNanos = 0 }},
		{"missing provenance", func(a *EntityAssignment) { a.SourceRevision = "" }},
		{"unknown exec with value", func(a *EntityAssignment) { a.Process.HasExecGeneration = false; a.Process.ExecGeneration = 1 }},
		{"mig missing epoch", func(a *EntityAssignment) { a.Sharing = "mig" }},
		{"mps role without sharing", func(a *EntityAssignment) { a.MPSRole = "client" }},
	} {
		t.Run(tt.name, func(t *testing.T) {
			a := entityAssignment()
			tt.mutate(&a)
			if err := a.Validate(); err == nil {
				t.Fatal("invalid assignment accepted")
			}
		})
	}
	a := entityAssignment()
	a.Sharing = "mig"
	a.MIGConfigurationEpoch = "config-1"
	a.Device.MIGScope = MIGScopeMIGInstance
	a.Device.MIGParentUUID = "GPU-parent"
	if err := a.Validate(); err != nil {
		t.Fatal(err)
	}
	a = entityAssignment()
	a.Sharing = "mps"
	a.MPSRole = "client"
	a.MPSServer = &a.Process
	if err := a.Validate(); err != nil {
		t.Fatal(err)
	}
}

func TestEntityGenerationCache(t *testing.T) {
	c, err := NewEntityCache(1, 10)
	if err != nil {
		t.Fatal(err)
	}
	a := entityAssignment()
	if err := c.Put([]EntityAssignment{a}, 0); err != nil {
		t.Fatal(err)
	}
	for _, tt := range []struct {
		name   string
		mutate func(*EntityAssignment)
	}{
		{"pid reuse", func(a *EntityAssignment) { a.Process.Process.Generation++ }},
		{"exec", func(a *EntityAssignment) { a.Process.ExecGeneration++ }},
		{"restart", func(a *EntityAssignment) { a.Process.BootID = "new" }},
		{"namespace", func(a *EntityAssignment) { a.Process.PIDNamespace = "pid:[2]" }},
		{"mig reconfiguration", func(a *EntityAssignment) { a.MIGConfigurationEpoch = "new" }},
		{"unknown exec", func(a *EntityAssignment) { a.Process.HasExecGeneration = false }},
	} {
		t.Run(tt.name, func(t *testing.T) {
			q := a
			tt.mutate(&q)
			if len(c.Get(q, 1)) != 0 {
				t.Fatal("stale exact join")
			}
		})
	}
	got := c.Get(a, 1)
	got[0].Process.NamespacePIDs[0] = 99
	if c.Get(a, 1)[0].Process.NamespacePIDs[0] != 12 {
		t.Fatal("cache aliased")
	}
	if len(c.Get(a, 10)) != 0 {
		t.Fatal("ttl not enforced")
	}
	a.EndNanos = 3
	if err := c.Put([]EntityAssignment{a}, 0); err != nil {
		t.Fatal(err)
	}
	if len(c.Get(a, 3)) != 0 {
		t.Fatal("completion not expired")
	}
	if err := (&EntityCache{}).Put([]EntityAssignment{a}, 0); err == nil {
		t.Fatal("zero cache accepted")
	}
	var wg sync.WaitGroup
	for range 8 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for range 30 {
				_ = c.Put([]EntityAssignment{a}, 0)
				c.Get(a, 1)
			}
		}()
	}
	wg.Wait()
	c.Clear()
	if len(c.Get(a, 1)) != 0 {
		t.Fatal("clear failed")
	}
}

func TestProcEntity(t *testing.T) {
	stat := "12 (worker ) nested) S 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 400"
	f, err := ReadProcEntity(strings.NewReader(stat), strings.NewReader("NSpid:\t12\t2\t1\n"), strings.NewReader("0::/pod/spoofed-name\n"), "boot", "node", "pid:[1]")
	if err != nil {
		t.Fatal(err)
	}
	if f.StartTimeTicks != 400 || len(f.Process.NamespacePIDs) != 3 || f.Process.HasExecGeneration {
		t.Fatalf("facts=%+v", f)
	}
	for _, bad := range []string{"NSpid: 99 2\n", "NSpid: 12 bad\n", "NSpid: 12\nNSpid: 12\n"} {
		if _, err := ReadProcEntity(strings.NewReader(stat), strings.NewReader(bad), strings.NewReader(""), "boot", "node", "pid:[1]"); err == nil {
			t.Fatal("invalid namespace accepted")
		}
	}
}

func TestVendorExportReaders(t *testing.T) {
	s := EntitySnapshot{SourceRevision: "fixture-revision", NodeID: "node", ClockDomain: "monotonic", ClockEpoch: "boot", StartNanos: 0, EndNanos: 100}
	p := `{"podResources":[{"namespace":"ns-a","name":"same","containers":[{"name":"app","devices":[{"resourceName":"nvidia.com/gpu","deviceIds":["opaque-id"]}]}]},{"namespace":"ns-b","name":"same","containers":[{"name":"app","devices":[{"resourceName":"nvidia.com/gpu","deviceIds":["opaque-id"]}]}]}]}`
	allocations, err := ReadPodResourcesJSON(strings.NewReader(p), s)
	if err != nil || len(allocations) != 2 {
		t.Fatalf("allocations %v %v", allocations, err)
	}
	if allocations[0].Namespace == allocations[1].Namespace {
		t.Fatal("duplicate names collapsed")
	}
	for _, bad := range []string{`{}`, `{"podResources":null}`, strings.ReplaceAll(p, `["opaque-id"]`, `["opaque-id","opaque-id"]`), `{"podResources":[],"podResources":[]}`} {
		if _, err := ReadPodResourcesJSON(strings.NewReader(bad), s); err == nil {
			t.Fatal("invalid pod export accepted")
		}
	}
	j := `{"jobs":[{"job_id":42,"job_state":["RUNNING"],"nodes":"node[1-2]","tres_alloc_str":"gres/gpu=2"},{"job_id":43,"job_state":["COMPLETED"]}]}`
	jobs, err := ReadSlurmSqueueJSON(strings.NewReader(j), s)
	if err != nil || len(jobs) != 1 || jobs[0].JobID != "42" {
		t.Fatalf("jobs %v %v", jobs, err)
	}
	for _, bad := range []string{`{"SLURM_JOB_ID":"42"}`, `{"jobs":[{"job_id":0}]}`, `{"jobs":[{"job_id":1.5}]}`, `{"jobs":[{"job_id":4294967296}]}`} {
		if _, err := ReadSlurmSqueueJSON(strings.NewReader(bad), s); err == nil {
			t.Fatal("spoofed or invalid scheduler accepted")
		}
	}
}

func TestEntityDocumentedFixtures(t *testing.T) {
	s := EntitySnapshot{SourceRevision: "synthetic-schema-fixtures-v1", NodeID: "node", ClockDomain: "monotonic", ClockEpoch: "boot", EndNanos: 100}
	p, err := os.Open("testdata/entity/podresources-v1.json")
	if err != nil {
		t.Fatal(err)
	}
	defer p.Close()
	allocations, err := ReadPodResourcesJSON(p, s)
	if err != nil || len(allocations) != 2 || allocations[0].Namespace == allocations[1].Namespace {
		t.Fatalf("pod fixture: %v %v", allocations, err)
	}
	j, err := os.Open("testdata/entity/squeue-v0.0.43.json")
	if err != nil {
		t.Fatal(err)
	}
	defer j.Close()
	jobs, err := ReadSlurmSqueueJSON(j, s)
	if err != nil || len(jobs) != 1 || jobs[0].JobID != "42" {
		t.Fatalf("slurm fixture: %v %v", jobs, err)
	}
}

func TestNVMLProcessFacts(t *testing.T) {
	s := EntitySnapshot{SourceRevision: "nvml-v3-fixture", ClockDomain: "monotonic", ClockEpoch: "boot", StartNanos: 0, EndNanos: 100}
	processes := []nvml.ProcessInfo{{Pid: 12, UsedGpuMemory: ^uint64(0), GpuInstanceId: ^uint32(0), ComputeInstanceId: ^uint32(0)}}
	f, err := AdaptNVMLProcesses(DeviceMetadata{UUID: "GPU-a"}, processes, "nvml_mps_compute_v3", s)
	if err != nil {
		t.Fatal(err)
	}
	if f[0].HasUsedMemory || f[0].HasGPUInstanceID || f[0].HasComputeInstanceID {
		t.Fatal("sentinel promoted")
	}
	processes[0].UsedGpuMemory = 0
	processes[0].GpuInstanceId = 0
	f, err = AdaptNVMLProcesses(DeviceMetadata{UUID: "GPU-a"}, processes, "nvml_compute_v3", s)
	if err != nil || !f[0].HasUsedMemory || !f[0].HasGPUInstanceID {
		t.Fatal("measured zero lost")
	}
	p := processes[0]
	p.GpuInstanceId = 1
	f, err = AdaptNVMLProcesses(DeviceMetadata{UUID: "GPU-a"}, append(processes, p), "nvml_compute_v3", s)
	if err != nil || len(f) != 2 {
		t.Fatalf("process across MIG instances: %v %v", f, err)
	}
}

func FuzzReadEntityExport(f *testing.F) {
	f.Add(`{"version":1,"assignments":[]}`)
	f.Add(`{"version":1,"version":1}`)
	f.Fuzz(func(t *testing.T, s string) {
		if len(s) > entityMaxBytes+1 {
			t.Skip()
		}
		e, err := ReadEntityExport(strings.NewReader(s))
		if err == nil {
			var b bytes.Buffer
			if err := WriteEntityExport(&b, e); err != nil {
				t.Fatal(err)
			}
			if _, err := ReadEntityExport(&b); err != nil {
				t.Fatal(err)
			}
		}
	})
}

func ExampleAdaptNVMLProcesses() {
	s := EntitySnapshot{SourceRevision: "synthetic-v3", ClockDomain: "monotonic", ClockEpoch: "boot", EndNanos: 1}
	f, err := AdaptNVMLProcesses(DeviceMetadata{UUID: "GPU-a"}, []nvml.ProcessInfo{{Pid: 12, UsedGpuMemory: ^uint64(0), GpuInstanceId: ^uint32(0), ComputeInstanceId: ^uint32(0)}}, "nvml_compute_v3", s)
	if err != nil {
		panic(err)
	}
	fmt.Println(f[0].PID, f[0].HasUsedMemory)
	// Output: 12 false
}
