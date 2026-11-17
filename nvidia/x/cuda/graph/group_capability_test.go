package graph_test

import (
	"errors"
	"math"
	"reflect"
	"strings"
	"sync"
	"testing"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda/graph"
	"github.com/tmc/lib/nvidia/x/isa/devicetable"
)

func groupCapabilityRecord(t *testing.T) devicetable.Architecture {
	t.Helper()
	record, ok := devicetable.Lookup("sm_121")
	if !ok {
		t.Fatal("missing recorded sm_121 device")
	}
	attrs := make(map[string]devicetable.Value, len(record.Attributes))
	for name, v := range record.Attributes {
		attrs[name] = v
	}
	record.Attributes = attrs
	if record.Probe != nil {
		probe := *record.Probe
		record.Probe = &probe
	}
	return record
}

func capabilityWarp(t *testing.T) graph.Group {
	t.Helper()
	warp, err := graph.NewGroup(graph.Warp, driver.Dim3{X: 32, Y: 1, Z: 1})
	if err != nil {
		t.Fatal(err)
	}
	return warp
}

func TestCapabilityRecordedFixture(t *testing.T) {
	warp := capabilityWarp(t)
	for _, target := range []string{"sm_121", "sm_121a"} {
		t.Run(target, func(t *testing.T) {
			record := groupCapabilityRecord(t)
			before := groupCapabilityRecord(t)
			f, err := graph.GenerateReductionFixtureWithCapability(warp, target, record)
			if err != nil {
				t.Fatal(err)
			}
			original, err := graph.GenerateReductionFixtureForTarget(warp, target)
			if err != nil || !reflect.DeepEqual(f, original) {
				t.Fatal("capability consumer changed the actual generated fixture", err)
			}
			if err := f.ValidateCapability(record); err != nil {
				t.Fatal(err)
			}
			if f.Target != target || !strings.Contains(f.Source, "warp_reduce_sum<float>") || !strings.Contains(f.Source, "__shfl_down_sync") || !strings.Contains(f.Source, "target="+target) {
				t.Fatal("not the target's actual warp reduction source")
			}
			if f.Launch.Block != (driver.Dim3{X: 32, Y: 1, Z: 1}) || f.Launch.Grid != (driver.Dim3{X: 1, Y: 1, Z: 1}) || f.Launch.Cluster != (driver.Dim3{}) {
				t.Fatal("changed generated launch", f.Launch)
			}
			if !reflect.DeepEqual(record, before) {
				t.Fatal("admission mutated the capability record")
			}
		})
	}
}

func TestCapabilityRecordRefusals(t *testing.T) {
	warp := capabilityWarp(t)
	for _, tt := range []struct {
		name   string
		change func(*devicetable.Architecture)
		want   error
	}{
		{"absent", func(r *devicetable.Architecture) { *r = devicetable.Architecture{} }, graph.ErrCapabilityAbsent},
		{"entire record unverified", func(r *devicetable.Architecture) {
			r.Probe = nil
			r.Attributes = map[string]devicetable.Value{
				"warpSize":           {Value: 32, Source: devicetable.Unverified, Note: "not measured"},
				"maxThreadsPerBlock": {Value: 1024, Source: devicetable.Unverified, Note: "not measured"},
			}
		}, graph.ErrCapabilityUnverified},
		{"other architecture", func(r *devicetable.Architecture) { r.Architecture = "sm_100" }, graph.ErrCapabilityInvalid},
		{"suffix is not an architecture", func(r *devicetable.Architecture) { r.Architecture = "sm_121a" }, graph.ErrCapabilityInvalid},
		{"other compute capability", func(r *devicetable.Architecture) { r.Probe.ComputeCapability = "9.0" }, graph.ErrCapabilityInvalid},
		{"noncanonical compute capability", func(r *devicetable.Architecture) { r.Probe.ComputeCapability = "12.01" }, graph.ErrCapabilityInvalid},
		{"no probe", func(r *devicetable.Architecture) { r.Probe = nil }, graph.ErrCapabilityInvalid},
		{"no host", func(r *devicetable.Architecture) { r.Probe.Host = "" }, graph.ErrCapabilityInvalid},
		{"no tool", func(r *devicetable.Architecture) { r.Probe.Tool = "" }, graph.ErrCapabilityInvalid},
		{"no date", func(r *devicetable.Architecture) { r.Probe.ProbedAt = "" }, graph.ErrCapabilityInvalid},
		{"no attributes", func(r *devicetable.Architecture) { r.Attributes = nil }, graph.ErrCapabilityInvalid},
	} {
		t.Run(tt.name, func(t *testing.T) {
			record := groupCapabilityRecord(t)
			tt.change(&record)
			assertCapabilityRefusal(t, warp, record, tt.want)
		})
	}
	for _, name := range []string{"warpSize", "maxThreadsPerBlock"} {
		for _, tt := range []struct {
			name   string
			change func(devicetable.Value) devicetable.Value
			want   error
		}{
			{"unverified", func(v devicetable.Value) devicetable.Value {
				v.Source, v.Instrument, v.Note = devicetable.Unverified, "", "not measured"
				return v
			}, graph.ErrCapabilityUnverified},
			{"derived", func(v devicetable.Value) devicetable.Value {
				v.Source, v.Instrument, v.Note = devicetable.Derived, "", "test derivation, not a direct probe"
				return v
			}, graph.ErrCapabilityUnverified},
			{"unverified placeholder", func(v devicetable.Value) devicetable.Value {
				v.Value, v.Source, v.Instrument, v.Note = 0, devicetable.Unverified, "", "not measured"
				return v
			}, graph.ErrCapabilityUnverified},
			{"invalid source", func(v devicetable.Value) devicetable.Value { v.Source = ""; return v }, graph.ErrCapabilityInvalid},
			{"no instrument", func(v devicetable.Value) devicetable.Value { v.Instrument = ""; return v }, graph.ErrCapabilityInvalid},
			{"not a device instrument", func(v devicetable.Value) devicetable.Value { v.Instrument = "ptxas -arch=sm_121a"; return v }, graph.ErrCapabilityInvalid},
			{"wrong device attribute", func(v devicetable.Value) devicetable.Value { v.Instrument = "DevAttrClockRate"; return v }, graph.ErrCapabilityInvalid},
			{"unverified with instrument", func(v devicetable.Value) devicetable.Value {
				v.Source, v.Note = devicetable.Unverified, "not measured"
				return v
			}, graph.ErrCapabilityInvalid},
			{"zero", func(v devicetable.Value) devicetable.Value { v.Value = 0; return v }, graph.ErrCapabilityInvalid},
			{"negative", func(v devicetable.Value) devicetable.Value { v.Value = -1; return v }, graph.ErrCapabilityInvalid},
		} {
			t.Run(name+"/"+tt.name, func(t *testing.T) {
				record := groupCapabilityRecord(t)
				record.Attributes[name] = tt.change(record.Attributes[name])
				assertCapabilityRefusal(t, warp, record, tt.want)
			})
		}
		t.Run(name+"/missing", func(t *testing.T) {
			record := groupCapabilityRecord(t)
			delete(record.Attributes, name)
			assertCapabilityRefusal(t, warp, record, graph.ErrCapabilityAbsent)
		})
	}
}

func assertCapabilityRefusal(t *testing.T, warp graph.Group, record devicetable.Architecture, want error) {
	t.Helper()
	// Generation must actually consume the record, not return unchecked source
	// while leaving validation as an unused helper.
	f, err := graph.GenerateReductionFixtureWithCapability(warp, "sm_121a", record)
	if !errors.Is(err, want) || !reflect.DeepEqual(f, graph.Fixture{}) {
		t.Fatalf("generation returned fixture %v, error %v; want empty fixture and %v", f, err, want)
	}
	original, err := graph.GenerateReductionFixtureForTarget(warp, "sm_121a")
	if err != nil {
		t.Fatal(err)
	}
	if err := original.ValidateCapability(record); !errors.Is(err, want) {
		t.Fatalf("direct admission error %v, want %v", err, want)
	}
}

func TestCapabilityMeasuredLimits(t *testing.T) {
	// All changed values below are controlled host mutations, not device facts.
	warp := capabilityWarp(t)
	for _, tt := range []struct {
		name  string
		warp  int64
		limit int64
		want  error
	}{
		{"exact block threshold", 32, 32, nil},
		{"below block threshold", 32, 31, graph.ErrCapabilityUnsupported},
		{"large positive limit", 32, math.MaxInt64, nil},
		{"smaller warp", 16, 1024, graph.ErrCapabilityUnsupported},
		{"larger warp", 64, 1024, graph.ErrCapabilityUnsupported},
		{"large warp", math.MaxInt64, 1024, graph.ErrCapabilityUnsupported},
	} {
		t.Run(tt.name, func(t *testing.T) {
			record := groupCapabilityRecord(t)
			v := record.Attributes["warpSize"]
			v.Value = tt.warp
			record.Attributes["warpSize"] = v
			v = record.Attributes["maxThreadsPerBlock"]
			v.Value = tt.limit
			record.Attributes["maxThreadsPerBlock"] = v
			f, err := graph.GenerateReductionFixtureWithCapability(warp, "sm_121a", record)
			if tt.want != nil {
				if !errors.Is(err, tt.want) || !reflect.DeepEqual(f, graph.Fixture{}) {
					t.Fatal("did not refuse measured incompatible limits", err)
				}
			} else if err != nil || f.Source == "" {
				t.Fatal("rejected supported declared limits", err)
			}
		})
	}
}

func TestCapabilityAssemblerIsNotDeviceEvidence(t *testing.T) {
	warp := capabilityWarp(t)
	feature, ok := devicetable.LookupTarget("sm_100a")
	if !ok {
		t.Fatal("missing assembler feature control")
	}
	if supported, err := feature.Supports("tcgen05"); err != nil || !supported {
		t.Fatal("assembler positive control changed", supported, err)
	}
	record, ok := devicetable.Lookup("sm_100a")
	if ok {
		t.Fatal("source-pinned absence control changed; refresh the fixture")
	}
	f, err := graph.GenerateReductionFixtureForTarget(warp, "sm_100a")
	if err != nil || f.Source == "" || f.ValidateLaunch() != nil {
		t.Fatal("legacy source-only compatibility changed", err)
	}
	if err := f.ValidateCapability(record); !errors.Is(err, graph.ErrCapabilityAbsent) || errors.Is(err, graph.ErrCapabilityUnsupported) {
		t.Fatal("assembler acceptance or missing device record became device support", err)
	}
	f, err = graph.GenerateReductionFixtureWithCapability(warp, "sm_100a", record)
	if !errors.Is(err, graph.ErrCapabilityAbsent) || f.Source != "" {
		t.Fatal("returned capability-admitted source without device data", err)
	}
	legacy, err := graph.GenerateReductionFixture(warp)
	if err != nil || legacy.Target != "sm_90" || legacy.Source == "" {
		t.Fatal("legacy default source-only compatibility changed", err)
	}
	if err := legacy.ValidateCapability(groupCapabilityRecord(t)); !errors.Is(err, graph.ErrCapabilityInvalid) {
		t.Fatal("default target borrowed a different architecture's limits", err)
	}
}

func TestCapabilityLaunchAdmission(t *testing.T) {
	warp := capabilityWarp(t)
	record := groupCapabilityRecord(t)
	for _, tt := range []struct {
		name   string
		change func(*graph.Fixture)
	}{
		{"block shape", func(f *graph.Fixture) { f.Launch.Block.X = 64 }},
		{"grid shape", func(f *graph.Fixture) { f.Launch.Grid.X = 2 }},
		{"cluster", func(f *graph.Fixture) { f.Launch.Cluster = driver.Dim3{X: 1, Y: 1, Z: 1} }},
		{"unknown target", func(f *graph.Fixture) { f.Target = "sm_999a" }},
		{"wrong group", func(f *graph.Fixture) { f.Group = graph.Group{} }},
	} {
		t.Run(tt.name, func(t *testing.T) {
			f, err := graph.GenerateReductionFixtureWithCapability(warp, "sm_121a", record)
			if err != nil {
				t.Fatal(err)
			}
			tt.change(&f)
			if err := f.ValidateCapability(record); err == nil {
				t.Fatal("capability record bypassed actual fixture launch validation")
			}
		})
	}
	for _, target := range []string{"sm_999a", "SM_121a", "sm_121a\n"} {
		f, err := graph.GenerateReductionFixtureWithCapability(warp, target, record)
		if err == nil || f.Source != "" {
			t.Fatal("capability admission widened the exact emitter target set", target)
		}
	}
}

func TestCapabilityConcurrentReaders(t *testing.T) {
	warp := capabilityWarp(t)
	record := groupCapabilityRecord(t)
	f, err := graph.GenerateReductionFixtureWithCapability(warp, "sm_121a", record)
	if err != nil {
		t.Fatal(err)
	}
	var wg sync.WaitGroup
	for range 16 {
		wg.Go(func() {
			for range 8 {
				if err := f.ValidateCapability(record); err != nil {
					t.Error(err)
				}
			}
		})
	}
	wg.Wait()
	if !reflect.DeepEqual(record, groupCapabilityRecord(t)) {
		t.Fatal("concurrent admission mutated record")
	}
}
