package cuptix_test

import (
	"fmt"
	"reflect"
	"testing"

	"github.com/tmc/lib/nvidia/cupti"
	"github.com/tmc/lib/nvidia/x/obs/cuptix"
)

func memoryEvent(ts uint64, op cupti.ActivityMemoryOperationType) cuptix.ScopedRecord {
	return cuptix.ScopedRecord{Session: "session", Run: "run", Process: "process-generation", Record: cuptix.ActivityRecord{Kind: cupti.ActivityKindMemory2, MemoryOperation: op, MemoryKind: cupti.ActivityMemoryKindDevice, Address: 1<<63 + 1, Bytes: 1<<63 + 9, Timestamp: ts}}
}

func TestMemoryLifetimes(t *testing.T) {
	a, r := cupti.ActivityMemoryOperationTypeAllocation, cupti.ActivityMemoryOperationTypeRelease
	records := []cuptix.ScopedRecord{memoryEvent(40, r), memoryEvent(10, a), memoryEvent(20, r), memoryEvent(30, a), memoryEvent(50, a)}
	want := []cuptix.AllocationLifetime{{AllocationIndex: 1, ReleaseIndex: 2, Generation: 1}, {AllocationIndex: 3, ReleaseIndex: 0, Generation: 2}, {AllocationIndex: 4, ReleaseIndex: -1, Generation: 3}}
	got, err := cuptix.MemoryLifetimes(records)
	if err != nil || !reflect.DeepEqual(got, want) {
		t.Fatalf("lifetimes=%v err=%v", got, err)
	}
	if records[0].Record.Bytes != 1<<63+9 || records[1].Record.Timestamp != 10 {
		t.Fatal("records changed")
	}
	for _, tt := range []struct {
		name   string
		change func(*cuptix.ScopedRecord)
	}{
		{"process generation", func(r *cuptix.ScopedRecord) { r.Process = "other" }},
		{"session", func(r *cuptix.ScopedRecord) { r.Session = "other" }},
		{"run", func(r *cuptix.ScopedRecord) { r.Run = "other" }},
		{"device", func(r *cuptix.ScopedRecord) { r.Record.DeviceID++ }},
		{"context", func(r *cuptix.ScopedRecord) { r.Record.ContextID++ }},
		{"memory kind", func(r *cuptix.ScopedRecord) { r.Record.MemoryKind = cupti.ActivityMemoryKindPinned }},
		{"address", func(r *cuptix.ScopedRecord) { r.Record.Address++ }},
	} {
		t.Run(tt.name, func(t *testing.T) {
			records := []cuptix.ScopedRecord{memoryEvent(10, a), memoryEvent(20, r)}
			tt.change(&records[1])
			got, err := cuptix.MemoryLifetimes(records)
			if err != nil || len(got) != 2 || got[0].ReleaseIndex != -1 || got[1].AllocationIndex != -1 || got[1].Generation != 0 {
				t.Fatalf("cross-scope join=%v err=%v", got, err)
			}
		})
	}
}

func TestMemoryLifetimesRejectAmbiguity(t *testing.T) {
	a := cupti.ActivityMemoryOperationTypeAllocation
	for _, tt := range []struct {
		name   string
		change func(*cuptix.ScopedRecord)
	}{
		{"overlap", func(*cuptix.ScopedRecord) {}},
		{"same timestamp", func(r *cuptix.ScopedRecord) { r.Record.Timestamp = 10 }},
		{"missing timestamp", func(r *cuptix.ScopedRecord) { r.Record.Timestamp = 0 }},
		{"missing address", func(r *cuptix.ScopedRecord) { r.Record.Address = 0 }},
		{"missing scope", func(r *cuptix.ScopedRecord) { r.Process = "" }},
		{"unknown operation", func(r *cuptix.ScopedRecord) { r.Record.MemoryOperation = 99 }},
	} {
		t.Run(tt.name, func(t *testing.T) {
			records := []cuptix.ScopedRecord{memoryEvent(10, a), memoryEvent(20, a)}
			tt.change(&records[1])
			if got, err := cuptix.MemoryLifetimes(records); err == nil || got != nil {
				t.Fatalf("ambiguous lifetimes=%v err=%v", got, err)
			}
		})
	}
}

func ExampleMemoryLifetimes() {
	r := cuptix.ScopedRecord{Session: "capture", Run: "live", Process: "generation-1", Record: cuptix.ActivityRecord{Kind: cupti.ActivityKindMemory2, MemoryOperation: cupti.ActivityMemoryOperationTypeAllocation, Timestamp: 10, Address: 4096}}
	lifetimes, err := cuptix.MemoryLifetimes([]cuptix.ScopedRecord{r})
	fmt.Println(lifetimes[0].ReleaseIndex, err)
	// Output: -1 <nil>
}

func ExampleAllocationLifetime() {
	l := cuptix.AllocationLifetime{AllocationIndex: 3, ReleaseIndex: -1, Generation: 1}
	fmt.Println(l.Generation, l.ReleaseIndex)
	// Output: 1 -1
}
