package cudagreen_test

import (
	"bytes"
	"encoding/binary"
	"fmt"
	"reflect"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cudagreen"
	"github.com/tmc/lib/nvidia/x/cudaprofile"
	"github.com/tmc/lib/nvidia/x/cudaprofile/iket"
)

const (
	ringHeaderSize  = 32
	ringCounterSize = 8
	ringSeal        = 0x4c414553 // "SEAL"
)

// recordRingEvent writes e into a cudaprofile binary ring buffer b in the same
// layout as cudaprofile.cuh's cudaprofile_record: ring = e.SM % rings,
// incrementing the ring's 64-bit counter and sealing the 32-byte slot.
// It returns the byte offset of the written 32-byte event slot.
func recordRingEvent(t *testing.T, b []byte, e cudaprofile.Event) int {
	t.Helper()
	le := binary.LittleEndian
	rings := int(le.Uint32(b[8:]))
	capacity := int(le.Uint32(b[12:]))
	r := int(e.SM) % rings
	counterOff := ringHeaderSize + ringCounterSize*r
	slot := le.Uint64(b[counterOff:])
	if slot >= uint64(capacity) {
		t.Fatalf("ring %d overflow (slot %d >= capacity %d)", r, slot, capacity)
	}
	le.PutUint64(b[counterOff:], slot+1)
	slotOff := ringHeaderSize + ringCounterSize*rings + (r*capacity+int(slot))*cudaprofile.EventSize
	s := b[slotOff : slotOff+cudaprofile.EventSize]
	le.PutUint64(s[0:], e.Start)
	le.PutUint64(s[8:], e.End)
	le.PutUint32(s[16:], e.SM)
	le.PutUint32(s[20:], e.Block)
	le.PutUint16(s[24:], e.ID)
	le.PutUint16(s[26:], e.Warp)
	le.PutUint32(s[28:], ringSeal)
	return slotOff
}

func TestVerifyGreenContextSMIsolation(t *testing.T) {
	tests := []struct {
		name         string
		trace        *cudaprofile.Trace
		idPartitions map[uint16]string
		want         *cudagreen.SMIsolationReport
		wantErr      bool
	}{
		{
			name:         "nil_trace",
			trace:        nil,
			idPartitions: map[uint16]string{1: "decode"},
			wantErr:      true,
		},
		{
			name:         "empty_events",
			trace:        &cudaprofile.Trace{},
			idPartitions: map[uint16]string{1: "decode"},
			wantErr:      true,
		},
		{
			name: "empty_id_partitions",
			trace: &cudaprofile.Trace{
				Events: []cudaprofile.Event{{Start: 10, End: 20, SM: 0, Block: 0, Warp: 0, ID: 1}},
			},
			idPartitions: nil,
			wantErr:      true,
		},
		{
			name: "no_matching_events",
			trace: &cudaprofile.Trace{
				Events: []cudaprofile.Event{{Start: 10, End: 20, SM: 0, Block: 0, Warp: 0, ID: 99}},
			},
			idPartitions: map[uint16]string{1: "decode"},
			wantErr:      true,
		},
		{
			name: "strictly_disjoint_partitions",
			trace: &cudaprofile.Trace{
				Events: []cudaprofile.Event{
					{Start: 100, End: 200, SM: 2, Block: 0, Warp: 0, ID: 1},
					{Start: 110, End: 210, SM: 0, Block: 1, Warp: 0, ID: 1},
					{Start: 120, End: 220, SM: 2, Block: 0, Warp: 1, ID: 1},
					{Start: 105, End: 250, SM: 10, Block: 0, Warp: 0, ID: 2},
					{Start: 115, End: 260, SM: 8, Block: 1, Warp: 0, ID: 2},
					{Start: 125, End: 270, SM: 10, Block: 1, Warp: 1, ID: 3},
				},
			},
			idPartitions: map[uint16]string{
				1: "decode",
				2: "prefill",
				3: "prefill",
			},
			want: &cudagreen.SMIsolationReport{
				PartitionSMs: map[string][]uint32{
					"decode":  {0, 2},
					"prefill": {8, 10},
				},
				SharedSMs:        []uint32{},
				StrictlyIsolated: true,
			},
		},
		{
			name: "overlapping_sm_sets",
			trace: &cudaprofile.Trace{
				Events: []cudaprofile.Event{
					{Start: 100, End: 200, SM: 0, Block: 0, Warp: 0, ID: 1},
					{Start: 110, End: 210, SM: 4, Block: 1, Warp: 0, ID: 1},
					{Start: 105, End: 250, SM: 4, Block: 0, Warp: 0, ID: 2},
					{Start: 115, End: 260, SM: 8, Block: 1, Warp: 0, ID: 2},
					{Start: 120, End: 270, SM: 0, Block: 0, Warp: 0, ID: 3},
				},
			},
			idPartitions: map[uint16]string{
				1: "decode",
				2: "prefill",
				3: "comm",
			},
			want: &cudagreen.SMIsolationReport{
				PartitionSMs: map[string][]uint32{
					"decode":  {0, 4},
					"prefill": {4, 8},
					"comm":    {0},
				},
				SharedSMs:        []uint32{0, 4},
				StrictlyIsolated: false,
			},
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got, err := cudagreen.VerifyGreenContextSMIsolation(tc.trace, tc.idPartitions)
			if (err != nil) != tc.wantErr {
				t.Fatalf("VerifyGreenContextSMIsolation() error = %v, wantErr %v", err, tc.wantErr)
			}
			if tc.wantErr {
				return
			}
			if !reflect.DeepEqual(got, tc.want) {
				t.Errorf("VerifyGreenContextSMIsolation() = %+v, want %+v", got, tc.want)
			}
		})
	}
}

func TestCheckGreenIsolationRingBuffer(t *testing.T) {
	cfg := cudaprofile.Config{Rings: 8, Capacity: 4}
	buf, err := cudaprofile.NewBuffer(cfg)
	if err != nil {
		t.Fatalf("NewBuffer: %v", err)
	}

	// Populate binary ring slots with %smid values:
	// - "decode" partition (ID 1, region "decode_step") is allowed SMs [0, 8).
	// - "prefill" partition (ID 2, region "prefill_mma") is allowed SMs [8, 16).
	recordRingEvent(t, buf, cudaprofile.Event{Start: 1000, End: 1400, SM: 0, Block: 0, Warp: 0, ID: 1})
	mutateSlotOff := recordRingEvent(t, buf, cudaprofile.Event{Start: 1050, End: 1450, SM: 3, Block: 1, Warp: 2, ID: 1})
	recordRingEvent(t, buf, cudaprofile.Event{Start: 1020, End: 2400, SM: 8, Block: 0, Warp: 0, ID: 2})
	recordRingEvent(t, buf, cudaprofile.Event{Start: 1100, End: 2500, SM: 11, Block: 2, Warp: 1, ID: 2})

	names := map[uint16]string{
		1: "decode_step",
		2: "prefill_mma",
	}
	rules := map[uint16]cudagreen.GreenIsolationRule{
		1: {
			Partition:   "decode",
			Region:      "decode_step",
			AllowedMask: cudagreen.Range(0, 8),
		},
		2: {
			Partition:   "prefill",
			Region:      "prefill_mma",
			AllowedMask: cudagreen.Range(8, 8),
		},
	}

	t.Run("clean_control", func(t *testing.T) {
		tr, err := cudaprofile.Decode(buf)
		if err != nil {
			t.Fatalf("Decode(clean): %v", err)
		}
		it, err := iket.FromSpanTrace(tr, "green_megakernel", [3]int{4, 1, 1}, [3]int{128, 1, 1}, names)
		if err != nil {
			t.Fatalf("FromSpanTrace(clean): %v", err)
		}
		if err := it.Validate(); err != nil {
			t.Fatalf("Trace.Validate(clean): %v", err)
		}
		rep, viols, err := cudagreen.CheckGreenIsolation(tr, rules)
		if err != nil {
			t.Fatalf("CheckGreenIsolation(clean): %v", err)
		}
		if len(viols) != 0 || !rep.StrictlyIsolated || len(rep.SharedSMs) != 0 {
			t.Fatalf("CheckGreenIsolation(clean): got Isolated=%v SharedSMs=%v Violations=%+v, want 0 violations",
				rep.StrictlyIsolated, rep.SharedSMs, viols)
		}
	})

	t.Run("mutated_out_of_partition_sm", func(t *testing.T) {
		// Mutate the second decode_step event's %smid in the binary ring slot
		// from SM 3 to SM 19 (19 % 8 == 3, same ring 3, outside decode's [0, 8)).
		mutated := bytes.Clone(buf)
		binary.LittleEndian.PutUint32(mutated[mutateSlotOff+16:], 19)

		tr, err := cudaprofile.Decode(mutated)
		if err != nil {
			t.Fatalf("Decode(mutated): %v", err)
		}
		it, err := iket.FromSpanTrace(tr, "green_megakernel", [3]int{4, 1, 1}, [3]int{128, 1, 1}, names)
		if err != nil {
			t.Fatalf("FromSpanTrace(mutated): %v", err)
		}
		if err := it.Validate(); err != nil {
			t.Fatalf("Trace.Validate(mutated): %v", err)
		}
		rep, viols, err := cudagreen.CheckGreenIsolation(tr, rules)
		if err != nil {
			t.Fatalf("CheckGreenIsolation(mutated): %v", err)
		}
		if len(viols) != 1 || rep.StrictlyIsolated {
			t.Fatalf("CheckGreenIsolation(mutated ring): got %d violations (StrictlyIsolated=%v), want 1 violation for SM 19 outside partition \"decode\"",
				len(viols), rep.StrictlyIsolated)
		}
		v := viols[0]
		if v.SM != 19 || v.Partition != "decode" || v.Region != "decode_step" || v.Block != 1 || v.Warp != 2 {
			t.Fatalf("violation = %+v, want SM=19 Partition=\"decode\" Region=\"decode_step\" Block=1 Warp=2", v)
		}
		msg := v.String()
		for _, wantSub := range []string{`partition "decode"`, `region "decode_step"`, "block=1", "warp=2", "SM 19"} {
			if !strings.Contains(msg, wantSub) {
				t.Errorf("violation.String() = %q, missing %q", msg, wantSub)
			}
		}
	})
}

func TestCheckGreenIsolationRejectsInvalidInput(t *testing.T) {
	ev := cudaprofile.Event{Start: 10, End: 20, SM: 0, Block: 0, Warp: 0, ID: 1}
	validTrace := &cudaprofile.Trace{Events: []cudaprofile.Event{ev}}
	validRules := map[uint16]cudagreen.GreenIsolationRule{
		1: {Partition: "decode", Region: "decode_step", AllowedSMs: []uint32{0, 1}},
	}

	if _, _, err := cudagreen.CheckGreenIsolation(nil, validRules); err == nil {
		t.Error("expected error for nil trace")
	}
	if _, _, err := cudagreen.CheckGreenIsolation(&cudaprofile.Trace{}, validRules); err == nil {
		t.Error("expected error for empty trace events")
	}
	if _, _, err := cudagreen.CheckGreenIsolation(validTrace, nil); err == nil {
		t.Error("expected error for nil rules")
	}
	if _, _, err := cudagreen.CheckGreenIsolation(validTrace, map[uint16]cudagreen.GreenIsolationRule{
		1: {Partition: "", AllowedSMs: []uint32{0}},
	}); err == nil {
		t.Error("expected error for empty partition name")
	}
	if _, _, err := cudagreen.CheckGreenIsolation(validTrace, map[uint16]cudagreen.GreenIsolationRule{
		1: {Partition: "decode"},
	}); err == nil {
		t.Error("expected error for empty allowed SM set")
	}
	if _, _, err := cudagreen.CheckGreenIsolation(validTrace, map[uint16]cudagreen.GreenIsolationRule{
		2: {Partition: "prefill", AllowedSMs: []uint32{8}},
	}); err == nil {
		t.Error("expected error for unmapped event ID")
	}
}

func ExampleVerifyGreenContextSMIsolation() {
	trace := &cudaprofile.Trace{
		Events: []cudaprofile.Event{
			{Start: 1000, End: 1400, SM: 0, Block: 0, Warp: 0, ID: 1},
			{Start: 1000, End: 1420, SM: 1, Block: 1, Warp: 0, ID: 1},
			{Start: 1010, End: 1900, SM: 8, Block: 0, Warp: 0, ID: 2},
			{Start: 1010, End: 1920, SM: 9, Block: 1, Warp: 0, ID: 2},
		},
	}
	idPartitions := map[uint16]string{
		1: "decode",
		2: "prefill",
	}

	rep, err := cudagreen.VerifyGreenContextSMIsolation(trace, idPartitions)
	if err != nil {
		panic(err)
	}
	fmt.Printf("isolated=%v decode=%v prefill=%v shared=%v\n",
		rep.StrictlyIsolated, rep.PartitionSMs["decode"], rep.PartitionSMs["prefill"], rep.SharedSMs)
	// Output:
	// isolated=true decode=[0 1] prefill=[8 9] shared=[]
}

func ExampleCheckGreenIsolation() {
	trace := &cudaprofile.Trace{
		Events: []cudaprofile.Event{
			{Start: 1000, End: 1400, SM: 0, Block: 0, Warp: 0, ID: 1},
			{Start: 1010, End: 1900, SM: 8, Block: 0, Warp: 0, ID: 2},
		},
	}
	rules := map[uint16]cudagreen.GreenIsolationRule{
		1: {Partition: "decode", Region: "decode_step", AllowedMask: cudagreen.Range(0, 8)},
		2: {Partition: "prefill", Region: "prefill_mma", AllowedMask: cudagreen.Range(8, 8)},
	}

	rep, viols, err := cudagreen.CheckGreenIsolation(trace, rules)
	if err != nil {
		panic(err)
	}
	fmt.Printf("isolated=%v violations=%d\n", rep.StrictlyIsolated, len(viols))
	// Output:
	// isolated=true violations=0
}
