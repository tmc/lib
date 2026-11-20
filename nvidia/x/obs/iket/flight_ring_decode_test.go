package iket_test

import (
	"errors"
	"slices"
	"testing"

	cudaflightrecorder "github.com/tmc/lib/nvidia/x/obs/iket"
	iket "github.com/tmc/lib/nvidia/x/obs/iket/ikettrace"
)

func TestFlightRingDecodeRoundTrip(t *testing.T) {
	cfg := iket.FlightConfig{
		RingPtr: 0x7f0010000000,
		Mode:    iket.FlightModeEntryExit,
		Mask:    0x00000001,
	}
	ring, err := iket.NewFlightRing(8, cfg)
	if err != nil {
		t.Fatalf("NewFlightRing: %v", err)
	}

	ring.Append(iket.FlightRecord{Clock: 1000, KernelID: 1, Flags: iket.FlightFlagEntry, SMID: 0, CTAID: 0})
	ring.Append(iket.FlightRecord{Clock: 1100, KernelID: 2, Flags: iket.FlightFlagEntry, SMID: 1, CTAID: 2})
	ring.Append(iket.FlightRecord{Clock: 1450, KernelID: 1, Flags: iket.FlightFlagExit, SMID: 0, CTAID: 0})
	ring.Append(iket.FlightRecord{Clock: 1600, KernelID: 2, Flags: iket.FlightFlagExit, SMID: 1, CTAID: 2})

	raw, err := ring.Encode()
	if err != nil {
		t.Fatalf("ring.Encode: %v", err)
	}

	snap, err := cudaflightrecorder.DecodeFlightRingSnapshot(raw, cudaflightrecorder.FlightRingDecodeOptions{
		KernelNames: map[uint32]string{
			1: "gemm_f16",
			2: "rmsnorm_f16",
		},
		ClockToNs: func(clock uint64) int64 { return int64(clock * 2) },
	})
	if err != nil {
		t.Fatalf("DecodeFlightRingSnapshot: %v", err)
	}

	if snap.Config != cfg {
		t.Fatalf("snap.Config = %+v, want %+v", snap.Config, cfg)
	}
	if snap.Overwritten != 0 {
		t.Fatalf("snap.Overwritten = %d, want 0", snap.Overwritten)
	}
	if len(snap.Records) != 4 {
		t.Fatalf("len(snap.Records) = %d, want 4", len(snap.Records))
	}
	if len(snap.Spans) != 2 {
		t.Fatalf("len(snap.Spans) = %d, want 2", len(snap.Spans))
	}

	if snap.Spans[0].KernelName != "gemm_f16" || snap.Spans[0].DurationClocks != 450 || snap.Spans[0].DurationNs != 900 {
		t.Errorf("span[0] = %+v, want gemm_f16 durClocks=450 durNs=900", snap.Spans[0])
	}
	if snap.Spans[1].KernelName != "rmsnorm_f16" || snap.Spans[1].DurationClocks != 500 || snap.Spans[1].DurationNs != 1000 {
		t.Errorf("span[1] = %+v, want rmsnorm_f16 durClocks=500 durNs=1000", snap.Spans[1])
	}

	recs := snap.RecordsForRecorder()
	if len(recs) != 2 {
		t.Fatalf("RecordsForRecorder len = %d, want 2", len(recs))
	}
	if recs[0].KernelName != "gemm_f16" || recs[0].TimestampNs != 2000 || recs[0].DurationNs != 900 {
		t.Errorf("recs[0] = %+v, want gemm_f16 ts=2000 dur=900", recs[0])
	}
	if recs[0].Labels["smid"] != "0" || recs[0].Labels["ctaid"] != "0" {
		t.Errorf("recs[0].Labels = %v, want smid=0 ctaid=0", recs[0].Labels)
	}
}

func TestFlightRingDecodeWrapAndFallbackName(t *testing.T) {
	cfg := iket.FlightConfig{
		RingPtr: 0x20000000,
		Mode:    iket.FlightModeFull,
		Mask:    0xffffffff,
	}
	ring, err := iket.NewFlightRing(4, cfg)
	if err != nil {
		t.Fatalf("NewFlightRing: %v", err)
	}

	// Write 6 records into capacity-4 ring so 2 records are overwritten.
	for i := uint64(0); i < 6; i++ {
		flags := iket.FlightFlagEntry
		if i%2 == 1 {
			flags = iket.FlightFlagExit
		}
		ring.Append(iket.FlightRecord{
			Clock:    100 * (i + 1),
			KernelID: 42,
			Flags:    flags,
			SMID:     3,
			CTAID:    7,
		})
	}

	raw, err := ring.Encode()
	if err != nil {
		t.Fatalf("ring.Encode: %v", err)
	}

	snap, err := cudaflightrecorder.DecodeFlightRingSnapshot(raw, cudaflightrecorder.FlightRingDecodeOptions{})
	if err != nil {
		t.Fatalf("DecodeFlightRingSnapshot: %v", err)
	}
	if snap.Overwritten != 2 {
		t.Fatalf("Overwritten = %d, want 2", snap.Overwritten)
	}
	if len(snap.Records) != 4 {
		t.Fatalf("len(Records) = %d, want 4", len(snap.Records))
	}
	if snap.Records[0].KernelName != "kernel_42" {
		t.Fatalf("KernelName = %q, want kernel_42", snap.Records[0].KernelName)
	}
	if len(snap.Spans) != 2 {
		t.Fatalf("len(Spans) = %d, want 2", len(snap.Spans))
	}
	if snap.Spans[0].EntrySeq != 2 || snap.Spans[0].ExitSeq != 3 {
		t.Errorf("span[0] seqs = (%d, %d), want (2, 3)", snap.Spans[0].EntrySeq, snap.Spans[0].ExitSeq)
	}
}

func TestFlightRingDecodeErrors(t *testing.T) {
	if _, err := cudaflightrecorder.DecodeFlightRingSnapshot([]byte{1, 2, 3}, cudaflightrecorder.FlightRingDecodeOptions{}); !errors.Is(err, iket.ErrFlightRingShortBuffer) {
		t.Fatalf("short buffer err = %v, want %v", err, iket.ErrFlightRingShortBuffer)
	}
	if _, err := cudaflightrecorder.DecodeFlightRing(nil, cudaflightrecorder.FlightRingDecodeOptions{}); err == nil {
		t.Fatal("DecodeFlightRing(nil) succeeded, want error")
	}
}

// A kernel that hangs or crashes leaves an entry with no exit. The recorder
// must still see it, and the markers, beside the kernels that completed.
func TestFlightRingRecordsForRecorderKeepsUnpaired(t *testing.T) {
	ring, err := iket.NewFlightRing(8, iket.FlightConfig{Mode: iket.FlightModeFull})
	if err != nil {
		t.Fatal(err)
	}
	ring.Append(iket.FlightRecord{Clock: 10, KernelID: 1, Flags: iket.FlightFlagEntry})
	ring.Append(iket.FlightRecord{Clock: 20, KernelID: 2, Flags: iket.FlightFlagEntry, CTAID: 3})
	ring.Append(iket.FlightRecord{Clock: 30, KernelID: 1, Flags: iket.FlightFlagExit})
	ring.Append(iket.FlightRecord{Clock: 40, KernelID: 1, Flags: iket.FlightFlagMark})
	snap, err := cudaflightrecorder.DecodeFlightRing(ring, cudaflightrecorder.FlightRingDecodeOptions{
		KernelNames: map[uint32]string{1: "gemm", 2: "hung"},
	})
	if err != nil {
		t.Fatal(err)
	}
	type rec struct {
		name, kind, seq string
		dur             uint64
	}
	var got []rec
	for _, r := range snap.RecordsForRecorder() {
		got = append(got, rec{r.KernelName, r.Labels["kind"], r.Labels["seq"], r.DurationNs})
	}
	want := []rec{
		{"gemm", "", "", 20},
		{"hung", "entry", "1", 0},
		{"gemm", "mark", "3", 0},
	}
	if !slices.Equal(got, want) {
		t.Errorf("RecordsForRecorder = %+v, want %+v", got, want)
	}
}
