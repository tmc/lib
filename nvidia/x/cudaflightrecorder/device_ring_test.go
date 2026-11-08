package cudaflightrecorder_test

import (
	"bytes"
	"context"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/cupti"
	"github.com/tmc/lib/nvidia/x/cudaflightrecorder"
	"github.com/tmc/lib/nvidia/x/cudaliveness"
	"github.com/tmc/lib/nvidia/x/cudaprofile/iket"
	"github.com/tmc/lib/nvidia/x/cuptiactivity"
	"github.com/tmc/lib/nvidia/x/cuptipmsampling"
)

// writeSealedIKETRange writes one sealed start+end range pair into warp segment 0
// of an iket.NewBuffer so LiveConsumer.Poll decodes it on host without a GPU.
func writeSealedIKETRange(t *testing.T, buf []byte, slotPair int, eventID uint16, startTs, endTs uint64) {
	t.Helper()
	le := binary.LittleEndian
	const (
		headerSize  = 64
		segmentSize = 72
		eventSize   = 24
		sealStart   = uint32(0x4c414500) | uint32(iket.RangeStartEnd)
	)
	segOff := headerSize
	slot0 := slotPair * 2
	slot1 := slot0 + 1

	writeEv := func(slot int, ts uint64, pos iket.EventPos) {
		evOff := headerSize + segmentSize + slot*eventSize
		clear(buf[evOff : evOff+eventSize])
		le.PutUint64(buf[evOff+0:], ts)
		le.PutUint16(buf[evOff+8:], eventID)
		buf[evOff+10] = byte(pos)
		buf[evOff+11] = byte(iket.PayloadNone)
		le.PutUint32(buf[evOff+12:], sealStart)
	}
	writeEv(slot0, startTs, iket.EventPosStart)
	writeEv(slot1, endTs, iket.EventPosEnd)
	le.PutUint32(buf[segOff+8:], 1) // smIDPlus1 = 1 (SM 0)
	le.PutUint32(buf[segOff+0:], uint32(slot1+1))
}

func TestDeviceRingLookbackTrigger(t *testing.T) {
	const (
		window    = 2 * time.Second
		threshold = 50 * time.Millisecond
		baseNs    = int64(1_000_000_000) // t = 0 reference offset (1.0s epoch)
	)

	rec, err := cudaflightrecorder.New(cudaflightrecorder.Config{
		Window:   window,
		Capacity: 4096,
	})
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	if err := rec.Start(); err != nil {
		t.Fatalf("Start: %v", err)
	}
	defer rec.Stop()

	reg, err := iket.NewNames("decode_stage")
	if err != nil {
		t.Fatalf("NewNames: %v", err)
	}
	stageID, ok := reg.ID("decode_stage")
	if !ok {
		t.Fatal("missing decode_stage ID")
	}
	iketCfg := iket.Config{
		Grid:             [3]int{1, 1, 1},
		Block:            [3]int{32, 1, 1},
		MaxEventsPerWarp: 128,
	}
	iketBuf, err := iket.NewBuffer(iketCfg)
	if err != nil {
		t.Fatalf("NewBuffer: %v", err)
	}
	consumer, err := iket.NewLiveConsumer(iketCfg, iket.LaunchInfo{
		ContextID:  1,
		GridID:     1,
		KernelName: "decode_megakernel",
		Grid:       [3]int{1, 1, 1},
		Block:      [3]int{32, 1, 1},
		Names:      reg.Map(),
	})
	if err != nil {
		t.Fatalf("NewLiveConsumer: %v", err)
	}

	var pendingAct []cuptiactivity.Record
	var pendingPM []cuptipmsampling.Sample

	ring, err := cudaflightrecorder.NewDeviceRing(rec, cudaflightrecorder.DeviceRingConfig{
		Window:               window,
		StepLatencyThreshold: threshold,
		ActivityPoller: func() ([]cuptiactivity.Record, error) {
			out := pendingAct
			pendingAct = nil
			return out, nil
		},
		PMPoller: func() ([]cuptipmsampling.Sample, error) {
			out := pendingPM
			pendingPM = nil
			return out, nil
		},
		IKETConsumer:    consumer,
		IKETBuffer:      iketBuf,
		RequireNonEmpty: true,
	})
	if err != nil {
		t.Fatalf("NewDeviceRing: %v", err)
	}
	if err := ring.Start(); err != nil {
		t.Fatalf("ring.Start: %v", err)
	}
	defer func() {
		if err := ring.Stop(); err != nil {
			t.Errorf("ring.Stop: %v", err)
		}
	}()

	ctx := context.Background()
	var snapBuf bytes.Buffer
	untriggeredSteps := 0

	// Run 29 steady steps at 100 ms intervals (t = 0.0s .. 2.8s), each taking 10 ms (< 50 ms threshold),
	// followed by step 30 starting at t = 2.92s and ending at t = 3.0s with duration 80 ms (> 50 ms threshold).
	for step := 1; step <= 30; step++ {
		var startNs, endNs int64
		dur := 10 * time.Millisecond
		if step < 30 {
			startOffset := time.Duration(step-1) * 100 * time.Millisecond
			startNs = baseNs + startOffset.Nanoseconds()
			endNs = startNs + dur.Nanoseconds()
		} else {
			dur = 80 * time.Millisecond // Slow step at t = 3.0s trips threshold
			endNs = baseNs + (3 * time.Second).Nanoseconds()
			startNs = endNs - dur.Nanoseconds()
		}

		pendingAct = append(pendingAct, cuptiactivity.Record{
			Kind:          cupti.ActivityKindConcurrentKernel,
			Name:          fmt.Sprintf("kernel_step_%02d", step),
			CorrelationID: uint32(step),
			Start:         uint64(startNs + int64(time.Millisecond)),
			End:           uint64(endNs - int64(time.Millisecond)),
			Complete:      true,
		})
		pendingPM = append(pendingPM, cuptipmsampling.Sample{
			Index:          uint(step),
			StartTimestamp: uint64(startNs),
			EndTimestamp:   uint64(endNs),
			DurationNs:     uint64(dur.Nanoseconds()),
			Values: map[string]float64{
				"sm__cycles_elapsed.avg": float64(1000 * step),
			},
		})
		writeSealedIKETRange(t, iketBuf, step-1, stageID, uint64(startNs+2_000_000), uint64(endNs-2_000_000))
		if err := ring.Poll(); err != nil {
			t.Fatalf("step %d Poll: %v", step, err)
		}

		manifest, lb, err := ring.ObserveStep(ctx, &snapBuf, step, "decode", startNs, endNs)
		if err != nil {
			t.Fatalf("step %d ObserveStep: %v", step, err)
		}
		if step < 30 {
			if manifest != nil || lb != nil || snapBuf.Len() != 0 {
				t.Fatalf("step %d unexpectedly triggered snapshot", step)
			}
			untriggeredSteps++
			continue
		}

		// Step 30 at t = 3.0s must trigger.
		if manifest == nil || lb == nil {
			t.Fatalf("step 30 at t=3.0s did not trigger snapshot")
		}
	}

	bundle, err := cudaflightrecorder.ReadBundle(&snapBuf)
	if err != nil {
		t.Fatalf("ReadBundle: %v", err)
	}
	lb, err := cudaflightrecorder.DecodeDeviceRingLookback(bundle)
	if err != nil {
		t.Fatalf("DecodeDeviceRingLookback: %v", err)
	}

	wantTriggerNs := baseNs + (3 * time.Second).Nanoseconds()
	wantCutoffNs := wantTriggerNs - window.Nanoseconds() // baseNs + 1.0s
	if lb.TriggerTimestampNs != wantTriggerNs || lb.CutoffTimestampNs != wantCutoffNs {
		t.Fatalf("TriggerTimestampNs=%d CutoffTimestampNs=%d, want %d and %d",
			lb.TriggerTimestampNs, lb.CutoffTimestampNs, wantTriggerNs, wantCutoffNs)
	}

	// Steps 1..10 ran at t = 0.0s .. 0.91s (< 1.0s cutoff), so 10 items must be evicted,
	// and steps 11..30 (20 items in [1.0s, 3.0s]) must be retained.
	if len(lb.Steps) != 20 || len(lb.Activities) != 20 || len(lb.PMSamples) != 20 || len(lb.IKETEvents) != 20 {
		t.Fatalf("retained counts steps=%d activities=%d pm=%d iket=%d, want 20 each",
			len(lb.Steps), len(lb.Activities), len(lb.PMSamples), len(lb.IKETEvents))
	}
	if lb.EvictedSteps != 10 || lb.EvictedActivities != 10 || lb.EvictedPMSamples != 10 || lb.EvictedIKETEvents != 10 {
		t.Fatalf("evicted counts steps=%d activities=%d pm=%d iket=%d, want 10 each",
			lb.EvictedSteps, lb.EvictedActivities, lb.EvictedPMSamples, lb.EvictedIKETEvents)
	}

	for _, a := range lb.Activities {
		if int64(a.Start) < wantCutoffNs || int64(a.Start) > wantTriggerNs {
			t.Fatalf("activity %s Start=%d outside [%d, %d]", a.Name, a.Start, wantCutoffNs, wantTriggerNs)
		}
	}
	for _, pm := range lb.PMSamples {
		if int64(pm.StartTimestamp) < wantCutoffNs || int64(pm.StartTimestamp) > wantTriggerNs {
			t.Fatalf("pm sample %d StartTimestamp=%d outside [%d, %d]", pm.Index, pm.StartTimestamp, wantCutoffNs, wantTriggerNs)
		}
	}
	for _, ev := range lb.IKETEvents {
		if ev.TimestampNs < wantCutoffNs || ev.TimestampNs > wantTriggerNs {
			t.Fatalf("iket event %s TimestampNs=%d outside [%d, %d]", ev.Name, ev.TimestampNs, wantCutoffNs, wantTriggerNs)
		}
		if ev.Name != "decode_stage" || ev.Kind != "range" {
			t.Fatalf("unexpected iket event %+v", ev)
		}
	}

	// Control 1: Blind ring (RequireNonEmpty: true with 0 device records) must return ErrEmptyDeviceRing.
	blindRec, err := cudaflightrecorder.New(cudaflightrecorder.Config{Window: window})
	if err != nil {
		t.Fatal(err)
	}
	if err := blindRec.Start(); err != nil {
		t.Fatal(err)
	}
	defer blindRec.Stop()
	blindRing, err := cudaflightrecorder.NewDeviceRing(blindRec, cudaflightrecorder.DeviceRingConfig{
		Window:               window,
		StepLatencyThreshold: threshold,
		RequireNonEmpty:      true,
	})
	if err != nil {
		t.Fatal(err)
	}
	var blindOut bytes.Buffer
	_, _, blindErr := blindRing.ObserveStep(ctx, &blindOut, 1, "blind_step", baseNs, baseNs+(100*time.Millisecond).Nanoseconds())
	if !errors.Is(blindErr, cudaflightrecorder.ErrEmptyDeviceRing) {
		t.Fatalf("blind ring ObserveStep err = %v, want %v", blindErr, cudaflightrecorder.ErrEmptyDeviceRing)
	}

	// Control 2: Planted out-of-window activity in DecodeDeviceRingLookback must be rejected.
	badLB := *lb
	badActs := append([]cuptiactivity.Record(nil), lb.Activities...)
	badActs[0].Start = uint64(wantCutoffNs - 1)
	badLB.Activities = badActs
	badBytes, err := json.Marshal(badLB)
	if err != nil {
		t.Fatal(err)
	}
	badBundle := &cudaflightrecorder.Bundle{
		Manifest: bundle.Manifest,
		Files: map[string][]byte{
			"device_ring.json": badBytes,
		},
	}
	_, plantedErr := cudaflightrecorder.DecodeDeviceRingLookback(badBundle)
	plantedCaught := 0
	if errors.Is(plantedErr, cudaflightrecorder.ErrArtifactInvalid) {
		plantedCaught = 1
	}

	if err := cudaliveness.Assert(
		cudaliveness.Refused{Site: "Blind DeviceRing returns ErrEmptyDeviceRing", Rejected: errors.Is(blindErr, cudaflightrecorder.ErrEmptyDeviceRing), Ran: true},
		cudaliveness.Planted{Site: "Out-of-window activity in device_ring.json", Reported: plantedCaught, Ran: true},
		cudaliveness.Adjacent{Site: "Normal steps below StepLatencyThreshold", Reported: 29 - untriggeredSteps, Ran: true},
	); err != nil {
		t.Fatal(err)
	}
}

func TestReadLoadedCUDALibraries(t *testing.T) {
	procDir := t.TempDir()
	pidDir := filepath.Join(procDir, "4242")
	if err := os.MkdirAll(pidDir, 0o755); err != nil {
		t.Fatal(err)
	}
	mapsContent := `7f0000100000-7f0000200000 r-xp 00000000 08:01 101 /usr/lib/x86_64-linux-gnu/libc.so.6
7f0000300000-7f0000400000 r-xp 00000000 08:01 102 /usr/local/cuda-12.9/targets/x86_64-linux/lib/libcublasLt.so.12.9.1.4
7f0000400000-7f0000500000 r--p 00100000 08:01 102 /usr/local/cuda-12.9/targets/x86_64-linux/lib/libcublasLt.so.12.9.1.4
7f0000500000-7f0000600000 r-xp 00000000 08:01 103 /usr/local/cuda-12.9/targets/x86_64-linux/lib/libnvrtc.so.12.9.86
7f0000700000-7f0000800000 r-xp 00000000 08:01 104 /usr/lib/x86_64-linux-gnu/libcuda.so.580.173.02
7f0000900000-7f0000a00000 rw-p 00000000 00:00 0   [heap]
`
	if err := os.WriteFile(filepath.Join(pidDir, "maps"), []byte(mapsContent), 0o644); err != nil {
		t.Fatal(err)
	}
	libs, err := cudaflightrecorder.ReadLoadedCUDALibraries(procDir, 4242)
	if err != nil {
		t.Fatalf("ReadLoadedCUDALibraries: %v", err)
	}
	want := []string{
		"/usr/lib/x86_64-linux-gnu/libcuda.so.580.173.02",
		"/usr/local/cuda-12.9/targets/x86_64-linux/lib/libcublasLt.so.12.9.1.4",
		"/usr/local/cuda-12.9/targets/x86_64-linux/lib/libnvrtc.so.12.9.86",
	}
	if len(libs) != len(want) {
		t.Fatalf("libs = %v, want %v", libs, want)
	}
	for i := range want {
		if libs[i] != want[i] {
			t.Fatalf("libs[%d] = %q, want %q", i, libs[i], want[i])
		}
	}
	if _, err := cudaflightrecorder.ReadLoadedCUDALibraries(procDir, 0); err == nil {
		t.Fatal("expected error for pid 0")
	}
}
