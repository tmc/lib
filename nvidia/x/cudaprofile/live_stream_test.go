package cudaprofile_test

import (
	"encoding/binary"
	"fmt"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cudaprofile"
)

const testSeal = 0x4c414553 // "SEAL"

func writeDeviceSlot(b []byte, cfg cudaprofile.Config, ring, slotIdx int, e cudaprofile.Event, sealed bool) {
	le := binary.LittleEndian
	eventsOff := 32 + 8*cfg.Rings
	off := eventsOff + (ring*cfg.Capacity+slotIdx)*cudaprofile.EventSize
	slot := b[off : off+cudaprofile.EventSize]
	le.PutUint64(slot[0:], e.Start)
	le.PutUint64(slot[8:], e.End)
	le.PutUint32(slot[16:], e.SM)
	le.PutUint32(slot[20:], e.Block)
	le.PutUint16(slot[24:], e.ID)
	le.PutUint16(slot[26:], e.Warp)
	if sealed {
		le.PutUint32(slot[28:], testSeal)
	} else {
		le.PutUint32(slot[28:], 0)
	}
}

func setRingCounter(b []byte, ring int, count uint64) {
	binary.LittleEndian.PutUint64(b[32+8*ring:], count)
}

func TestLiveStreamConsumer_Poll(t *testing.T) {
	cfg := cudaprofile.Config{Rings: 2, Capacity: 4}
	buf, err := cudaprofile.NewBuffer(cfg)
	if err != nil {
		t.Fatalf("NewBuffer: %v", err)
	}
	consumer, err := cudaprofile.NewLiveStreamConsumer(cfg)
	if err != nil {
		t.Fatalf("NewLiveStreamConsumer: %v", err)
	}

	// Empty poll returns no events and no error.
	ev, dropped, err := consumer.Poll(buf)
	if err != nil || dropped != 0 || len(ev) != 0 {
		t.Fatalf("empty Poll = (%d events, %d dropped, %v), want (0, 0, nil)", len(ev), dropped, err)
	}

	// Batch 1: ring 0 has 2 reserved slots, but slot 1 is still unsealed (in-flight write by GPU).
	writeDeviceSlot(buf, cfg, 0, 0, cudaprofile.Event{Start: 100, End: 200, SM: 0, Block: 0, Warp: 0, ID: 1}, true)
	writeDeviceSlot(buf, cfg, 0, 1, cudaprofile.Event{Start: 210, End: 300, SM: 0, Block: 0, Warp: 1, ID: 2}, false)
	setRingCounter(buf, 0, 2)

	ev, dropped, err = consumer.Poll(buf)
	if err != nil {
		t.Fatalf("batch 1 Poll: %v", err)
	}
	if dropped != 0 || len(ev) != 1 || ev[0].ID != 1 {
		t.Fatalf("batch 1 Poll = (%+v, dropped=%d), want 1 event with ID=1", ev, dropped)
	}

	// Polling again while slot 1 is still unsealed yields 0 new events.
	ev, _, err = consumer.Poll(buf)
	if err != nil || len(ev) != 0 {
		t.Fatalf("unsealed repeat Poll = (%+v, %v), want empty", ev, err)
	}

	// Batch 2: GPU seals slot 1 on ring 0 and writes a sealed event on ring 1.
	writeDeviceSlot(buf, cfg, 0, 1, cudaprofile.Event{Start: 210, End: 300, SM: 0, Block: 0, Warp: 1, ID: 2}, true)
	writeDeviceSlot(buf, cfg, 1, 0, cudaprofile.Event{Start: 150, End: 250, SM: 1, Block: 1, Warp: 0, ID: 3}, true)
	setRingCounter(buf, 1, 1)

	ev, dropped, err = consumer.Poll(buf)
	if err != nil {
		t.Fatalf("batch 2 Poll: %v", err)
	}
	if dropped != 0 || len(ev) != 2 {
		t.Fatalf("batch 2 Poll = (%+v, dropped=%d), want 2 events", ev, dropped)
	}
	if ev[0].ID != 2 || ev[1].ID != 3 {
		t.Fatalf("batch 2 event IDs = (%d, %d), want (2, 3)", ev[0].ID, ev[1].ID)
	}

	// DrainAndResetRing across epochs: write one more event, then drain and reset.
	writeDeviceSlot(buf, cfg, 0, 2, cudaprofile.Event{Start: 400, End: 500, SM: 2, Block: 0, Warp: 0, ID: 4}, true)
	setRingCounter(buf, 0, 3)

	drained, err := consumer.DrainAndResetRing(buf)
	if err != nil {
		t.Fatalf("DrainAndResetRing: %v", err)
	}
	if len(drained) != 1 || drained[0].ID != 4 {
		t.Fatalf("DrainAndResetRing events = %+v, want 1 event with ID=4", drained)
	}

	// Epoch 2: buffer is clean and ready for fresh events starting at slot 0.
	writeDeviceSlot(buf, cfg, 0, 0, cudaprofile.Event{Start: 600, End: 700, SM: 0, Block: 0, Warp: 0, ID: 5}, true)
	setRingCounter(buf, 0, 1)

	// Verify full Decode also succeeds on the recycled buffer in Epoch 2.
	tr, err := cudaprofile.Decode(buf)
	if err != nil {
		t.Fatalf("Decode after DrainAndResetRing: %v", err)
	}
	if len(tr.Events) != 1 || tr.Events[0].ID != 5 {
		t.Fatalf("Decode events = %+v, want 1 event with ID=5", tr.Events)
	}

	ev, _, err = consumer.Poll(buf)
	if err != nil || len(ev) != 1 || ev[0].ID != 5 {
		t.Fatalf("epoch 2 Poll = (%+v, %v), want 1 event with ID=5", ev, err)
	}
}

func TestLiveStreamConsumer_DeltaDropsAndStuckRing(t *testing.T) {
	cfg := cudaprofile.Config{Rings: 1, Capacity: 2}
	buf, err := cudaprofile.NewBuffer(cfg)
	if err != nil {
		t.Fatalf("NewBuffer: %v", err)
	}
	consumer, err := cudaprofile.NewLiveStreamConsumer(cfg)
	if err != nil {
		t.Fatalf("NewLiveStreamConsumer: %v", err)
	}

	// Write 2 sealed events and set counter to 5 (3 dropped events).
	writeDeviceSlot(buf, cfg, 0, 0, cudaprofile.Event{Start: 10, End: 20, SM: 0, Block: 0, Warp: 0, ID: 1}, true)
	writeDeviceSlot(buf, cfg, 0, 1, cudaprofile.Event{Start: 30, End: 40, SM: 0, Block: 0, Warp: 0, ID: 2}, true)
	setRingCounter(buf, 0, 5)

	_, dropped1, err := consumer.Poll(buf)
	if err != nil {
		t.Fatalf("first Poll: %v", err)
	}
	_, dropped2, err := consumer.Poll(buf)
	if err != nil {
		t.Fatalf("second Poll: %v", err)
	}
	if dropped1+dropped2 != 3 {
		t.Fatalf("two polls on one overflowed buffer returned dropped1=%d + dropped2=%d = %d, want delta sum 3", dropped1, dropped2, dropped1+dropped2)
	}

	// Stuck ring detection: reset ring, reserve slot 0 (counter=1) and leave it unsealed across polls.
	if _, err := consumer.DrainAndResetRing(buf); err != nil {
		t.Fatalf("DrainAndResetRing: %v", err)
	}
	writeDeviceSlot(buf, cfg, 0, 0, cudaprofile.Event{Start: 50, End: 60, SM: 0, Block: 0, Warp: 0, ID: 3}, false)
	setRingCounter(buf, 0, 1)

	var stuckErr error
	for range 8 {
		_, _, err := consumer.Poll(buf)
		if err != nil {
			stuckErr = err
			break
		}
	}
	if stuckErr == nil {
		t.Fatalf("repeated Poll on reserved but unsealed slot returned nil error, want stuck-ring error")
	}
}

func TestHeaderSystemScopeRelease(t *testing.T) {
	for _, want := range []string{
		"__threadfence_system();",
		"*(volatile unsigned int*)&e->seal = CUDAPROFILE_SEAL;",
	} {
		if !strings.Contains(cudaprofile.Header, want) {
			t.Errorf("cudaprofile.Header missing %q", want)
		}
	}
}

func ExampleLiveStreamConsumer_Poll() {
	cfg := cudaprofile.Config{Rings: 1, Capacity: 4}
	buf, err := cudaprofile.NewBuffer(cfg)
	if err != nil {
		panic(err)
	}
	consumer, err := cudaprofile.NewLiveStreamConsumer(cfg)
	if err != nil {
		panic(err)
	}

	// Simulate the device writing and sealing slot 0 on ring 0.
	writeDeviceSlot(buf, cfg, 0, 0, cudaprofile.Event{
		Start: 1000,
		End:   1250,
		SM:    0,
		Block: 0,
		Warp:  0,
		ID:    1,
	}, true)
	setRingCounter(buf, 0, 1)

	events, dropped, err := consumer.Poll(buf)
	if err != nil {
		panic(err)
	}
	fmt.Printf("events=%d dropped=%d duration=%v\n", len(events), dropped, events[0].Duration())
	// Output:
	// events=1 dropped=0 duration=250ns
}
