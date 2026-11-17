package ikettrace_test

import (
	"encoding/binary"
	"errors"
	"fmt"
	iket "github.com/tmc/lib/nvidia/x/obs/iket/ikettrace"
	"testing"
)

const (
	testIKETHeaderSize      = 64
	testIKETWarpSegmentSize = 72
	testIKETRawEventSize    = 24
	testIKETEventSealMask   = 0x4c414500
)

func putIKETSegmentMeta(b []byte, seg int, used, overflow, smIDPlus1, ctaX, warpID uint32, gridID, warpStartTs, warpEndTs uint64) {
	le := binary.LittleEndian
	off := testIKETHeaderSize + seg*testIKETWarpSegmentSize
	s := b[off : off+testIKETWarpSegmentSize]
	le.PutUint32(s[0:], used)
	le.PutUint32(s[4:], overflow)
	le.PutUint32(s[8:], smIDPlus1)
	le.PutUint32(s[20:], ctaX)
	le.PutUint32(s[44:], warpID)
	le.PutUint64(s[48:], gridID)
	le.PutUint64(s[56:], warpStartTs)
	le.PutUint64(s[64:], warpEndTs)
}

func putIKETRawSlot(b []byte, numSegments, maxEvents, seg, slot int, ts uint64, eventID uint16, pos iket.EventPos, rangeType iket.RangeType, pType iket.PayloadType, payload uint64, seal bool) {
	le := binary.LittleEndian
	eventsBase := testIKETHeaderSize + numSegments*testIKETWarpSegmentSize
	off := eventsBase + (seg*maxEvents+slot)*testIKETRawEventSize
	ev := b[off : off+testIKETRawEventSize]
	le.PutUint64(ev[0:], ts)
	le.PutUint16(ev[8:], eventID)
	ev[10] = uint8(pos)
	ev[11] = uint8(pType)
	if seal {
		le.PutUint32(ev[12:], testIKETEventSealMask|uint32(rangeType))
	} else {
		le.PutUint32(ev[12:], 0)
	}
	le.PutUint64(ev[16:], payload)
}

func sealIKETRawSlot(b []byte, numSegments, maxEvents, seg, slot int, rangeType iket.RangeType) {
	le := binary.LittleEndian
	eventsBase := testIKETHeaderSize + numSegments*testIKETWarpSegmentSize
	off := eventsBase + (seg*maxEvents+slot)*testIKETRawEventSize
	le.PutUint32(b[off+12:], testIKETEventSealMask|uint32(rangeType))
}

func TestLiveConsumer_PollStepsAndUnsealed(t *testing.T) {
	cfg := iket.Config{
		Grid:             [3]int{2, 1, 1},
		Block:            [3]int{32, 1, 1},
		MaxEventsPerWarp: 8,
	}
	names, err := iket.NewNames("stage_a", "stage_b", "mark_1")
	if err != nil {
		t.Fatal(err)
	}
	idStageA, _ := names.ID("stage_a")
	idStageB, _ := names.ID("stage_b")
	idMark1, _ := names.ID("mark_1")

	info := iket.LaunchInfo{
		KernelName: "mega_kernel",
		Grid:       cfg.Grid,
		Block:      cfg.Block,
		Names:      names.Map(),
	}
	b, err := iket.NewBuffer(cfg)
	if err != nil {
		t.Fatal(err)
	}
	lc, err := iket.NewLiveConsumer(cfg, info)
	if err != nil {
		t.Fatalf("NewLiveConsumer: %v", err)
	}

	// Step 1:
	// Warp 0 reserves 2 slots (push stage_a sealed, pop stage_a UNSEALED).
	// Warp 1 reserves 1 slot (marker mark_1 UNSEALED).
	// Neither range nor marker should be emitted yet because their completing
	// slots are unsealed (sealed == 0).
	putIKETSegmentMeta(b, 0, 2, 0, 1, 0, 0, 1, 100, 0)
	putIKETRawSlot(b, 2, 8, 0, 0, 110, idStageA, iket.EventPosStart, iket.RangePushPop, iket.PayloadUI32, 1, true)
	putIKETRawSlot(b, 2, 8, 0, 1, 190, iket.EventPop, iket.EventPosEnd, iket.RangePushPop, iket.PayloadNone, 0, false)

	putIKETSegmentMeta(b, 1, 1, 0, 2, 1, 0, 1, 105, 0)
	putIKETRawSlot(b, 2, 8, 1, 0, 150, idMark1, iket.EventPosNone, iket.RangeInvalid, iket.PayloadUI32, 7, false)

	ranges, markers, lifetimes, err := lc.Poll(b)
	if err != nil {
		t.Fatalf("step 1 Poll: %v", err)
	}
	if len(ranges) != 0 || len(markers) != 0 || len(lifetimes) != 0 {
		t.Fatalf("step 1 got (%d ranges, %d markers, %d lifetimes), want (0, 0, 0) while slots are unsealed",
			len(ranges), len(markers), len(lifetimes))
	}

	// Step 2:
	// Seal warp 0's pop slot and warp 1's marker slot, and reserve warp 1's
	// stage_b start/end (with end UNSEALED).
	sealIKETRawSlot(b, 2, 8, 0, 1, iket.RangePushPop)
	putIKETSegmentMeta(b, 0, 2, 0, 1, 0, 0, 1, 100, 200)

	sealIKETRawSlot(b, 2, 8, 1, 0, iket.RangeInvalid)
	putIKETSegmentMeta(b, 1, 3, 0, 2, 1, 0, 1, 105, 0)
	putIKETRawSlot(b, 2, 8, 1, 1, 160, idStageB, iket.EventPosStart, iket.RangeStartEnd, iket.PayloadUI32, 2, true)
	putIKETRawSlot(b, 2, 8, 1, 2, 240, idStageB, iket.EventPosEnd, iket.RangeStartEnd, iket.PayloadUI32, 2, false)

	ranges, markers, lifetimes, err = lc.Poll(b)
	if err != nil {
		t.Fatalf("step 2 Poll: %v", err)
	}
	if len(ranges) != 1 || ranges[0].StartTs != 110 || ranges[0].EndTs != 190 {
		t.Fatalf("step 2 ranges = %+v, want [110..190]", ranges)
	}
	if len(markers) != 1 || markers[0].Timestamp != 150 {
		t.Fatalf("step 2 markers = %+v, want [ts=150]", markers)
	}
	if len(lifetimes) != 1 || lifetimes[0].StartTs != 100 || lifetimes[0].EndTs != 200 {
		t.Fatalf("step 2 lifetimes = %+v, want [100..200]", lifetimes)
	}

	// Step 3:
	// Seal warp 1's stage_b end slot and set warp 1's warp_end_ts = 250.
	// Warp 0's already-consumed range and lifetime must NOT be re-emitted.
	sealIKETRawSlot(b, 2, 8, 1, 2, iket.RangeStartEnd)
	putIKETSegmentMeta(b, 1, 3, 0, 2, 1, 0, 1, 105, 250)

	ranges, markers, lifetimes, err = lc.Poll(b)
	if err != nil {
		t.Fatalf("step 3 Poll: %v", err)
	}
	if len(ranges) != 1 || ranges[0].StartTs != 160 || ranges[0].EndTs != 240 {
		t.Fatalf("step 3 ranges = %+v, want [160..240]", ranges)
	}
	if len(markers) != 0 {
		t.Fatalf("step 3 markers = %+v, want 0", markers)
	}
	if len(lifetimes) != 1 || lifetimes[0].StartTs != 105 || lifetimes[0].EndTs != 250 {
		t.Fatalf("step 3 lifetimes = %+v, want [105..250]", lifetimes)
	}

	// Step 4: idempotent Poll with no new events yields nothing.
	ranges, markers, lifetimes, err = lc.Poll(b)
	if err != nil {
		t.Fatalf("step 4 Poll: %v", err)
	}
	if len(ranges) != 0 || len(markers) != 0 || len(lifetimes) != 0 {
		t.Fatalf("step 4 Poll = (%d, %d, %d), want (0, 0, 0)", len(ranges), len(markers), len(lifetimes))
	}

	tr := lc.Trace()
	if err := tr.Validate(); err != nil {
		t.Fatalf("Trace().Validate: %v", err)
	}
	if len(tr.Launches) != 1 || len(tr.Launches[0].Ranges) != 2 || len(tr.Launches[0].Markers) != 1 || len(tr.Launches[0].WarpLifetimes) != 2 {
		t.Fatalf("cumulative Trace = %+v", tr.Launches)
	}
}

func TestLiveConsumer_DeltaDropsAndStuckSegment(t *testing.T) {
	cfg := iket.Config{
		Grid:             [3]int{1, 1, 1},
		Block:            [3]int{32, 1, 1},
		MaxEventsPerWarp: 2,
	}
	names, err := iket.NewNames("work")
	if err != nil {
		t.Fatal(err)
	}
	idWork, _ := names.ID("work")
	info := iket.LaunchInfo{
		KernelName: "overflow_kernel",
		Grid:       cfg.Grid,
		Block:      cfg.Block,
		Names:      names.Map(),
	}
	b, err := iket.NewBuffer(cfg)
	if err != nil {
		t.Fatal(err)
	}
	lc, err := iket.NewLiveConsumer(cfg, info)
	if err != nil {
		t.Fatal(err)
	}
	lc.SetMaxUnsealedPolls(3)

	// Warp 0 attempts 5 events with MaxEventsPerWarp = 2 (3 dropped).
	putIKETSegmentMeta(b, 0, 5, 3, 1, 0, 0, 1, 10, 90)
	putIKETRawSlot(b, 1, 2, 0, 0, 20, idWork, iket.EventPosStart, iket.RangePushPop, iket.PayloadNone, 0, true)
	putIKETRawSlot(b, 1, 2, 0, 1, 80, iket.EventPop, iket.EventPosEnd, iket.RangePushPop, iket.PayloadNone, 0, true)

	ranges, _, lifetimes, err := lc.Poll(b)
	var dropErr *iket.DropError
	if !errors.As(err, &dropErr) || dropErr.Dropped != 3 {
		t.Fatalf("first Poll err = %v, want *DropError{Dropped: 3}", err)
	}
	if len(ranges) != 1 || len(lifetimes) != 1 {
		t.Fatalf("first Poll ranges=%d lifetimes=%d, want 1 and 1", len(ranges), len(lifetimes))
	}

	// Second Poll with no new drops reports nil error; third Poll with used=7 (2 more drops) reports delta=2.
	if _, _, _, err := lc.Poll(b); err != nil {
		t.Fatalf("second Poll err = %v, want nil", err)
	}
	putIKETSegmentMeta(b, 0, 7, 5, 1, 0, 0, 1, 10, 90)
	_, _, _, err = lc.Poll(b)
	if !errors.As(err, &dropErr) || dropErr.Dropped != 2 {
		t.Fatalf("third Poll err = %v, want *DropError{Dropped: 2}", err)
	}

	// Reset and test stuck unsealed segment across MaxUnsealedPolls = 3.
	if _, _, _, err := lc.DrainAndReset(b); err != nil {
		t.Fatalf("DrainAndReset: %v", err)
	}
	putIKETSegmentMeta(b, 0, 1, 0, 1, 0, 0, 1, 500, 0)
	putIKETRawSlot(b, 1, 2, 0, 0, 510, idWork, iket.EventPosNone, iket.RangeInvalid, iket.PayloadNone, 0, false)

	for poll := 1; poll <= 2; poll++ {
		if _, _, _, err := lc.Poll(b); err != nil {
			t.Fatalf("poll %d before threshold: unexpected err %v", poll, err)
		}
	}
	_, _, _, err = lc.Poll(b)
	var stuckErr *iket.StuckSegmentError
	if !errors.As(err, &stuckErr) {
		t.Fatalf("poll 3 at threshold: err = %v, want *StuckSegmentError", err)
	}
	if stuckErr.Segment != 0 || stuckErr.Slot != 0 || stuckErr.Polls != 3 {
		t.Fatalf("StuckSegmentError = %+v, want Segment=0 Slot=0 Polls=3", stuckErr)
	}
}

func ExampleLiveConsumer_Poll() {
	cfg := iket.Config{
		Grid:             [3]int{1, 1, 1},
		Block:            [3]int{32, 1, 1},
		MaxEventsPerWarp: 4,
	}
	names, _ := iket.NewNames("gemm")
	idGemm, _ := names.ID("gemm")
	b, _ := iket.NewBuffer(cfg)
	lc, _ := iket.NewLiveConsumer(cfg, iket.LaunchInfo{
		KernelName: "persistent_gemm",
		Grid:       cfg.Grid,
		Block:      cfg.Block,
		Names:      names.Map(),
	})

	putIKETSegmentMeta(b, 0, 2, 0, 1, 0, 0, 1, 100, 200)
	putIKETRawSlot(b, 1, 4, 0, 0, 110, idGemm, iket.EventPosStart, iket.RangePushPop, iket.PayloadUI32, 1, true)
	putIKETRawSlot(b, 1, 4, 0, 1, 190, iket.EventPop, iket.EventPosEnd, iket.RangePushPop, iket.PayloadNone, 0, true)

	ranges, _, lifetimes, err := lc.Poll(b)
	fmt.Println(err == nil, len(ranges), ranges[0].EndTs-ranges[0].StartTs, len(lifetimes))
	// Output:
	// true 1 80 1
}
