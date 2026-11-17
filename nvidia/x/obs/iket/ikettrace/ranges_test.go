package ikettrace_test

import (
	"encoding/binary"
	"errors"
	"fmt"
	iket "github.com/tmc/lib/nvidia/x/obs/iket/ikettrace"
	"math/rand/v2"
	"reflect"
	"testing"
)

// randomIKETBuffer returns a buffer of up to 6 warp segments of up to 6
// events each. Half the time each recorded segment holds well-formed
// nested and start/end ranges, markers and internal events; otherwise its
// events are drawn at random, which most often makes the buffer invalid.
// Some segments count dropped events. A random byte of the result is sometimes flipped.
func randomIKETBuffer(r *rand.Rand) []byte {
	numSegments, maxEvents := 1+r.IntN(6), 1+r.IntN(6)
	b, err := iket.NewBuffer(iket.Config{Warps: numSegments, MaxEventsPerWarp: maxEvents, Grid: [3]int{numSegments, 1, 1}, Block: [3]int{32, 1, 1}})
	if err != nil {
		panic(err)
	}
	valid := r.IntN(2) == 0
	for seg := range numSegments {
		if r.IntN(4) == 0 {
			continue
		}
		ts := uint64(1000 + r.IntN(100))
		next := func() uint64 { ts += uint64(r.IntN(50)); return ts }
		slot := 0
		put := func(id uint16, pos iket.EventPos, rt iket.RangeType, pt iket.PayloadType, payload uint64) {
			if slot < maxEvents {
				putIKETRawSlot(b, numSegments, maxEvents, seg, slot, next(), id, pos, rt, pt, payload, true)
			}
			slot++
		}
		if valid {
			var stack []uint16
			for slot < maxEvents {
				switch k := r.IntN(6); {
				case k < 2 && slot+len(stack) < maxEvents-1:
					id := uint16(1 + r.IntN(3))
					put(id, iket.EventPosStart, iket.RangePushPop, iket.PayloadUI32, uint64(r.IntN(3)))
					stack = append(stack, id)
				case k == 2 && len(stack) > 0:
					put(iket.EventPop, iket.EventPosEnd, iket.RangePushPop, iket.PayloadCycles, uint64(r.IntN(1e6)))
					stack = stack[:len(stack)-1]
				case k == 3 && len(stack) > 0:
					put(uint16(4), iket.EventPosInternal, iket.RangeInvalid, iket.PayloadNone, 0)
				case k == 4 && slot+len(stack) < maxEvents:
					put(uint16(1+r.IntN(4)), iket.EventPosNone, iket.RangeInvalid, iket.PayloadI32, uint64(r.IntN(9)))
				case slot+len(stack) < maxEvents:
					put(uint16(1+r.IntN(4)), iket.EventPosStartEnd, iket.RangeStartEnd, iket.PayloadNone, 0)
				default:
					for len(stack) > 0 {
						put(iket.EventPop, iket.EventPosEnd, iket.RangePushPop, iket.PayloadCycles, 7)
						stack = stack[:len(stack)-1]
					}
				}
				if slot >= maxEvents {
					break
				}
				if len(stack) == 0 && r.IntN(3) == 0 {
					break
				}
			}
		} else {
			for range r.IntN(maxEvents + 2) {
				pos := []iket.EventPos{iket.EventPosNone, iket.EventPosStart, iket.EventPosEnd, iket.EventPosStartEnd, iket.EventPosInternal, 3}[r.IntN(6)]
				pt := []iket.PayloadType{iket.PayloadNone, iket.PayloadUI32, iket.PayloadCycles}[r.IntN(3)]
				put(uint16(r.IntN(32)), pos, iket.RangeType(r.IntN(3)), pt, uint64(r.IntN(5)))
			}
		}
		used, overflow := min(slot, maxEvents), max(0, slot-maxEvents)
		if r.IntN(10) == 0 {
			overflow++
		}
		putIKETSegmentMeta(b, seg, uint32(used), uint32(overflow), uint32(1+seg%3), uint32(seg), uint32(r.IntN(2)), 7, 0, 0)
	}
	if r.IntN(8) == 0 {
		b[r.IntN(len(b))] ^= 1 << r.IntN(8)
	}
	return b
}

// TestRangesMatchesDecode checks that Ranges reports Decode's ranges, in
// Decode's order, with their names and warps' locations, and returns
// Decode's errors, on random buffers.
func TestRangesMatchesDecode(t *testing.T) {
	r := rand.New(rand.NewPCG(1, 2))
	info := iket.LaunchInfo{KernelName: "k", Names: map[uint16]string{1: "a", 2: "b", 3: "c"}}
	kinds := make(map[string]int)
	for i := range 20000 {
		b := randomIKETBuffer(r)
		tr, derr := iket.Decode(b, info)
		type got struct {
			r    iket.Range
			name string
			loc  iket.Location
		}
		var gots []got
		rerr := iket.Ranges(b, info, func(rg iket.Range, name string, loc iket.Location) error {
			gots = append(gots, got{rg, name, loc})
			return nil
		})
		var drop *iket.DropError
		switch {
		case derr == nil:
			kinds["ok"]++
		case errors.As(derr, &drop):
			kinds["drop"]++
		case errors.Is(derr, iket.ErrNoEvents):
			kinds["empty"]++
		default:
			kinds["error"]++
		}
		if fmt.Sprint(derr) != fmt.Sprint(rerr) {
			t.Fatalf("buffer %d: Decode error %v, Ranges error %v", i, derr, rerr)
		}
		if tr == nil {
			continue
		}
		var want []got
		for _, rg := range tr.Launches[0].Ranges {
			loc := tr.LocationTable[rg.PrimaryLocIdx()]
			name := tr.StringTable[rg.RangeNameIdx]
			rg.RangeNameIdx, rg.WarpLocIdxs = 0, nil
			want = append(want, got{rg, name, loc})
		}
		for j := range gots {
			gots[j].r.RangeNameIdx = 0
		}
		if !reflect.DeepEqual(gots, want) {
			t.Fatalf("buffer %d: Ranges reported\n%+v\nDecode decoded\n%+v", i, gots, want)
		}
	}
	// The generator must reach every outcome, and decode most buffers it
	// means to be valid.
	for _, k := range []string{"ok", "drop", "empty", "error"} {
		if kinds[k] < 500 {
			t.Errorf("%d buffers with outcome %s, want 500 or more: %v", kinds[k], k, kinds)
		}
	}
}

// TestDecodeMatchesOriginal checks that Decode returns the same trace and
// error as the Decode of 5e50a675a, frozen in decode_oracle_test.go, on
// random buffers. Decode and Ranges share rawBuffer.walk, so
// TestRangesMatchesDecode cannot see a fault in the walk; this test can.
func TestDecodeMatchesOriginal(t *testing.T) {
	r := rand.New(rand.NewPCG(3, 4))
	info := iket.LaunchInfo{KernelName: "k", Names: map[uint16]string{1: "a", 2: "b", 3: "c"}}
	n := 100000
	if testing.Short() {
		n = 10000
	}
	kinds := make(map[string]int)
	for i := range n {
		b := randomIKETBuffer(r)
		got, gerr := iket.Decode(b, info)
		want, werr := iket.OriginalDecode(b, info)
		if fmt.Sprint(gerr) != fmt.Sprint(werr) {
			t.Fatalf("buffer %d: Decode error %v, original %v", i, gerr, werr)
		}
		if !reflect.DeepEqual(got, want) {
			t.Fatalf("buffer %d: Decode returned\n%+v\noriginal returned\n%+v", i, got, want)
		}
		if got != nil {
			kinds["trace"]++
		} else {
			kinds["nil"]++
		}
	}
	if kinds["trace"] < n/10 || kinds["nil"] < n/10 {
		t.Errorf("outcomes %v, want at least %d of each", kinds, n/10)
	}
}

// TestRangesStops checks that Ranges stops at fn's first error and returns it.
func TestRangesStops(t *testing.T) {
	b, err := iket.NewBuffer(iket.Config{Warps: 3, MaxEventsPerWarp: 2})
	if err != nil {
		t.Fatal(err)
	}
	for seg := range 3 {
		putIKETRawSlot(b, 3, 2, seg, 0, 10, 1, iket.EventPosStart, iket.RangePushPop, iket.PayloadNone, 0, true)
		putIKETRawSlot(b, 3, 2, seg, 1, 20, iket.EventPop, iket.EventPosEnd, iket.RangePushPop, iket.PayloadNone, 0, true)
		putIKETSegmentMeta(b, seg, 2, 0, 1, uint32(seg), 0, 0, 0, 0)
	}
	stop := errors.New("stop")
	n := 0
	err = iket.Ranges(b, iket.LaunchInfo{KernelName: "k", Grid: [3]int{3, 1, 1}, Block: [3]int{32, 1, 1}}, func(iket.Range, string, iket.Location) error {
		n++
		if n == 2 {
			return stop
		}
		return nil
	})
	if err != stop || n != 2 {
		t.Errorf("Ranges returned %v after %d ranges, want %v after 2", err, n, stop)
	}
}

func ExampleRanges() {
	// One warp of each of two CTAs pushes and pops range 1.
	b, err := iket.NewBuffer(iket.Config{Grid: [3]int{2, 1, 1}, Block: [3]int{32, 1, 1}, MaxEventsPerWarp: 2})
	if err != nil {
		panic(err)
	}
	le := binary.LittleEndian
	for cta := range 2 {
		seg := b[64+cta*72:]
		le.PutUint32(seg[0:], 2)            // events used
		le.PutUint32(seg[8:], 1)            // SM ID + 1
		le.PutUint32(seg[20:], uint32(cta)) // CTA x
		for i, pos := range []iket.EventPos{iket.EventPosStart, iket.EventPosEnd} {
			ev := b[64+2*72+(2*cta+i)*24:]
			le.PutUint64(ev[0:], uint64(1000*(cta+1)+100*i*(cta+1))) // timestamp
			le.PutUint16(ev[8:], []uint16{1, iket.EventPop}[i])
			ev[10] = byte(pos)
			le.PutUint32(ev[12:], 0x4c414500|uint32(iket.RangePushPop)) // sealed
		}
	}
	info := iket.LaunchInfo{KernelName: "k", Grid: [3]int{2, 1, 1}, Block: [3]int{32, 1, 1}, Names: map[uint16]string{1: "main"}}
	err = iket.Ranges(b, info, func(r iket.Range, name string, loc iket.Location) error {
		fmt.Printf("%s on cta %d: %d ns\n", name, loc.CTAID[0], r.EndTs-r.StartTs)
		return nil
	})
	if err != nil {
		panic(err)
	}
	// Output:
	// main on cta 0: 100 ns
	// main on cta 1: 200 ns
}
