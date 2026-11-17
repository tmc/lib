package ring

import (
	"bufio"
	"cmp"
	"encoding/json"
	"fmt"
	"io"
	"slices"
	"strconv"
)

// WriteChromeTrace writes t as Chrome Trace Event JSON, which
// ui.perfetto.dev and chrome://tracing load. Each SM is a process, so
// Perfetto shows one track group per SM, and each warp is a thread
// within it, numbered block*32 + warp. names maps event ids to span
// names; an id it lacks is named "id N". Times are microseconds from the
// earliest start, and otherData records that start as origin_ns.
//
// The dropped count goes in otherData and, when nonzero, in a global
// instant event, so a trace that lost events says so on its timeline.
// Point markers ([Event.IsMarker]) are emitted as thread-scoped instant
// events ("ph":"i","s":"t") without a duration field.
// WriteChromeTrace returns [ErrNoEvents] for a trace with no events and
// no drops.
func (t *Trace) WriteChromeTrace(w io.Writer, names map[uint16]string) error {
	if len(t.Events) == 0 && t.Dropped == 0 {
		return ErrNoEvents
	}
	var origin uint64
	if len(t.Events) > 0 {
		origin = t.Events[0].Start
		for _, e := range t.Events {
			origin = min(origin, e.Start)
		}
	}
	bw := bufio.NewWriter(w)
	fmt.Fprintf(bw, `{"displayTimeUnit":"ns","otherData":{"clock":"globaltimer","origin_ns":"%d","rings":%d,"capacity":%d,"events":%d,"dropped":%d},"traceEvents":[`,
		origin, t.Config.Rings, t.Config.Capacity, len(t.Events), t.Dropped)
	sep := "\n"
	event := func(format string, args ...any) {
		bw.WriteString(sep)
		fmt.Fprintf(bw, format, args...)
		sep = ",\n"
	}
	if t.Dropped > 0 {
		event(`{"ph":"i","s":"g","name":%s,"ts":0,"pid":0,"tid":0}`, ringQuote(fmt.Sprintf("cudaprofile: %d events dropped", t.Dropped)))
	}
	type thread struct {
		sm    uint32
		block uint32
		warp  uint16
	}
	var sms []uint32
	var threads []thread
	for _, e := range t.Events {
		sms = append(sms, e.SM)
		threads = append(threads, thread{e.SM, e.Block, e.Warp})
	}
	slices.Sort(sms)
	for _, sm := range slices.Compact(sms) {
		event(`{"ph":"M","name":"process_name","pid":%d,"args":{"name":"SM %d"}}`, sm, sm)
		event(`{"ph":"M","name":"process_sort_index","pid":%d,"args":{"sort_index":%d}}`, sm, sm)
	}
	slices.SortFunc(threads, func(a, b thread) int {
		if a.sm != b.sm {
			return cmp.Compare(a.sm, b.sm)
		}
		return cmp.Compare(ringTID(a.block, a.warp), ringTID(b.block, b.warp))
	})
	for _, th := range slices.Compact(threads) {
		event(`{"ph":"M","name":"thread_name","pid":%d,"tid":%d,"args":{"name":"block %d warp %d"}}`, th.sm, ringTID(th.block, th.warp), th.block, th.warp)
	}
	quoted := make(map[uint16]string)
	for _, e := range t.Events {
		name, ok := quoted[e.ID]
		if !ok {
			s, ok := names[e.ID]
			if !ok {
				s = "id " + strconv.Itoa(int(e.ID))
			}
			name = ringQuote(s)
			quoted[e.ID] = name
		}
		if e.IsMarker() {
			event(`{"ph":"i","s":"t","name":%s,"pid":%d,"tid":%d,"ts":%s,"args":{"id":%d,"block":%d,"warp":%d}}`,
				name, e.SM, ringTID(e.Block, e.Warp), ringMicros(e.Start-origin), e.ID, e.Block, e.Warp)
		} else {
			event(`{"ph":"X","name":%s,"pid":%d,"tid":%d,"ts":%s,"dur":%s,"args":{"id":%d,"block":%d,"warp":%d}}`,
				name, e.SM, ringTID(e.Block, e.Warp), ringMicros(e.Start-origin), ringMicros(e.End-e.Start), e.ID, e.Block, e.Warp)
		}
	}
	bw.WriteString("\n]}\n")
	return bw.Flush()
}

// tid is the Chrome trace thread id of a warp: at most 32 warps fit in a
// block.
func ringTID(block uint32, warp uint16) int64 { return int64(block)*32 + int64(warp) }

// micros formats ns as microseconds with nanosecond precision.
func ringMicros(ns uint64) string {
	return fmt.Sprintf("%d.%03d", ns/1000, ns%1000)
}

func ringQuote(s string) string {
	b, _ := json.Marshal(s) // a string always marshals
	return string(b)
}
