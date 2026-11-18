package sass

import (
	"encoding/json"
	"fmt"
	"io"
)

// WaterfallOptions configures [Function.WaterfallTrace].
type WaterfallOptions struct {
	// Arch selects the control-code encoding table. Currently only [SM121a] is supported.
	Arch Arch

	// WarpSlots is the number of warp tracks to emit. Values <= 0 default to 1.
	WarpSlots int
}

// WaterfallTrace is a Chrome Trace Event JSON document representing a SASS
// function's instructions in stall-field order.
//
// Timing values (ts, dur) are derived from the 4-bit stall field in each
// instruction's control word, not hardware latency tables.
type WaterfallTrace struct {
	Metadata    WaterfallMetadata `json:"metadata"`
	TraceEvents []WaterfallEvent  `json:"traceEvents"`
}

// WaterfallMetadata documents the timing model of a [WaterfallTrace].
type WaterfallMetadata struct {
	Function    string `json:"function"`
	Arch        Arch   `json:"arch"`
	TimingModel string `json:"timing_model"`
	WarpSlots   int    `json:"warp_slots"`
}

// WaterfallEvent is one Chrome Trace Event in a [WaterfallTrace].
type WaterfallEvent struct {
	Phase string         `json:"ph"`
	PID   int            `json:"pid"`
	TID   int            `json:"tid"`
	TS    uint64         `json:"ts,omitempty"`
	Dur   uint64         `json:"dur,omitempty"`
	ID    uint64         `json:"id,omitempty"`
	Name  string         `json:"name"`
	Cat   string         `json:"cat,omitempty"`
	Args  map[string]any `json:"args,omitempty"`
}

const waterfallTimingModel = "stall-field order (not latency)"

// WaterfallTrace builds a Chrome Trace Event JSON structure for fn, with one
// track per warp slot and instruction durations taken from the control word's
// stall field.
func (f *Function) WaterfallTrace(opts WaterfallOptions) (*WaterfallTrace, error) {
	if f == nil {
		return nil, fmt.Errorf("cudasass: nil function")
	}
	slots := opts.WarpSlots
	if slots <= 0 {
		slots = 1
	}
	tr := &WaterfallTrace{
		Metadata: WaterfallMetadata{
			Function:    f.Name,
			Arch:        opts.Arch,
			TimingModel: waterfallTimingModel,
			WarpSlots:   slots,
		},
	}
	for s := 0; s < slots; s++ {
		tr.TraceEvents = append(tr.TraceEvents, WaterfallEvent{
			Phase: "M",
			PID:   1,
			TID:   s,
			Name:  "thread_name",
			Args: map[string]any{
				"name": fmt.Sprintf("Warp Slot %d", s),
			},
		})
	}

	type barrierProducer struct {
		slot int
		ts   uint64
		pc   uint64
	}
	var lastWriter [6]*barrierProducer
	var lastReader [6]*barrierProducer
	cursors := make([]uint64, slots)
	var nextFlowID uint64 = 1

	for idx, inst := range f.Instructions {
		ctrl, err := DecodeControl(inst.Encoding, opts.Arch)
		if err != nil {
			return nil, fmt.Errorf("cudasass: instruction %#x: %w", inst.Address, err)
		}
		slot := idx % slots
		start := cursors[slot]
		dur := uint64(ctrl.Stall)
		if dur == 0 {
			dur = 1
		}
		cursors[slot] = start + dur

		args := map[string]any{
			"pc":           fmt.Sprintf("%#04x", inst.Address),
			"stall":        ctrl.Stall,
			"yield":        ctrl.Yield,
			"wait_mask":    fmt.Sprintf("%#02x", ctrl.WaitMask),
			"timing_model": waterfallTimingModel,
		}
		if ctrl.WriteBarrier != NoBarrier {
			args["write_barrier"] = ctrl.WriteBarrier
		}
		if ctrl.ReadBarrier != NoBarrier {
			args["read_barrier"] = ctrl.ReadBarrier
		}

		tr.TraceEvents = append(tr.TraceEvents, WaterfallEvent{
			Phase: "X",
			PID:   1,
			TID:   slot,
			TS:    start,
			Dur:   dur,
			Name:  fmt.Sprintf("%#04x %s", inst.Address, inst.Opcode),
			Cat:   "stall-field-order",
			Args:  args,
		})

		// Emit flow events for any waited-on scoreboard barriers.
		for b := 0; b < 6; b++ {
			if !ctrl.Waits(b) {
				continue
			}
			for _, prod := range []*barrierProducer{lastWriter[b], lastReader[b]} {
				if prod == nil {
					continue
				}
				fid := nextFlowID
				nextFlowID++
				tr.TraceEvents = append(tr.TraceEvents,
					WaterfallEvent{
						Phase: "s",
						PID:   1,
						TID:   prod.slot,
						TS:    prod.ts,
						ID:    fid,
						Name:  fmt.Sprintf("barrier b%d", b),
						Cat:   "scoreboard",
					},
					WaterfallEvent{
						Phase: "f",
						PID:   1,
						TID:   slot,
						TS:    start,
						ID:    fid,
						Name:  fmt.Sprintf("barrier b%d", b),
						Cat:   "scoreboard",
					},
				)
			}
		}

		if ctrl.WriteBarrier < 6 {
			lastWriter[ctrl.WriteBarrier] = &barrierProducer{slot: slot, ts: start, pc: inst.Address}
		}
		if ctrl.ReadBarrier < 6 {
			lastReader[ctrl.ReadBarrier] = &barrierProducer{slot: slot, ts: start, pc: inst.Address}
		}
	}

	return tr, nil
}

// WriteWaterfallJSON writes the Chrome Trace Event JSON for f to w.
func (f *Function) WriteWaterfallJSON(w io.Writer, opts WaterfallOptions) error {
	tr, err := f.WaterfallTrace(opts)
	if err != nil {
		return err
	}
	enc := json.NewEncoder(w)
	enc.SetIndent("", "  ")
	return enc.Encode(tr)
}
