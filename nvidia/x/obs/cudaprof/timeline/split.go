package timeline

import (
	"cmp"
	"fmt"
	"maps"
	"math"
	"slices"

	"github.com/tmc/lib/nvidia/x/obs/internal/obsprofcore"
)

// A ProcessCapture is the part of a capture that one process generation
// recorded.
type ProcessCapture struct {
	Process    uint64
	Generation uint64
	// Journal is the name of the generation's journal member.
	Journal string
	// Devices lists the devices the generation's activities ran on, in
	// increasing order.
	Devices []uint32
	// Capture holds the capture's files with only this generation's journal
	// and no pprof projection, so its timeline comes from that journal.
	Capture *obsprofcore.Capture
}

// SplitProcesses returns one capture for each process generation of cap that
// recorded device activity, ordered by process and generation. A server whose
// tensor-parallel workers are separate processes, captured together, splits
// into one capture per worker.
//
// It refuses a capture that [Journals] refuses, and a journal whose records
// carry more than one process generation, which cannot be divided by journal.
// Generations with no device activity, such as a launcher or a tokenizer, are
// left out.
func SplitProcesses(cap *obsprofcore.Capture) ([]ProcessCapture, error) {
	return SplitProcessesLimits(cap, MaxRecords, obsprofcore.MaxCaptureInputBytes)
}

// SplitProcessesLimits is like [SplitProcesses], decoding each journal under
// the given record and decompressed byte bounds. Zero bounds select defaults
// ([MaxRecords] and [obsprofcore.MaxCaptureInputBytes]); negative bounds remove
// the corresponding limit.
func SplitProcessesLimits(cap *obsprofcore.Capture, maxRecords, maxBytes int64) ([]ProcessCapture, error) {
	journals, err := Journals(cap)
	if err != nil {
		return nil, err
	}
	switch {
	case maxRecords == 0:
		maxRecords = MaxRecords
	case maxRecords < 0:
		maxRecords = math.MaxUint32
	}
	switch {
	case maxBytes == 0:
		maxBytes = obsprofcore.MaxCaptureInputBytes
	case maxBytes < 0:
		maxBytes = math.MaxInt64
	}
	records, err := Decode(journals, maxRecords, maxBytes)
	if err != nil {
		return nil, err
	}
	devices := map[string]map[uint32]bool{}
	for _, a := range records.Activities {
		if devices[a.Journal] == nil {
			devices[a.Journal] = map[uint32]bool{}
		}
		devices[a.Journal][a.Device] = true
	}
	for _, g := range records.Graphs {
		if devices[g.Journal] == nil {
			devices[g.Journal] = map[uint32]bool{}
		}
		devices[g.Journal][g.Device] = true
	}
	var out []ProcessCapture
	for _, j := range records.Journals {
		name := j.Name
		if devices[name] == nil {
			continue
		}
		if j.Process == 0 {
			return nil, fmt.Errorf("journal %s holds records of more than one process generation", name)
		}
		files := make(map[string][]byte, len(cap.Files))
		for f, data := range cap.Files {
			if f == name || !obsprofcore.IsJournalName(f) {
				files[f] = data
			}
		}
		sub := *cap
		sub.Profile = nil
		sub.Files = files
		out = append(out, ProcessCapture{
			Process:    j.Process,
			Generation: j.Generation,
			Journal:    name,
			Devices:    slices.Sorted(maps.Keys(devices[name])),
			Capture:    &sub,
		})
	}
	slices.SortFunc(out, func(a, b ProcessCapture) int {
		return cmp.Or(cmp.Compare(a.Process, b.Process), cmp.Compare(a.Generation, b.Generation))
	})
	return out, nil
}
