package timeline

import (
	"cmp"
	"errors"
	"fmt"
	"sort"
	"strings"

	"github.com/tmc/lib/nvidia/x/obs/internal/obsprofcore"
)

// ErrMultiProcess reports a capture with more than one active process
// generation journal when a single-process analysis is requested.
var ErrMultiProcess = errors.New("multiple process journals")

// A StreamKey uniquely identifies a CUDA stream across process generations and
// devices in a capture.
//
// Stream IDs are process-local, so two processes using stream 7 represent two
// distinct streams and carry distinct StreamKeys.
type StreamKey struct {
	Journal string
	Device  uint32
	Stream  uint32
}

// String formats k for diagnostics and display.
func (k StreamKey) String() string {
	if k.Journal == "" {
		return fmt.Sprintf("device %d stream %d", k.Device, k.Stream)
	}
	return fmt.Sprintf("%s: device %d stream %d", k.Journal, k.Device, k.Stream)
}

// CompareStreamKey orders StreamKeys by Journal, then Device, then Stream.
func CompareStreamKey(a, b StreamKey) int {
	if c := cmp.Compare(a.Journal, b.Journal); c != 0 {
		return c
	}
	if c := cmp.Compare(a.Device, b.Device); c != 0 {
		return c
	}
	return cmp.Compare(a.Stream, b.Stream)
}

// StreamKey returns the process-, device-, and stream-scoped key of e.
func (e Event) StreamKey() StreamKey {
	return StreamKey{Journal: e.Journal, Device: e.Device, Stream: e.Stream}
}

// StreamKey returns the process-, device-, and stream-scoped key of a.
func (a Activity) StreamKey() StreamKey {
	return StreamKey{Journal: a.Journal, Device: a.Device, Stream: a.Stream}
}

// GroupEventsByStream groups events by their [StreamKey].
func GroupEventsByStream(events []Event) map[StreamKey][]Event {
	out := make(map[StreamKey][]Event)
	for _, ev := range events {
		k := ev.StreamKey()
		out[k] = append(out[k], ev)
	}
	return out
}

// GroupActivitiesByStream groups activities by their [StreamKey].
func GroupActivitiesByStream(activities []Activity) map[StreamKey][]Activity {
	out := make(map[StreamKey][]Activity)
	for _, a := range activities {
		k := a.StreamKey()
		out[k] = append(out[k], a)
	}
	return out
}

// EventsByStream returns the device activities of cap keyed by [StreamKey], so
// distinct process generations or devices that share a stream ID never merge.
//
// The source precedence and second return match [Events]: pprof samples when
// timed, journals otherwise, and JSON activity files when neither yields an
// event.
func EventsByStream(cap *obsprofcore.Capture) (map[StreamKey][]Event, bool) {
	if cap == nil {
		return make(map[StreamKey][]Event), false
	}
	events := profileEvents(cap)
	if !anyEventTimed(events) {
		if jevents, opaque, err := JournalEvents(cap); err == nil && anyEventTimed(jevents) {
			return GroupEventsByStream(jevents), opaque
		}
	}
	if len(events) == 0 && len(cap.Files) > 0 {
		for _, fname := range []string{"activities.json", "capture-status.json", "status.json", "trace.json"} {
			if data, ok := cap.Files[fname]; ok && len(data) > 0 {
				events = parseStreamEventsFromJSON(data)
				if len(events) > 0 {
					break
				}
			}
		}
	}
	return GroupEventsByStream(events), false
}

// ActiveProcessJournals returns the sorted distinct journal names in records
// that contributed CUDA device work. Journals admitted as [Journal.NoCUDA] are
// excluded because their process ran no CUDA.
func ActiveProcessJournals(records Records) []string {
	seen := make(map[string]bool)
	for _, a := range records.Activities {
		if a.Journal != "" {
			seen[a.Journal] = true
		}
	}
	for _, g := range records.Graphs {
		if g.Journal != "" {
			seen[g.Journal] = true
		}
	}
	if len(seen) == 0 {
		for _, j := range records.Journals {
			if !j.NoCUDA && j.Name != "" {
				seen[j.Name] = true
			}
		}
	}
	out := make([]string, 0, len(seen))
	for name := range seen {
		out = append(out, name)
	}
	sort.Strings(out)
	return out
}

// CheckSingleProcess returns an error wrapping [ErrMultiProcess] if records
// contains more than one active process generation journal. Single-process
// readers call this when merging process-local stream IDs across processes
// would corrupt their analysis.
func CheckSingleProcess(records Records, command string) error {
	active := ActiveProcessJournals(records)
	if len(active) <= 1 {
		return nil
	}
	return &refusal{
		msg: fmt.Sprintf("%s: capture contains %d active process journals (%s); single-process analysis cannot merge process-local stream IDs across processes: re-run with -per-process or select a single process generation",
			command, len(active), strings.Join(active, ", ")),
		kind: ErrMultiProcess,
	}
}
