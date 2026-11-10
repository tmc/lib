package cudapdl

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/cudalaunch"
)

// A StreamLaunch is one launch in a stream, with the device memory it
// accesses. CheckStream takes a stream's launches in stream order.
type StreamLaunch struct {
	Name string

	// Programmatic reports that the launch allows programmatic stream
	// serialization (cudalaunch.ProgrammaticStreamSerializationAttr): it
	// may start once its predecessor has started, not once it has
	// completed.
	Programmatic bool

	// Waits reports that every thread of the launch executes
	// griddepcontrol.wait.
	Waits bool

	Accesses []StreamAccess
}

// A StreamAccess is one access of a launch to device memory. The zero
// value of each flag is the one that orders the access least.
type StreamAccess struct {
	Range  cudalaunch.Range
	Access AccessMode

	// AfterWait reports that the access follows griddepcontrol.wait on
	// every path. It means nothing in a launch that does not wait.
	AfterWait bool

	// NonCoherent reports that a read may go through the non-coherent
	// path, as an __ldg load and a load through a const __restrict__
	// pointer may: the compiler may issue ld.global.nc, which it need not
	// order after griddepcontrol.wait, so the read counts as at the
	// launch's start wherever it is written.
	NonCoherent bool
}

// A Hazard is a pair of accesses to overlapping memory, at least one a
// write and not both atomic, where nothing guarantees that launch Earlier
// has completed, and its writes are visible, before the access of launch
// Later.
type Hazard struct {
	Earlier, Later             int // indices of the launches
	EarlierAccess, LaterAccess int // indices of the accesses in them
	Reason                     string
}

func (h Hazard) String() string { return h.Reason }

// CheckStream returns the hazards between the accesses of launches, in
// stream order. It assumes of each launch only what the stream and its
// declarations guarantee:
//   - A launch that is not programmatic starts after every earlier launch
//     has completed.
//   - A programmatic launch starts no earlier than its predecessor, and
//     its griddepcontrol.wait returns once its predecessor has completed.
//   - A launch completes after its wait, and so after everything that wait
//     covers, and after all its own accesses.
//
// A launch that completes before its predecessor has, because it is
// programmatic and does not wait, therefore leaves that predecessor
// uncovered for the launches after it.
func CheckStream(launches []StreamLaunch) []Hazard {
	// done[i] lists the launches known complete when launch i starts,
	// waited[i] those known complete when its wait returns, and end[i]
	// those known complete when it completes, itself included.
	n := len(launches)
	done, waited, end := make([][]bool, n), make([][]bool, n), make([][]bool, n)
	for i, l := range launches {
		done[i] = make([]bool, n)
		if i > 0 {
			if l.Programmatic {
				copy(done[i], done[i-1])
			} else {
				copy(done[i], end[i-1])
			}
		}
		waited[i] = done[i]
		if l.Waits && l.Programmatic && i > 0 {
			waited[i] = make([]bool, n)
			for j := range i {
				waited[i][j] = done[i][j] || end[i-1][j]
			}
		}
		end[i] = make([]bool, n)
		copy(end[i], waited[i])
		end[i][i] = true
	}

	var hazards []Hazard
	for i, l := range launches {
		for bi, b := range l.Accesses {
			known, why := done[i], ""
			switch {
			case !l.Waits:
				why = fmt.Sprintf("%s does not wait", l.Name)
			case !b.AfterWait:
				why = fmt.Sprintf("%s accesses it before griddepcontrol.wait", l.Name)
			case b.NonCoherent && b.Access.reads() && !b.Access.writes():
				why = fmt.Sprintf("%s reads it through the non-coherent path, which griddepcontrol.wait does not order", l.Name)
			default:
				known = waited[i]
			}
			for j := range i {
				if known[j] {
					continue
				}
				for ai, a := range launches[j].Accesses {
					if !a.Access.writes() && !b.Access.writes() || a.Access == AccessAtomic && b.Access == AccessAtomic || !a.Range.Overlaps(b.Range) {
						continue
					}
					reason := why
					if reason == "" {
						reason = fmt.Sprintf("griddepcontrol.wait in %s does not cover %s: %s", l.Name, launches[j].Name, uncovered(launches, j, i))
					}
					hazards = append(hazards, Hazard{
						Earlier: j, Later: i, EarlierAccess: ai, LaterAccess: bi,
						Reason: fmt.Sprintf("launch %d %s %s %#x, which launch %d %s %s and may not have completed: %s",
							i, l.Name, verb(b.Access), b.Range.Ptr, j, launches[j].Name, verb(a.Access), reason),
					})
				}
			}
		}
	}
	return hazards
}

// uncovered names a launch between j and i that leaves j's completion
// unknown to i's wait: a programmatic launch that does not wait.
func uncovered(launches []StreamLaunch, j, i int) string {
	for k := j + 1; k < i; k++ {
		if l := launches[k]; l.Programmatic && !l.Waits {
			return fmt.Sprintf("%s is programmatic and does not wait", l.Name)
		}
	}
	return "an earlier launch may still run"
}

func verb(m AccessMode) string {
	switch {
	case m == AccessAtomic:
		return "atomically updates"
	case m.reads() && m.writes():
		return "reads and writes"
	case m.writes():
		return "writes"
	case m.reads():
		return "reads"
	}
	return m.String()
}
