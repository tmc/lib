package smtopology

// A Launch is what one launch measured.
type Launch struct {
	VictimNS        float64 // device ns per unit of the victim's timed work
	InterfererNS    float64 // device ns the interferer ran
	InterfererUnits uint64  // passes or lines the interferer ran
}

// Reasons a launch is discarded, for [Sample.Discard].
const (
	DiscardUnwritten = "unwritten" // a block wrote nothing
	DiscardMoved     = "moved"     // a block ended on another SM than it started on
	DiscardPlacement = "placement" // not exactly one block on the victim SM and one on the interferer SM
	DiscardTimeout   = "timeout"   // a bounded wait ran out
	DiscardOverlap   = "overlap"   // the interference did not fall where it had to
	DiscardWork      = "work"      // the victim or interferer did not do its work
)

// Decode reads the words the blocks of one launch wrote, [OutWords] per
// block, for pair p of the given resource. It returns the reason to
// discard the launch, or "" if it counts.
//
// For [ICache] the interferer must have finished a pass before the
// victim's timed work began and still have been running when it ended;
// for [L2] it must have ended before the timed work began, and the
// victim must be back at the head of its chain.
func Decode(words []uint64, p Pair, resource string) (Launch, string) {
	var victim, interferer []uint64
	for b := 0; b+OutWords <= len(words); b += OutWords {
		w := words[b : b+OutWords]
		if w[0] == 0 || w[1] == 0 {
			return Launch{}, DiscardUnwritten
		}
		if w[0] != w[1] {
			return Launch{}, DiscardMoved
		}
		if w[7]&1 != 0 {
			return Launch{}, DiscardTimeout
		}
		sm := int(w[0]) - 1
		if (sm == p.Victim) != (w[2]&1 != 0) || (sm == p.Interferer) != (w[2]&2 != 0) {
			return Launch{}, DiscardPlacement
		}
		if sm == p.Victim {
			if victim != nil {
				return Launch{}, DiscardPlacement
			}
			victim = w
		}
		if sm == p.Interferer {
			if interferer != nil {
				return Launch{}, DiscardPlacement
			}
			interferer = w
		}
	}
	if victim == nil || interferer == nil {
		return Launch{}, DiscardPlacement
	}
	if victim[4] == 0 || victim[3] == 0 || (resource == L2 && victim[7]>>8 != 0) {
		return Launch{}, DiscardWork
	}
	l := Launch{VictimNS: float64(victim[3]) / float64(victim[4])}
	if p.Control() {
		return l, ""
	}
	l.InterfererNS, l.InterfererUnits = float64(interferer[3]), interferer[4]
	ok := interferer[5] != 0 && interferer[5] <= victim[5] && interferer[6] >= victim[6]
	if resource == L2 {
		ok = interferer[5] != 0 && interferer[6] <= victim[5]
	} else if l.InterfererUnits == 0 {
		return Launch{}, DiscardWork
	}
	if !ok {
		return Launch{}, DiscardOverlap
	}
	return l, ""
}
