package cudaprof

import (
	"bufio"
	"errors"
	"fmt"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/timeline"
	"io"
	"sort"
	"strconv"
	"strings"
)

// The sources of a window.
const (
	Profiler = "profiler" // a cudaProfilerStart/cudaProfilerStop pair
	NVTX     = "nvtx"     // an NVTX range
	Supplied = "supplied" // a timestamp pair supplied by a controller
)

// A Window is a named interval [Start, End) on a capture's device clock, in
// nanoseconds.
type LaunchWindow struct {
	Name   string `json:"name"`
	Source string `json:"source"`
	// Index numbers the windows of one source and name from 0, by start.
	Index int   `json:"index"`
	Start int64 `json:"start_ns"`
	End   int64 `json:"end_ns"`
}

// Nanos returns the length of w.
func (w LaunchWindow) Nanos() int64 { return w.End - w.Start }

// String returns the spec that selects w alone.
func (w LaunchWindow) String() string {
	return fmt.Sprintf("%s:%s#%d", w.Source, w.Name, w.Index)
}

// A Set is the windows of one capture, ordered by start.
type Set []LaunchWindow

// FromRanges returns one window per NVTX range, named as the range is. A
// range that spans no time is left out.
func FromRanges(ranges []timeline.Range) Set {
	var s Set
	for _, r := range ranges {
		if r.End > r.Start {
			s = append(s, LaunchWindow{Name: r.Name, Source: NVTX, Start: r.Start, End: r.End})
		}
	}
	return s.index()
}

// A Pair is the device timestamps of one profiler start and its stop.
type Pair struct {
	Start, End int64
}

// FromPairs returns one window per profiler start/stop pair. Pair i takes
// names[i], or "phase<i>" when names is shorter: the profiler API carries no
// name, so the caller supplies them in the order the target opened the range.
// More names than pairs, an empty or repeated name, and a pair that spans no
// time are errors.
func FromPairs(pairs []Pair, names []string) (Set, error) {
	if len(names) > len(pairs) {
		return nil, fmt.Errorf("%d window names for %d profiler ranges", len(names), len(pairs))
	}
	seen := make(map[string]bool)
	var s Set
	for i, p := range pairs {
		name := "phase" + strconv.Itoa(i)
		if i < len(names) {
			name = names[i]
		}
		if name == "" {
			return nil, fmt.Errorf("profiler range %d: empty window name", i)
		}
		if seen[name] {
			return nil, fmt.Errorf("profiler range %d: window name %q repeats", i, name)
		}
		seen[name] = true
		if p.End <= p.Start {
			return nil, fmt.Errorf("profiler range %d (%s): stop %d is not after start %d", i, name, p.End, p.Start)
		}
		s = append(s, LaunchWindow{Name: name, Source: Profiler, Start: p.Start, End: p.End})
	}
	return s.index(), nil
}

// Parse reads supplied windows, one per line:
//
//	name start_ns end_ns
//
// or the event form a controller appends to as the target runs,
//
//	name start start_ns
//	name stop end_ns
//
// where each stop closes the open start of the same name. Timestamps are
// nanoseconds on the capture's clock. Blank lines and lines beginning with #
// are skipped. A stop with no open start, a start left open, a start reopened
// before its stop and an interval that spans no time are errors.
func ParseWindow(r io.Reader) (Set, error) {
	var s Set
	open := make(map[string]int64)
	sc := bufio.NewScanner(r)
	for n := 1; sc.Scan(); n++ {
		line := strings.TrimSpace(sc.Text())
		if line == "" || strings.HasPrefix(line, "#") {
			continue
		}
		f := strings.Fields(line)
		if len(f) != 3 {
			return nil, fmt.Errorf("line %d: want \"name start_ns end_ns\" or \"name start|stop ns\", got %q", n, line)
		}
		name := f[0]
		last, err := strconv.ParseInt(f[2], 10, 64)
		if err != nil {
			return nil, fmt.Errorf("line %d: timestamp %q: %w", n, f[2], err)
		}
		var start int64
		switch f[1] {
		case "start":
			if _, ok := open[name]; ok {
				return nil, fmt.Errorf("line %d: window %q started while open", n, name)
			}
			open[name] = last
			continue
		case "stop":
			at, ok := open[name]
			if !ok {
				return nil, fmt.Errorf("line %d: window %q stopped while not open", n, name)
			}
			delete(open, name)
			start = at
		default:
			if start, err = strconv.ParseInt(f[1], 10, 64); err != nil {
				return nil, fmt.Errorf("line %d: timestamp %q: %w", n, f[1], err)
			}
		}
		if last <= start {
			return nil, fmt.Errorf("line %d: window %q: end %d is not after start %d", n, name, last, start)
		}
		s = append(s, LaunchWindow{Name: name, Source: Supplied, Start: start, End: last})
	}
	if err := sc.Err(); err != nil {
		return nil, err
	}
	if len(open) > 0 {
		names := make([]string, 0, len(open))
		for name := range open {
			names = append(names, name)
		}
		sort.Strings(names)
		return nil, fmt.Errorf("window %q never stopped", names[0])
	}
	return s.index(), nil
}

// Merge returns the windows of every set as one set.
func Merge(sets ...Set) Set {
	var s Set
	for _, t := range sets {
		s = append(s, t...)
	}
	return s.index()
}

// index orders s by start and numbers the occurrences of each source and name.
func (s Set) index() Set {
	sort.SliceStable(s, func(i, j int) bool {
		if s[i].Start != s[j].Start {
			return s[i].Start < s[j].Start
		}
		return s[i].End < s[j].End
	})
	type key struct{ source, name string }
	next := make(map[key]int)
	for i := range s {
		k := key{s[i].Source, s[i].Name}
		s[i].Index = next[k]
		next[k]++
	}
	return s
}

// A Name is one window name of a set and how often it occurs.
type Name struct {
	Name   string `json:"name"`
	Source string `json:"source"`
	Count  int    `json:"count"`
	Nanos  int64  `json:"total_ns"` // summed over occurrences
	First  int64  `json:"first_start_ns"`
}

// Names lists the distinct windows of s in order of first start.
func (s Set) Names() []Name {
	type key struct{ source, name string }
	at := make(map[key]int)
	var out []Name
	for _, w := range s {
		k := key{w.Source, w.Name}
		i, ok := at[k]
		if !ok {
			i = len(out)
			at[k] = i
			out = append(out, Name{Name: w.Name, Source: w.Source, First: w.Start})
		}
		out[i].Count++
		out[i].Nanos += w.Nanos()
	}
	return out
}

// Select returns the windows spec names. A spec is
//
//	[source:]name[#index]
//
// where source is profiler, nvtx or supplied. Without a source the name must
// belong to one source only; without an index every occurrence is selected.
// The name must match exactly. A spec that selects nothing is an error that
// lists the names the set holds.
func (s Set) Select(spec string) (WindowSelection, error) {
	source, name, index := "", spec, -1
	for _, src := range []string{Profiler, NVTX, Supplied} {
		if rest, ok := strings.CutPrefix(spec, src+":"); ok {
			source, name = src, rest
			break
		}
	}
	// A range may itself be named "step#3": the whole name wins when a
	// window has it.
	whole := false
	for _, w := range s {
		whole = whole || w.Name == name
	}
	if i := strings.LastIndexByte(name, '#'); i >= 0 && !whole {
		if n, err := strconv.Atoi(name[i+1:]); err == nil && n >= 0 {
			name, index = name[:i], n
		}
	}
	if name == "" {
		return WindowSelection{}, fmt.Errorf("window spec %q names no window", spec)
	}
	sel := WindowSelection{Spec: spec}
	sources := make(map[string]bool)
	for _, w := range s {
		if w.Name != name || source != "" && w.Source != source {
			continue
		}
		sources[w.Source] = true
		if index < 0 || w.Index == index {
			sel.Windows = append(sel.Windows, w)
		}
	}
	if len(sources) > 1 {
		return WindowSelection{}, fmt.Errorf("window %q exists in several sources; qualify it, as in %s:%s", name, NVTX, name)
	}
	if len(sel.Windows) == 0 {
		return WindowSelection{}, fmt.Errorf("no window matches %q; the capture has %s", spec, s.describe())
	}
	sel.merge()
	return sel, nil
}

func (s Set) describe() string {
	names := s.Names()
	if len(names) == 0 {
		return "no windows"
	}
	const limit = 12
	var b strings.Builder
	for i, n := range names {
		if i == limit {
			fmt.Fprintf(&b, ", and %d more", len(names)-limit)
			break
		}
		if i > 0 {
			b.WriteString(", ")
		}
		fmt.Fprintf(&b, "%s:%s (%d)", n.Source, n.Name, n.Count)
	}
	return b.String()
}

// A Selection is the windows one spec selected. Its interval is the union of
// Windows, which may overlap when ranges of one name are open on several
// threads at once.
type WindowSelection struct {
	Spec    string         `json:"spec"`
	Windows []LaunchWindow `json:"windows"`

	spans []LaunchWindow // disjoint, by start
}

// Of returns the selection of the given windows.
func Of(spec string, windows ...LaunchWindow) WindowSelection {
	sel := WindowSelection{Spec: spec, Windows: windows}
	sel.merge()
	return sel
}

func (s *WindowSelection) merge() {
	ws := append([]LaunchWindow(nil), s.Windows...)
	sort.Slice(ws, func(i, j int) bool { return ws[i].Start < ws[j].Start })
	s.spans = s.spans[:0]
	for _, w := range ws {
		if n := len(s.spans); n > 0 && w.Start <= s.spans[n-1].End {
			s.spans[n-1].End = max(s.spans[n-1].End, w.End)
			continue
		}
		s.spans = append(s.spans, LaunchWindow{Start: w.Start, End: w.End})
	}
}

// Nanos returns the time the selection covers, counting overlap once.
func (s WindowSelection) Nanos() int64 {
	var n int64
	for _, w := range s.spans {
		n += w.Nanos()
	}
	return n
}

// Bounds returns the start of the first selected window and the end of the
// last.
func (s WindowSelection) Bounds() (start, end int64) {
	if len(s.spans) == 0 {
		return 0, 0
	}
	return s.spans[0].Start, s.spans[len(s.spans)-1].End
}

// A Placement says where an interval lies against a selection.
type Placement int

const (
	Outside   Placement = iota // touches no selected interval
	Inside                     // lies entirely inside one selected interval
	Straddler                  // crosses an edge of a selected interval
)

// Place places the interval [start, end]. An interval is Inside when
// span.Start <= start and end <= span.End for one selected span: a record
// that ends exactly at the window's end is inside, and one that starts
// exactly there is outside.
func (s WindowSelection) Place(start, end int64) Placement {
	i := sort.Search(len(s.spans), func(i int) bool { return s.spans[i].End >= start })
	p := Outside
	for ; i < len(s.spans) && s.spans[i].Start <= end; i++ {
		w := s.spans[i]
		if w.Start <= start && end <= w.End {
			return Inside
		}
		if end > w.Start && start < w.End {
			p = Straddler
		}
	}
	return p
}

// Intersect returns the parts of [start, end) the selection covers, in order.
func (s WindowSelection) Intersect(start, end int64) []Pair {
	var out []Pair
	for _, w := range s.spans {
		if lo, hi := max(start, w.Start), min(end, w.End); lo < hi {
			out = append(out, Pair{lo, hi})
		}
	}
	return out
}

// Clip returns how much of [start, end) the selection covers.
func (s WindowSelection) Clip(start, end int64) int64 {
	var n int64
	for _, p := range s.Intersect(start, end) {
		n += p.End - p.Start
	}
	return n
}

// Activities returns the records of acts that lie entirely inside the
// selection, in their original order, and counts the ones that cross an edge
// and the ones outside. A record whose End precedes its Start is an error.
func (s WindowSelection) Activities(acts []timeline.Activity) (inside []timeline.Activity, straddlers, outside int, err error) {
	if len(s.spans) == 0 {
		return nil, 0, 0, errors.New("empty window selection")
	}
	for _, a := range acts {
		if a.End < a.Start {
			return nil, 0, 0, fmt.Errorf("record %d of %s ends before it starts", a.Sequence, a.Journal)
		}
		switch s.Place(a.Start, a.End) {
		case Inside:
			inside = append(inside, a)
		case Straddler:
			straddlers++
		default:
			outside++
		}
	}
	return inside, straddlers, outside, nil
}
