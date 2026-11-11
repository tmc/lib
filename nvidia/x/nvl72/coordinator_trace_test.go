package nvl72

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/racktopology"
)

// checkTrace checks every event of a Coordinator trace against the
// invariants documented on Coordinator. It reads only the trace, as an
// external checker would.
func checkTrace(events []CoordinatorEvent) error {
	for i, e := range events {
		if err := checkEvent(e); err != nil {
			return fmt.Errorf("event %d (%s): %w", i, e.Op, err)
		}
		if e.Seq != i {
			return fmt.Errorf("event %d: seq %d", i, e.Seq)
		}
		if i > 0 && !stateEqual(events[i-1].After, e.Before) {
			return fmt.Errorf("event %d: before %v is not the previous after %v", i, e.Before, events[i-1].After)
		}
	}
	return nil
}

func stateEqual(a, b CoordinatorState) bool {
	return slices.Equal(a.Active, b.Active) && slices.Equal(a.Spares, b.Spares) && slices.Equal(a.Cached, b.Cached)
}

func without(rs []int, drop func(int) bool) []int {
	return slices.DeleteFunc(slices.Clone(rs), drop)
}

func checkEvent(e CoordinatorEvent) error {
	if e.Version != CoordinatorTraceVersion {
		return fmt.Errorf("version %d", e.Version)
	}
	if e.Args == nil || e.Result == nil {
		return errors.New("null args or result")
	}
	b, a := e.Before, e.After
	members := func(s CoordinatorState) []int { return append(slices.Clone(s.Active), s.Spares...) }
	if m := members(a); len(m) != len(slices.Compact(slices.Sorted(slices.Values(m)))) {
		return fmt.Errorf("a rank appears twice in active %v and spares %v", a.Active, a.Spares)
	}
	for _, r := range members(a) {
		if !slices.Contains(members(b), r) {
			return fmt.Errorf("rank %d appeared from nowhere", r)
		}
	}
	if !slices.IsSorted(a.Cached) {
		return fmt.Errorf("cached %v not ascending", a.Cached)
	}
	if e.Err != "" {
		if len(e.Result) != 0 {
			return fmt.Errorf("error %s with result %v", e.Err, e.Result)
		}
		if !stateEqual(a, b) {
			return fmt.Errorf("error %s changed the state", e.Err)
		}
		return nil
	}
	switch e.Op {
	case "route_prompt":
		if len(e.Args) != 2+len(b.Active) || len(e.Result) != 2 {
			return fmt.Errorf("args %v result %v", e.Args, e.Result)
		}
		if !stateEqual(a, b) {
			return errors.New("routing changed the state")
		}
		tokens, loadCap, sel, matched := e.Args[0], e.Args[1], e.Result[0], e.Result[1]
		i := slices.Index(b.Active, sel)
		switch {
		case i < 0:
			return fmt.Errorf("selected rank %d is not active", sel)
		case loadCap > 0 && e.Args[2+i] >= loadCap:
			return fmt.Errorf("selected rank %d has load %d, cap %d", sel, e.Args[2+i], loadCap)
		case matched < 0 || matched > tokens:
			return fmt.Errorf("matched %d of %d tokens", matched, tokens)
		case tokens == 0:
			return errors.New("routed an empty prompt")
		}
	case "failover_rank":
		if len(e.Args) != 2 || len(e.Result) != 1 {
			return fmt.Errorf("args %v result %v", e.Args, e.Result)
		}
		faulted, xid, repl := e.Args[0], e.Args[1], e.Result[0]
		if !fatalXIDs[xid] {
			return fmt.Errorf("xid %d is not fatal", xid)
		}
		i := slices.Index(b.Active, faulted)
		if i < 0 || len(b.Spares) == 0 || repl != b.Spares[0] {
			return fmt.Errorf("replacement %d for rank %d, spares %v", repl, faulted, b.Spares)
		}
		want := slices.Clone(b.Active)
		want[i] = repl
		if !slices.Equal(a.Active, want) || !slices.Equal(a.Spares, b.Spares[1:]) {
			return fmt.Errorf("active %v spares %v, want %v %v", a.Active, a.Spares, want, b.Spares[1:])
		}
		if want := without(b.Cached, func(r int) bool { return r == faulted }); !slices.Equal(a.Cached, want) {
			return fmt.Errorf("cached %v, want %v", a.Cached, want)
		}
	case "failover_tray":
		lost := func(r int) bool { return slices.Contains(e.Args, r) }
		if !slices.ContainsFunc(b.Active, lost) {
			return errors.New("no tray rank was active")
		}
		if len(e.Result)%2 != 0 {
			return fmt.Errorf("result %v", e.Result)
		}
		repl := map[int]int{}
		var used []int
		for i := 0; i < len(e.Result); i += 2 {
			repl[e.Result[i]] = e.Result[i+1]
			used = append(used, e.Result[i+1])
		}
		var want []int
		var lostActive []int
		dropped := false
		for _, r := range b.Active {
			switch s, ok := repl[r]; {
			case !lost(r):
				want = append(want, r)
			case ok:
				lostActive = append(lostActive, r)
				want = append(want, s)
			default:
				lostActive = append(lostActive, r)
				dropped = true
			}
		}
		outside := without(b.Spares, lost)
		if len(used) > len(outside) || !slices.Equal(used, outside[:len(used)]) {
			return fmt.Errorf("replacements %v are not the first spares outside the tray %v", used, outside)
		}
		if len(repl) != len(used) || len(e.Result)/2 > len(lostActive) {
			return fmt.Errorf("result %v does not pair lost active ranks %v", e.Result, lostActive)
		}
		for i, r := range lostActive[:len(used)] {
			if e.Result[2*i] != r {
				return fmt.Errorf("result %v: pair %d is not lost rank %d in ring order", e.Result, i, r)
			}
		}
		if dropped && len(used) != len(outside) {
			return fmt.Errorf("dropped a rank with spares %v unused", outside[len(used):])
		}
		if !slices.Equal(a.Active, want) {
			return fmt.Errorf("active %v, want %v", a.Active, want)
		}
		if w := outside[len(used):]; !slices.Equal(a.Spares, w) {
			return fmt.Errorf("spares %v, want %v", a.Spares, w)
		}
		if w := without(b.Cached, lost); !slices.Equal(a.Cached, w) {
			return fmt.Errorf("cached %v, want %v", a.Cached, w)
		}
	default:
		return fmt.Errorf("unknown op %q", e.Op)
	}
	return nil
}

// traceScenario runs a fixed sequence of calls that reaches every op and
// every error code but other, including a routing tie, and returns the
// trace.
func traceScenario(t *testing.T) []CoordinatorEvent {
	t.Helper()
	prompt := append(seqTokens(1000, 512), seqTokens(90000, 64)...)
	var events []CoordinatorEvent
	c := &Coordinator{
		// Trays of five: tray 1 is ranks 5 to 9, of which 6, 7 and 5
		// are active, in that ring order, and 9 is a spare.
		Topology:    racktopology.Topology{Trays: 15, GPUsPerTray: 5},
		ActiveRanks: []int{0, 1, 2, 3, 6, 4, 7, 5},
		SpareRanks:  []int{70, 9, 71, 72, 73},
		RadixTrees:  map[int]*RadixPageAllocator{0: nil},
		Trace:       func(e CoordinatorEvent) { events = append(events, e) },
	}
	for r, n := range map[int]int{1: 128, 2: 512, 5: 256} {
		a := newAllocator(t, 64, 0)
		cachePrefix(t, a, "sys", prompt[:n])
		c.RadixTrees[r] = a
	}
	ones := map[int]int{}
	for r := range 8 {
		ones[r] = 1
	}
	c.RoutePrompt(prompt, nil, 0)
	c.RoutePrompt(prompt, map[int]int{2: 5, 5: 1}, 5)
	c.RoutePrompt(seqTokens(500000, 40), map[int]int{0: 2, 3: 1}, 0) // tie: no rank matches
	c.RoutePrompt(nil, nil, 0)
	c.RoutePrompt(prompt, ones, 1)
	c.FailoverRank(2, 13)
	c.FailoverRank(2, 79)
	c.FailoverRank(2, 48)
	c.FailoverTray(2)
	c.FailoverTray(1)
	c.FailoverRank(0, 149)
	c.RoutePrompt(prompt, nil, 0)
	return events
}

func encodeTrace(events []CoordinatorEvent) []byte {
	var b bytes.Buffer
	for _, e := range events {
		line, err := json.Marshal(e)
		if err != nil {
			panic(err)
		}
		b.Write(line)
		b.WriteByte('\n')
	}
	return b.Bytes()
}

func decodeTrace(t *testing.T, data []byte) []CoordinatorEvent {
	t.Helper()
	var events []CoordinatorEvent
	for i, line := range strings.Split(strings.TrimSuffix(string(data), "\n"), "\n") {
		d := json.NewDecoder(strings.NewReader(line))
		d.DisallowUnknownFields()
		var e CoordinatorEvent
		if err := d.Decode(&e); err != nil {
			t.Fatalf("line %d: %v", i+1, err)
		}
		events = append(events, e)
	}
	return events
}

// TestCoordinatorTraceInvariants checks every recorded call of the
// scenario against the documented invariants.
func TestCoordinatorTraceInvariants(t *testing.T) {
	events := traceScenario(t)
	if err := checkTrace(events); err != nil {
		t.Fatal(err)
	}
	codes := map[string]bool{}
	for _, e := range events {
		codes[e.Op+"/"+e.Err] = true
	}
	for _, want := range []string{
		"route_prompt/", "route_prompt/empty_prompt", "route_prompt/no_eligible_rank",
		"failover_rank/", "failover_rank/xid_not_fatal", "failover_rank/rank_not_active", "failover_rank/no_spare_rank",
		"failover_tray/", "failover_tray/rank_not_active",
	} {
		if !codes[want] {
			t.Errorf("scenario never records %s", want)
		}
	}
}

// TestCoordinatorTraceGolden checks that the scenario's trace is byte for
// byte the checked-in one, which external checkers consume, and that it
// encodes the same on every run. On a mismatch the new trace is written to a
// temporary file, not to testdata.
func TestCoordinatorTraceGolden(t *testing.T) {
	got := encodeTrace(traceScenario(t))
	for range 20 { // map iteration order varies between runs
		if again := encodeTrace(traceScenario(t)); !bytes.Equal(got, again) {
			t.Fatal("two runs of the scenario encode differently")
		}
	}
	golden := filepath.Join("testdata", "coordinator_trace_v1.jsonl")
	want, err := os.ReadFile(golden)
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(got, want) {
		out := filepath.Join(t.TempDir(), "coordinator_trace_v1.jsonl")
		if err := os.WriteFile(out, got, 0o644); err != nil {
			t.Log(err)
		}
		gl, wl := strings.Split(string(got), "\n"), strings.Split(string(want), "\n")
		for i := range min(len(gl), len(wl)) {
			if gl[i] != wl[i] {
				t.Errorf("line %d:\n got %s\nwant %s", i+1, gl[i], wl[i])
				break
			}
		}
		t.Fatalf("trace differs from %s; new trace in %s", golden, out)
	}
	if err := checkTrace(decodeTrace(t, want)); err != nil {
		t.Fatalf("golden trace: %v", err)
	}
}

// TestCoordinatorCheckerRejects breaks one event of a valid trace at a
// time and checks that the checker rejects each broken trace.
func TestCoordinatorCheckerRejects(t *testing.T) {
	valid := traceScenario(t)
	find := func(op, errCode string) int {
		i := slices.IndexFunc(valid, func(e CoordinatorEvent) bool { return e.Op == op && e.Err == errCode })
		if i < 0 {
			t.Fatalf("no %s/%s event", op, errCode)
		}
		return i
	}
	route, rank, tray := find("route_prompt", ""), find("failover_rank", ""), find("failover_tray", "")
	notFatal, noRank := find("failover_rank", "xid_not_fatal"), find("failover_tray", "rank_not_active")
	capped := 1
	if valid[capped].Args[1] != 5 {
		t.Fatal("scenario changed: event 1 is not the capped route")
	}
	tests := []struct {
		name  string
		event int
		edit  func(*CoordinatorEvent)
	}{
		{"version", route, func(e *CoordinatorEvent) { e.Version = 2 }},
		{"seq", rank, func(e *CoordinatorEvent) { e.Seq++ }},
		{"route to inactive rank", route, func(e *CoordinatorEvent) { e.Result[0] = 70 }},
		{"route over cap", capped, func(e *CoordinatorEvent) { e.Result[0] = 2 }},
		{"route changes state", route, func(e *CoordinatorEvent) { e.After.Spares = e.After.Spares[1:] }},
		{"error changes state", notFatal, func(e *CoordinatorEvent) { e.After.Active[2] = 70 }},
		{"failover reorders", rank, func(e *CoordinatorEvent) { e.After.Active[0], e.After.Active[1] = e.After.Active[1], e.After.Active[0] }},
		{"failover keeps spare", rank, func(e *CoordinatorEvent) { e.After.Spares = e.Before.Spares }},
		{"failover keeps cache", rank, func(e *CoordinatorEvent) { e.After.Cached = e.Before.Cached }},
		{"failover drops other cache", rank, func(e *CoordinatorEvent) { e.After.Cached = e.After.Cached[1:] }},
		{"failover non-fatal xid", rank, func(e *CoordinatorEvent) { e.Args[1] = 13 }},
		{"failover second spare", rank, func(e *CoordinatorEvent) { e.Result[0] = e.Before.Spares[1] }},
		{"tray uses spare inside tray", tray, func(e *CoordinatorEvent) { e.Result[1] = 9 }},
		{"tray keeps tray spare", tray, func(e *CoordinatorEvent) { e.After.Spares = append(e.After.Spares, 9) }},
		{"tray keeps lost rank", tray, func(e *CoordinatorEvent) { e.After.Active = append(e.After.Active, 7) }},
		{"tray keeps lost cache", tray, func(e *CoordinatorEvent) { e.After.Cached = e.Before.Cached }},
		{"tray success without active rank", noRank, func(e *CoordinatorEvent) { e.Err = "" }},
		{"tray drops with spares left", tray, func(e *CoordinatorEvent) {
			e.Result = []int{}
			e.After.Active = without(e.Before.Active, func(r int) bool { return slices.Contains(e.Args, r) })
			e.After.Spares = []int{71, 72, 73}
		}},
		{"tray pairs out of ring order", tray, func(e *CoordinatorEvent) {
			e.Result[0], e.Result[2] = e.Result[2], e.Result[0]
			e.Result[1], e.Result[3] = e.Result[3], e.Result[1]
		}},
		{"invented rank", rank, func(e *CoordinatorEvent) { e.After.Spares = append(e.After.Spares, 99) }},
		{"duplicate rank", rank, func(e *CoordinatorEvent) { e.After.Active = append(e.After.Active, e.After.Active[0]) }},
		{"unchained before", rank, func(e *CoordinatorEvent) { e.Before.Cached = []int{} }},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			events := decodeTrace(t, encodeTrace(valid)) // deep copy
			tt.edit(&events[tt.event])
			if err := checkTrace(events); err == nil {
				t.Error("broken trace accepted")
			}
		})
	}
}

func ExampleCoordinator_trace() {
	c := &Coordinator{
		ActiveRanks: []int{0, 1},
		SpareRanks:  []int{2},
		Trace: func(e CoordinatorEvent) {
			line, _ := json.Marshal(e)
			fmt.Println(string(line))
		},
	}
	c.FailoverRank(1, 79)
	// Output:
	// {"version":1,"seq":0,"op":"failover_rank","args":[1,79],"result":[2],"err":"","before":{"active":[0,1],"spares":[2],"cached":[]},"after":{"active":[0,2],"spares":[],"cached":[]}}
}
