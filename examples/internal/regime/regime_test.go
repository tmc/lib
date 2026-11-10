package regime

import (
	"math/rand/v2"
	"testing"
	"time"
)

// Three in-hull regimes: short chat, a long-prompt burst, decode-heavy.
var (
	chat   = Regime{Name: "chat", PromptTokens: Range{0, 512}, OutputTokens: Range{0, 256}}
	long   = Regime{Name: "long_prompt", PromptTokens: Range{512, 8192}, OutputTokens: Range{0, 256}}
	decode = Regime{Name: "decode_heavy", PromptTokens: Range{0, 512}, OutputTokens: Range{256, 4096}}

	chatF   = Features{ArrivalRate: 4, PromptTokens: 200, OutputTokens: 100}
	longF   = Features{ArrivalRate: 1, PromptTokens: 4000, OutputTokens: 100}
	decodeF = Features{ArrivalRate: 2, PromptTokens: 200, OutputTokens: 1500}
	// hugeF is outside every fitted prompt range; long is nearest.
	hugeF = Features{ArrivalRate: 1, PromptTokens: 50000, OutputTokens: 100}
)

func classifier(t *testing.T, rs ...Regime) *Classifier {
	t.Helper()
	if len(rs) == 0 {
		rs = []Regime{chat, long, decode}
	}
	c, err := NewClassifier(rs)
	if err != nil {
		t.Fatal(err)
	}
	return c
}

func TestClassify(t *testing.T) {
	tests := []struct {
		name   string
		f      Features
		want   string
		wantIn bool
	}{
		{"chat", chatF, "chat", true},
		{"long", longF, "long_prompt", true},
		{"decode", decodeF, "decode_heavy", true},
		{"boundary goes to first", Features{PromptTokens: 512, OutputTokens: 10}, "chat", true},
		{"huge prompt nearest long", hugeF, "long_prompt", false},
		{"huge output nearest decode", Features{PromptTokens: 100, OutputTokens: 100000}, "decode_heavy", false},
		{"long and decode-heavy nearest", Features{PromptTokens: 4000, OutputTokens: 300}, "long_prompt", false},
	}
	c := classifier(t)
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, in := c.Classify(tt.f)
			if got != tt.want || in != tt.wantIn {
				t.Errorf("Classify(%+v) = %s, %v; want %s, %v", tt.f, got, in, tt.want, tt.wantIn)
			}
		})
	}
}

// TestClassifyBelow checks the nearest regime for features below every
// range.
func TestClassifyBelow(t *testing.T) {
	near := Regime{Name: "near", PromptTokens: Range{1000, 2000}}
	far := Regime{Name: "far", PromptTokens: Range{100000, 200000}}
	for _, rs := range [][]Regime{{near, far}, {far, near}} {
		got, in := classifier(t, rs...).Classify(Features{PromptTokens: 10})
		if got != "near" || in {
			t.Errorf("Classify over %s, %s = %s, %v; want near, false", rs[0].Name, rs[1].Name, got, in)
		}
	}
}

func TestNewClassifierErrors(t *testing.T) {
	tests := []struct {
		name string
		rs   []Regime
	}{
		{"empty", nil},
		{"no name", []Regime{{PromptTokens: Range{0, 1}}}},
		{"repeated", []Regime{chat, chat}},
		{"inverted", []Regime{{Name: "x", PromptTokens: Range{5, 1}}}},
		{"negative", []Regime{{Name: "x", OutputTokens: Range{-1, 1}}}},
	}
	for _, tt := range tests {
		if _, err := NewClassifier(tt.rs); err == nil {
			t.Errorf("%s: NewClassifier succeeded", tt.name)
		}
	}
}

// A segment of a scripted trace: features f, perturbed by jitter, for d.
type segment struct {
	f Features
	d time.Duration
}

var t0 = time.Date(2026, 11, 9, 0, 0, 0, 0, time.UTC)

// replay feeds ctl one observation per step of the segments, scaling each
// feature by a factor in [1-jitter, 1+jitter], and returns the events
// other than None.
func replay(ctl *Controller, step time.Duration, jitter float64, segs ...segment) []Event {
	rng := rand.New(rand.NewPCG(1, 2))
	j := func(v float64) float64 { return v * (1 + jitter*(2*rng.Float64()-1)) }
	var evs []Event
	at := t0
	for _, s := range segs {
		for end := at.Add(s.d); at.Before(end); at = at.Add(step) {
			f := Features{ArrivalRate: j(s.f.ArrivalRate), PromptTokens: j(s.f.PromptTokens), OutputTokens: j(s.f.OutputTokens)}
			if ev := ctl.Observe(at, f); ev.Action != None {
				evs = append(evs, ev)
			}
		}
	}
	return evs
}

func controller(t *testing.T, cls *Classifier, initial string, dwell time.Duration) *Controller {
	t.Helper()
	c, err := NewController(cls, initial, dwell)
	if err != nil {
		t.Fatal(err)
	}
	return c
}

func TestControllerNoShift(t *testing.T) {
	ctl := controller(t, classifier(t), "chat", 30*time.Second)
	evs := replay(ctl, time.Second, 0.3, segment{chatF, time.Hour})
	if len(evs) != 0 {
		t.Fatalf("steady chat load gave %d events, first %+v", len(evs), evs[0])
	}
	if s := ctl.Stats(); s.Switches != 0 || s.Reextracts != 0 || s.Fallbacks != 0 {
		t.Errorf("stats = %+v, want no switches, re-extractions or fallbacks", s)
	}
}

func TestControllerPlantedShift(t *testing.T) {
	const dwell = 30 * time.Second
	ctl := controller(t, classifier(t), "chat", dwell)
	evs := replay(ctl, time.Second, 0.1, segment{chatF, 10 * time.Minute}, segment{longF, 10 * time.Minute})
	if len(evs) != 1 {
		t.Fatalf("got %d events %+v, want one switch", len(evs), evs)
	}
	ev := evs[0]
	if ev.Action != Switch || ev.From != "chat" || ev.To != "long_prompt" {
		t.Errorf("event = %+v, want switch chat to long_prompt", ev)
	}
	shift := t0.Add(10 * time.Minute)
	if lat := ev.At.Sub(shift); lat != dwell {
		t.Errorf("detection latency %v, want the dwell %v", lat, dwell)
	}
}

func TestControllerThreeShifts(t *testing.T) {
	ctl := controller(t, classifier(t), "chat", 30*time.Second)
	evs := replay(ctl, time.Second, 0.1, segment{chatF, 10 * time.Minute}, segment{longF, 5 * time.Minute}, segment{decodeF, 10 * time.Minute})
	var got []string
	for _, ev := range evs {
		if ev.Action != Switch {
			t.Errorf("unexpected %+v", ev)
		}
		got = append(got, ev.To)
	}
	if len(got) != 2 || got[0] != "long_prompt" || got[1] != "decode_heavy" {
		t.Errorf("switches to %v, want [long_prompt decode_heavy]", got)
	}
}

func TestControllerOscillation(t *testing.T) {
	const dwell = 30 * time.Second
	tests := []struct {
		name string
		half time.Duration // time spent in each regime per period
		max  int
	}{
		// Faster than the dwell: nothing ever holds long enough.
		{"10s halves", 10 * time.Second, 0},
		{"29s halves", 29 * time.Second, 0},
		// Slower than the dwell: switches, but never more than one per dwell.
		{"31s halves", 31 * time.Second, int(time.Hour / dwell)},
		{"2m halves", 2 * time.Minute, int(time.Hour / dwell)},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			ctl := controller(t, classifier(t), "chat", dwell)
			var segs []segment
			for d := time.Duration(0); d < time.Hour; d += 2 * tt.half {
				segs = append(segs, segment{chatF, tt.half}, segment{longF, tt.half})
			}
			evs := replay(ctl, time.Second, 0.1, segs...)
			if len(evs) > tt.max {
				t.Errorf("%d switches, want at most %d", len(evs), tt.max)
			}
			if tt.max > 0 && len(evs) == 0 {
				t.Errorf("no switches for a load that holds longer than the dwell")
			}
			for i := 1; i < len(evs); i++ {
				if gap := evs[i].At.Sub(evs[i-1].At); gap < dwell {
					t.Errorf("switches %d and %d are %v apart, less than the dwell", i-1, i, gap)
				}
			}
		})
	}
}

// TestControllerHysteresis checks that, where two regimes overlap, the
// current one is kept, so load that jitters across the boundary of the
// first-matching regime does not switch.
func TestControllerHysteresis(t *testing.T) {
	low := Regime{Name: "low", PromptTokens: Range{0, 1000}}
	high := Regime{Name: "high", PromptTokens: Range{800, 10000}}
	ctl := controller(t, classifier(t, low, high), "low", 10*time.Second)
	evs := replay(ctl, time.Second, 0, segment{Features{PromptTokens: 2000}, time.Minute})
	if len(evs) != 1 || evs[0].To != "high" {
		t.Fatalf("events %+v, want one switch to high", evs)
	}
	// 900 is in both; low matches first, but high is current.
	evs = replay(ctl, time.Second, 0, segment{Features{PromptTokens: 900}, time.Hour})
	if len(evs) != 0 {
		t.Errorf("overlap load switched: %+v", evs)
	}
}

func TestControllerReextract(t *testing.T) {
	const dwell = 30 * time.Second
	ctl := controller(t, classifier(t), "chat", dwell)
	evs := replay(ctl, time.Second, 0.1, segment{chatF, 5 * time.Minute}, segment{hugeF, 10 * time.Minute})
	var re, sw []Event
	for _, ev := range evs {
		switch ev.Action {
		case Reextract:
			re = append(re, ev)
		case Switch:
			sw = append(sw, ev)
		}
	}
	if len(re) != 1 {
		t.Fatalf("%d re-extractions, want 1: %+v", len(re), re)
	}
	shift := t0.Add(5 * time.Minute)
	if lat := re[0].At.Sub(shift); lat != dwell {
		t.Errorf("re-extraction after %v, want the dwell %v", lat, dwell)
	}
	// Until admission, run the nearest in-hull regime.
	if len(sw) != 1 || sw[0].To != "long_prompt" {
		t.Errorf("switches %+v, want one fallback switch to long_prompt", sw)
	}
	if !ctl.Pending() || ctl.Current() != "long_prompt" {
		t.Errorf("pending %v, current %s; want pending on long_prompt", ctl.Pending(), ctl.Current())
	}
	if s := ctl.Stats(); s.Fallbacks != uint64(10*time.Minute/time.Second) {
		t.Errorf("fallbacks = %d, want one per out-of-hull observation", s.Fallbacks)
	}

	huge := Regime{Name: "huge_prompt", PromptTokens: Range{8192, 100000}, OutputTokens: Range{0, 256}}
	if err := ctl.Admit(Regime{Name: "wrong", PromptTokens: Range{0, 10}}); err == nil {
		t.Error("admitted a regime that misses the triggering features")
	}
	if err := ctl.Admit(huge); err != nil {
		t.Fatal(err)
	}
	if err := ctl.Admit(huge); err == nil {
		t.Error("second Admit succeeded with nothing pending")
	}
	evs = replay(ctl, time.Second, 0.1, segment{hugeF, 10 * time.Minute})
	if len(evs) != 1 || evs[0].Action != Switch || evs[0].To != "huge_prompt" {
		t.Errorf("after admission: %+v, want one switch to huge_prompt", evs)
	}
	if s := ctl.Stats(); s.Reextracts != 1 || s.Admitted != 1 {
		t.Errorf("stats = %+v, want one admitted re-extraction", s)
	}
}

func TestControllerRefuse(t *testing.T) {
	ctl := controller(t, classifier(t), "chat", 30*time.Second)
	count := func(evs []Event) (n int) {
		for _, ev := range evs {
			if ev.Action == Reextract {
				n++
			}
		}
		return n
	}
	if n := count(replay(ctl, time.Second, 0.1, segment{hugeF, 5 * time.Minute})); n != 1 {
		t.Fatalf("%d re-extractions, want 1", n)
	}
	if err := ctl.Refuse(); err != nil {
		t.Fatal(err)
	}
	if err := ctl.Refuse(); err == nil {
		t.Error("second Refuse succeeded with nothing pending")
	}
	// Refused: stay on the nearest regime for the rest of the episode.
	if n := count(replay(ctl, time.Second, 0.1, segment{hugeF, 10 * time.Minute})); n != 0 {
		t.Errorf("%d re-extractions after refusal in one episode, want 0", n)
	}
	if ctl.Current() != "long_prompt" {
		t.Errorf("current %s, want long_prompt", ctl.Current())
	}
	// A new episode, after the load returns to the hull, re-extracts again.
	if n := count(replay(ctl, time.Second, 0.1, segment{longF, time.Minute}, segment{hugeF, 5 * time.Minute})); n != 1 {
		t.Errorf("%d re-extractions in a new episode, want 1", n)
	}
}

// A re-extraction still pending when the load returns to the hull and
// leaves it again is not joined by a second one.
func TestControllerOnePending(t *testing.T) {
	ctl := controller(t, classifier(t), "chat", 30*time.Second)
	evs := replay(ctl, time.Second, 0.1, segment{hugeF, 5 * time.Minute}, segment{longF, time.Minute}, segment{hugeF, 5 * time.Minute})
	n := 0
	for _, ev := range evs {
		if ev.Action == Reextract {
			n++
		}
	}
	if n != 1 || !ctl.Pending() {
		t.Errorf("%d re-extractions, pending %v; want 1 still pending", n, ctl.Pending())
	}
}

// A brief excursion outside the hull, shorter than the dwell, re-extracts
// nothing.
func TestControllerBriefExcursion(t *testing.T) {
	ctl := controller(t, classifier(t), "chat", 30*time.Second)
	evs := replay(ctl, time.Second, 0, segment{chatF, time.Minute}, segment{hugeF, 20 * time.Second}, segment{chatF, time.Minute})
	if len(evs) != 0 {
		t.Errorf("brief excursion gave %+v", evs)
	}
}

func TestNewControllerErrors(t *testing.T) {
	cls := classifier(t)
	if _, err := NewController(nil, "chat", time.Second); err == nil {
		t.Error("nil classifier accepted")
	}
	if _, err := NewController(cls, "chat", 0); err == nil {
		t.Error("zero dwell accepted")
	}
	if _, err := NewController(cls, "nope", time.Second); err == nil {
		t.Error("unknown initial regime accepted")
	}
}

func TestWindow(t *testing.T) {
	w, err := NewWindow(10 * time.Second)
	if err != nil {
		t.Fatal(err)
	}
	if _, ok := w.Features(t0); ok {
		t.Error("empty window has features")
	}
	// Added in finishing order, not arrival order.
	for _, i := range []int{2, 0, 1} {
		n := 100 + 200*i
		if err := w.Add(t0.Add(time.Duration(i)*time.Second), n, 2*n); err != nil {
			t.Fatal(err)
		}
	}
	tests := []struct {
		at   time.Duration
		want Features
		ok   bool
	}{
		{time.Second, Features{ArrivalRate: 0.2, PromptTokens: 200, OutputTokens: 400}, true},
		{2 * time.Second, Features{ArrivalRate: 0.3, PromptTokens: 300, OutputTokens: 600}, true},
		{10 * time.Second, Features{ArrivalRate: 0.2, PromptTokens: 400, OutputTokens: 800}, true},
		{12 * time.Second, Features{}, false},
	}
	for _, tt := range tests {
		got, ok := w.Features(t0.Add(tt.at))
		if got != tt.want || ok != tt.ok {
			t.Errorf("Features(t0+%v) = %+v, %v; want %+v, %v", tt.at, got, ok, tt.want, tt.ok)
		}
	}
	if err := w.Add(t0.Add(time.Minute), -1, 1); err == nil {
		t.Error("negative tokens accepted")
	}
}
