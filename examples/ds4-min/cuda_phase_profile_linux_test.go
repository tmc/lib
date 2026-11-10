//go:build linux

package main

import (
	"context"
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"io"
	"maps"
	"os"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/cuda"
)

const cudaPhaseTokenPrefixHash = "8e2073735828d7714e51be5fdc31d2b5b40ed2ce091d226371dba62517354310"

type cudaPhaseEvent struct {
	name     string
	position int
	layer    int
	event    *cuda.Event
}

type cudaPhaseProfile struct {
	runtime *cudaRuntime
	events  []cudaPhaseEvent
}

type cudaPhaseResult struct {
	Tokens          int                 `json:"tokens"`
	HostElapsedNS   int64               `json:"host_elapsed_ns"`
	StreamElapsedNS map[string]int64    `json:"stream_elapsed_ns"`
	Counts          map[string]int      `json:"counts"`
	Intervals       []cudaPhaseInterval `json:"intervals"`
	LogitsSHA256    string              `json:"logits_sha256"`
	ReferenceSHA256 string              `json:"reference_logits_sha256"`
	Scope           string              `json:"scope"`
}

type cudaPhaseInterval struct {
	Name      string `json:"name"`
	Position  int    `json:"position"`
	Layer     int    `json:"layer"`
	ElapsedNS int64  `json:"elapsed_ns"`
}

func (p *cudaPhaseProfile) mark(name string, position, layer int) error {
	event, err := p.runtime.device.NewEvent()
	if err != nil {
		return fmt.Errorf("cuda phase profile: create event: %w", err)
	}
	if err := event.Record(p.runtime.device.DefaultStream()); err != nil {
		event.Close()
		return fmt.Errorf("cuda phase profile: record event: %w", err)
	}
	p.events = append(p.events, cudaPhaseEvent{name: name, position: position, layer: layer, event: event})
	return nil
}

func (p *cudaPhaseProfile) finish() (map[string]int64, map[string]int, []cudaPhaseInterval, error) {
	if err := p.mark("profile-end", -1, -1); err != nil {
		return nil, nil, nil, err
	}
	defer func() {
		for _, event := range p.events {
			event.event.Close()
		}
	}()
	if err := p.events[len(p.events)-1].event.Synchronize(context.Background()); err != nil {
		return nil, nil, nil, fmt.Errorf("cuda phase profile: synchronize: %w", err)
	}
	durations := make(map[string]int64)
	counts := make(map[string]int)
	intervals := make([]cudaPhaseInterval, 0, len(p.events)-1)
	for i := 0; i+1 < len(p.events); i++ {
		d, err := p.events[i+1].event.ElapsedSince(p.events[i].event)
		if err != nil {
			return nil, nil, nil, fmt.Errorf("cuda phase profile: elapsed %s: %w", p.events[i].name, err)
		}
		ns := d.Nanoseconds()
		durations[p.events[i].name] += ns
		counts[p.events[i].name]++
		intervals = append(intervals, cudaPhaseInterval{Name: p.events[i].name, Position: p.events[i].position, Layer: p.events[i].layer, ElapsedNS: ns})
	}
	return durations, counts, intervals, nil
}

// validateCUDAPhaseCounts checks the phase counts of a prefill of tokens split
// into groups of width, the runtime's configured chunk (prefillWidth). The
// maximum, cudaPrefillGroupWidth, is not the width a runtime batches at.
func validateCUDAPhaseCounts(width, tokens int, counts map[string]int) error {
	if tokens < width || tokens%width != 0 {
		return fmt.Errorf("cuda phase profile: token count %d is not a positive multiple of batch width %d", tokens, width)
	}
	// attention-output and expert-ffn are group phases, like dense-front: the
	// projections they measure are one batched launch per weight for the whole
	// group, so marking them per token would leave seven empty intervals and
	// charge one token with the group's work.
	want := map[string]int{
		"dense-front":       (tokens / width) * cudaLayers,
		"compression-raw":   tokens * 2,
		"compression":       tokens * (cudaLayers - 2),
		"attention":         tokens * cudaLayers,
		"attention-output":  (tokens / width) * cudaLayers,
		"ffn-pre":           tokens * cudaLayers,
		"shared-ffn":        tokens * cudaLayers,
		"expert-ffn":        (tokens / width) * cudaLayers,
		"ffn-post":          tokens * cudaLayers,
		"qkv-normalization": tokens * cudaLayers,
		"group-tail":        tokens / width,
	}
	if len(counts) != len(want) {
		return fmt.Errorf("cuda phase profile: got %d phase names, want %d", len(counts), len(want))
	}
	for name, n := range want {
		if counts[name] != n {
			return fmt.Errorf("cuda phase profile: %s count %d, want %d", name, counts[name], n)
		}
	}
	return nil
}

func validateCUDAPhaseTokens(tokens []int) error {
	const count = 64
	if len(tokens) < count {
		return fmt.Errorf("cuda phase profile: got %d tokens, want at least %d", len(tokens), count)
	}
	got := fmt.Sprintf("%x", sha256.Sum256(oracleWorkloadTokenBytes(tokens[:count])))
	if got != cudaPhaseTokenPrefixHash {
		return fmt.Errorf("cuda phase profile: token prefix hash %s, want %s", got, cudaPhaseTokenPrefixHash)
	}
	return nil
}

func expectedCUDAPhaseCoordinates(width, tokens int) []cudaPhaseInterval {
	if tokens < width || tokens%width != 0 {
		return nil
	}
	intervals := make([]cudaPhaseInterval, 0, (tokens/width)*(cudaLayers+1)+tokens*cudaLayers*8)
	add := func(name string, position, layer int) {
		intervals = append(intervals, cudaPhaseInterval{Name: name, Position: position, Layer: layer})
	}
	for base := 0; base < tokens; base += width {
		for layer := range cudaLayers {
			add("dense-front", base, layer)
			// The batched front end runs each layer in token-ordered passes
			// separated by the group's batched projections: the attention the
			// compressor caches order, then the attention output, then the
			// router and the shared FFN's activation, then the shared
			// projections, then the routed experts.
			for position := base; position < base+width; position++ {
				add("qkv-normalization", position, layer)
				if layer < 2 {
					add("compression-raw", position, layer)
				} else {
					add("compression", position, layer)
				}
				add("attention", position, layer)
			}
			add("attention-output", base, layer)
			for position := base; position < base+width; position++ {
				add("ffn-pre", position, layer)
				add("shared-ffn", position, layer)
			}
			add("expert-ffn", base, layer)
			for position := base; position < base+width; position++ {
				add("ffn-post", position, layer)
			}
		}
		add("group-tail", base+width-1, -1)
	}
	return intervals
}

func validateCUDAPhaseDurations(durations map[string]int64, counts map[string]int) error {
	if len(durations) != len(counts) {
		return fmt.Errorf("cuda phase profile: got %d duration names, want %d", len(durations), len(counts))
	}
	var total int64
	for name, count := range counts {
		duration, ok := durations[name]
		if !ok {
			return fmt.Errorf("cuda phase profile: missing %s duration", name)
		}
		if duration < 0 {
			return fmt.Errorf("cuda phase profile: negative %s duration %d", name, duration)
		}
		if count < 1 {
			return fmt.Errorf("cuda phase profile: non-positive %s count %d", name, count)
		}
		total += duration
	}
	if total <= 0 {
		return fmt.Errorf("cuda phase profile: non-positive aggregate duration %d", total)
	}
	return nil
}

func validateCUDAPhaseIntervals(width, tokens int, intervals []cudaPhaseInterval, durations map[string]int64, counts map[string]int) error {
	want := expectedCUDAPhaseCoordinates(width, tokens)
	if len(intervals) != len(want) {
		return fmt.Errorf("cuda phase profile: got %d intervals, want %d", len(intervals), len(want))
	}
	gotDurations := make(map[string]int64)
	gotCounts := make(map[string]int)
	for i, interval := range intervals {
		if interval.ElapsedNS < 0 {
			return fmt.Errorf("cuda phase profile: interval %d has negative duration %d", i, interval.ElapsedNS)
		}
		if interval.Name != want[i].Name || interval.Position != want[i].Position || interval.Layer != want[i].Layer {
			return fmt.Errorf("cuda phase profile: interval %d coordinate (%q,%d,%d), want (%q,%d,%d)", i, interval.Name, interval.Position, interval.Layer, want[i].Name, want[i].Position, want[i].Layer)
		}
		gotDurations[interval.Name] += interval.ElapsedNS
		gotCounts[interval.Name]++
	}
	if err := validateCUDAPhaseCounts(width, tokens, gotCounts); err != nil {
		return err
	}
	if len(gotDurations) != len(durations) {
		return fmt.Errorf("cuda phase profile: interval durations have %d names, want %d", len(gotDurations), len(durations))
	}
	for name, want := range durations {
		if gotDurations[name] != want {
			return fmt.Errorf("cuda phase profile: interval %s duration %d, want %d", name, gotDurations[name], want)
		}
	}
	return nil
}

func TestCUDAPhaseProfile(t *testing.T) {
	if os.Getenv("DS4_CUDA_PHASE_PROFILE") == "" {
		t.Skip("DS4_CUDA_PHASE_PROFILE is not set")
	}
	if os.Getenv("DS4_CUDA_PHASE_PROFILE") != "1" {
		t.Fatal("DS4_CUDA_PHASE_PROFILE must be 1")
	}
	required := func(name string) string {
		t.Helper()
		value := os.Getenv(name)
		if value == "" {
			t.Fatalf("%s is required", name)
		}
		return value
	}
	model := required("DS4_MODEL")
	tokensPath := required("DS4_PREFILL_TOKENS")
	resultPath := required("DS4_CUDA_PHASE_PROFILE_OUT")
	input, err := os.ReadFile(tokensPath)
	if err != nil {
		t.Fatal(err)
	}
	tokens, err := parsePrefillTokens(input)
	if err != nil {
		t.Fatal(err)
	}
	const profileTokens = 64
	if err := validateCUDAPhaseTokens(tokens); err != nil {
		t.Fatal(err)
	}
	tokens = tokens[:profileTokens]
	backend, closer, err := openSessionBackend(config{model: model, backend: "cuda", context: 1024, log: io.Discard})
	if err != nil {
		t.Fatal(err)
	}
	closed := false
	defer func() {
		if !closed {
			closer.Close()
		}
	}()
	runtime, ok := backend.(*cudaRuntime)
	if !ok {
		t.Fatal("CUDA phase profile opened a non-CUDA runtime")
	}
	if err := runtime.EvalBatch(tokens, 0); err != nil {
		t.Fatal(err)
	}
	reference := append([]float32(nil), runtime.Logits()...)
	referenceHash, err := oracleWorkloadHash(reference)
	if err != nil {
		t.Fatal(err)
	}
	if err := runtime.Reset(); err != nil {
		t.Fatal(err)
	}
	profile := &cudaPhaseProfile{runtime: runtime}
	runtime.phaseMark = profile.mark
	start := time.Now()
	if err := runtime.EvalBatch(tokens, 0); err != nil {
		t.Fatal(err)
	}
	hostElapsed := time.Since(start)
	durations, counts, intervals, err := profile.finish()
	if err != nil {
		t.Fatal(err)
	}
	runtime.phaseMark = nil
	width := runtime.prefillWidth()
	if err := validateCUDAPhaseCounts(width, profileTokens, counts); err != nil {
		t.Fatal(err)
	}
	if err := validateCUDAPhaseDurations(durations, counts); err != nil {
		t.Fatal(err)
	}
	if err := validateCUDAPhaseIntervals(width, profileTokens, intervals, durations, counts); err != nil {
		t.Fatal(err)
	}
	if err := exactFloat32Bits(runtime.Logits(), reference); err != nil {
		t.Fatalf("instrumented logits differ from reference: %v", err)
	}
	logitsHash, err := oracleWorkloadHash(runtime.Logits())
	if err != nil {
		t.Fatal(err)
	}
	if err := closer.Close(); err != nil {
		t.Fatal(err)
	}
	closed = true
	result := cudaPhaseResult{
		Tokens:          profileTokens,
		HostElapsedNS:   hostElapsed.Nanoseconds(),
		StreamElapsedNS: durations,
		Counts:          counts,
		Intervals:       intervals,
		LogitsSHA256:    logitsHash,
		ReferenceSHA256: referenceHash,
		Scope:           "warmed CUDA positions 0..63 only; attention-output and expert-ffn are group phases covering one batched projection per weight for the whole group; default-stream elapsed intervals include device idle time and instrumentation; group-tail spans each synchronized batch return and the next batch embedding, with the last interval also including the output head; compression-raw measures marker overhead on raw layers 0 and 1; this is phase attribution, not kernel busy time or throughput",
	}
	data, err := json.MarshalIndent(result, "", "  ")
	if err != nil {
		t.Fatal(err)
	}
	f, err := os.OpenFile(resultPath, os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0600)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := f.Write(data); err != nil {
		f.Close()
		t.Fatal(err)
	}
	if err := f.Close(); err != nil {
		t.Fatal(err)
	}
}

// cudaPhaseCountsAt is the phase census of a prefill of tokens in groups of
// width, written out independently of validateCUDAPhaseCounts.
func cudaPhaseCountsAt(width, tokens int) map[string]int {
	groups := tokens / width
	want := map[string]int{
		"dense-front":     groups * cudaLayers,
		"compression-raw": tokens * 2,
		"compression":     tokens * (cudaLayers - 2),
		"group-tail":      groups,
	}
	for _, name := range []string{"qkv-normalization", "attention", "ffn-pre", "shared-ffn", "ffn-post"} {
		want[name] = tokens * cudaLayers
	}
	for _, name := range []string{"attention-output", "expert-ffn"} {
		want[name] = groups * cudaLayers
	}
	return want
}

func TestValidateCUDAPhaseCounts(t *testing.T) {
	// Two groups at each configured width. A literal token count silently
	// stops exercising the validator once the width passes it: 64 is not a
	// multiple of any width above 64, so the validator would reject the
	// fixture rather than check the counts. Two groups also keeps the
	// stale-count mutation below discriminating, since it turns on the group
	// count differing from one.
	for _, width := range []int{256, 2048, 4096} {
		tokens := 2 * width
		want := cudaPhaseCountsAt(width, tokens)
		if want["group-tail"] != 2 || want["dense-front"] != 2*cudaLayers {
			t.Fatalf("width %d: fixture has %d groups, want 2", width, want["group-tail"])
		}
		if err := validateCUDAPhaseCounts(width, tokens, want); err != nil {
			t.Fatalf("width %d: %v", width, err)
		}
		stale := maps.Clone(want)
		stale["dense-front"] = cudaLayers
		stale["group-tail"] = 1
		if err := validateCUDAPhaseCounts(width, tokens, stale); err == nil {
			t.Fatalf("width %d: one-group phase counts passed at two groups", width)
		}
		for name := range want {
			bad := maps.Clone(want)
			delete(bad, name)
			if err := validateCUDAPhaseCounts(width, tokens, bad); err == nil {
				t.Fatalf("width %d: missing %s passed", width, name)
			}
		}
		badCount := maps.Clone(want)
		badCount["attention"]--
		if err := validateCUDAPhaseCounts(width, tokens, badCount); err == nil {
			t.Fatalf("width %d: wrong attention count passed", width)
		}
		replaced := maps.Clone(want)
		delete(replaced, "attention")
		replaced["fabricated"] = tokens * cudaLayers
		if err := validateCUDAPhaseCounts(width, tokens, replaced); err == nil {
			t.Fatalf("width %d: replacement phase name passed", width)
		}
	}
}

func TestValidateCUDAPhaseCountsConfiguredWidth(t *testing.T) {
	// A runtime configured below the maximum batches at its own width. Its
	// counts must pass at that width and fail at the maximum, so a validator
	// that read cudaPrefillGroupWidth instead of the configured width fails.
	const width = 2048
	if cudaPrefillGroupWidth == width {
		t.Fatalf("maximum width %d equals the configured width; the case cannot discriminate", width)
	}
	for _, tokens := range []int{width, 2 * width} {
		got := cudaPhaseCountsAt(width, tokens)
		if err := validateCUDAPhaseCounts(width, tokens, got); err != nil {
			t.Fatalf("%d tokens at width %d: %v", tokens, width, err)
		}
		if err := validateCUDAPhaseCounts(cudaPrefillGroupWidth, tokens, got); err == nil {
			t.Fatalf("%d tokens at width %d passed at the maximum width %d", tokens, width, cudaPrefillGroupWidth)
		}
	}
	// The base's 64-token profile is rejected at every accepted width, as
	// before; this is not a configured-width effect.
	for _, width := range []int{256, 2048, cudaPrefillGroupWidth} {
		if err := validateCUDAPhaseCounts(width, 64, cudaPhaseCountsAt(width, 64)); err == nil {
			t.Fatalf("64-token profile passed at width %d", width)
		}
	}
}

func TestValidateCUDAPhaseTokens(t *testing.T) {
	tokens := []int{
		36662, 342, 119403, 10307, 43, 13019, 4687, 43,
		80267, 33901, 22493, 36444, 60, 125394, 6328, 17239,
		9, 13930, 9401, 3152, 31528, 2795, 7117, 392,
		52218, 687, 3919, 45393, 7246, 266, 14067, 3493,
		201, 54, 93729, 14, 77448, 2666, 304, 98681,
		523, 11898, 1298, 69222, 1940, 9, 35334, 64097,
		784, 61166, 41351, 14, 411, 6030, 62199, 201,
		72, 25879, 22632, 21225, 75, 14, 9573, 8954,
	}
	if err := validateCUDAPhaseTokens(tokens); err != nil {
		t.Fatal(err)
	}
	if err := validateCUDAPhaseTokens(tokens[:63]); err == nil {
		t.Fatal("short token prefix passed")
	}
	tokens[0]++
	if err := validateCUDAPhaseTokens(tokens); err == nil {
		t.Fatal("mutated token prefix passed")
	}
}

func TestValidateCUDAPhaseDurations(t *testing.T) {
	counts := map[string]int{"a": 1, "b": 2}
	for _, tt := range []struct {
		name      string
		durations map[string]int64
		ok        bool
	}{
		{name: "positive", durations: map[string]int64{"a": 1, "b": 2}, ok: true},
		{name: "negative", durations: map[string]int64{"a": -1, "b": 2}},
		{name: "zero aggregate", durations: map[string]int64{"a": 0, "b": 0}},
		{name: "missing", durations: map[string]int64{"a": 1}},
		{name: "replacement", durations: map[string]int64{"a": 1, "c": 2}},
	} {
		t.Run(tt.name, func(t *testing.T) {
			err := validateCUDAPhaseDurations(tt.durations, counts)
			if (err == nil) != tt.ok {
				t.Fatalf("error = %v, want success %t", err, tt.ok)
			}
		})
	}
}

func TestValidateCUDAPhaseIntervals(t *testing.T) {
	// Two groups at each width. A literal token count silently stops
	// exercising the validator once the width passes it: 64 is not a multiple
	// of any width above 64, so the validator would reject the fixture rather
	// than check the counts.
	for _, width := range []int{256, 2048} {
		testValidateCUDAPhaseIntervals(t, width)
	}
	// A configured-width profile does not validate at the maximum.
	const width, tokens = 2048, 2 * 2048
	intervals := expectedCUDAPhaseCoordinates(width, tokens)
	durations, counts := cudaPhaseIntervalTotals(intervals)
	if err := validateCUDAPhaseIntervals(cudaPrefillGroupWidth, tokens, intervals, durations, counts); err == nil {
		t.Fatalf("width %d intervals passed at the maximum width %d", width, cudaPrefillGroupWidth)
	}
}

func cudaPhaseIntervalTotals(intervals []cudaPhaseInterval) (map[string]int64, map[string]int) {
	durations := make(map[string]int64)
	counts := make(map[string]int)
	for _, interval := range intervals {
		durations[interval.Name] += interval.ElapsedNS
		counts[interval.Name]++
	}
	return durations, counts
}

func testValidateCUDAPhaseIntervals(t *testing.T, width int) {
	t.Helper()
	tokens := 2 * width
	intervals := expectedCUDAPhaseCoordinates(width, tokens)
	for i := range intervals {
		intervals[i].ElapsedNS = 1
	}
	durations, counts := cudaPhaseIntervalTotals(intervals)
	if err := validateCUDAPhaseIntervals(width, tokens, intervals, durations, counts); err != nil {
		t.Fatal(err)
	}
	bad := append([]cudaPhaseInterval(nil), intervals...)
	bad[0].Position = 1
	if err := validateCUDAPhaseIntervals(width, tokens, bad, durations, counts); err == nil {
		t.Fatal("invalid dense-front position passed")
	}
	bad = append([]cudaPhaseInterval(nil), intervals...)
	bad[len(bad)-1].ElapsedNS++
	if err := validateCUDAPhaseIntervals(width, tokens, bad, durations, counts); err == nil {
		t.Fatal("inconsistent interval duration passed")
	}
	bad = append([]cudaPhaseInterval(nil), intervals...)
	bad[1] = bad[2]
	if err := validateCUDAPhaseIntervals(width, tokens, bad, durations, counts); err == nil {
		t.Fatal("duplicate coordinate passed")
	}
	bad = append([]cudaPhaseInterval(nil), intervals...)
	for i := range bad {
		if bad[i].Name == "compression-raw" {
			bad[i].Layer = 2
			break
		}
	}
	if err := validateCUDAPhaseIntervals(width, tokens, bad, durations, counts); err == nil {
		t.Fatal("raw compression on compressed layer passed")
	}
}
