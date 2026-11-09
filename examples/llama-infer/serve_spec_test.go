//go:build !tpu

package main

import (
	"context"
	"reflect"
	"runtime"
	"strings"
	"testing"

	"github.com/tmc/lib/examples/internal/servesettings"
)

func TestServeSpecVerify(t *testing.T) {
	for _, tt := range []struct {
		name                string
		target, draft, want []int32
		accepted            int
	}{
		{"no draft", []int32{7}, nil, []int32{7}, 0},
		{"first mismatch", []int32{9, 2, 3, 4}, []int32{1, 2, 3}, []int32{9}, 0},
		{"middle mismatch", []int32{1, 9, 3, 4}, []int32{1, 2, 3}, []int32{1, 9}, 1},
		{"last mismatch", []int32{1, 2, 9, 4}, []int32{1, 2, 3}, []int32{1, 2, 9}, 2},
		{"all accepted plus bonus", []int32{1, 2, 3, 4}, []int32{1, 2, 3}, []int32{1, 2, 3, 4}, 3},
	} {
		t.Run(tt.name, func(t *testing.T) {
			got, n, err := verifyServeDraft(tt.target, tt.draft)
			if err != nil || n != tt.accepted || !reflect.DeepEqual(got, tt.want) {
				t.Fatalf("verify = %v, %d, %v; want %v, %d", got, n, err, tt.want, tt.accepted)
			}
		})
	}
	if _, _, err := verifyServeDraft([]int32{1}, []int32{1}); err == nil {
		t.Fatal("accepted a missing bonus/correction output")
	}
}

func TestServeSpecHistory(t *testing.T) {
	h := newServeSpecHistory([]int32{1, 2, 3, 4, 1, 2}, 3)
	if got := h.draft(3, 7, 64, 20); !reflect.DeepEqual(got, []int32{4, 1, 2}) {
		t.Fatalf("draft = %v", got)
	}
	before := append([]int32(nil), h.tokens...)
	h.draft(3, 7, 64, 20)
	if !reflect.DeepEqual(h.tokens, before) {
		t.Fatal("draft changed committed history")
	}
	h.feed([]int32{9}) // correction; discarded 4,1,2 must not be committed
	if !reflect.DeepEqual(h.tokens, append(before, 9)) {
		t.Fatalf("committed history = %v", h.tokens)
	}
	h = newServeSpecHistory([]int32{1, 2, 8, 9, 1}, 2)
	if got := h.draft(3, 6, 64, 20); len(got) == 0 || got[0] != 8 {
		t.Fatalf("2-gram fallback = %v", got)
	}
	for _, tt := range []struct{ position, capacity, remaining, want int }{
		{7, 64, 20, 3}, {7, 9, 20, 1}, {7, 8, 20, 0}, {7, 64, 1, 0}, {7, 64, 2, 1},
	} {
		h = newServeSpecHistory([]int32{1, 2, 3, 4, 1, 2}, 3)
		if got := len(h.draft(3, tt.position, tt.capacity, tt.remaining)); got != tt.want {
			t.Fatalf("limits %+v: got %d", tt, got)
		}
	}
}

func TestServeSpecSettingsAndWarmShapes(t *testing.T) {
	m, err := servesettings.New(servesettings.Options{Bootstrap: map[string]any{"serve.spec_ngram": 3}})
	if err != nil {
		t.Fatal(err)
	}
	if m.Snapshot().Model.SpecNgram != 3 {
		t.Fatal("missing bootstrap opt-in")
	}
	eager := *m.Snapshot()
	eager.Prefill.Eager = true
	if eager.Validate() == nil {
		t.Fatal("accepted graph verification in eager mode")
	}
	for _, k := range []int{-1, 4} {
		if _, err := servesettings.New(servesettings.Options{Bootstrap: map[string]any{"serve.spec_ngram": k}}); err == nil {
			t.Fatalf("accepted K=%d", k)
		}
	}
	r := m.Apply(context.Background(), servesettings.Update{Layer: "admin", Version: "changed", Values: map[string]any{"serve.spec_ngram": 2}})
	if r.ACK || m.Snapshot().Model.SpecNgram != 3 {
		t.Fatal("changed restart-only speculation policy live")
	}
	seen := make(map[serveShape]bool)
	for _, sh := range settingsWarmShapes(m.Snapshot(), true, 1) {
		seen[sh] = true
	}
	for _, n := range []int{1, 2, 4} {
		if !seen[serveShape{rows: n, outputs: n, singles: n}] {
			t.Fatalf("verification graph M=%d not warmed", n)
		}
	}
}

func TestFinishServeDraft(t *testing.T) {
	for _, tt := range []struct {
		name                string
		generated, minimum  int
		target, draft, want []int32
		accepted            int
		done                bool
	}{
		{"EOS in accepted prefix", 1, 0, []int32{1, 2, 3, 4}, []int32{1, 2, 3}, []int32{1, 2}, 2, true},
		{"EOS at minimum", 1, 3, []int32{1, 2, 3, 4}, []int32{1, 2, 3}, []int32{1, 2}, 2, true},
		{"EOS below minimum", 1, 5, []int32{1, 2, 3, 4}, []int32{1, 2, 3}, []int32{1, 2, 3, 4}, 3, false},
		{"EOS correction", 1, 0, []int32{2, 9, 8, 7}, []int32{1, 2, 3}, []int32{2}, 0, true},
		{"EOS bonus", 1, 0, []int32{1, 3, 4, 2}, []int32{1, 3, 4}, []int32{1, 3, 4, 2}, 3, true},
	} {
		t.Run(tt.name, func(t *testing.T) {
			h := newServeSpecHistory([]int32{10, 11}, 12)
			ids, stats, done, err := finishServeDraft(h, tt.target, tt.draft, tt.generated, tt.minimum, func(id int32) bool { return id == 2 })
			if err != nil || !reflect.DeepEqual(ids, tt.want) || done != tt.done || stats.AcceptedTokens != tt.accepted || stats.TokensPerStep != len(tt.want) {
				t.Fatalf("finish=%v,%+v,%v,%v", ids, stats, done, err)
			}
			if !reflect.DeepEqual(h.tokens, append([]int32{10, 11, 12}, tt.want...)) {
				t.Fatalf("history=%v", h.tokens)
			}
		})
	}
}

func TestServeSpecRejectsMetal(t *testing.T) {
	if runtime.GOOS == "linux" {
		t.Skip("Metal platform rejection")
	}
	m, err := servesettings.New(servesettings.Options{Bootstrap: map[string]any{"serve.spec_ngram": 3}})
	if err != nil {
		t.Fatal(err)
	}
	s := NewTelemetryServer(nil, Config{Settings: m})
	defer s.Close()
	if s.continuousInitErr == nil || !strings.Contains(s.continuousInitErr.Error(), "requires CUDA") {
		t.Fatalf("Metal speculation error=%v", s.continuousInitErr)
	}
}

func TestServeSpecPlannedWarmShapes(t *testing.T) {
	m, err := servesettings.New(servesettings.Options{Bootstrap: map[string]any{"serve.spec_ngram": 3}})
	if err != nil {
		t.Fatal(err)
	}
	for _, fp8 := range []bool{false, true} {
		shapes, preserve := plannedWarmShapes(m.Snapshot(), fp8, true, 1, true)
		if !preserve || len(shapes) != 0 {
			t.Fatalf("initial attach fp8=%v: shapes=%v preserve=%v", fp8, shapes, preserve)
		}
		shapes, preserve = plannedWarmShapes(m.Snapshot(), fp8, true, 1, false)
		if preserve {
			t.Fatal("live re-warm preserved old graph bindings")
		}
		for _, want := range specVerifyShapes(3) {
			found := false
			for _, got := range shapes {
				found = found || got == want
			}
			if !found {
				t.Fatalf("live fp8=%v missing verify shape %+v", fp8, want)
			}
		}
		if fp8 && len(shapes) != len(fp8DecodeWarmShapes()) {
			t.Fatal("lost FP8 decode graph set")
		}
	}
}

func TestServeSpecRejectsDescriptorExecution(t *testing.T) {
	for _, option := range []map[string]any{{"serve.descriptors": true}, {"serve.descriptor_log_path": "steps.jsonl"}} {
		option["serve.spec_ngram"] = 3
		if _, err := servesettings.New(servesettings.Options{Bootstrap: option}); err == nil || !strings.Contains(err.Error(), "descriptor") {
			t.Fatalf("combined settings error=%v", err)
		}
	}
}
