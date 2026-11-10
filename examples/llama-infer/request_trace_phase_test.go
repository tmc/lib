//go:build !tpu

package main

import (
	"testing"
	"time"
)

func TestRequestTracePhaseSpans(t *testing.T) {
	t0 := time.Unix(1000, 0)
	at := func(ms int) time.Time { return t0.Add(time.Duration(ms) * time.Millisecond) }
	type times struct{ queued, admitted, prefill, first, last time.Time }
	for _, tt := range []struct {
		name string
		at   times
		want map[string]time.Duration // phase -> duration; missing phases absent
	}{
		{"all phases", times{at(1), at(5), at(5), at(30), at(90)},
			map[string]time.Duration{"queue_wait": 4 * time.Millisecond, "prefill": 25 * time.Millisecond, "decode_loop": 60 * time.Millisecond}},
		{"no queueing", times{at(1), at(1), at(1), at(30), at(30)},
			map[string]time.Duration{"queue_wait": 0, "prefill": 29 * time.Millisecond, "decode_loop": 0}},
		{"never queued", times{time.Time{}, at(1), at(1), at(30), at(40)},
			map[string]time.Duration{"prefill": 29 * time.Millisecond, "decode_loop": 10 * time.Millisecond}},
		{"no token", times{at(1), at(2), at(2), time.Time{}, time.Time{}},
			map[string]time.Duration{"queue_wait": time.Millisecond, "prefill": 98 * time.Millisecond}},
	} {
		t.Run(tt.name, func(t *testing.T) {
			tr := &requestTrace{TraceID: "00112233445566778899aabbccddeeff", SpanID: "0011223344556677", RequestID: "r",
				queuedAt: tt.at.queued, admittedAt: tt.at.admitted, prefillAt: tt.at.prefill, firstToken: tt.at.first, lastToken: tt.at.last}
			got := make(map[string]time.Duration)
			for _, s := range tr.phaseSpans(at(100)) {
				got[s.Name] = time.Duration(s.End - s.Start)
			}
			if len(got) != len(tt.want) {
				t.Errorf("phases %v, want %v", got, tt.want)
			}
			for name, d := range tt.want {
				if g, ok := got["llama_infer.request."+name]; !ok || g != d {
					t.Errorf("%s = %v (present %v), want %v", name, g, ok, d)
				}
			}
		})
	}
}
