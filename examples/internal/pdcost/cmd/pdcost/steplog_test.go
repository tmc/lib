package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"math"
	"strings"
	"testing"
)

// syntheticStepLog writes a serve step log: 60 prefill steps timed by
// 2 + 0.01·uncached + 1e-5·A ms, then 800 decode steps timed by
// 4 + 0.3·B ms, each batch held for 40 steps.
func syntheticStepLog() string {
	var b strings.Builder
	var now int64
	id := 0
	line := func(ms float64, decode, prompt int, parts string) {
		id++
		end := now + int64(ms*1e6)
		fmt.Fprintf(&b, `{"step_id":%d,"wall_start_unix_ns":%d,"wall_end_unix_ns":%d,"wall_ms":%g,"decode_rows":%d,"prompt_rows":%d,"graph_or_eager":"eager","prompt_parts":[%s]}`+"\n", id, now, end, ms, decode, prompt, parts)
		now = end + 1000
	}
	for i := range 60 {
		u, ctx := 32+(i*97)%900, (i%3)*(i*53%700)
		a := float64(u)*float64(ctx) + float64(u)*float64(u+1)/2
		line(2+0.01*float64(u)+1e-5*a, 0, u, fmt.Sprintf(`{"rows":%d,"start_pos":%d,"first_chunk":true,"prefix_matched_tokens":%d}`, u, ctx, ctx))
	}
	for i := range 800 {
		bs := 1 + i/40%8
		line(4+0.3*float64(bs), bs, 0, "")
	}
	return b.String()
}

func TestRunStepLog(t *testing.T) {
	var out bytes.Buffer
	if err := runStepLog(strings.NewReader(syntheticStepLog()), 1, nil, &out); err != nil {
		t.Fatal(err)
	}
	var rep stepLogReport
	if err := json.Unmarshal(out.Bytes(), &rep); err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(rep.RestoreTerm, "refused") || !strings.Contains(rep.RestoreTerm, "rank 3/4") {
		t.Errorf("restore term %q, want rank refusal", rep.RestoreTerm)
	}
	if rep.Prefill == nil || rep.Decode == nil {
		t.Fatalf("fits missing: %s %s", rep.PrefillError, rep.DecodeError)
	}
	for i, want := range []float64{2, 0.01, 1e-5} {
		if got := rep.Prefill.Fit.Coefficients[i]; math.Abs(got-want) > 1e-6*want {
			t.Errorf("prefill coefficient %d = %g, want %g", i, got, want)
		}
	}
	for i, want := range []float64{4, 0.3} {
		if got := rep.Decode.Fit.Coefficients[i]; math.Abs(got-want) > 1e-6*want {
			t.Errorf("decode coefficient %d = %g, want %g", i, got, want)
		}
	}
	if e, ok := rep.DecodeSteps["2-8"]; !ok || e.Samples == 0 || e.MeanRelative > 1e-9 {
		t.Errorf("decode held-out 2-8 = %+v, want exact samples", e)
	}
	if e, ok := rep.PrefillSteps["1"]; !ok || e.Samples == 0 || e.MeanRelative > 1e-9 {
		t.Errorf("prefill held-out single = %+v, want exact samples", e)
	}
	if rep.NoPairs == nil || rep.NoPairs.Errors.MeanRelative < 0.01 {
		t.Errorf("fit without pairs = %+v, want held-out error above 1%%", rep.NoPairs)
	}
}
