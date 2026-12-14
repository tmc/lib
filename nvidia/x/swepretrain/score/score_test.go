// Copyright 2026 The Authors. All rights reserved.
// Ported from wenhaochai/swe-pretrain (MIT License, commit 5e2639e).

package score

import (
	"compress/gzip"
	"encoding/json"
	"math"
	"os"
	"os/exec"
	"strings"
	"testing"
	"unicode/utf8"
)

func TestAssistantToolAndArgsSpans(t *testing.T) {
	H := func(role string) string {
		return "<|start_header_id|>" + role + "<|end_header_id|>\n"
	}
	const E = "<|eot_id|>"
	arg1 := `{"cmd": "ls -la src/ αβγ"}`
	arg2 := `{"path": "src/αβγ.py", "line": 1}`
	tc1 := "<tool_call>\n{\"name\": \"bash\", \"arguments\": " + arg1 + "}\n</tool_call>"
	tc2 := "<tool_call>\n{\"name\": \"read_file\", \"arguments\": " + arg2 + "}\n</tool_call>"

	text := "<|begin_of_text|>" +
		H("system") + "You are a coding agent. café, αβγ, 中文, 🔧." + E +
		H("user") + "Fix bug 🎉 and <think>decoy</think> <tool_call>decoy</tool_call>" + E +
		H("assistant") + "<think>Let me inspect 🤔\n日本語</think>\nInspecting 世界 🚀:\n" + tc1 + E +
		H("user") + "<tool_response>\n<think>tool</think>\n<tool_call>not real</tool_call>\n</tool_response>" + E +
		H("assistant") + "Running:\n" + tc2 + E +
		H("assistant") + "<think>Silent thought</think>" + E

	spans := AssistantSpans(text)
	if len(spans) != 3 {
		t.Fatalf("AssistantSpans got %d spans, want 3", len(spans))
	}
	runes := []rune(text)
	wantAsst := []string{
		"Inspecting 世界 🚀:\n" + tc1 + E,
		"Running:\n" + tc2 + E,
		E,
	}
	for i, w := range wantAsst {
		got := string(runes[spans[i].Start:spans[i].End])
		if got != w {
			t.Errorf("span[%d] = %q, want %q", i, got, w)
		}
	}

	tcs := ToolCallSpans(text, spans)
	if len(tcs) != 2 {
		t.Fatalf("ToolCallSpans got %d, want 2", len(tcs))
	}
	if got := string(runes[tcs[0].Start:tcs[0].End]); got != tc1 {
		t.Errorf("tc[0] = %q, want %q", got, tc1)
	}
	if got := string(runes[tcs[1].Start:tcs[1].End]); got != tc2 {
		t.Errorf("tc[1] = %q, want %q", got, tc2)
	}

	ags := ToolArgsSpans(text, tcs)
	if len(ags) != 2 {
		t.Fatalf("ToolArgsSpans got %d, want 2", len(ags))
	}
	if got := string(runes[ags[0].Start:ags[0].End]); got != arg1 {
		t.Errorf("args[0] = %q, want %q", got, arg1)
	}
	if got := string(runes[ags[1].Start:ags[1].End]); got != arg2 {
		t.Errorf("args[1] = %q, want %q", got, arg2)
	}

	if got, want := SpanBytes(text, ags), len(arg1)+len(arg2); got != want {
		t.Errorf("SpanBytes(args) = %d, want %d", got, want)
	}
	if got, want := SpanBytes(text, tcs), len(tc1)+len(tc2); got != want {
		t.Errorf("SpanBytes(tcs) = %d, want %d", got, want)
	}
	wantTotalBytes := len(wantAsst[0]) + len(wantAsst[1]) + len(wantAsst[2])
	if got := SpanBytes(text, spans); got != wantTotalBytes {
		t.Errorf("SpanBytes(asst) = %d, want %d", got, wantTotalBytes)
	}
}

func TestModelOutputMaskEdgeCases(t *testing.T) {
	spans := []Span{{Start: 1, End: 3}}
	offsets := []Span{{0, 0}, {0, 2}, {2, 2}, {2, 5}, {0, 1}}
	got := ModelOutputMask(offsets, spans)
	want := []bool{false, true, false, false, false}
	for i := range want {
		if got[i] != want[i] {
			t.Errorf("mask[%d] = %v, want %v", i, got[i], want[i])
		}
	}
}

func TestPlanSlidingWindows(t *testing.T) {
	tests := []struct {
		name    string
		n, L    int
		bosID   int32
		hasBOS  bool
		firstID int32
		want    []Window
	}{
		{
			name:   "no_bos_single",
			n:      10,
			L:      16,
			hasBOS: false,
			want:   []Window{{Lo: 0, Hi: 10, ScoreFrom: 0, PrependBOS: false}},
		},
		{
			name:   "no_bos_multi",
			n:      20,
			L:      8,
			hasBOS: false,
			want: []Window{
				{Lo: 0, Hi: 8, ScoreFrom: 0, PrependBOS: false},
				{Lo: 4, Hi: 12, ScoreFrom: 8, PrependBOS: false},
				{Lo: 8, Hi: 16, ScoreFrom: 12, PrependBOS: false},
				{Lo: 12, Hi: 20, ScoreFrom: 16, PrependBOS: false},
			},
		},
		{
			name:    "with_bos_text_starts_with_bos",
			n:       12,
			L:       8,
			bosID:   128000,
			hasBOS:  true,
			firstID: 128000,
			want: []Window{
				{Lo: 0, Hi: 8, ScoreFrom: 0, PrependBOS: false},
				{Lo: 4, Hi: 12, ScoreFrom: 8, PrependBOS: true},
			},
		},
		{
			name:    "with_bos_text_without_bos",
			n:       12,
			L:       8,
			bosID:   128000,
			hasBOS:  true,
			firstID: 42,
			want: []Window{
				{Lo: 0, Hi: 8, ScoreFrom: 0, PrependBOS: true},
				{Lo: 4, Hi: 12, ScoreFrom: 8, PrependBOS: true},
			},
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got := Plan(tc.n, tc.L, tc.bosID, tc.hasBOS, tc.firstID)
			if len(got) != len(tc.want) {
				t.Fatalf("Plan len = %d, want %d (%+v)", len(got), len(tc.want), got)
			}
			for i := range got {
				if got[i] != tc.want[i] {
					t.Errorf("window[%d] = %+v, want %+v", i, got[i], tc.want[i])
				}
			}
		})
	}
}

// byteModel is a deterministic causal byte-level model for host tests.
type byteModel struct {
	ctx        int
	bosID      int32
	hasBOS     bool
	leakFuture bool // if true, deliberately breaks causality
	badOffsets bool
}

func (m *byteModel) Tokenize(text string) ([]int32, error) {
	b := []byte(text)
	ids := make([]int32, len(b))
	for i, c := range b {
		ids[i] = int32(c)
	}
	return ids, nil
}

func (m *byteModel) Detokenize(ids []int32) (string, error) {
	b := make([]byte, len(ids))
	for i, id := range ids {
		b[i] = byte(id)
	}
	return string(b), nil
}

func (m *byteModel) Context() int       { return m.ctx }
func (m *byteModel) BOS() (int32, bool) { return m.bosID, m.hasBOS }

func (m *byteModel) Logits(ids []int32) ([]float32, int, error) {
	const V = 256
	T := len(ids)
	out := make([]float32, T*V)
	for t := 0; t < T; t++ {
		nxt := (int(ids[t]) + 7) % V
		out[t*V+nxt] = 2.5
		if m.leakFuture && t+1 < T {
			fut := int(ids[t+1]) % V
			out[t*V+fut] += 0.5
		}
	}
	return out, V, nil
}

// fastByteModel wraps byteModel and also implements OffsetTokenizer, BitsScorer, CausalChecker.
type fastByteModel struct {
	*byteModel
}

func (m *fastByteModel) TokenOffsets(text string) ([]Span, error) {
	if m.badOffsets {
		return []Span{{0, 1}}, nil
	}
	// Each UTF-8 byte of a multi-byte rune gets that rune's [r, r+1) span,
	// matching HuggingFace ByteLevel BPE behavior.
	out := make([]Span, 0, len(text))
	ri := 0
	for i := 0; i < len(text); {
		_, sz := utf8.DecodeRuneInString(text[i:])
		for k := 0; k < sz; k++ {
			out = append(out, Span{Start: ri, End: ri + 1})
		}
		i += sz
		ri++
	}
	return out, nil
}

func (m *fastByteModel) WindowBits(x []int32, posStart int, targets []int32) ([]float64, error) {
	logits, vocab, err := m.Logits(x)
	if err != nil {
		return nil, err
	}
	return BitsOf(logits[posStart*vocab:(posStart+len(targets))*vocab], vocab, targets)
}

func (m *fastByteModel) MaxLogitDiff(x1, x2 []int32, prefixLen int) (float64, error) {
	l1, v1, err := m.Logits(x1)
	if err != nil {
		return 0, err
	}
	l2, v2, err := m.Logits(x2)
	if err != nil {
		return 0, err
	}
	if v1 != v2 {
		return math.Inf(1), nil
	}
	d := 0.0
	for i := 0; i < prefixLen*v1; i++ {
		if diff := math.Abs(float64(l1[i]) - float64(l2[i])); diff > d {
			d = diff
		}
	}
	return d, nil
}

func TestEvaluateParityAndCausalMutation(t *testing.T) {
	H := func(r string) string { return "<|start_header_id|>" + r + "<|end_header_id|>\n" }
	const E = "<|eot_id|>"
	sessions := []Session{
		{
			ID: "s1",
			Text: "<|begin_of_text|>" + H("user") + "hi 🎉" + E +
				H("assistant") + "<think>plan</think>\nRun:\n" +
				"<tool_call>\n{\"name\": \"bash\", \"arguments\": {\"cmd\": \"echo café 🚀\"}}\n</tool_call>" + E,
		},
		{
			ID:   "s2",
			Text: "<|begin_of_text|>" + H("user") + "bye" + E + H("assistant") + "done ✅" + E,
		},
	}

	base := &byteModel{ctx: 64}
	fast := &fastByteModel{byteModel: base}

	rBase, err := Evaluate(base, sessions, Options{})
	if err != nil {
		t.Fatalf("Evaluate(base): %v", err)
	}
	rFast, err := Evaluate(fast, sessions, Options{})
	if err != nil {
		t.Fatalf("Evaluate(fast): %v", err)
	}
	if !rBase.RoundtripCheck || !rBase.OffsetsCheck || !rBase.CausalCheck {
		t.Fatalf("base checks failed: rt=%v off=%v causal=%v", rBase.RoundtripCheck, rBase.OffsetsCheck, rBase.CausalCheck)
	}
	if !rFast.RoundtripCheck || !rFast.OffsetsCheck || !rFast.CausalCheck {
		t.Fatalf("fast checks failed: rt=%v off=%v causal=%v", rFast.RoundtripCheck, rFast.OffsetsCheck, rFast.CausalCheck)
	}
	if math.Abs(rBase.BPBToolArgs-rFast.BPBToolArgs) > 1e-12 {
		t.Errorf("BPBToolArgs mismatch: base=%v fast=%v", rBase.BPBToolArgs, rFast.BPBToolArgs)
	}
	if rBase.BytesToolArgs != rFast.BytesToolArgs || rBase.Bytes != rFast.Bytes || rBase.BytesToolCall != rFast.BytesToolCall {
		t.Errorf("byte totals mismatch: base=(%d,%d,%d) fast=(%d,%d,%d)",
			rBase.Bytes, rBase.BytesToolCall, rBase.BytesToolArgs,
			rFast.Bytes, rFast.BytesToolCall, rFast.BytesToolArgs)
	}
	if len(rBase.PerSession) != len(sessions) {
		t.Fatalf("PerSession len = %d, want %d", len(rBase.PerSession), len(sessions))
	}
	var psBitsArgs float64
	var psBytesArgs, psBytesReply, psModelToks int
	for _, ps := range rBase.PerSession {
		psBitsArgs += ps.BitsToolArgs
		psBytesArgs += ps.BytesToolArgs
		psBytesReply += ps.BytesReply
		psModelToks += ps.ModelTokens
	}
	if math.Abs(psBitsArgs-rBase.BitsToolArgs) > 1e-12 || psBytesArgs != rBase.BytesToolArgs || psBytesReply != rBase.BytesReply || psModelToks != rBase.ModelTokens {
		t.Errorf("PerSession sums mismatch: bitsArgs=%v/%v bytesArgs=%d/%d bytesReply=%d/%d modelToks=%d/%d",
			psBitsArgs, rBase.BitsToolArgs, psBytesArgs, rBase.BytesToolArgs, psBytesReply, rBase.BytesReply, psModelToks, rBase.ModelTokens)
	}

	// Mutation 1: non-causal model must fail CausalCheck.
	leaky := &byteModel{ctx: 64, leakFuture: true}
	rLeaky, err := Evaluate(leaky, sessions, Options{})
	if err != nil {
		t.Fatalf("Evaluate(leaky): %v", err)
	}
	if rLeaky.CausalCheck {
		t.Fatalf("expected CausalCheck=false for leaky model, got true (max_diff=%v)", rLeaky.Causal.MaxDiff)
	}

	// Mutation 2: bad offsets must fail OffsetsCheck and exclude bytes from denominator.
	bad := &fastByteModel{byteModel: &byteModel{ctx: 64, badOffsets: true}}
	rBad, err := Evaluate(bad, sessions, Options{SkipCausal: true})
	if err != nil {
		t.Fatalf("Evaluate(bad): %v", err)
	}
	if rBad.OffsetsCheck || rBad.BytesToolArgs != 0 || !math.IsNaN(rBad.BPBToolArgs) {
		t.Fatalf("bad offsets should zero denominator: offsets_check=%v bytes_args=%d bpb_args=%v",
			rBad.OffsetsCheck, rBad.BytesToolArgs, rBad.BPBToolArgs)
	}
}

// TestSpansParityAgainstPythonDev495 verifies AssistantSpans, ToolCallSpans,
// ToolArgsSpans, and SpanBytes against Python swe_pretrain.score on all 495
// real dev sessions when the fixture and swe-pretrain clone are present.
func TestSpansParityAgainstPythonDev495(t *testing.T) {
	sessPath := "/Users/tmc/tmp/swe-pretrain/20261207-gb10/fixtures/sessions.jsonl.gz"
	repoRoot := "/Users/tmc/tmp/swe-pretrain/clone"
	if _, err := os.Stat(sessPath); err != nil {
		t.Skipf("dev sessions fixture not present: %v", err)
	}
	if _, err := os.Stat(repoRoot + "/swe_pretrain/score.py"); err != nil {
		t.Skipf("swe-pretrain clone not present: %v", err)
	}

	pyScript := `
import gzip, json, sys
sys.path.insert(0, sys.argv[1])
from swe_pretrain.score import assistant_spans, tool_call_spans, tool_args_spans, span_bytes
tot_asst = tot_tc = tot_args = n = 0
n_asst_sp = n_tc_sp = n_args_sp = 0
with gzip.open(sys.argv[2], "rt", encoding="utf-8") as f:
    for line in f:
        if not line.strip():
            continue
        text = json.loads(line)["text"]
        sp = assistant_spans(text)
        tc = tool_call_spans(text, sp)
        ag = tool_args_spans(text, tc)
        tot_asst += span_bytes(text, sp)
        tot_tc += span_bytes(text, tc)
        tot_args += span_bytes(text, ag)
        n_asst_sp += len(sp)
        n_tc_sp += len(tc)
        n_args_sp += len(ag)
        n += 1
print(json.dumps({
    "sessions": n,
    "asst_bytes": tot_asst, "tc_bytes": tot_tc, "args_bytes": tot_args,
    "asst_spans": n_asst_sp, "tc_spans": n_tc_sp, "args_spans": n_args_sp,
}))
`
	cmd := exec.Command("python3", "-c", pyScript, repoRoot, sessPath)
	out, err := cmd.CombinedOutput()
	if err != nil {
		t.Fatalf("python oracle failed: %v\n%s", err, out)
	}
	var want struct {
		Sessions  int `json:"sessions"`
		AsstBytes int `json:"asst_bytes"`
		TCBytes   int `json:"tc_bytes"`
		ArgsBytes int `json:"args_bytes"`
		AsstSpans int `json:"asst_spans"`
		TCSpans   int `json:"tc_spans"`
		ArgsSpans int `json:"args_spans"`
	}
	if err := json.Unmarshal(out, &want); err != nil {
		t.Fatalf("unmarshal python output %q: %v", out, err)
	}
	if want.Sessions < 495 {
		t.Fatalf("expected >=495 dev sessions, got %d", want.Sessions)
	}

	f, err := os.Open(sessPath)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	gz, err := gzip.NewReader(f)
	if err != nil {
		t.Fatal(err)
	}
	defer gz.Close()

	dec := json.NewDecoder(gz)
	var gotSessions, gotAsstBytes, gotTCBytes, gotArgsBytes int
	var gotAsstSpans, gotTCSpans, gotArgsSpans int
	for dec.More() {
		var s Session
		if err := dec.Decode(&s); err != nil {
			t.Fatal(err)
		}
		if strings.TrimSpace(s.Text) == "" {
			continue
		}
		sp := AssistantSpans(s.Text)
		tc := ToolCallSpans(s.Text, sp)
		ag := ToolArgsSpans(s.Text, tc)
		gotAsstBytes += SpanBytes(s.Text, sp)
		gotTCBytes += SpanBytes(s.Text, tc)
		gotArgsBytes += SpanBytes(s.Text, ag)
		gotAsstSpans += len(sp)
		gotTCSpans += len(tc)
		gotArgsSpans += len(ag)
		gotSessions++
	}

	if gotSessions != want.Sessions {
		t.Errorf("sessions = %d, want %d", gotSessions, want.Sessions)
	}
	if gotAsstSpans != want.AsstSpans || gotTCSpans != want.TCSpans || gotArgsSpans != want.ArgsSpans {
		t.Errorf("span counts = (%d,%d,%d), want (%d,%d,%d)",
			gotAsstSpans, gotTCSpans, gotArgsSpans, want.AsstSpans, want.TCSpans, want.ArgsSpans)
	}
	if gotAsstBytes != want.AsstBytes || gotTCBytes != want.TCBytes || gotArgsBytes != want.ArgsBytes {
		t.Errorf("span bytes = (%d,%d,%d), want (%d,%d,%d)",
			gotAsstBytes, gotTCBytes, gotArgsBytes, want.AsstBytes, want.TCBytes, want.ArgsBytes)
	}
	t.Logf("495-session parity EXACT: sessions=%d asst_bytes=%d tc_bytes=%d args_bytes=%d (spans=%d/%d/%d)",
		gotSessions, gotAsstBytes, gotTCBytes, gotArgsBytes, gotAsstSpans, gotTCSpans, gotArgsSpans)
}
