// Copyright 2026 The Authors. All rights reserved.
// Ported from wenhaochai/swe-pretrain (MIT License, commit 5e2639e).

package score

import (
	"regexp"
	"sort"
	"strings"
	"unicode/utf8"
)

// Span is a half-open [Start, End) character (Unicode code point / rune) range
// within a session text. Character offsets match Python's str indexing and
// HuggingFace tokenizers' enc.offsets.
type Span struct {
	Start int
	End   int
}

var (
	asstRE  = regexp.MustCompile(`(?s)<\|start_header_id\|>assistant<\|end_header_id\|>\n?(.*?<\|eot_id\|>)`)
	thinkRE = regexp.MustCompile(`(?s)\A<think>.*?</think>\n?`)
	toolRE  = regexp.MustCompile(`(?s)<tool_call>.*?</tool_call>`)
	argsRE  = regexp.MustCompile(`(?s)<tool_call>\n\{"name": "[^"]*", "arguments": (.*?)\}\n</tool_call>`)
)

// byteToRuneTable returns a slice mapping UTF-8 byte offsets (at rune boundaries)
// to rune indices, plus a slice mapping rune indices [0..nRunes] to byte offsets.
func buildRuneMap(s string) (runeToByte []int, byteToRune func(int) int) {
	nRunes := utf8.RuneCountInString(s)
	r2b := make([]int, nRunes+1)
	b2r := make([]int, len(s)+1)
	ri := 0
	for bi := range s {
		r2b[ri] = bi
		b2r[bi] = ri
		ri++
	}
	r2b[nRunes] = len(s)
	b2r[len(s)] = nRunes
	return r2b, func(bi int) int { return b2r[bi] }
}

// AssistantSpans returns the [Start, End) character spans of the model-output
// parts of a chat-rendered session (assistant content plus its <|eot_id|>),
// stripping any leading <think>...</think> block in each assistant turn.
func AssistantSpans(text string) []Span {
	matches := asstRE.FindAllStringSubmatchIndex(text, -1)
	if len(matches) == 0 {
		return nil
	}
	_, b2r := buildRuneMap(text)
	out := make([]Span, 0, len(matches))
	for _, m := range matches {
		a, b := m[2], m[3]
		if tm := thinkRE.FindStringIndex(text[a:b]); tm != nil {
			a += tm[1]
		}
		if b > a {
			out = append(out, Span{Start: b2r(a), End: b2r(b)})
		}
	}
	return out
}

// ToolCallSpans returns the [Start, End) character spans of <tool_call>...</tool_call>
// blocks inside the given assistant spans.
func ToolCallSpans(text string, spans []Span) []Span {
	if len(spans) == 0 {
		return nil
	}
	r2b, b2r := buildRuneMap(text)
	var out []Span
	for _, sp := range spans {
		if sp.Start < 0 || sp.End > len(r2b)-1 || sp.Start >= sp.End {
			continue
		}
		base := r2b[sp.Start]
		sub := text[base:r2b[sp.End]]
		for _, m := range toolRE.FindAllStringIndex(sub, -1) {
			out = append(out, Span{Start: b2r(base + m[0]), End: b2r(base + m[1])})
		}
	}
	return out
}

// ToolArgsSpans returns the [Start, End) character spans of the JSON arguments
// inside each tool call span (the value after `"arguments": ` up to the closing
// brace of the call object). This defines the ranked AgenticBPB metric.
func ToolArgsSpans(text string, toolSpans []Span) []Span {
	if len(toolSpans) == 0 {
		return nil
	}
	r2b, b2r := buildRuneMap(text)
	var out []Span
	for _, sp := range toolSpans {
		if sp.Start < 0 || sp.End > len(r2b)-1 || sp.Start >= sp.End {
			continue
		}
		base := r2b[sp.Start]
		sub := text[base:r2b[sp.End]]
		for _, m := range argsRE.FindAllStringSubmatchIndex(sub, -1) {
			out = append(out, Span{Start: b2r(base + m[2]), End: b2r(base + m[3])})
		}
	}
	return out
}

// SpanBytes returns the total UTF-8 byte length of text covered by spans.
func SpanBytes(text string, spans []Span) int {
	if len(spans) == 0 {
		return 0
	}
	r2b, _ := buildRuneMap(text)
	nRunes := len(r2b) - 1
	total := 0
	for _, sp := range spans {
		a, b := sp.Start, sp.End
		if a < 0 {
			a = 0
		}
		if b > nRunes {
			b = nRunes
		}
		if b > a {
			total += r2b[b] - r2b[a]
		}
	}
	return total
}

// ModelOutputMask returns a boolean slice of length len(offsets) where entry i
// is true iff token i has positive length and its last character (End-1) lies
// inside one of the sorted spans.
func ModelOutputMask(offsets []Span, spans []Span) []bool {
	mask := make([]bool, len(offsets))
	if len(spans) == 0 || len(offsets) == 0 {
		return mask
	}
	for i, off := range offsets {
		if off.End <= off.Start {
			continue
		}
		last := off.End - 1
		if last < off.Start {
			last = off.Start
		}
		// Upper-bound search matching np.searchsorted(starts, last, side="right") - 1.
		j := sort.Search(len(spans), func(k int) bool {
			return spans[k].Start > last
		}) - 1
		if j >= 0 && last < spans[j].End {
			mask[i] = true
		}
	}
	return mask
}

// DecodeOffsets computes character [Start, End) spans for each token by
// incremental decoding, matching swe_pretrain.score.decode_offsets.
// It returns nil if the decoded pieces do not reconstruct text exactly.
func DecodeOffsets(detokenize func([]int32) (string, error), ids []int32, text string) ([]Span, error) {
	n := len(ids)
	out := make([]Span, n)
	pos := 0
	prefix, read := 0, 0
	prevText := ""
	prevRunes := 0
	var pieces strings.Builder
	for i := 0; i < n; i++ {
		cur, err := detokenize(ids[prefix : i+1])
		if err != nil {
			return nil, err
		}
		curRunes := utf8.RuneCountInString(cur)
		if curRunes > prevRunes && utf8.ValidString(cur) && !strings.HasSuffix(cur, "\uFFFD") {
			delta := sliceRunesFrom(cur, prevRunes)
			deltaRunes := curRunes - prevRunes
			start := pos
			pos += deltaRunes
			for k := read; k <= i; k++ {
				out[k] = Span{Start: start, End: pos}
			}
			pieces.WriteString(delta)
			prefix, read = read, i+1
			prevText, err = detokenize(ids[prefix:read])
			if err != nil {
				return nil, err
			}
			prevRunes = utf8.RuneCountInString(prevText)
		}
	}
	for k := read; k < n; k++ {
		out[k] = Span{Start: pos, End: pos}
	}
	if pieces.String() != text {
		return nil, nil
	}
	return out, nil
}

func sliceRunesFrom(s string, runeStart int) string {
	if runeStart <= 0 {
		return s
	}
	ri := 0
	for bi := range s {
		if ri == runeStart {
			return s[bi:]
		}
		ri++
	}
	return ""
}
