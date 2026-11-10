package main

import (
	"bytes"
	"fmt"
	"reflect"
	"strings"
	"testing"

	"github.com/tmc/lib/examples/ds4-min/dsv4chat"
	"github.com/tmc/lib/gguf"
)

func TestV41ThinkLevelParse(t *testing.T) {
	for _, text := range []string{"0", "1", "50", "75", "100", "000100"} {
		mode, err := parseThinkLevel(text)
		if err != nil {
			t.Fatal(text, err)
		}
		level, ok := mode.level()
		if !ok || level < 0 || level > 100 || mode.enabled() != (level > 0) {
			t.Fatalf("%q: mode %v level %d", text, mode, level)
		}
	}
	for _, text := range []string{"", "-1", "+1", "101", "1000", " 1", "1 ", "high", "１", "999999999999999999999"} {
		if _, err := parseThinkLevel(text); err == nil {
			t.Fatalf("accepted %q", text)
		}
	}
}

func TestV41ThinkingCLIOrder(t *testing.T) {
	for _, tt := range []struct {
		args []string
		want ThinkMode
	}{
		{[]string{"-think-level", "50"}, thinkLevelBase + 50},
		{[]string{"-think-level=0"}, thinkLevelBase},
		{[]string{"-think-level=50", "-think"}, ThinkHigh},
		{[]string{"-think", "-think-level", "100"}, thinkLevelBase + 100},
		{[]string{"-think-level", "50", "-nothink"}, ThinkNone},
		{[]string{"-think-level=50", "-think=false"}, thinkLevelBase + 50},
		{[]string{"-prompt", "-think", "-nothink"}, ThinkNone},
	} {
		args := append([]string{"-model", "m", "-backend", "cpu"}, tt.args...)
		cfg, err := parseConfig(args, strings.NewReader(""), new(bytes.Buffer))
		if err != nil || cfg.thinkMode != tt.want {
			t.Fatalf("%v: mode=%v err=%v", tt.args, cfg.thinkMode, err)
		}
	}
	for _, args := range [][]string{{"-think-level"}, {"-think-level="}, {"-think-level=bad", "-think"}, {"-think-level", "101", "-nothink"}} {
		if _, err := parseConfig(append([]string{"-model", "m"}, args...), strings.NewReader(""), new(bytes.Buffer)); err == nil {
			t.Fatalf("accepted %v", args)
		}
	}
	// Parsing family=auto must defer family refusal until metadata is read.
	cfg, err := parseConfig([]string{"-model", "m", "-backend", "cpu", "-think-level=50"}, strings.NewReader(""), new(bytes.Buffer))
	if err != nil {
		t.Fatal(err)
	}
	if err := validateFamilyProfile(&cfg, &gguf.File{Metadata: map[string]gguf.Value{}}); err == nil || !strings.Contains(err.Error(), "V4.1") {
		t.Fatalf("Flash metadata accepted numeric mode: %v", err)
	}
}

func v41ThinkingTokenizer() *tokenizer {
	tok := maxPrefixTokenizer()
	tok.v41, tok.system, tok.eos = true, 300, 9
	return tok
}

func TestV41ThinkingRendering(t *testing.T) {
	tok := v41ThinkingTokenizer()
	for _, tt := range []struct {
		mode  ThinkMode
		level int
		name  string
	}{
		{ThinkNone, 0, "none"}, {thinkLevelBase, 0, "0"}, {ThinkHigh, 75, "high"}, {ThinkMax, 100, "max"},
		{thinkLevelBase + 1, 1, "1"}, {thinkLevelBase + 50, 50, "50"}, {thinkLevelBase + 75, 75, "75"}, {thinkLevelBase + 100, 100, "100"},
	} {
		for _, system := range []string{"", "system"} {
			want := []int{tok.bos}
			if tt.level > 0 || system != "" {
				want = append(want, tok.system)
			}
			if tt.level > 0 {
				text := fmt.Sprintf("Reasoning Effort: %d (range 1-100, the higher the value, the more thorough the reasoning)\n\n", tt.level)
				ids, err := tok.Encode(text)
				if err != nil {
					t.Fatal(err)
				}
				want = append(want, ids...)
			}
			ids, err := tok.Encode(system)
			if err != nil {
				t.Fatal(err)
			}
			want = append(want, ids...)
			want = append(want, tok.user, tok.assistant)
			marker := tok.thinkingEnd
			if tt.level > 0 {
				marker = tok.thinking
			}
			want = append(want, marker)
			got, err := tok.RenderChat(system, "", tt.mode, 8)
			if err != nil || !reflect.DeepEqual(got, want) {
				t.Fatalf("mode=%s system=%q: got %v want %v err=%v", tt.name, system, got, want, err)
			}
			if tt.mode.name() != tt.name {
				t.Fatalf("mode name=%q want %q", tt.mode.name(), tt.name)
			}
		}
	}
	flash := maxPrefixTokenizer()
	if _, err := flash.RenderChat("", "", thinkLevelBase+50, 100); err == nil {
		t.Fatal("Flash accepted numeric mode")
	}
	if ThinkMax.effective(false, 8) != ThinkHigh || ThinkMax.effective(true, 8) != ThinkMax {
		t.Fatal("family MAX context policy")
	}
	for _, mode := range []ThinkMode{ThinkNone, thinkLevelBase, thinkLevelBase + 1} {
		if tok.IsStopForMode(tok.thinkingEnd, mode) != !mode.enabled() || tok.IsStopForMode(tok.thinking, mode) != !mode.enabled() {
			t.Fatal("numeric stop policy")
		}
	}
}

func TestV41ThinkingPrefixAndHistory(t *testing.T) {
	tok := v41ThinkingTokenizer()
	mode := thinkLevelBase + 50
	start, err := tok.chatStart("sys", mode)
	if err != nil {
		t.Fatal(err)
	}
	ids, err := tok.RenderPrefix("sys", []prefixTurn{{role: prefixUser, content: "u"}, {role: prefixAssistant, content: "a"}}, mode)
	if err != nil || len(ids) < len(start) || !reflect.DeepEqual(ids[:len(start)], start) {
		t.Fatalf("prefix start: %v", err)
	}
	history := []dsv4chat.Message{{Role: "user", Text: "u"}, {Role: "assistant", Tokens: []int{701, 702}, Prefix: []int{tok.assistant, tok.thinking}}}
	got, err := tok.renderInteractiveHistory("sys", history, thinkLevelBase, 1000)
	if err != nil {
		t.Fatal(err)
	}
	old, _ := tok.chatStart("sys", thinkLevelBase)
	user, _ := tok.Encode("u")
	want := append(old, tok.user)
	want = append(want, user...)
	want = append(want, tok.assistant, tok.thinking, 701, 702, tok.eos)
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("rewrote historical IDs: %v want %v", got, want)
	}
	if history[1].Prefix[1] != tok.thinking || history[1].Tokens[0] != 701 {
		t.Fatal("history mutated")
	}
}

func TestV41ThinkingModeTransaction(t *testing.T) {
	tok := v41ThinkingTokenizer()
	var out bytes.Buffer
	c := interactiveCommands{mode: thinkLevelBase, v41: true, output: &out, context: 1000}
	action := c.modeAction(tok, "", thinkLevelBase+50, "50")
	changed, err := action.Prepare(nil, 8)
	if err == nil || changed || c.mode != thinkLevelBase || out.Len() != 0 {
		t.Fatal("failed no-room preparation published mode")
	}
	changed, err = action.Prepare(nil, 1000)
	if err != nil || !changed || c.mode != thinkLevelBase || out.Len() != 0 {
		t.Fatal("prepare must not publish")
	}
	if err := action.Commit(); err != nil || c.mode != thinkLevelBase+50 || out.String() != "Thinking mode: 50.\n" {
		t.Fatal("commit", err)
	}
	c.mode = ThinkHigh
	// Check complete retained history, not only the evaluated frontier: the
	// EOS appended after the answer is part of the prefix-change admission.
	history := []dsv4chat.Message{{Role: "user", Text: "u"}, {Role: "assistant", Tokens: []int{701}, Prefix: []int{tok.assistant, tok.thinking}}}
	transcript, err := tok.renderInteractiveHistory("", history, c.mode, 1000)
	if err != nil {
		t.Fatal(err)
	}
	oldStart, _ := tok.chatStart("", c.mode)
	newStart, _ := tok.chatStart("", ThinkMax)
	boundary := len(transcript) + len(newStart) - len(oldStart)
	growth := c.modeAction(tok, "", ThinkMax, "max")
	if _, err := growth.Prepare(history, boundary); err == nil {
		t.Fatal("admitted full transcript at context limit")
	}
	if c.mode != ThinkHigh {
		t.Fatal("failed history admission changed mode")
	}
	equivalent := c.modeAction(tok, "", thinkLevelBase+75, "75")
	if changed, err := equivalent.Prepare(nil, 1000); err != nil || changed {
		t.Fatal("identical prefix invalidated", err)
	}
	if err := equivalent.Commit(); err != nil || c.mode.name() != "75" {
		t.Fatal("equivalent mode not published")
	}
	c.changeMode = func(mode ThinkMode, label string) (dsv4chat.Action, error) {
		return c.modeAction(tok, "", mode, label), nil
	}
	for _, line := range []string{"/think 0", "/think 1", "/think 100", "/think-max", "/nothink", "/think"} {
		a, err := c.command(line)
		if err != nil {
			t.Fatal(line, err)
		}
		if _, err := a.Prepare(nil, 1000); err != nil {
			t.Fatal(err)
		}
		if err := a.Commit(); err != nil {
			t.Fatal(err)
		}
	}
	for _, line := range []string{"/think -1", "/think 101", "/think 1 2"} {
		if _, err := c.command(line); err == nil {
			t.Fatal("accepted", line)
		}
	}
}
