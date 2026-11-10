package main

import (
	"bytes"
	"fmt"
	"testing"
)

func TestThinkingEffectiveContext(t *testing.T) {
	for _, context := range []int{-1, 0, 1, maxThinkContext - 1, maxThinkContext, maxThinkContext + 1} {
		for _, v41 := range []bool{false, true} {
			t.Run(fmt.Sprintf("v41=%t/context=%d", v41, context), func(t *testing.T) {
				want := ThinkMax
				if !v41 && context < maxThinkContext {
					want = ThinkHigh
				}
				if got := ThinkMax.effective(v41, context); got != want {
					t.Fatalf("maximum mode context semantics: got %v want %v", got, want)
				}
				for _, mode := range []ThinkMode{ThinkHigh, ThinkNone, thinkLevelBase + 50} {
					if mode.effective(v41, context) != mode {
						t.Fatal("non-maximum mode changed")
					}
				}
			})
		}
	}
}

func TestThinkingModeActionContext(t *testing.T) {
	for _, capacity := range []int{-1, 0, 1, 1000} {
		t.Run(fmt.Sprintf("capacity=%d", capacity), func(t *testing.T) {
			tok := v41ThinkingTokenizer()
			var out bytes.Buffer
			c := interactiveCommands{mode: thinkLevelBase, v41: true, output: &out}
			a := c.modeAction(tok, "", thinkLevelBase+50, "50")
			changed, err := a.Prepare(nil, capacity)
			want := capacity <= 0 || capacity == 1000
			if (err == nil) != want || changed != want {
				t.Fatalf("prefix context admission: changed=%t err=%v want=%t", changed, err, want)
			}
			if c.mode != thinkLevelBase || out.Len() != 0 {
				t.Fatal("prepare published state")
			}
			if want {
				if err := a.Commit(); err != nil {
					t.Fatal(err)
				}
				if c.mode != thinkLevelBase+50 {
					t.Fatal("commit did not publish mode")
				}
			}
		})
	}
}
