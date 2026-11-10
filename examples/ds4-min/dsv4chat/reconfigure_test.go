package dsv4chat

import (
	"bytes"
	"context"
	"errors"
	"reflect"
	"strings"
	"testing"
)

func TestCommandReconfigureTransaction(t *testing.T) {
	for _, tt := range []struct {
		name            string
		changed, fail   bool
		resets, commits int
	}{
		{"changed", true, false, 1, 1}, {"same", false, false, 0, 1}, {"refused", false, true, 0, 0},
	} {
		t.Run(tt.name, func(t *testing.T) {
			b := new(backend)
			cfg := fixture(b)
			commits := 0
			cfg.Command = func(line string) (Action, error) {
				if line != "/mode" {
					return Action{}, nil
				}
				return Action{Handled: true, Prepare: func(history []Message, capacity int) (bool, error) {
					if len(history) != 2 || history[1].Tokens[0] != 7 || capacity != 100 {
						t.Fatalf("prepare history/capacity: %v %d", history, capacity)
					}
					history[1].Tokens[0] = 8 // The runner must hand out a detached view.
					if tt.fail {
						return false, errors.New("no room")
					}
					return tt.changed, nil
				}, Commit: func() error {
					if b.state.resets != tt.resets {
						t.Fatalf("commit before invalidation: resets=%d", b.state.resets)
					}
					commits++
					return nil
				}}, nil
			}
			var out bytes.Buffer
			if err := Run(context.Background(), strings.NewReader("one\n/mode\ntwo\n/quit\n"), &out, cfg); err != nil {
				t.Fatal(err)
			}
			if b.state.resets != tt.resets || commits != tt.commits {
				t.Fatalf("resets=%d commits=%d", b.state.resets, commits)
			}
			want := []int{1, 2, 3, 7, 99, 2, 3, 7}
			if tt.changed {
				want = []int{1, 2, 3, 7, 1, 2, 3, 7, 99, 2, 3, 7}
			}
			if !reflect.DeepEqual(b.evaluated, want) {
				t.Fatalf("history/replay: got %v want %v", b.evaluated, want)
			}
		})
	}
}
