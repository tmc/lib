package main

import (
	"bytes"
	"encoding/json"
	"strings"
	"testing"
)

func TestStartupLog(t *testing.T) {
	var buf bytes.Buffer
	l := &startupLog{w: &buf}
	l.mark("a")
	l.mark("b")
	lines := strings.Split(strings.TrimSpace(buf.String()), "\n")
	if len(lines) != 2 {
		t.Fatalf("got %d lines, want 2:\n%s", len(lines), buf.String())
	}
	var prev int64
	for i, want := range []string{"a", "b"} {
		var rec struct {
			Phase  string `json:"phase"`
			UnixNS int64  `json:"unix_ns"`
		}
		if err := json.Unmarshal([]byte(lines[i]), &rec); err != nil {
			t.Fatalf("line %d: %v", i, err)
		}
		if rec.Phase != want || rec.UnixNS < prev || rec.UnixNS == 0 {
			t.Errorf("line %d = %+v, want phase %q after %d", i, rec, want, prev)
		}
		prev = rec.UnixNS
	}
	var off *startupLog
	off.mark("ignored") // a nil log records nothing
}
