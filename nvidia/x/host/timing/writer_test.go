package timing

import (
	"bytes"
	"errors"
	"strings"
	"testing"
)

func TestWriterErrors(t *testing.T) {
	tests := []struct {
		name  string
		write func(w *Writer) error
		want  string
	}{
		{"upper key", func(w *Writer) error { w.Config("Seed", "1"); return w.Err() }, `invalid configuration key "Seed"`},
		{"space key", func(w *Writer) error { w.Config("a b", "1"); return w.Err() }, "invalid configuration key"},
		{"colon key", func(w *Writer) error { w.Config("a:b", "1"); return w.Err() }, "invalid configuration key"},
		{"empty key", func(w *Writer) error { w.Config("", "1"); return w.Err() }, "invalid configuration key"},
		{"newline value", func(w *Writer) error { w.Config("a", "1\n2"); return w.Err() }, "invalid configuration value"},
		{"space unit", func(w *Writer) error { return w.Step(1, Value{1, "a b"}) }, `invalid unit "a b"`},
		{"empty unit", func(w *Writer) error { return w.Step(1, Value{1, ""}) }, "invalid unit"},
		{"no values", func(w *Writer) error { return w.Step(1) }, "no values"},
		{"space name", func(w *Writer) error { return w.Result("a b", 1, Value{1, "x"}) }, "invalid result name"},
		{"zero iterations", func(w *Writer) error { return w.Result("A", 0, Value{1, "x"}) }, "iteration count 0"},
		{"bad metadata", func(w *Writer) error { w.Unit("loss", "better"); return w.Err() }, `invalid metadata "better"`},
		{"sticky", func(w *Writer) error { w.Config("A", "1"); return w.Step(1, Value{1, "loss"}) }, "invalid configuration key"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var buf bytes.Buffer
			err := tt.write(NewWriter(&buf))
			if err == nil || !strings.Contains(err.Error(), tt.want) {
				t.Fatalf("err = %v, want %q", err, tt.want)
			}
			if buf.Len() != 0 {
				t.Errorf("wrote %q after an error", buf.String())
			}
		})
	}
}

func TestWriterLateUnit(t *testing.T) {
	w := NewWriter(new(bytes.Buffer))
	w.Step(1, Value{1, "loss"})
	w.Unit("loss", "better=lower")
	if err := w.Err(); err == nil || !strings.Contains(err.Error(), "after its first use") {
		t.Fatalf("Err = %v, want after its first use", err)
	}
}

type errWriter struct{}

func (errWriter) Write([]byte) (int, error) { return 0, errors.New("disk full") }

func TestWriterWriteError(t *testing.T) {
	w := NewWriter(errWriter{})
	if err := w.Step(1, Value{1, "loss"}); err == nil || !strings.Contains(err.Error(), "disk full") {
		t.Fatalf("Step = %v, want disk full", err)
	}
	if w.Err() == nil {
		t.Fatal("Err = nil after a failed write")
	}
}

// countWriter counts Write calls.
type countWriter struct {
	bytes.Buffer
	n int
}

func (c *countWriter) Write(p []byte) (int, error) {
	c.n++
	return c.Buffer.Write(p)
}

func TestWriterOneWritePerResult(t *testing.T) {
	var c countWriter
	w := NewWriter(&c)
	w.Config("seed", "1")
	w.Config("mode", "lora")
	w.Step(1, Value{1, "loss"}, Value{2, "sec/step"})
	w.Config("seed", "2")
	w.Step(2, Value{1, "loss"})
	w.Step(3, Value{1, "loss"})
	if c.n != 3 {
		t.Errorf("%d writes for 3 results", c.n)
	}
	if got := strings.Count(c.String(), "Unit loss"); got != 1 {
		t.Errorf("Unit loss written %d times, want 1", got)
	}
	if got := strings.Count(c.String(), "mode: lora"); got != 1 {
		t.Errorf("mode written %d times, want 1", got)
	}
}
