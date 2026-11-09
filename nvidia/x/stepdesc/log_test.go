package stepdesc

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"reflect"
	"testing"
)

// fakeModel is a host stand-in for a model executor: each sequence's next
// token is a hash of every row it has run, so a changed input changes that
// sequence's tokens from then on and no other sequence's.
type fakeModel struct {
	state map[uint32]uint64
	calls []*Descriptor
}

func (m *fakeModel) Execute(_ context.Context, d *Descriptor) ([]int32, error) {
	if m.state == nil {
		m.state = map[uint32]uint64{}
	}
	if d.Abort != 0 {
		return nil, fmt.Errorf("aborted with cause %d", d.Abort)
	}
	m.calls = append(m.calls, clone(d))
	next := make([]uint64, len(d.Rows))
	for i, r := range d.Rows {
		h := m.state[r.Seq]
		if r.Pos == 0 {
			h = 14695981039346656037
		}
		for _, v := range [...]uint64{uint64(uint32(r.Token)), uint64(r.Pos), uint64(r.Slot)} {
			h = (h ^ v) * 1099511628211
		}
		m.state[r.Seq] = h
		next[i] = h
	}
	out := make([]int32, len(d.Outputs))
	for i, o := range d.Outputs {
		out[i] = int32(next[o] % 32000)
	}
	return out, nil
}

func clone(d *Descriptor) *Descriptor {
	c := *d
	c.Rows = append([]Row(nil), d.Rows...)
	c.Outputs = append([]uint32(nil), d.Outputs...)
	return &c
}

// liveRun plans steps for seqs prompts of promptLen tokens, each decoding
// gen tokens, runs them on m and logs them to w. The first step prefills
// every prompt; later steps decode every sequence, feeding back the
// tokens m returned. It returns the number of steps.
func liveRun(t *testing.T, m Executor, w *LogWriter, seqs, promptLen, gen int) int {
	t.Helper()
	ctx := context.Background()
	d := &Descriptor{Header: Header{Epoch: 1, StepID: 1}}
	for s := range seqs {
		for p := range promptLen {
			d.Rows = append(d.Rows, Row{Token: int32(100*s + p), Pos: int32(p), Slot: int32(s), Seq: uint32(s + 1)})
		}
		d.Outputs = append(d.Outputs, uint32(len(d.Rows)-1))
	}
	d.SetActive(0, uint32(len(d.Rows)))
	steps := 0
	for range gen {
		toks, err := m.Execute(ctx, d)
		if err != nil {
			t.Fatal(err)
		}
		if err := w.WriteDescriptor(d); err != nil {
			t.Fatal(err)
		}
		if err := w.WriteResult(Result{StepID: d.StepID, Tokens: toks}); err != nil {
			t.Fatal(err)
		}
		steps++
		next := &Descriptor{Header: Header{Epoch: 1, StepID: d.StepID + 1}}
		for i, o := range d.Outputs {
			r := d.Rows[o]
			next.Rows = append(next.Rows, Row{Token: toks[i], Pos: r.Pos + 1, Slot: r.Slot, Seq: r.Seq})
			next.Outputs = append(next.Outputs, uint32(i))
		}
		next.SetActive(0, uint32(len(next.Rows)))
		d = next
	}
	if err := w.Flush(); err != nil {
		t.Fatal(err)
	}
	return steps
}

var testPreamble = Preamble{ModelHash: "sha256:abc", Settings: json.RawMessage(`{"eager":false}`), StartUnixNano: 1}

func record(t *testing.T) (*bytes.Buffer, *fakeModel, int) {
	t.Helper()
	var buf bytes.Buffer
	w, err := NewLogWriter(&buf, testPreamble)
	if err != nil {
		t.Fatal(err)
	}
	live := &fakeModel{}
	steps := liveRun(t, live, w, 4, 5, 12)
	return &buf, live, steps
}

func readAll(t *testing.T, r io.Reader) []Record {
	t.Helper()
	lr := NewLogReader(r)
	var recs []Record
	for {
		rec, err := lr.Next()
		if err == io.EOF {
			return recs
		}
		if err != nil {
			t.Fatal(err)
		}
		recs = append(recs, rec)
	}
}

func TestLogRoundTrip(t *testing.T) {
	buf, live, steps := record(t)
	recs := readAll(t, bytes.NewReader(buf.Bytes()))
	if len(recs) != 1+2*steps {
		t.Fatalf("read %d records, want %d", len(recs), 1+2*steps)
	}
	if !reflect.DeepEqual(*recs[0].Preamble, testPreamble) {
		t.Errorf("preamble = %+v, want %+v", *recs[0].Preamble, testPreamble)
	}
	for i := range steps {
		if d := recs[1+2*i].Descriptor; !reflect.DeepEqual(d, live.calls[i]) {
			t.Fatalf("descriptor %d = %+v, want %+v", i, d, live.calls[i])
		}
		if r := recs[2+2*i].Result; r == nil || r.StepID != live.calls[i].StepID {
			t.Fatalf("record %d is not step %d's result", 2+2*i, live.calls[i].StepID)
		}
	}
}

// TestReplayCalls is the host replay gate: replaying a recorded log on a
// fresh executor makes the recorded sequence of executor calls and
// reproduces every recorded token.
func TestReplayCalls(t *testing.T) {
	buf, live, steps := record(t)
	replayed := &fakeModel{}
	rep, err := Replay(context.Background(), NewLogReader(buf), replayed, func(p Preamble) error {
		if p.ModelHash != testPreamble.ModelHash {
			return errors.New("model mismatch")
		}
		return nil
	})
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(replayed.calls, live.calls) {
		t.Fatalf("replay made %d calls differing from the %d recorded", len(replayed.calls), len(live.calls))
	}
	// Denominator: 4 sequences, each with 1 prefill token and 11 decode
	// tokens over 12 steps.
	if rep.Steps != steps || rep.Tokens != 4*12 || len(rep.Seqs) != 4 {
		t.Fatalf("replayed %d steps, %d tokens, %d sequences; want %d, 48, 4", rep.Steps, rep.Tokens, len(rep.Seqs), steps)
	}
	if d := rep.Diverged(); len(d) != 0 {
		t.Fatalf("unchanged log diverged: %+v", d)
	}
	for _, s := range rep.Seqs {
		if s.Partial || s.Tokens != 12 {
			t.Errorf("sequence %+v: want 12 tokens from position 0", s)
		}
	}
}

// mutateLog rewrites a log, applying f to every descriptor.
func mutateLog(t *testing.T, log []byte, f func(*Descriptor)) []byte {
	t.Helper()
	var out bytes.Buffer
	recs := readAll(t, bytes.NewReader(log))
	w, err := NewLogWriter(&out, *recs[0].Preamble)
	if err != nil {
		t.Fatal(err)
	}
	for _, rec := range recs[1:] {
		switch {
		case rec.Descriptor != nil:
			f(rec.Descriptor)
			err = w.WriteDescriptor(rec.Descriptor)
		case rec.Result != nil:
			err = w.WriteResult(*rec.Result)
		}
		if err != nil {
			t.Fatal(err)
		}
	}
	if err := w.Flush(); err != nil {
		t.Fatal(err)
	}
	return out.Bytes()
}

// TestReplayTokenMutant is the replay control: one changed token id in the
// log makes that sequence, and only it, diverge from that step on.
func TestReplayTokenMutant(t *testing.T) {
	buf, _, _ := record(t)
	const step, seq = 6, 3
	mutated := mutateLog(t, buf.Bytes(), func(d *Descriptor) {
		if d.StepID != step {
			return
		}
		for i := range d.Rows {
			if d.Rows[i].Seq == seq {
				d.Rows[i].Token++
			}
		}
	})
	rep, err := Replay(context.Background(), NewLogReader(bytes.NewReader(mutated)), &fakeModel{}, nil)
	if err != nil {
		t.Fatal(err)
	}
	div := rep.Diverged()
	if len(div) != 1 || div[0].Seq != seq || div[0].FirstStep != step {
		t.Fatalf("diverged = %+v, want only sequence %d from step %d", div, seq, step)
	}
	// The fake's tokens hash the whole history, so every token from the
	// mutated step on differs. Count them against the recorded log.
	differ := 0
	got := &fakeModel{}
	recs := readAll(t, bytes.NewReader(mutated))
	for i := 1; i < len(recs); i += 2 {
		d, want := recs[i].Descriptor, recs[i+1].Result
		toks, err := got.Execute(context.Background(), d)
		if err != nil {
			t.Fatal(err)
		}
		for j := range toks {
			if toks[j] != want.Tokens[j] {
				differ++
			}
		}
	}
	if want := 12 - (step - 1); differ != want {
		t.Errorf("%d tokens differ, want %d (steps %d through 12)", differ, want, step)
	}
}

func TestReplayFailedStep(t *testing.T) {
	buf, _, _ := record(t)
	mutated := mutateLog(t, buf.Bytes(), func(d *Descriptor) {
		if d.StepID == 4 {
			d.Abort = 1
		}
	})
	rep, err := Replay(context.Background(), NewLogReader(bytes.NewReader(mutated)), &fakeModel{}, nil)
	if err != nil {
		t.Fatal(err)
	}
	div := rep.Diverged()
	if len(div) != 4 {
		t.Fatalf("a step failing only in replay diverged %d sequences, want all 4", len(div))
	}
	for _, s := range div {
		if s.FirstStep != 4 {
			t.Errorf("sequence %d diverged first at step %d, want the failed step 4", s.Seq, s.FirstStep)
		}
	}
}

func TestReplayRefuses(t *testing.T) {
	buf, _, _ := record(t)
	good := buf.Bytes()
	recs := readAll(t, bytes.NewReader(good))
	var noResult bytes.Buffer
	w, _ := NewLogWriter(&noResult, testPreamble)
	w.WriteDescriptor(recs[1].Descriptor)
	w.WriteDescriptor(recs[3].Descriptor)
	w.Flush()
	tests := []struct {
		name  string
		log   []byte
		check func(Preamble) error
	}{
		{"empty", nil, nil},
		{"no preamble", good[len(good)-100:], nil},
		{"truncated", good[:len(good)-1], nil},
		{"missing result", noResult.Bytes(), nil},
		{"preamble check", good, func(Preamble) error { return errors.New("other model") }},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if _, err := Replay(context.Background(), NewLogReader(bytes.NewReader(tt.log)), &fakeModel{}, tt.check); err == nil {
				t.Error("Replay accepted it")
			}
		})
	}
}

func TestLogRefusesCorruption(t *testing.T) {
	buf, _, _ := record(t)
	good := buf.Bytes()
	for i := range good {
		bad := bytes.Clone(good)
		bad[i] ^= 0x10
		lr := NewLogReader(bytes.NewReader(bad))
		var err error
		for err == nil {
			_, err = lr.Next()
		}
		if err == io.EOF {
			t.Fatalf("flipping a bit of byte %d went undetected", i)
		}
	}
}

func TestLogRotation(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "steps.log")
	const keep = 2
	l, err := OpenLog(path, testPreamble, 4096, keep)
	if err != nil {
		t.Fatal(err)
	}
	d := sample()
	for i := range 100 {
		d.StepID = uint64(i + 1)
		if err := l.WriteStep(d, Result{StepID: d.StepID, Tokens: []int32{1, 2}}); err != nil {
			t.Fatal(err)
		}
	}
	if err := l.Close(); err != nil {
		t.Fatal(err)
	}
	files, err := filepath.Glob(path + "*")
	if err != nil {
		t.Fatal(err)
	}
	if len(files) != keep+1 {
		t.Fatalf("%d log files, want %d: %v", len(files), keep+1, files)
	}
	last := uint64(0)
	for i := keep; i >= 0; i-- {
		name := path
		if i > 0 {
			name = fmt.Sprintf("%s.%d", path, i)
		}
		fi, err := os.Stat(name)
		if err != nil {
			t.Fatal(err)
		}
		if fi.Size() > 4096+int64(2*d.Size()) {
			t.Errorf("%s is %d bytes, over the limit by more than one step", name, fi.Size())
		}
		f, err := os.Open(name)
		if err != nil {
			t.Fatal(err)
		}
		recs := readAll(t, f)
		f.Close()
		if recs[0].Preamble == nil || recs[0].Preamble.ModelHash != testPreamble.ModelHash {
			t.Fatalf("%s does not start with the preamble", name)
		}
		for _, rec := range recs[1:] {
			if rec.Descriptor != nil {
				if last != 0 && rec.Descriptor.StepID != last+1 {
					t.Fatalf("%s: step %d follows %d", name, rec.Descriptor.StepID, last)
				}
				last = rec.Descriptor.StepID
			}
		}
	}
	if last != 100 {
		t.Errorf("last step %d, want 100", last)
	}
}

func FuzzLogReader(f *testing.F) {
	var buf bytes.Buffer
	w, _ := NewLogWriter(&buf, testPreamble)
	w.WriteDescriptor(sample())
	w.WriteResult(Result{StepID: 41, Tokens: []int32{3, 4}})
	w.Flush()
	f.Add(buf.Bytes())
	f.Fuzz(func(t *testing.T, b []byte) {
		lr := NewLogReader(bytes.NewReader(b))
		for range 1000 {
			if _, err := lr.Next(); err != nil {
				return
			}
		}
	})
}

// TestReplayPartial checks that a log missing a sequence's first rows, as
// a rotated log's later file does, marks the sequence partial.
func TestReplayPartial(t *testing.T) {
	buf, _, _ := record(t)
	recs := readAll(t, bytes.NewReader(buf.Bytes()))
	var tail bytes.Buffer
	w, err := NewLogWriter(&tail, testPreamble)
	if err != nil {
		t.Fatal(err)
	}
	for _, rec := range recs[3:] {
		if rec.Descriptor != nil {
			w.WriteDescriptor(rec.Descriptor)
		} else {
			w.WriteResult(*rec.Result)
		}
	}
	w.Flush()
	rep, err := Replay(context.Background(), NewLogReader(&tail), &fakeModel{}, nil)
	if err != nil {
		t.Fatal(err)
	}
	for _, s := range rep.Seqs {
		if !s.Partial {
			t.Errorf("sequence %d not marked partial", s.Seq)
		}
	}
}
