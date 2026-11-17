package mega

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
func liveRun(t *testing.T, m ReplayExecutor, w *LogWriter, seqs, promptLen, gen int) int {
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
	d := sampleDescriptor()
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
	w.WriteDescriptor(sampleDescriptor())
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

// TestReplayTruncatedTail checks that a log cut inside its last step, as a
// killed process leaves it, replays every step before the cut and reports
// the cut, wherever in the step's records it falls.
func TestReplayTruncatedTail(t *testing.T) {
	buf, _, steps := record(t)
	good := buf.Bytes()
	recs := readAll(t, bytes.NewReader(good))
	d, r := recs[len(recs)-2].Descriptor, recs[len(recs)-1].Result
	var tail bytes.Buffer // the last step's two records
	w, err := NewLogWriter(&tail, testPreamble)
	if err != nil {
		t.Fatal(err)
	}
	w.Flush()
	pre := tail.Len()
	w.WriteDescriptor(d)
	w.WriteResult(*r)
	w.Flush()
	last := tail.Len() - pre
	if !bytes.HasSuffix(good, tail.Bytes()[pre:]) {
		t.Fatal("the last step's records are not the log's tail")
	}
	full, err := Replay(context.Background(), NewLogReader(bytes.NewReader(good)), &fakeModel{}, nil)
	if err != nil {
		t.Fatal(err)
	}
	if full.Truncated || full.Steps != steps {
		t.Fatalf("whole log: truncated %v, %d steps; want false, %d", full.Truncated, full.Steps, steps)
	}
	for n := 1; n < last; n++ {
		rep, err := Replay(context.Background(), NewLogReader(bytes.NewReader(good[:len(good)-n])), &fakeModel{}, nil)
		if err != nil {
			t.Fatalf("cut %d bytes: %v", n, err)
		}
		if !rep.Truncated || rep.Steps != steps-1 || len(rep.Diverged()) != 0 {
			t.Fatalf("cut %d bytes: truncated %v, %d steps, %d diverged; want true, %d, 0",
				n, rep.Truncated, rep.Steps, len(rep.Diverged()), steps-1)
		}
	}
	// A cut at a record boundary is a whole log.
	rep, err := Replay(context.Background(), NewLogReader(bytes.NewReader(good[:len(good)-last])), &fakeModel{}, nil)
	if err != nil || rep.Truncated || rep.Steps != steps-1 {
		t.Fatalf("cut at the last step: %v, %+v", err, rep)
	}
}

// rotated writes steps to a log at path that rotates after every step and
// returns its files, oldest first.
func rotated(t *testing.T, path string, p Preamble, steps, keep int) []string {
	t.Helper()
	l, err := OpenLog(path, p, 1, keep)
	if err != nil {
		t.Fatal(err)
	}
	d := sampleDescriptor()
	for i := range steps {
		d.StepID = uint64(i + 1)
		if err := l.WriteStep(d, Result{StepID: d.StepID, Tokens: []int32{1, 2}}); err != nil {
			t.Fatal(err)
		}
	}
	if err := l.Close(); err != nil {
		t.Fatal(err)
	}
	files := []string{path}
	for i := 1; ; i++ {
		name := fmt.Sprintf("%s.%d", path, i)
		if _, err := os.Stat(name); err != nil {
			break
		}
		files = append([]string{name}, files...)
	}
	return files
}

func concat(t *testing.T, files ...string) []byte {
	t.Helper()
	var b []byte
	for _, f := range files {
		data, err := os.ReadFile(f)
		if err != nil {
			t.Fatal(err)
		}
		b = append(b, data...)
	}
	return b
}

// TestLogClearsStaleRotations checks that a log opened on the path of an
// earlier, rotated log removes the earlier run's files.
func TestLogClearsStaleRotations(t *testing.T) {
	path := filepath.Join(t.TempDir(), "steps.log")
	if files := rotated(t, path, testPreamble, 3, 4); len(files) != 4 {
		t.Fatalf("first run left %d files, want 4", len(files))
	}
	other := testPreamble
	other.ModelHash, other.StartUnixNano = "sha256:other", 2
	if files := rotated(t, path, other, 0, 4); len(files) != 1 {
		t.Fatalf("second run sees %d files, want 1: %v", len(files), files)
	}
}

// TestReplayRotatedSegments checks that a replay of rotated files accepts
// the segments of one run in order and refuses any other sequence.
func TestReplayRotatedSegments(t *testing.T) {
	dir := t.TempDir()
	a := rotated(t, filepath.Join(dir, "a.log"), testPreamble, 3, 4)
	other := testPreamble
	other.StartUnixNano = 2
	b := rotated(t, filepath.Join(dir, "b.log"), other, 3, 4)
	model := testPreamble
	model.ModelHash = "sha256:other"
	c := rotated(t, filepath.Join(dir, "c.log"), model, 3, 4)
	settings := testPreamble
	settings.Settings = json.RawMessage(`{"eager":true}`)
	e := rotated(t, filepath.Join(dir, "e.log"), settings, 3, 4)
	replay := func(files ...string) (*ReplayReport, error) {
		return Replay(context.Background(), NewLogReader(bytes.NewReader(concat(t, files...))), ReplayExecutorFunc(func(context.Context, *Descriptor) ([]int32, error) {
			return []int32{1, 2}, nil
		}), nil)
	}
	if rep, err := replay(a...); err != nil || rep.Steps != 3 {
		t.Fatalf("replay of one run's segments: %v, %+v", err, rep)
	}
	tests := []struct {
		name  string
		files []string
	}{
		{"another run", []string{a[0], a[1], b[2]}},
		{"another model", []string{a[0], a[1], c[2]}},
		{"other settings", []string{a[0], a[1], e[2]}},
		{"skipped segment", []string{a[0], a[2]}},
		{"out of order", []string{a[1], a[0]}},
		{"repeated", []string{a[0], a[0]}},
	}
	for _, tt := range tests {
		if _, err := replay(tt.files...); err == nil {
			t.Errorf("%s: Replay accepted it", tt.name)
		}
	}
}

// TestLogFlushesSteps checks that each step is on disk once WriteStep
// returns, before Close.
func TestLogFlushesSteps(t *testing.T) {
	path := filepath.Join(t.TempDir(), "steps.log")
	l, err := OpenLog(path, testPreamble, 1<<20, 0)
	if err != nil {
		t.Fatal(err)
	}
	defer l.Close()
	d := sampleDescriptor()
	for i := range 3 {
		d.StepID = uint64(i + 1)
		if err := l.WriteStep(d, Result{StepID: d.StepID, Tokens: []int32{1, 2}}); err != nil {
			t.Fatal(err)
		}
		rep, err := Replay(context.Background(), NewLogReader(bytes.NewReader(concat(t, path))), ReplayExecutorFunc(func(context.Context, *Descriptor) ([]int32, error) {
			return []int32{1, 2}, nil
		}), nil)
		if err != nil {
			t.Fatal(err)
		}
		if rep.Steps != i+1 || rep.Truncated {
			t.Fatalf("after step %d the file holds %d steps (truncated %v)", i+1, rep.Steps, rep.Truncated)
		}
	}
}

// TestReplayCancel checks that Replay stops when its context is done.
func TestReplayCancel(t *testing.T) {
	buf, _, _ := record(t)
	ctx, cancel := context.WithCancel(context.Background())
	n := 0
	_, err := Replay(ctx, NewLogReader(buf), ReplayExecutorFunc(func(context.Context, *Descriptor) ([]int32, error) {
		if n++; n == 2 {
			cancel()
		}
		return nil, errors.New("not run")
	}), nil)
	if !errors.Is(err, context.Canceled) || n != 2 {
		t.Fatalf("Replay = %v after %d steps, want context.Canceled after 2", err, n)
	}
}
