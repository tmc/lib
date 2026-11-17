package mega

import (
	"bytes"
	"cmp"
	"context"
	"errors"
	"fmt"
	"io"
	"slices"
)

// An Executor runs one step from its descriptor and returns the next token
// of each output row, in order.
type ReplayExecutor interface {
	Execute(ctx context.Context, d *Descriptor) ([]int32, error)
}

// ExecutorFunc adapts a function to Executor.
type ReplayExecutorFunc func(ctx context.Context, d *Descriptor) ([]int32, error)

// Execute calls f.
func (f ReplayExecutorFunc) Execute(ctx context.Context, d *Descriptor) ([]int32, error) {
	return f(ctx, d)
}

// A SeqReport is how the replay of one sequence compared with the log.
type SeqReport struct {
	Seq uint32
	// Tokens is the number of output tokens compared.
	Tokens int
	// Diverged reports whether any compared token differed or a step
	// failed in only one of the run and the replay.
	Diverged bool
	// FirstStep and FirstToken locate the first difference: the step id
	// and the index of the token among the sequence's compared tokens.
	FirstStep  uint64
	FirstToken int
	// Partial reports that the log does not hold the sequence's first row
	// (position 0), so its replay started from a cache it never filled.
	Partial bool
}

// A Report summarizes a replay.
type ReplayReport struct {
	Preamble Preamble
	// Steps is the number of steps replayed.
	Steps int
	// Tokens is the number of output tokens compared, the denominator of
	// the comparison.
	Tokens int
	// Seqs reports each sequence seen, ordered by Seq.
	Seqs []SeqReport
	// Truncated reports that the log ended inside a step's records, as
	// the log of a process that died does. The cut step is not replayed.
	Truncated bool
}

// Diverged returns the sequences that diverged.
func (r *ReplayReport) Diverged() []SeqReport {
	var out []SeqReport
	for _, s := range r.Seqs {
		if s.Diverged {
			out = append(out, s)
		}
	}
	return out
}

// Replay runs every step of the log in r through x, in order, and compares
// what x returns with the recorded results. The log must start with a
// preamble, and every descriptor must be followed by its result.
// When check is not nil, Replay calls it with the preamble before the
// first step, and stops if it returns an error.
//
// The log may be the files of a rotated [Log] read in order, oldest
// first. Each later preamble must continue the first: the same model
// hash, settings and start time, and the next segment. A log that ends
// inside a record is replayed up to the cut and reported as
// [Report.Truncated].
//
// The replay is teacher-forced: every step runs on its logged rows, not
// on the tokens the replay produced. A changed row that outputs no token
// shows up at the sequence's next output.
func Replay(ctx context.Context, r *LogReader, x ReplayExecutor, check func(Preamble) error) (*ReplayReport, error) {
	rec, err := r.Next()
	if err != nil {
		if err == io.EOF {
			return nil, errors.New("stepdesc: replay: empty log")
		}
		return nil, fmt.Errorf("stepdesc: replay: %w", err)
	}
	if rec.Preamble == nil {
		return nil, errors.New("stepdesc: replay: log does not start with a preamble")
	}
	rep := &ReplayReport{Preamble: *rec.Preamble}
	last := rep.Preamble
	if check != nil {
		if err := check(rep.Preamble); err != nil {
			return nil, fmt.Errorf("stepdesc: replay: %w", err)
		}
	}
	seqs := map[uint32]*SeqReport{}
	seq := func(id uint32) *SeqReport {
		s := seqs[id]
		if s == nil {
			s = &SeqReport{Seq: id}
			seqs[id] = s
		}
		return s
	}
	diverge := func(s *SeqReport, step uint64) {
		if !s.Diverged {
			s.Diverged, s.FirstStep, s.FirstToken = true, step, s.Tokens
		}
	}
	cut := func(err error) bool { return err == io.EOF || errors.Is(err, io.ErrUnexpectedEOF) }
	for {
		if err := ctx.Err(); err != nil {
			return nil, fmt.Errorf("stepdesc: replay: %w", err)
		}
		rec, err := r.Next()
		if err == io.EOF {
			break
		}
		if cut(err) {
			rep.Truncated = true
			break
		}
		if err != nil {
			return nil, fmt.Errorf("stepdesc: replay: %w", err)
		}
		if p := rec.Preamble; p != nil {
			// A rotated log's next file; the steps continue.
			if p.ModelHash != last.ModelHash || !bytes.Equal(p.Settings, last.Settings) ||
				p.StartUnixNano != last.StartUnixNano || p.Segment != last.Segment+1 {
				return nil, fmt.Errorf("stepdesc: replay: segment %d of the run started at %d does not follow segment %d of the run started at %d",
					p.Segment, p.StartUnixNano, last.Segment, last.StartUnixNano)
			}
			last = *p
			continue
		}
		d := rec.Descriptor
		if d == nil {
			return nil, errors.New("stepdesc: replay: result without a descriptor")
		}
		rec, err = r.Next()
		if cut(err) {
			rep.Truncated = true
			break
		}
		if err != nil {
			return nil, fmt.Errorf("stepdesc: replay: step %d result: %w", d.StepID, err)
		}
		want := rec.Result
		if want == nil || want.StepID != d.StepID {
			return nil, fmt.Errorf("stepdesc: replay: step %d has no result", d.StepID)
		}
		for _, row := range d.Rows {
			if s := seqs[row.Seq]; s == nil {
				seq(row.Seq).Partial = row.Pos != 0
			}
		}
		got, err := x.Execute(ctx, d)
		rep.Steps++
		failed := err != nil
		if failed != want.Failed || !failed && len(got) != len(d.Outputs) || !want.Failed && len(want.Tokens) != len(d.Outputs) {
			for _, row := range d.Rows {
				diverge(seq(row.Seq), d.StepID)
			}
			continue
		}
		for i, o := range d.Outputs {
			if failed {
				break
			}
			s := seq(d.Rows[o].Seq)
			if got[i] != want.Tokens[i] {
				diverge(s, d.StepID)
			}
			s.Tokens++
			rep.Tokens++
		}
	}
	for _, s := range seqs {
		rep.Seqs = append(rep.Seqs, *s)
	}
	slices.SortFunc(rep.Seqs, func(a, b SeqReport) int { return cmp.Compare(a.Seq, b.Seq) })
	return rep, nil
}
