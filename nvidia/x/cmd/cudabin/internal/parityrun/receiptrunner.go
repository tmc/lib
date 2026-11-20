package parityrun

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"

	"github.com/tmc/lib/nvidia/x/host/receipt"
)

// VerifyOptions configures the [receipt.ParityRunner] verify uses.
type VerifyOptions struct {
	Options
	// EnvDirs are the directories holding environment-supplied files
	// (an author's original program, an author oracle). Files directly
	// inside them are found by digest.
	EnvDirs []string
	// CPUParallel bounds concurrent CPU oracle processes.
	CPUParallel int
}

// NewParityRunner returns the [receipt.ParityRunner] plain verify uses:
// it re-runs the candidate, every control and every oracle on the cases
// in parity.refutes, through the embedded driver.
func NewParityRunner(opts VerifyOptions) receipt.ParityRunner {
	return &receiptRunner{opts: opts}
}

type receiptRunner struct {
	opts VerifyOptions
}

var _ receipt.ParityRunner = (*receiptRunner)(nil)

func (rr *receiptRunner) RunParity(ctx context.Context, r *receipt.Receipt, b *receipt.Bundle) (*receipt.ParityRun, error) {
	env, err := IndexDirs(rr.opts.EnvDirs...)
	if err != nil {
		return nil, err
	}
	files := MultiFiles{bundleFiles{b}, env}
	plan, err := planFor(r, files)
	if err != nil {
		return nil, err
	}
	plan.CPUParallel = rr.opts.CPUParallel
	opts := rr.opts.Options
	opts.Files = files
	run, err := New(opts)
	if err != nil {
		return nil, err
	}
	defer run.Close()
	res, err := run.RunPlan(ctx, plan)
	if err != nil {
		return nil, err
	}
	pr := &receipt.ParityRun{
		Device:      receipt.ParityDevice{Name: res.DeviceName, DriverVersion: res.GPUDriver},
		Oracles:     make(map[string]map[string][]receipt.Tensor),
		Subjects:    make(map[string]map[string]map[int][]receipt.Tensor),
		Ports:       res.Ports,
		Driver:      res.Driver,
		EnvObserved: res.EnvObserved,
	}
	for id, byCase := range res.Oracles {
		pr.Oracles[id] = make(map[string][]receipt.Tensor)
		for c, ts := range byCase {
			pr.Oracles[id][c] = tensors(ts)
		}
	}
	for id, byCase := range res.Subjects {
		pr.Subjects[id] = make(map[string]map[int][]receipt.Tensor)
		for c, byCall := range byCase {
			pr.Subjects[id][c] = make(map[int][]receipt.Tensor)
			for call, ts := range byCall {
				pr.Subjects[id][c][call] = tensors(ts)
			}
		}
	}
	return pr, nil
}

// initJSON returns args as the driver's --init JSON list, or nil if absent.
func initJSON(args receipt.InitArgs) json.RawMessage {
	if args == nil {
		return nil
	}
	data, _ := json.Marshal(args) // a list of raw JSON values always marshals
	return data
}

func tensors(ts []Tensor) []receipt.Tensor {
	out := make([]receipt.Tensor, len(ts))
	for i, t := range ts {
		out[i] = receipt.Tensor{Name: t.Name, DType: receipt.DType(t.DType), Shape: t.Shape, Data: t.Data}
	}
	return out
}

// bundleFiles reads a receipt bundle as Files.
type bundleFiles struct{ b *receipt.Bundle }

func (f bundleFiles) Open(digest string) ([]byte, error) {
	data, err := f.b.Open(digest)
	var missing *receipt.MissingBlobError
	if errors.As(err, &missing) {
		return nil, fmt.Errorf("%w %s in the bundle", ErrNoFile, digest)
	}
	return data, err
}

// planFor builds the re-run plan for a receipt: every subject and oracle
// on every case in parity.refutes.
func planFor(r *receipt.Receipt, files Files) (Plan, error) {
	var p Plan
	switch {
	case r.Parity == nil:
		return p, errors.New("receipt has no parity section")
	case r.Inputs == nil:
		return p, errors.New("receipt has no inputs section")
	case len(r.Parity.Refutes) == 0:
		return p, errors.New("parity.refutes is empty: nothing to re-run")
	}
	byID := make(map[string]*receipt.Case)
	for i := range r.Inputs.Cases {
		byID[r.Inputs.Cases[i].ID] = &r.Inputs.Cases[i]
	}
	for _, id := range r.Parity.Refutes {
		ic, ok := byID[id]
		if !ok {
			return p, fmt.Errorf("refuted case %s is not in inputs", id)
		}
		c := Case{ID: ic.ID, Dims: ic.Dims}
		for _, v := range ic.Values {
			data, err := files.Open(v.SHA256)
			if err != nil {
				return p, fmt.Errorf("case %s input %s: %w", id, v.Name, err)
			}
			c.Inputs = append(c.Inputs, Tensor{Name: v.Name, DType: string(v.DType), Shape: v.Shape, SHA256: v.SHA256, Data: data})
		}
		p.Cases = append(p.Cases, c)
	}

	var outputs []Output
	for _, o := range r.Inputs.Outputs {
		outputs = append(outputs, Output{Name: o.Name, DType: string(o.DType)})
	}
	subject := func(id string, k *receipt.KernelArtifact) (Subject, error) {
		s := Subject{ID: id, SHA256: k.SHA256, Hint: k.SourceHint, Entry: k.Entry, Init: initJSON(k.Init), Env: k.Env, Outputs: outputs}
		switch {
		case k.Kind != "program" || k.Replay != "run":
			return s, fmt.Errorf("subject %s: kind %q replay %q, want a program with replay run", id, k.Kind, k.Replay)
		case k.Runtime == nil:
			return s, fmt.Errorf("subject %s: no runtime", id)
		case k.Process == nil || k.Process.Mode != "fresh_per_case":
			return s, fmt.Errorf("subject %s: process mode is not fresh_per_case", id)
		case k.Env == nil:
			return s, fmt.Errorf("subject %s: no env", id)
		}
		s.Runtime, s.Calls = Runtime(k.Runtime), k.Process.Calls
		if k.Original != nil {
			s.Original = k.Original.SHA256
		}
		if k.Port != nil {
			for _, e := range k.Port.Edits {
				s.Edits = append(s.Edits, Edit{Line: e.Line, Old: e.Old, New: e.New})
			}
		}
		return s, nil
	}
	cand, err := subject("candidate", &r.Candidate)
	if err != nil {
		return p, err
	}
	p.Subjects = append(p.Subjects, cand)
	for i := range r.Controls {
		s, err := subject(r.Controls[i].ID, &r.Controls[i].Subject)
		if err != nil {
			return p, err
		}
		p.Subjects = append(p.Subjects, s)
	}
	for _, o := range r.Oracles {
		pinned := o.Outputs[p.Cases[0].ID]
		if len(pinned) == 0 {
			return p, fmt.Errorf("oracle %s: no outputs recorded for %s", o.ID, p.Cases[0].ID)
		}
		var outs []Output
		for _, t := range pinned {
			outs = append(outs, Output{Name: t.Name, DType: string(t.DType)})
		}
		p.Oracles = append(p.Oracles, Oracle{ID: o.ID, SHA256: o.Program.SHA256, Hint: o.Program.Hint,
			Entry: o.Program.Entry, Init: initJSON(o.Program.Init), Device: o.Device, Runtime: cand.Runtime, Outputs: outs})
	}
	return p, nil
}
