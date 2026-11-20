//go:build parity_stub

package parityrun

import (
	"context"
	"errors"
	"fmt"
)

// VerifyOptions configures the ParityRunner verify uses.
type VerifyOptions struct {
	Options
	// EnvDirs are the directories holding environment-supplied files
	// (an author's original program, an author oracle). Files directly
	// inside them are found by digest.
	EnvDirs []string
	// CPUParallel bounds concurrent CPU oracle processes.
	CPUParallel int
}

// NewParityRunner returns the ParityRunner plain verify uses: it re-runs
// the candidate, every control and every oracle on the cases in
// parity.refutes, through the embedded driver.
func NewParityRunner(opts VerifyOptions) ParityRunner {
	return &receiptRunner{opts: opts}
}

type receiptRunner struct {
	opts VerifyOptions
}

func (rr *receiptRunner) RunParity(ctx context.Context, r *Receipt, b *Bundle) (*ParityRun, error) {
	env, err := IndexDirs(rr.opts.EnvDirs...)
	if err != nil {
		return nil, err
	}
	files := MultiFiles{b, env}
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
	return &ParityRun{
		Device:   ParityDevice{Name: res.DeviceName, DriverVersion: res.GPUDriver},
		Oracles:  res.Oracles,
		Subjects: res.Subjects,
		Ports:    res.Ports,
		Driver:   res.Driver,
	}, nil
}

// planFor builds the re-run plan for a receipt: every subject and oracle
// on every case in parity.refutes.
func planFor(r *Receipt, files Files) (Plan, error) {
	var p Plan
	if r.Parity == nil {
		return p, errors.New("receipt has no parity section")
	}
	if r.Inputs == nil {
		return p, errors.New("receipt has no inputs section")
	}
	if len(r.Parity.Refutes) == 0 {
		return p, errors.New("parity.refutes is empty: nothing to re-run")
	}
	if r.Candidate == nil {
		return p, errors.New("receipt has no candidate")
	}
	byID := make(map[string]*InputCase)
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
			v.Data = data
			c.Inputs = append(c.Inputs, v)
		}
		p.Cases = append(p.Cases, c)
	}

	var outputs []Output
	for _, o := range r.Inputs.Outputs {
		outputs = append(outputs, Output{Name: o.Name, DType: o.DType})
	}
	subject := func(id string, k *KernelArtifact) (Subject, error) {
		s := Subject{ID: id, SHA256: k.SHA256, Hint: k.SourceHint, Entry: k.Entry, Init: k.Init, Env: k.Env, Outputs: outputs}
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
		s.Runtime, s.Calls = *k.Runtime, k.Process.Calls
		if k.Original != nil {
			s.Original = k.Original.SHA256
		}
		if k.Port != nil {
			s.Edits = k.Port.Edits
		}
		return s, nil
	}
	cand, err := subject("candidate", r.Candidate)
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
			outs = append(outs, Output{Name: t.Name, DType: t.DType})
		}
		p.Oracles = append(p.Oracles, Oracle{ID: o.ID, SHA256: o.Program.SHA256, Hint: o.Program.Hint,
			Entry: o.Program.Entry, Init: o.Program.Init, Device: o.Device, Runtime: cand.Runtime, Outputs: outs})
	}
	return p, nil
}
