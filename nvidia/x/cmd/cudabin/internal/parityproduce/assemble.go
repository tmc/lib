package parityproduce

import (
	"encoding/json"
	"fmt"
	"maps"
	"os"
	"path/filepath"
	"sort"

	"github.com/tmc/lib/nvidia/x/cmd/cudabin/internal/paritydriver"
	"github.com/tmc/lib/nvidia/x/cmd/cudabin/internal/parityrun"
	"github.com/tmc/lib/nvidia/x/host/receipt"
)

// evidence loads the cached evidence for every selected (job, case) from
// Out/evidence. It is an error if any is missing or if runs
// disagree on the runtime or device.
func (p *Producer) evidence() (*evidenceSet, error) {
	es := &evidenceSet{runs: make(map[string]map[string]*Evidence)}
	var driver string
	for _, j := range p.jobs {
		es.runs[j.id()] = make(map[string]*Evidence)
		for _, c := range p.cases {
			if !p.wantCase(c.ID) {
				continue
			}
			if driver == "" {
				driver = p.driverDigest()
			}
			key := p.key(j, c, driver)
			data, err := os.ReadFile(p.evidencePath(key))
			if err != nil {
				return nil, fmt.Errorf("%s %s on %s: no evidence (run the producer first): %w", j.kind, j.id(), c.ID, err)
			}
			var ev Evidence
			if err := json.Unmarshal(data, &ev); err != nil {
				return nil, fmt.Errorf("evidence %s: %w", key, err)
			}
			es.runs[j.id()][c.ID] = &ev
			if err := es.note(&ev, j.gpu); err != nil {
				return nil, err
			}
		}
	}
	es.driver = driver
	return es, nil
}

type evidenceSet struct {
	runs    map[string]map[string]*Evidence // job id -> case id -> evidence
	runtime parityrun.Runtime
	device  string
	gpuDrv  string
	driver  string
}

func (es *evidenceSet) note(ev *Evidence, gpu bool) error {
	rt := ev.Info.Runtime()
	if es.runtime == nil {
		es.runtime = rt
	} else if !maps.Equal(es.runtime, rt) {
		return fmt.Errorf("%s %s on %s ran under runtime %v, others under %v", ev.Kind, ev.ID, ev.Case, rt, es.runtime)
	}
	if !gpu {
		return nil
	}
	if es.device == "" {
		es.device, es.gpuDrv = ev.Info.DeviceName, ev.Info.GPUDriver
	} else if es.device != ev.Info.DeviceName || es.gpuDrv != ev.Info.GPUDriver {
		return fmt.Errorf("%s %s on %s ran on %q (driver %s), others on %q (driver %s)",
			ev.Kind, ev.ID, ev.Case, ev.Info.DeviceName, ev.Info.GPUDriver, es.device, es.gpuDrv)
	}
	return nil
}

func (p *Producer) driverDigest() string {
	return paritydriver.Digest()
}

type record struct {
	Name   string  `json:"name"`
	DType  string  `json:"dtype"`
	Shape  []int64 `json:"shape"`
	SHA256 string  `json:"sha256"`
}

func records(ts []parityrun.Tensor) []record {
	out := make([]record, len(ts))
	for i, t := range ts {
		out[i] = record{t.Name, t.DType, t.Shape, t.SHA256}
	}
	return out
}

// Skeleton builds the receipt sections the producer owns: subjects,
// inputs, oracles with pinned outputs, and the parity section's device
// and output digests. Metrics, verdicts and refutes are computed by the
// receipt package and are not part of the skeleton.
func (p *Producer) Skeleton() (map[string]any, error) {
	es, err := p.evidence()
	if err != nil {
		return nil, err
	}
	rt := es.runtime
	subj := func(j *job, s *SubjectSpec) map[string]any {
		m := map[string]any{
			"kind": "program", "sha256": j.subject.SHA256, "source_hint": s.SourceHint,
			"runtime":       rt,
			"driver_sha256": es.driver, "entry": s.Entry, "init": s.Init, "env": s.Env,
			"process": map[string]any{"mode": "fresh_per_case", "calls": s.Calls, "recorded_call": s.RecordedCall},
			"replay":  "run",
		}
		if s.Port != nil {
			m["original"] = map[string]string{"sha256": j.subject.Original, "source": "environment"}
			m["port"] = s.Port
		}
		if obs := envObserved(es.runs[j.id()]); obs != nil {
			m["env_observed"] = obs
		}
		return m
	}
	jobs := make(map[string]*job)
	for _, j := range p.jobs {
		jobs[j.id()] = j
	}
	r := map[string]any{}
	for k, v := range p.spec.Receipt {
		r[k] = v
	}
	r["candidate"] = subj(jobs["candidate"], &p.spec.Candidate)
	var controls []any
	for i := range p.spec.Controls {
		c := &p.spec.Controls[i]
		controls = append(controls, map[string]any{"id": c.ID, "must_pass": c.MustPass, "subject": subj(jobs[c.ID], &c.Subject)})
	}
	r["controls"] = controls

	var cases []any
	for i, c := range p.cases {
		if !p.wantCase(c.ID) {
			continue
		}
		cs := p.spec.Cases[i]
		m := map[string]any{"id": c.ID, "role": cs.Role, "dims": c.Dims, "values": records(c.Inputs)}
		if cs.DerivedFrom != "" {
			m["derived_from"] = cs.DerivedFrom
		}
		for k, v := range map[string]json.RawMessage{"transform": cs.Transform, "invariants": cs.Invariants, "provenance": cs.Provenance} {
			if v != nil {
				m[k] = v
			}
		}
		cases = append(cases, m)
	}
	r["inputs"] = map[string]any{"tensors": p.spec.Inputs.Tensors, "outputs": p.spec.Inputs.Outputs, "cases": cases}

	var oracles []any
	for _, o := range p.spec.Oracles {
		j := jobs[o.ID]
		outs := map[string]any{}
		for cid, ev := range es.runs[o.ID] {
			outs[cid] = records(ev.Outputs[1])
		}
		prog := map[string]any{"sha256": j.oracle.SHA256, "hint": o.Hint, "source": o.Source, "entry": o.Entry}
		if o.Init != nil {
			prog["init"] = o.Init
		}
		m := map[string]any{"id": o.ID, "role": o.Role, "origin": o.Origin, "precision": o.Precision,
			"program": prog, "device": o.Device, "outputs": outs}
		if o.RerunBound != nil {
			m["rerun_bound"] = o.RerunBound
		}
		oracles = append(oracles, m)
	}
	r["oracles"] = oracles

	parity := map[string]any{}
	if raw, ok := p.spec.Receipt["parity"]; ok {
		if err := json.Unmarshal(raw, &parity); err != nil {
			return nil, fmt.Errorf("spec receipt.parity: %w", err)
		}
	}
	parity["device"] = map[string]string{"name": es.device, "driver_version": es.gpuDrv}
	recorded := func(s *SubjectSpec, id string) map[string]any {
		out := map[string]any{}
		for cid, ev := range es.runs[id] {
			out[cid] = records(ev.Outputs[s.RecordedCall])
		}
		return out
	}
	parity["candidate_outputs"] = recorded(&p.spec.Candidate, "candidate")
	co := map[string]any{}
	for i := range p.spec.Controls {
		c := &p.spec.Controls[i]
		co[c.ID] = recorded(&c.Subject, c.ID)
	}
	parity["control_outputs"] = co
	parity["cases"] = p.parityCases(es)
	r["parity"] = parity
	return r, nil
}

// parityCases returns the parity.cases skeleton: per case, the digests
// of each candidate call other than the recorded one. RecordParity fills
// in the rest.
func (p *Producer) parityCases(es *evidenceSet) []map[string]any {
	var out []map[string]any
	for _, c := range p.cases {
		if !p.wantCase(c.ID) {
			continue
		}
		ev := es.runs["candidate"][c.ID]
		calls := make([]int, 0, len(ev.Outputs))
		for call := range ev.Outputs {
			if call != p.spec.Candidate.RecordedCall {
				calls = append(calls, call)
			}
		}
		sort.Ints(calls)
		var cr []map[string]any
		for _, call := range calls {
			outs := map[string]string{}
			for _, t := range ev.Outputs[call] {
				outs[t.Name] = t.SHA256
			}
			cr = append(cr, map[string]any{"call": call, "outputs": outs})
		}
		m := map[string]any{"id": c.ID}
		if cr != nil {
			m["calls"] = cr
		}
		out = append(out, m)
	}
	return out
}

// envObserved returns a subject's env_observed, which is the same on
// every case, or nil if its evidence has none.
func envObserved(byCase map[string]*Evidence) *receipt.EnvObserved {
	var obs *receipt.EnvObserved
	for _, ev := range byCase {
		if obs == nil || ev.EnvObserved == nil {
			obs = ev.EnvObserved
		}
		if obs == nil {
			return nil
		}
	}
	return obs
}

func (p *Producer) job(id string) *job {
	for _, j := range p.jobs {
		if j.id() == id {
			return j
		}
	}
	return nil
}

// WriteSkeleton writes the skeleton to Out/receipt.skeleton.json and
// ships every oracle program whose source is "bundle" as a blob.
func (p *Producer) WriteSkeleton() error {
	if err := p.shipPrograms(); err != nil {
		return err
	}
	r, err := p.Skeleton()
	if err != nil {
		return err
	}
	data, err := json.MarshalIndent(r, "", " ")
	if err != nil {
		return err
	}
	return os.WriteFile(filepath.Join(p.opts.Out, "receipt.skeleton.json"), append(data, '\n'), 0o644)
}

// shipPrograms writes every oracle program whose source is "bundle" to
// the bundle's blobs.
func (p *Producer) shipPrograms() error {
	bs := blobStore(filepath.Join(p.opts.Out, "blobs"))
	for _, o := range p.spec.Oracles {
		if o.Source == "bundle" {
			if err := bs.put(p.files[p.job(o.ID).oracle.SHA256]); err != nil {
				return err
			}
		}
	}
	return nil
}
