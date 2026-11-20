package parityproduce

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path"
	"path/filepath"
	"slices"
	"strings"
	"sync"

	"github.com/tmc/lib/nvidia/x/cmd/cudabin/internal/parityrun"
	"github.com/tmc/lib/nvidia/x/host/receipt"
)

// Options configures a producer run.
type Options struct {
	// Out is the bundle directory. Evidence is cached in Out/evidence,
	// keyed by everything that decides a run, so an interrupted
	// producer resumes where it stopped.
	Out string
	// Run configures the runner. Its Files is set by the producer.
	Run parityrun.Options
	// Phase selects which runs to do: "gpu" (subjects and GPU oracles),
	// "cpu" (CPU oracles), or "all".
	Phase string
	// Cases, if non-empty, limits the runs to case ids matching one of
	// these path.Match patterns.
	Cases []string
	// Only, if non-empty, limits the runs to these subject and oracle
	// ids.
	Only []string
	// CPUParallel bounds concurrent CPU oracle processes; zero means 1.
	CPUParallel int
	Log         io.Writer
}

// An Evidence record is one finished run.
type Evidence struct {
	Key     string `json:"key"`
	Kind    string `json:"kind"`
	ID      string `json:"id"`
	Case    string `json:"case"`
	Program string `json:"program"`
	Driver  string `json:"driver"`
	// Info is the run's run.json with outputs moved to Outputs.
	Info    parityrun.Info             `json:"info"`
	Outputs map[int][]parityrun.Tensor `json:"outputs"`
	// EnvObserved is a subject run's env_observed (SLICE1 §20.6).
	EnvObserved *receipt.EnvObserved `json:"env_observed,omitempty"`
}

// A prepared subject or oracle with its program bytes.
type job struct {
	kind    string // "subject" or "oracle"
	subject parityrun.Subject
	oracle  parityrun.Oracle
	gpu     bool
}

func (j *job) id() string {
	if j.kind == "subject" {
		return j.subject.ID
	}
	return j.oracle.ID
}

// Producer holds a loaded spec, its programs and its case bytes.
type Producer struct {
	spec  *Spec
	opts  Options
	files memFiles
	cases []parityrun.Case
	jobs  []*job
}

type memFiles map[string][]byte

func (m memFiles) Open(d string) ([]byte, error) {
	if b, ok := m[d]; ok {
		return b, nil
	}
	return nil, fmt.Errorf("%w %s", parityrun.ErrNoFile, d)
}

// New loads the spec's programs and case bytes.
func New(spec *Spec, opts Options) (*Producer, error) {
	p := &Producer{spec: spec, opts: opts, files: make(memFiles)}
	if p.opts.Log == nil {
		p.opts.Log = io.Discard
	}
	for _, c := range spec.Cases {
		pc, err := p.loadCase(c)
		if err != nil {
			return nil, err
		}
		p.cases = append(p.cases, pc)
	}
	add := func(id string, s *SubjectSpec) error {
		ps, err := p.subject(id, s)
		if err != nil {
			return err
		}
		p.jobs = append(p.jobs, &job{kind: "subject", subject: ps, gpu: true})
		return nil
	}
	if err := add("candidate", &spec.Candidate); err != nil {
		return nil, err
	}
	for i := range spec.Controls {
		if err := add(spec.Controls[i].ID, &spec.Controls[i].Subject); err != nil {
			return nil, err
		}
	}
	for _, o := range spec.Oracles {
		data, err := os.ReadFile(spec.path(o.File))
		if err != nil {
			return nil, fmt.Errorf("oracle %s: %w", o.ID, err)
		}
		d := parityrun.Digest(data)
		p.files[d] = data
		var outs []parityrun.Output
		for _, od := range o.Outputs {
			outs = append(outs, parityrun.Output{Name: od.Name, DType: od.DType})
		}
		p.jobs = append(p.jobs, &job{kind: "oracle", gpu: o.Device == "gpu", oracle: parityrun.Oracle{
			ID: o.ID, SHA256: d, Hint: o.Hint, Entry: o.Entry, Init: o.Init, Device: o.Device, Outputs: outs}})
	}
	return p, nil
}

func (p *Producer) loadCase(c CaseSpec) (parityrun.Case, error) {
	pc := parityrun.Case{ID: c.ID, Dims: c.Dims}
	for _, td := range p.spec.Inputs.Tensors {
		shape, err := shapeOf(td.Dims, c.Dims)
		if err != nil {
			return pc, fmt.Errorf("case %s input %s: %w", c.ID, td.Name, err)
		}
		data, err := os.ReadFile(filepath.Join(p.spec.path(c.Dir), td.Name+".bin"))
		if err != nil {
			return pc, fmt.Errorf("case %s: %w", c.ID, err)
		}
		pc.Inputs = append(pc.Inputs, parityrun.Tensor{Name: td.Name, DType: td.DType, Shape: shape,
			SHA256: parityrun.Digest(data), Data: data})
	}
	return pc, nil
}

func shapeOf(dims []string, vals map[string]int64) ([]int64, error) {
	shape := make([]int64, len(dims))
	for i, d := range dims {
		v, ok := vals[d]
		if !ok {
			return nil, fmt.Errorf("unknown dim %s", d)
		}
		shape[i] = v
	}
	return shape, nil
}

func (p *Producer) subject(id string, s *SubjectSpec) (parityrun.Subject, error) {
	orig, err := os.ReadFile(p.spec.path(s.File))
	if err != nil {
		return parityrun.Subject{}, fmt.Errorf("subject %s: %w", id, err)
	}
	ps := parityrun.Subject{ID: id, Hint: s.SourceHint, Entry: s.Entry, Init: s.Init,
		Env: s.Env, Calls: s.Calls}
	p.files[parityrun.Digest(orig)] = orig
	ps.SHA256 = parityrun.Digest(orig)
	if s.Port != nil {
		for _, e := range s.Port.Edits {
			ps.Edits = append(ps.Edits, parityrun.Edit{Line: e.Line, Old: e.Old, New: e.New})
		}
		ported, err := parityrun.ApplyPort(orig, ps.Edits)
		if err != nil {
			return ps, fmt.Errorf("subject %s: %w", id, err)
		}
		ps.Original = ps.SHA256
		ps.SHA256 = parityrun.Digest(ported)
	}
	for _, od := range p.spec.Inputs.Outputs {
		ps.Outputs = append(ps.Outputs, parityrun.Output{Name: od.Name, DType: od.DType})
	}
	return ps, nil
}

// key digests everything that decides a run's outputs.
func (p *Producer) key(j *job, c parityrun.Case, driver string) string {
	in := make([]string, len(c.Inputs))
	for i, t := range c.Inputs {
		in[i] = t.Name + "=" + t.SHA256
	}
	k := struct {
		Kind    string
		Subject parityrun.Subject
		Oracle  parityrun.Oracle
		Dims    map[string]int64
		Inputs  []string
		Driver  string
		Python  string
		Over    map[string]string
	}{Kind: j.kind, Dims: c.Dims, Inputs: in, Driver: driver, Python: p.opts.Run.Python, Over: p.opts.Run.EnvOverride}
	if j.kind == "subject" {
		k.Subject = j.subject
	} else {
		k.Oracle = j.oracle
	}
	data, _ := json.Marshal(k)
	return parityrun.Digest(data)
}

func (p *Producer) wantCase(id string) bool {
	if len(p.opts.Cases) == 0 {
		return true
	}
	for _, pat := range p.opts.Cases {
		if ok, _ := path.Match(pat, id); ok {
			return true
		}
	}
	return false
}

// Collect runs every selected (job, case) without cached evidence and
// writes its evidence and blobs.
func (p *Producer) Collect(ctx context.Context) error {
	ro := p.opts.Run
	ro.Files = p.files
	r, err := parityrun.New(ro)
	if err != nil {
		return err
	}
	defer r.Close()
	driver := r.DriverDigest()

	bs := blobStore(filepath.Join(p.opts.Out, "blobs"))
	for _, c := range p.cases {
		for _, t := range c.Inputs {
			if err := bs.put(t.Data); err != nil {
				return err
			}
		}
	}
	for _, d := range []string{"evidence"} {
		if err := os.MkdirAll(filepath.Join(p.opts.Out, d), 0o755); err != nil {
			return err
		}
	}

	type task struct {
		j   *job
		c   parityrun.Case
		key string
	}
	var gpu, cpu []task
	for _, j := range p.jobs {
		if p.opts.Phase == "gpu" && !j.gpu || p.opts.Phase == "cpu" && j.gpu {
			continue
		}
		if len(p.opts.Only) > 0 && !slices.Contains(p.opts.Only, j.id()) {
			continue
		}
		for _, c := range p.cases {
			if !p.wantCase(c.ID) {
				continue
			}
			key := p.key(j, c, driver)
			if _, err := os.Stat(p.evidencePath(key)); err == nil {
				continue
			}
			if j.gpu {
				gpu = append(gpu, task{j, c, key})
			} else {
				cpu = append(cpu, task{j, c, key})
			}
		}
	}
	fmt.Fprintf(p.opts.Log, "parityproduce: %d gpu runs, %d cpu runs to do\n", len(gpu), len(cpu))

	id, err := parityrun.HostIdentity()
	if err != nil {
		return err
	}
	runOne := func(t task) error {
		ev := &Evidence{Key: t.key, Kind: t.j.kind, ID: t.j.id(), Case: t.c.ID, Driver: driver}
		var info *parityrun.Info
		var err error
		if t.j.kind == "subject" {
			ev.Program = t.j.subject.SHA256
			ev.Outputs, info, err = r.RunSubject(ctx, t.j.subject, t.c)
		} else {
			ev.Program = t.j.oracle.SHA256
			var outs []parityrun.Tensor
			outs, info, err = r.RunOracle(ctx, t.j.oracle, t.c)
			ev.Outputs = map[int][]parityrun.Tensor{1: outs}
		}
		if err != nil {
			return err
		}
		if t.j.kind == "subject" {
			if ev.EnvObserved, err = parityrun.ObserveEnv(info, t.j.subject.Env); err != nil {
				return fmt.Errorf("subject %s on %s: %w", ev.ID, ev.Case, err)
			}
		}
		for _, ts := range ev.Outputs {
			for _, t := range ts {
				if err := bs.put(t.Data); err != nil {
					return err
				}
			}
		}
		ev.Info = *info
		ev.Info.Outputs = nil
		if err := receipt.ResidualCheck(ev, id); err != nil {
			return fmt.Errorf("%s %s on %s: evidence: %w", ev.Kind, ev.ID, ev.Case, err)
		}
		return p.writeEvidence(ev)
	}

	// CPU oracles run alongside the GPU sequence; they do not touch the
	// GPU.
	var wg sync.WaitGroup
	var mu sync.Mutex
	var errs []error
	n := max(p.opts.CPUParallel, 1)
	sem := make(chan struct{}, n)
	for _, t := range cpu {
		wg.Add(1)
		go func() {
			defer wg.Done()
			sem <- struct{}{}
			defer func() { <-sem }()
			if err := runOne(t); err != nil {
				mu.Lock()
				errs = append(errs, err)
				mu.Unlock()
			}
		}()
	}
	for _, t := range gpu {
		if err := runOne(t); err != nil {
			mu.Lock()
			errs = append(errs, err)
			mu.Unlock()
			break
		}
	}
	wg.Wait()
	return errors.Join(errs...)
}

func (p *Producer) evidencePath(key string) string {
	return filepath.Join(p.opts.Out, "evidence", strings.TrimPrefix(key, "sha256:")+".json")
}

func (p *Producer) writeEvidence(ev *Evidence) error {
	data, err := json.MarshalIndent(ev, "", " ")
	if err != nil {
		return err
	}
	tmp := p.evidencePath(ev.Key) + ".tmp"
	if err := os.WriteFile(tmp, append(data, '\n'), 0o644); err != nil {
		return err
	}
	return os.Rename(tmp, p.evidencePath(ev.Key))
}

// blobStore is a directory holding sha256/<hex> blobs.
type blobStore string

func (b blobStore) put(data []byte) error {
	d := strings.TrimPrefix(parityrun.Digest(data), "sha256:")
	p := filepath.Join(string(b), "sha256", d)
	if _, err := os.Stat(p); err == nil {
		return nil
	}
	if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
		return err
	}
	f, err := os.CreateTemp(filepath.Dir(p), "tmp-")
	if err != nil {
		return err
	}
	if _, err := f.Write(data); err != nil {
		f.Close()
		os.Remove(f.Name())
		return err
	}
	if err := f.Close(); err != nil {
		os.Remove(f.Name())
		return err
	}
	return os.Rename(f.Name(), p)
}
