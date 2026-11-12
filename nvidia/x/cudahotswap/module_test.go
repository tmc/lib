package cudahotswap

import (
	"context"
	"crypto/sha256"
	"errors"
	"fmt"
	"io"
	"os"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cudakernel"
	"github.com/tmc/lib/nvidia/x/cudalaunch"
)

// moduleTestLoader compiles a three-directive language into PTX:
//
//	kernel NAME TYPE...   defines an entry with the given PTX parameter types
//	tag N                 marks the image; entry i loads as function N<<16|i+1
//	#error                fails compilation
//	#include <PATH>       records PATH as a tracked header and splices it in
//
// The unit is otherwise opaque, so one file can hold tag and another kernels.
type moduleTestLoader struct {
	mu       sync.Mutex
	images   map[uint64]*moduleTestImage // the latest image loaded with each tag
	all      []*moduleTestImage
	compiles atomic.Int64
	loads    atomic.Int64
	fixture  func(tag uint64, entry int) *fixtureTestKernel
}

type moduleTestImage struct {
	tag      uint64
	entries  int
	closes   atomic.Int64
	launches atomic.Int64
	fixture  func(entry int) *fixtureTestKernel
}

func (m *moduleTestImage) Raw(entry int) driver.Function {
	return driver.Function(m.tag<<16 | uint64(entry+1))
}
func (m *moduleTestImage) Launch(entry int, _ cudalaunch.Config, _ ...any) error {
	if m.closes.Load() != 0 {
		return errors.New("launch on an unloaded image")
	}
	m.launches.Add(1)
	return nil
}
func (m *moduleTestImage) Wait(ctx context.Context, _ *cuda.Stream) error { return ctx.Err() }
func (m *moduleTestImage) Close() error                                   { m.closes.Add(1); return nil }

func (l *moduleTestLoader) Compile(_ context.Context, source Source) (*Compilation, error) {
	l.compiles.Add(1)
	c := &Compilation{Entry: source.Entry}
	var ptx strings.Builder
	ptx.WriteString(".version 7.0\n.target sm_70\n.address_size 64\n")
	var expand func(code string) error
	identity := sha256.New()
	expand = func(code string) error {
		for _, line := range strings.Split(code, "\n") {
			fields := strings.Fields(line)
			switch {
			case len(fields) == 0:
			case fields[0] == "#error":
				return errors.New("compile kernel: unit.cu(1): error: #error")
			case fields[0] == "#include":
				path := strings.Trim(fields[1], "<>")
				data, err := os.ReadFile(path)
				if err != nil {
					return fmt.Errorf("compile kernel: %w", err)
				}
				c.Dependencies = append(c.Dependencies, cudakernel.Dependency{Path: path, Digest: fmt.Sprintf("%x", sha256.Sum256(data)), Tracked: true})
				if err := expand(string(data)); err != nil {
					return err
				}
			case fields[0] == "tag":
				fmt.Fprintf(&ptx, "// tag %s\n", fields[1])
			case fields[0] == "kernel":
				var params []string
				for i, typ := range fields[2:] {
					params = append(params, fmt.Sprintf(".param .%s p%d", typ, i))
				}
				fmt.Fprintf(&ptx, ".visible .entry %s(%s) { ret; }\n", fields[1], strings.Join(params, ", "))
			}
			fmt.Fprintln(identity, line)
		}
		return nil
	}
	if err := expand(source.Code); err != nil {
		return nil, err
	}
	c.PTX = ptx.String()
	c.Key = fmt.Sprintf("%x", identity.Sum(nil))
	if _, err := cudalaunch.SignatureFromPTX(c.PTX, source.Entry); err != nil {
		return nil, fmt.Errorf("compile kernel entry: %w", err)
	}
	return c, nil
}

func (l *moduleTestLoader) Load(context.Context, *Compilation) (Kernel, error) {
	return nil, errors.New("module test loader loads only modules")
}

func (l *moduleTestLoader) LoadModule(_ context.Context, c *Compilation, entries []string) (ModuleImage, error) {
	l.loads.Add(1)
	_, rest, ok := strings.Cut(c.PTX, "// tag ")
	if !ok {
		return nil, errors.New("load module: untagged image")
	}
	line, _, _ := strings.Cut(rest, "\n")
	tag, err := strconv.ParseUint(line, 10, 48)
	if err != nil {
		return nil, err
	}
	image := &moduleTestImage{tag: tag, entries: len(entries)}
	if l.fixture != nil {
		image.fixture = func(entry int) *fixtureTestKernel { return l.fixture(tag, entry) }
	}
	l.mu.Lock()
	defer l.mu.Unlock()
	if l.images == nil {
		l.images = make(map[uint64]*moduleTestImage)
	}
	l.images[tag] = image
	l.all = append(l.all, image)
	return image, nil
}

func (l *moduleTestLoader) image(tag uint64) *moduleTestImage {
	l.mu.Lock()
	defer l.mu.Unlock()
	return l.images[tag]
}

type moduleTestLease struct {
	mu     *sync.Mutex
	active *atomic.Int64
	closed atomic.Bool
}

func (l *moduleTestLease) Close() error {
	if !l.closed.Swap(true) {
		l.active.Add(-1)
		l.mu.Unlock()
	}
	return nil
}

// moduleTestService gives the service an exclusive lease that queues, as the
// real lock does. The counter reports leases held.
func moduleTestService(t testing.TB, l *moduleTestLoader) (*Service, *atomic.Int64) {
	t.Helper()
	s, err := NewService(l)
	if err != nil {
		t.Fatal(err)
	}
	active := new(atomic.Int64)
	mu := new(sync.Mutex)
	s.acquire = func(context.Context, string) (io.Closer, error) {
		mu.Lock()
		active.Add(1)
		return &moduleTestLease{mu: mu, active: active}, nil
	}
	return s, active
}

var moduleTestEntries = []string{"k00", "k01", "k02", "k03", "k04", "k05", "k06", "k07", "k08", "k09", "k10", "k11"}

// moduleTestSource is a compile unit of two files: the first carries the
// image tag, the second defines every entry with one u32 parameter.
func moduleTestSource(tag uint64) ModuleSource {
	var kernels strings.Builder
	for _, entry := range moduleTestEntries {
		fmt.Fprintf(&kernels, "kernel %s u32\n", entry)
	}
	return ModuleSource{
		Files:   []ModuleFile{{Name: "shared.cuh", Code: fmt.Sprintf("tag %d", tag)}, {Name: "kernels.cu", Code: kernels.String()}},
		Entries: moduleTestEntries,
	}
}

func moduleTestRegister(t testing.TB, s *Service) (*Module, []Handle) {
	t.Helper()
	m, err := RegisterModule(context.Background(), s, "unit", moduleTestSource(1), "original")
	if err != nil {
		t.Fatal(err)
	}
	handles := make([]Handle, len(moduleTestEntries))
	for i, entry := range moduleTestEntries {
		if handles[i], err = m.Handle(entry); err != nil {
			t.Fatal(err)
		}
	}
	return m, handles
}

func moduleTestClose(t testing.TB, s *Service, l *moduleTestLoader, active *atomic.Int64) {
	t.Helper()
	if err := s.Close(context.Background()); err != nil {
		t.Fatal(err)
	}
	l.mu.Lock()
	defer l.mu.Unlock()
	for _, image := range l.all {
		if n := image.closes.Load(); n != 1 {
			t.Errorf("image %d closed %d times, want once", image.tag, n)
		}
	}
	if active.Load() != 0 {
		t.Error("service retains a lease after Close")
	}
}

// stepTag runs one step of launches and returns the image tag every handle
// resolved to, or an error naming a step that saw two.
func stepTag(step *Step, handles []Handle, launches int) (uint64, error) {
	var first uint64
	for i := 0; i < launches; i++ {
		h := handles[i%len(handles)]
		fn := uint64(step.Function(h))
		if fn&0xffff != uint64(i%len(handles)+1) {
			return 0, fmt.Errorf("launch %d resolved to function %#x of another entry", i, fn)
		}
		if i == 0 {
			first = fn >> 16
		} else if fn>>16 != first {
			return 0, fmt.Errorf("mixed step: launch 0 used image %d, launch %d used image %d", first, i, fn>>16)
		}
	}
	return first, nil
}

func TestModuleStepNeverMixesGenerations(t *testing.T) {
	l := new(moduleTestLoader)
	s, active := moduleTestService(t, l)
	m, handles := moduleTestRegister(t, s)
	if _, err := m.SetCheck(ModuleCheck{Step: func(_ context.Context, candidate *Step) error {
		_, err := stepTag(candidate, handles, len(handles))
		return err
	}}, "step check"); err != nil {
		t.Fatal(err)
	}
	const pushes, readers, launches = 400, 4, 300
	var steps, observed atomic.Int64
	stop := make(chan struct{})
	errs := make(chan error, readers)
	var wg sync.WaitGroup
	for r := 0; r < readers; r++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			seen := make(map[uint64]bool)
			defer func() { observed.Add(int64(len(seen))) }()
			for {
				select {
				case <-stop:
					return
				default:
				}
				step, err := m.Begin()
				if err != nil {
					errs <- err
					return
				}
				tag, err := stepTag(step, handles, launches)
				if err == nil && tag != step.State().Version {
					err = fmt.Errorf("step of version %d resolved to image %d", step.State().Version, tag)
				}
				if err == nil && l.image(tag).closes.Load() != 0 {
					err = fmt.Errorf("image %d was unloaded under a step", tag)
				}
				if err := errors.Join(err, step.End(context.Background())); err != nil {
					errs <- err
					return
				}
				seen[tag] = true
				steps.Add(1)
			}
		}()
	}
	published := 0
	for i := 0; i < pushes; i++ {
		version := uint64(published + 2)
		src := moduleTestSource(version)
		refuse := i%5 == 4
		if refuse {
			src.Files[1].Code = "#error\n" + src.Files[1].Code
		}
		result, err := m.Push(context.Background(), src, "push")
		switch {
		case refuse && (err == nil || result.Published):
			t.Fatalf("push %d: bad source was published", i)
		case !refuse && (err != nil || !result.Published || result.State.Version != version):
			t.Fatalf("push %d: %v %+v", i, err, result.State)
		case !refuse:
			published++
		}
	}
	close(stop)
	wg.Wait()
	select {
	case err := <-errs:
		t.Fatal(err)
	default:
	}
	t.Logf("%d steps of %d launches over %d entries by %d readers; %d pushes, %d published; %d reader-generation observations", steps.Load(), launches, len(handles), readers, pushes, published, observed.Load())
	if steps.Load() < pushes || observed.Load() < 8 {
		t.Fatalf("readers ran %d steps over %d generation observations: too few to witness a swap", steps.Load(), observed.Load())
	}
	if got := len(l.all); got != published+1 {
		t.Fatalf("%d images loaded, want %d", got, published+1)
	}
	moduleTestClose(t, s, l, active)
}

func TestModulePushRefusalsKeepPreviousGeneration(t *testing.T) {
	stepErr := errors.New("step differs")
	tests := []struct {
		name    string
		edit    func(*ModuleSource)
		check   *ModuleCheck
		outcome Outcome
		loads   int64 // candidate images loaded before the refusal
		want    string
	}{
		{name: "failed compile", edit: func(s *ModuleSource) { s.Files[0].Code += "\n#error" }, outcome: OutcomeCompileError, want: "#error"},
		{name: "missing entry", edit: func(s *ModuleSource) {
			s.Files[1].Code = strings.Replace(s.Files[1].Code, "kernel k07 u32\n", "", 1)
		}, outcome: OutcomeHarnessError, want: `entry "k07"`},
		{name: "signature change", edit: func(s *ModuleSource) {
			s.Files[1].Code = strings.Replace(s.Files[1].Code, "kernel k07 u32", "kernel k07 u32 u32", 1)
		}, outcome: OutcomeABIMismatch, want: "parameter ABI mismatch"},
		{name: "failed step check", check: &ModuleCheck{Step: func(context.Context, *Step) error { return stepErr }}, outcome: OutcomeWrongAnswer, loads: 1, want: "step differs"},
		{name: "entries differ", edit: func(s *ModuleSource) { s.Entries = s.Entries[:3] }, outcome: OutcomeHarnessError, want: "entries differ"},
		{name: "no check", check: new(ModuleCheck), outcome: OutcomeHarnessError, want: "no replay or step check configured"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			l := new(moduleTestLoader)
			s, active := moduleTestService(t, l)
			m, handles := moduleTestRegister(t, s)
			pass := ModuleCheck{Step: func(context.Context, *Step) error { return nil }}
			if _, err := m.SetCheck(pass, "pass"); err != nil {
				t.Fatal(err)
			}
			good, err := m.Push(context.Background(), moduleTestSource(2), "good")
			if err != nil || !good.Published || good.State.Generation != 2 || good.State.Version != 2 {
				t.Fatalf("good push: %v %+v", err, good)
			}
			switch {
			case tt.check == nil:
			case tt.check.Step == nil:
				// SetCheck refuses an empty check; a module that never had one
				// is the only way to reach Push without a check.
				if _, err := m.SetCheck(*tt.check, "none"); err == nil {
					t.Fatal("SetCheck admitted a module with no check")
				}
				s.mu.Lock()
				m.check = nil
				s.mu.Unlock()
			default:
				if _, err := m.SetCheck(*tt.check, "failing"); err != nil {
					t.Fatal(err)
				}
			}
			before := m.State()
			loads := l.loads.Load()
			src := moduleTestSource(3)
			if tt.edit != nil {
				tt.edit(&src)
			}
			result, err := m.Push(context.Background(), src, "bad")
			if err == nil || result == nil || result.Published || result.RolledBack {
				t.Fatalf("refused push = %+v, %v", result, err)
			}
			if !strings.Contains(err.Error(), tt.want) || result.Report.Outcome != tt.outcome || result.Report.Reason == "" {
				t.Fatalf("err = %v, outcome %q; want %q, %q", err, result.Report.Outcome, tt.want, tt.outcome)
			}
			if got := l.loads.Load() - loads; got != tt.loads {
				t.Fatalf("refusal loaded %d candidate images, want %d", got, tt.loads)
			}
			if tt.loads != 0 && l.image(3).closes.Load() != 1 {
				t.Fatal("refused candidate image was not unloaded")
			}
			if m.State() != before || result.Selected != before {
				t.Fatalf("state = %+v, selected %+v; want %+v", m.State(), result.Selected, before)
			}
			step, err := m.Begin()
			if err != nil {
				t.Fatal(err)
			}
			if tag, err := stepTag(step, handles, len(handles)); err != nil || tag != 2 || step.State().Generation != before.Generation || step.State().Version != 2 {
				t.Fatalf("after refusal a step ran image %d (%v), want 2", tag, err)
			}
			if err := step.End(context.Background()); err != nil {
				t.Fatal(err)
			}
			state, err := m.Revert(context.Background(), "revert")
			if err != nil || state.Generation != 3 || state.Version != 1 || state.Label != "revert" {
				t.Fatalf("revert = %+v, %v", state, err)
			}
			step, err = m.Begin()
			if err != nil {
				t.Fatal(err)
			}
			if tag, err := stepTag(step, handles, len(handles)); err != nil || tag != 1 || step.State() != state {
				t.Fatalf("after Revert a step ran image %d (%v), want the original", tag, err)
			}
			if err := step.End(context.Background()); err != nil {
				t.Fatal(err)
			}
			if l.image(2).closes.Load() != 1 || l.image(1).closes.Load() != 0 {
				t.Fatal("Revert did not unload the superseded image, or unloaded the original")
			}
			moduleTestClose(t, s, l, active)
		})
	}
}

func TestModuleGenerationOutlivesPushesWhileAcquired(t *testing.T) {
	l := new(moduleTestLoader)
	s, active := moduleTestService(t, l)
	m, handles := moduleTestRegister(t, s)
	if _, err := m.SetCheck(ModuleCheck{Step: func(context.Context, *Step) error { return nil }}, "pass"); err != nil {
		t.Fatal(err)
	}
	push := func(tag uint64) {
		t.Helper()
		if r, err := m.Push(context.Background(), moduleTestSource(tag), "push"); err != nil || !r.Published {
			t.Fatalf("push %d: %v", tag, err)
		}
	}
	original, err := m.Begin()
	if err != nil {
		t.Fatal(err)
	}
	push(2)
	held, err := m.Begin()
	if err != nil {
		t.Fatal(err)
	}
	second, err := m.Begin()
	if err != nil {
		t.Fatal(err)
	}
	push(3)
	push(4)
	if l.image(3).closes.Load() != 1 {
		t.Fatal("an image nothing acquired stayed loaded after it was superseded")
	}
	for _, step := range []*Step{held, second} {
		if tag, err := stepTag(step, handles, 300); err != nil || tag != 2 || step.State().Generation != 2 {
			t.Fatalf("step begun on generation 2 ran image %d after two pushes: %v", tag, err)
		}
		if err := step.Launch(handles[0], cudalaunch.Config{}, uint32(1)); err != nil {
			t.Fatal(err)
		}
	}
	if tag, err := stepTag(original, handles, 300); err != nil || tag != 1 {
		t.Fatalf("step begun on the original ran image %d: %v", tag, err)
	}
	if l.image(2).closes.Load() != 0 {
		t.Fatal("image 2 was unloaded under the steps that acquired it")
	}
	leases := active.Load()
	if err := second.End(context.Background()); err != nil || l.image(2).closes.Load() != 0 {
		t.Fatalf("ending one of two steps unloaded their image: %v", err)
	}
	if err := held.End(context.Background()); err != nil || l.image(2).closes.Load() != 1 || active.Load() != leases {
		t.Fatalf("ending the last step: err %v, image closed %d times", err, l.image(2).closes.Load())
	}
	if held.Function(handles[0]) != 0 || held.Launch(handles[0], cudalaunch.Config{}) == nil {
		t.Fatal("an ended step still resolves a handle")
	}
	if err := held.End(context.Background()); err != nil || l.image(2).closes.Load() != 1 {
		t.Fatal("a second End unloaded again")
	}
	if err := original.End(context.Background()); err != nil || l.image(1).closes.Load() != 0 || l.image(4).closes.Load() != 0 {
		t.Fatal("ending a step unloaded the original or the selected image")
	}
	other, err := RegisterModule(context.Background(), s, "other", ModuleSource{Files: []ModuleFile{{"o.cu", "tag 9\nkernel k00 u32"}}, Entries: []string{"k00"}}, "other")
	if err != nil {
		t.Fatal(err)
	}
	foreign, _ := other.Handle("k00")
	step, err := m.Begin()
	if err != nil {
		t.Fatal(err)
	}
	if step.Function(foreign) != 0 || step.Function(Handle{}) != 0 {
		t.Fatal("a step resolved a handle of another module")
	}
	// Close with a step outstanding keeps its image loaded and can be retried.
	if err := s.Close(context.Background()); !errors.Is(err, errGenerationPinned) || l.image(4).closes.Load() != 0 {
		t.Fatalf("Close under a step = %v, image closed %d times", err, l.image(4).closes.Load())
	}
	if err := step.End(context.Background()); err != nil {
		t.Fatal(err)
	}
	moduleTestClose(t, s, l, active)
}

// moduleFixtureBackend unwraps a module entry to the fake kernel that the
// replay engine's test backend executes.
type moduleFixtureBackend struct {
	*fixtureTestBackend
	service *Service
	lease   io.Closer
}

func (b *moduleFixtureBackend) Begin(ctx context.Context) error {
	if b.lease == nil {
		lease, err := b.service.replayLease(ctx, "unit")
		b.lease = lease
		if err != nil {
			return err
		}
	}
	return b.fixtureTestBackend.Begin(ctx)
}

func (b *moduleFixtureBackend) End(ctx context.Context) error {
	if err := b.fixtureTestBackend.End(ctx); err != nil {
		return err
	}
	if b.lease != nil {
		if err := b.lease.Close(); err != nil {
			return err
		}
		b.lease = nil
	}
	return nil
}

func (b *moduleFixtureBackend) Close(ctx context.Context) error {
	if err := b.fixtureTestBackend.Close(ctx); err != nil {
		return err
	}
	return b.End(ctx)
}

func (b *moduleFixtureBackend) Run(ctx context.Context, arm replayArm, spec replaySpec, timed bool) (time.Duration, error) {
	k := arm.Kernel.(moduleKernel)
	arm.Kernel = k.image.(*moduleTestImage).fixture(k.entry)
	return b.fixtureTestBackend.Run(ctx, arm, spec, timed)
}

func TestModuleFixtureAndStepCheckCompose(t *testing.T) {
	tests := []struct {
		name      string
		wrong     bool // the candidate's replayed entry computes another answer
		stepErr   error
		published bool
		steps     int
		outcome   Outcome
	}{
		{name: "both pass", published: true, steps: 1, outcome: OutcomeOK},
		{name: "replay fails", wrong: true, steps: 0, outcome: OutcomeWrongAnswer},
		{name: "step fails", stepErr: errors.New("step differs"), steps: 1, outcome: OutcomeWrongAnswer},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			l := &moduleTestLoader{}
			l.fixture = func(tag uint64, entry int) *fixtureTestKernel {
				name := "baseline"
				if tag != 1 {
					name = "candidate"
				}
				k := fixtureKernel(name, false)
				if tt.wrong && tag != 1 && entry == 1 {
					run := k.run
					k.run = func(cfg cudalaunch.Config, args []any) error {
						err := run(cfg, args)
						copy(args[1].([]byte), fixtureBytes(1, 1))
						return err
					}
				}
				return k
			}
			s, active := moduleTestService(t, l)
			entries := []string{"scale", "axpy"}
			source := func(tag uint64) ModuleSource {
				return ModuleSource{Files: []ModuleFile{{"shared.cuh", fmt.Sprintf("tag %d", tag)}, {"kernels.cu", "kernel scale u32\nkernel axpy b64 b64 b64 u32"}}, Entries: entries}
			}
			m, err := RegisterModule(context.Background(), s, "unit", source(1), "original")
			if err != nil {
				t.Fatal(err)
			}
			s.newReplay = func(name string, spec replaySpec, _ replayPolicy, _ []replayDeviceBinding) (replayBackend, error) {
				if name != "unit" || len(spec.Signature.Params) != 4 {
					t.Errorf("replay factory got %q with %d parameters", name, len(spec.Signature.Params))
				}
				return &moduleFixtureBackend{fixtureTestBackend: fixtureBackend(), service: s}, nil
			}
			spec := fixtureSpec()
			config := FixtureConfig{Args: spec.Args, Launch: spec.Config, Policy: DefaultReplayPolicy(), Outputs: []FixtureOutput{{Arg: 1, Elem: "f32"}}}
			for _, d := range spec.Buffers {
				config.Buffers = append(config.Buffers, FixtureBuffer{Arg: d.Arg, Bytes: d.Bytes, Stable: d.Stable})
			}
			f, err := m.RecordFixture(context.Background(), "axpy", config)
			if err != nil {
				t.Fatal(err)
			}
			if _, err := m.SetCheck(ModuleCheck{Fixtures: map[string]*Fixture{"scale": f}}, "wrong entry"); err == nil {
				t.Fatal("SetCheck admitted a fixture under another entry")
			}
			if _, err := s.SetCheck("unit", CheckConfig{Fixture: f}, "kernel check"); err == nil {
				t.Fatal("Service.SetCheck admitted a module fixture")
			}
			steps := 0
			if _, err := m.SetCheck(ModuleCheck{Fixtures: map[string]*Fixture{"axpy": f}, Step: func(_ context.Context, candidate *Step) error {
				steps++
				if candidate.State().Version != 2 || candidate.State().Generation != 2 {
					t.Errorf("candidate step state = %+v", candidate.State())
				}
				return tt.stepErr
			}}, "both"); err != nil {
				t.Fatal(err)
			}
			result, err := m.Push(context.Background(), source(2), "candidate")
			if result.Published != tt.published || (err == nil) != tt.published || steps != tt.steps || result.Report.Outcome != tt.outcome {
				t.Fatalf("published %t, err %v, %d step checks, outcome %q", result.Published, err, steps, result.Report.Outcome)
			}
			if result.Report.Replay == nil || result.Report.Replay.Passed == tt.wrong {
				t.Fatalf("replay report = %+v", result.Report.Replay)
			}
			if tt.wrong && !errors.Is(err, errPushReplayMismatch) {
				t.Fatalf("err = %v, want a replay mismatch", err)
			}
			if !tt.published && (l.image(2).closes.Load() != 1 || m.State().Version != 1) {
				t.Fatal("refused candidate stayed loaded or was selected")
			}
			if tt.published {
				// The fixture keeps the baseline it recorded loaded: here the
				// original, which the module retains anyway.
				if m.State().Version != 2 || l.image(1).closes.Load() != 0 {
					t.Fatal("published candidate not selected, or baseline unloaded under its fixture")
				}
			}
			if err := f.Close(context.Background()); err != nil {
				t.Fatal(err)
			}
			moduleTestClose(t, s, l, active)
		})
	}
}

func TestModuleRegisterRefusals(t *testing.T) {
	good := moduleTestSource(1)
	tests := []struct {
		name   string
		source ModuleSource
		loader Loader
		want   string
	}{
		{"no files", ModuleSource{Entries: good.Entries}, nil, "1..64 files"},
		{"no entries", ModuleSource{Files: good.Files}, nil, "1..256 entries"},
		{"repeated entry", ModuleSource{Files: good.Files, Entries: []string{"k00", "k00"}}, nil, "repeated"},
		{"undefined entry", ModuleSource{Files: good.Files, Entries: []string{"k00", "absent"}}, nil, `entry "absent"`},
		{"kernel loader", good, &serviceLoader{kernel: &serviceKernel{raw: 1}}, "does not implement ModuleLoader"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			l := new(moduleTestLoader)
			s, active := moduleTestService(t, l)
			if tt.loader != nil {
				s.loader = tt.loader
			}
			m, err := RegisterModule(context.Background(), s, "unit", tt.source, "original")
			if err == nil || m != nil || !strings.Contains(err.Error(), tt.want) {
				t.Fatalf("RegisterModule = %v, %v; want %q", m, err, tt.want)
			}
			if len(s.List()) != 0 || l.loads.Load() != 0 {
				t.Fatal("refused registration left state or a loaded image")
			}
			moduleTestClose(t, s, l, active)
		})
	}
	l := new(moduleTestLoader)
	s, active := moduleTestService(t, l)
	m, _ := moduleTestRegister(t, s)
	if _, err := RegisterModule(context.Background(), s, "unit", moduleTestSource(2), "again"); err == nil {
		t.Fatal("a second module registered under the same name")
	}
	if _, err := m.Handle("absent"); err == nil {
		t.Fatal("Handle bound an entry the module does not have")
	}
	if states := s.List(); len(states) != 1 || states[0].Kind != "module" || states[0].Name != m.Name() {
		t.Fatalf("List = %+v", states)
	}
	if _, err := s.Pin("unit"); err == nil {
		t.Fatal("Service.Pin pinned a module as a kernel")
	}
	moduleTestClose(t, s, l, active)
}

func TestModuleStepFunctionDoesNotAllocate(t *testing.T) {
	l := new(moduleTestLoader)
	s, active := moduleTestService(t, l)
	m, handles := moduleTestRegister(t, s)
	step, err := m.Begin()
	if err != nil {
		t.Fatal(err)
	}
	var sink driver.Function
	if n := testing.AllocsPerRun(100, func() {
		for i := 0; i < 300; i++ {
			sink += step.Function(handles[i%len(handles)])
		}
	}); n != 0 {
		t.Fatalf("300 handle resolutions allocate %v times, want 0", n)
	}
	if err := step.End(context.Background()); err != nil {
		t.Fatal(err)
	}
	perStep := testing.AllocsPerRun(100, func() {
		step, err := m.Begin()
		if err != nil {
			t.Fatal(err)
		}
		for i := 0; i < 300; i++ {
			sink += step.Function(handles[i%len(handles)])
		}
		if err := step.End(context.Background()); err != nil {
			t.Fatal(err)
		}
	})
	if perStep > 1 {
		t.Fatalf("a step of 300 launches allocates %v times, want at most the Step itself", perStep)
	}
	_ = sink
	moduleTestClose(t, s, l, active)
}

// The two benchmarks resolve 300 launches over 12 entries per step. The Pin
// benchmark is the cheapest use of the per-kernel API: twelve registered
// kernels pinned once per step, with no guarantee that they agree.
func BenchmarkModuleStep(b *testing.B) {
	l := new(moduleTestLoader)
	s, _ := moduleTestService(b, l)
	m, handles := moduleTestRegister(b, s)
	var sink driver.Function
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		step, err := m.Begin()
		if err != nil {
			b.Fatal(err)
		}
		for j := 0; j < 300; j++ {
			sink += step.Function(handles[j%len(handles)])
		}
		if err := step.End(context.Background()); err != nil {
			b.Fatal(err)
		}
	}
	b.StopTimer()
	_ = sink
	if err := s.Close(context.Background()); err != nil {
		b.Fatal(err)
	}
}

func BenchmarkPinStep(b *testing.B) {
	loads := 0
	l := &serviceLoader{}
	s, err := NewService(l)
	if err != nil {
		b.Fatal(err)
	}
	s.acquire = func(context.Context, string) (io.Closer, error) { return new(serviceCloser), nil }
	for _, entry := range moduleTestEntries {
		loads++
		l.kernel = &serviceKernel{raw: driver.Function(loads)}
		if _, err := s.Register(context.Background(), entry, Source{Code: "source", Entry: "entry"}, "original"); err != nil {
			b.Fatal(err)
		}
	}
	pins := make([]*Pin, len(moduleTestEntries))
	var sink driver.Function
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		for j, entry := range moduleTestEntries {
			if pins[j], err = s.Pin(entry); err != nil {
				b.Fatal(err)
			}
		}
		for j := 0; j < 300; j++ {
			sink += pins[j%len(pins)].Function()
		}
		for _, pin := range pins {
			if err := pin.Release(context.Background()); err != nil {
				b.Fatal(err)
			}
		}
	}
	b.StopTimer()
	_ = sink
	if err := s.Close(context.Background()); err != nil {
		b.Fatal(err)
	}
}

// The next two benchmarks isolate one handle resolution inside a step.
func BenchmarkStepFunction(b *testing.B) {
	l := new(moduleTestLoader)
	s, _ := moduleTestService(b, l)
	m, handles := moduleTestRegister(b, s)
	step, err := m.Begin()
	if err != nil {
		b.Fatal(err)
	}
	var sink driver.Function
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		sink += step.Function(handles[i%len(handles)])
	}
	b.StopTimer()
	_ = sink
	if err := errors.Join(step.End(context.Background()), s.Close(context.Background())); err != nil {
		b.Fatal(err)
	}
}

func BenchmarkPinFunction(b *testing.B) {
	l := &serviceLoader{}
	s, err := NewService(l)
	if err != nil {
		b.Fatal(err)
	}
	s.acquire = func(context.Context, string) (io.Closer, error) { return new(serviceCloser), nil }
	pins := make([]*Pin, len(moduleTestEntries))
	for i, entry := range moduleTestEntries {
		l.kernel = &serviceKernel{raw: driver.Function(i + 1)}
		if _, err := s.Register(context.Background(), entry, Source{Code: "source", Entry: "entry"}, "original"); err != nil {
			b.Fatal(err)
		}
		if pins[i], err = s.Pin(entry); err != nil {
			b.Fatal(err)
		}
	}
	var sink driver.Function
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		sink += pins[i%len(pins)].Function()
	}
	b.StopTimer()
	_ = sink
	for _, pin := range pins {
		if err := pin.Release(context.Background()); err != nil {
			b.Fatal(err)
		}
	}
	if err := s.Close(context.Background()); err != nil {
		b.Fatal(err)
	}
}
