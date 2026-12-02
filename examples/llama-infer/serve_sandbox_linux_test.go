//go:build linux && !tpu

package main

import (
	"context"
	"errors"
	"fmt"
	"os"
	"reflect"
	"regexp"
	"slices"
	"strings"
	"sync"
	"testing"
	"unsafe"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
)

// sandboxFixture is a live serve step, or several, and a sandbox over them.
// The steps compile serve.cu with IKET when iket is set, which declares
// serve_iket_prof, without enabling a trace.
type sandboxFixture struct {
	eng  *ModelEngine
	live []*serveStep
	b    *kernelSandbox
}

func newSandboxFixture(t *testing.T, steps int, iket bool) *sandboxFixture {
	t.Helper()
	path := os.Getenv("LLAMA_MODEL_PATH")
	if path == "" {
		t.Skip("LLAMA_MODEL_PATH is empty")
	}
	cfg := Llama3_2_1BConfig(path)
	cfg.Precision = "bf16"
	cfg.MaxSeqLen = 2048
	eng, err := GetOrCompileEngine(cfg)
	if err != nil {
		t.Fatal(err)
	}
	f := &sandboxFixture{eng: eng}
	newStep := func(slots int) (*serveStep, error) {
		return newServeStepWithSettingsIKET(eng.dev, eng.memory, eng.weights, eng.mCfg, slots, testServeSettings(t, slots).Snapshot(), iket)
	}
	for range steps {
		s, err := newStep(4)
		if err != nil {
			t.Fatal(err)
		}
		if s.iketKernels != iket {
			s.close()
			t.Fatalf("step compiled with IKET %t, want %t", s.iketKernels, iket)
		}
		f.live = append(f.live, s)
	}
	f.b, err = newKernelSandbox(f.live, serveKernelsCUDA, servePhysicalLinesEnabled(), func() (*serveStep, error) { return newStep(1) })
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := f.b.Close(); err != nil {
			t.Errorf("sandbox close: %v", err)
		}
		for _, s := range f.live {
			if err := s.close(); err != nil {
				t.Errorf("step close: %v", err)
			}
		}
	})
	return f
}

// greedy runs a synthetic prompt on slot of s and decodes n tokens,
// calling between, if set, before each decode step.
func greedy(ctx context.Context, s *serveStep, slot, n int, between func(i int) error) ([]int32, error) {
	const promptLen = 16
	rows := make([]serveRow, promptLen)
	for i := range rows {
		rows[i] = serveRow{token: sandboxProbeToken(slot+5, i), slot: slot, pos: i, prompt: true}
	}
	out, err := s.run(ctx, rows, []int{promptLen - 1})
	if err != nil {
		return nil, err
	}
	toks := []int32{out[0]}
	for i := range n {
		if between != nil {
			if err := between(i); err != nil {
				return toks, err
			}
		}
		out, err := s.run(ctx, []serveRow{{token: toks[len(toks)-1], slot: slot, pos: promptLen + i}}, []int{0})
		if err != nil {
			return toks, fmt.Errorf("decode %d: %w", i, err)
		}
		toks = append(toks, out[0])
	}
	return toks, nil
}

// injectServeKernel inserts code at the start of kernel's body in src.
func injectServeKernel(t *testing.T, src, kernel, code string) string {
	t.Helper()
	re := regexp.MustCompile(`extern "C" __global__ void (__launch_bounds__\(\d+\) )?` + kernel + `\(`)
	locs := re.FindAllStringIndex(src, -1)
	if len(locs) != 1 {
		t.Fatalf("serve.cu has %d definitions of %s", len(locs), kernel)
	}
	i := locs[0][0]
	j := strings.Index(src[i:], "{")
	return src[:i+j+1] + " " + code + " " + src[i+j+1:]
}

// noopServeKernel edits kernel without changing what it computes.
func noopServeKernel(t *testing.T, src, kernel string) string {
	return injectServeKernel(t, src, kernel, "if (clock64() == -1) return;")
}

// constArgmax makes ServeArgmax output token 7 for every row.
func constArgmax(t *testing.T) string {
	return injectServeKernel(t, serveKernelsCUDA, "ServeArgmax", "if (threadIdx.x == 0) { tokens[blockIdx.x] = 7; } return;")
}

func (f *sandboxFixture) install(t *testing.T, src, label string) sandboxCandidate {
	t.Helper()
	c, err := f.b.Install(context.Background(), []byte(src), label)
	if err != nil {
		t.Fatalf("install %s: %v", label, err)
	}
	return c
}

func (f *sandboxFixture) checkPromote(t *testing.T, src, label string) sandboxCandidate {
	t.Helper()
	ctx := context.Background()
	c := f.install(t, src, label)
	r, err := f.b.Check(ctx, c)
	if err != nil {
		t.Fatalf("check %s: %v", label, err)
	}
	if !r.Passed {
		t.Fatalf("check %s: %s", label, r.Reason)
	}
	if _, err := f.b.Promote(ctx, c); err != nil {
		t.Fatalf("promote %s: %v", label, err)
	}
	return c
}

// TestKernelSandboxSwap checks that a promoted generation is what the
// step launches, through captured graphs too, that Check refuses a
// candidate that computes something else, and that Reset restores the
// original output.
func TestKernelSandboxSwap(t *testing.T) {
	f := newSandboxFixture(t, 1, false)
	ctx := context.Background()
	s := f.live[0]
	want, err := greedy(ctx, s, 0, 8, nil)
	if err != nil {
		t.Fatal(err)
	}
	if len(s.graphs) == 0 && !s.eager {
		t.Fatal("no graphs captured before the swap")
	}
	held := len(s.graphs)

	c := f.install(t, constArgmax(t), "const-argmax")
	r, err := f.b.Check(ctx, c)
	if err != nil {
		t.Fatal(err)
	}
	if r.Passed {
		t.Fatal("check passed a candidate whose argmax is constant")
	}
	t.Logf("check refused: %s", r.Reason)
	if _, err := f.b.Promote(ctx, c); err == nil {
		t.Fatal("promote accepted a candidate that failed check")
	}

	// Promote it anyway, as if it had passed, to see that the step
	// launches it, replaying recaptured graphs.
	f.b.installed.report.Passed = true
	st, err := f.b.Promote(ctx, c)
	if err != nil {
		t.Fatal(err)
	}
	if st.Recaptured != held {
		t.Errorf("recaptured %d graphs, step held %d", st.Recaptured, held)
	}
	got, err := greedy(ctx, s, 1, 8, nil)
	if err != nil {
		t.Fatal(err)
	}
	for i, tok := range got {
		if tok != 7 {
			t.Fatalf("token %d after promote = %d, want 7 (tokens %v)", i, tok, got)
		}
	}
	if _, err := f.b.Reset(ctx); err != nil {
		t.Fatal(err)
	}
	got, err = greedy(ctx, s, 0, 8, nil)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(got, want) {
		t.Errorf("tokens after reset = %v, want %v", got, want)
	}
}

// TestKernelSandboxDrain swaps generations under a running request: the
// request completes with the tokens it gets without a swap, and the
// generation it started on is unloaded afterwards.
func TestKernelSandboxDrain(t *testing.T) {
	f := newSandboxFixture(t, 1, false)
	ctx := context.Background()
	s := f.live[0]
	const n = 96
	want, err := greedy(ctx, s, 0, n, nil)
	if err != nil {
		t.Fatal(err)
	}
	f.checkPromote(t, noopServeKernel(t, serveKernelsCUDA, "ServeRMSNorm"), "a")
	a := s.kgen
	cb := f.install(t, noopServeKernel(t, serveKernelsCUDA, "ServeSwiGLU"), "b")
	if r, err := f.b.Check(ctx, cb); err != nil || !r.Passed {
		t.Fatalf("check b: %v %+v", err, r)
	}

	// A step of other requests runs just before the swap, after any
	// unload of the generation being replaced would have happened. Its
	// shape, three decode rows, has no graph yet, so it launches the
	// serving generation's kernels rather than replaying a graph.
	f.b.swapHook = func(int) error {
		rows := []serveRow{{token: 1, slot: 1, pos: 0}, {token: 1, slot: 2, pos: 0}, {token: 1, slot: 3, pos: 0}}
		_, err := s.run(ctx, rows, []int{0, 1, 2})
		return err
	}
	var wg sync.WaitGroup
	var promoteErr error
	got, err := greedy(ctx, s, 0, n, func(i int) error {
		if i == n/3 {
			wg.Add(1)
			go func() {
				defer wg.Done()
				_, promoteErr = f.b.Promote(ctx, cb)
			}()
		}
		return nil
	})
	wg.Wait()
	if err != nil {
		t.Fatalf("request across the swap: %v", err)
	}
	if promoteErr != nil {
		t.Fatal(promoteErr)
	}
	if !slices.Equal(got, want) {
		t.Errorf("tokens across the swap = %v, want %v", got, want)
	}
	if s.kgen == a {
		t.Fatal("step still serves generation a")
	}
	if _, err := a.mod.Function("ServeEmbed"); err == nil {
		t.Error("generation a's module is still loaded")
	}
}

// TestKernelSandboxAllOrNone fails the swap of the second of two steps
// and checks that both still serve the original generation.
func TestKernelSandboxAllOrNone(t *testing.T) {
	f := newSandboxFixture(t, 2, false)
	ctx := context.Background()
	orig := []*serveKernelGen{f.live[0].kgen, f.live[1].kgen}
	c := f.install(t, noopServeKernel(t, serveKernelsCUDA, "ServeEmbed"), "c")
	if r, err := f.b.Check(ctx, c); err != nil || !r.Passed {
		t.Fatalf("check: %v %+v", err, r)
	}
	injected := errors.New("injected swap failure")
	f.b.swapHook = func(i int) error {
		if i == 1 {
			return injected
		}
		return nil
	}
	st, err := f.b.Promote(ctx, c)
	if !errors.Is(err, injected) {
		t.Fatalf("promote = %v, want the injected failure", err)
	}
	if !st.RolledBack {
		t.Error("state does not report the rollback")
	}
	for i, s := range f.live {
		if s.kgen != orig[i] {
			t.Errorf("step %d serves another generation after a failed promote", i)
		}
	}
	if _, err := greedy(ctx, f.live[0], 0, 4, nil); err != nil {
		t.Errorf("step 0 after rollback: %v", err)
	}
	f.b.swapHook = nil
	if _, err := f.b.Promote(ctx, c); err != nil {
		t.Fatalf("promote without the failure: %v", err)
	}
}

// TestKernelSandboxGlobals checks that Install refuses a new or changed
// module variable and that Promote carries the host-written ones.
func TestKernelSandboxGlobals(t *testing.T) {
	f := newSandboxFixture(t, 1, true)
	ctx := context.Background()
	for _, tt := range []struct{ name, old, new, want string }{
		{"new global", "", `extern "C" __device__ unsigned serve_extra;`, "global"},
		{"type and size", `extern "C" __device__ void* serve_iket_prof = nullptr;`, `extern "C" __device__ unsigned serve_iket_prof = 0;`, "global"},
		{"entry parameters", `int* SERVE_RESTRICT tokens, int vocab) {`, `int* SERVE_RESTRICT tokens, int vocab, int extra) {`, "ServeArgmax"},
	} {
		src := serveKernelsCUDA + "\n" + tt.new + "\n"
		if tt.old != "" {
			if strings.Count(serveKernelsCUDA, tt.old) != 1 {
				t.Fatalf("%s: serve.cu lacks %q", tt.name, tt.old)
			}
			src = strings.Replace(serveKernelsCUDA, tt.old, tt.new, 1)
		}
		src = strings.ReplaceAll(src, "void* p = serve_iket_prof;", "void* p = (void*)(unsigned long long)serve_iket_prof;")
		if _, err := f.b.Install(ctx, []byte(src), tt.name); err == nil || !strings.Contains(err.Error(), tt.want) {
			t.Errorf("%s: install = %v, want a refusal naming %s", tt.name, err, tt.want)
		}
	}

	s := f.live[0]
	const sentinel = 0x5a5a_0000_1234
	setProf := func(m *cuda.Module, v uint64) error {
		return s.dev.WithContext(func() error {
			return m.WithGlobal("serve_iket_prof", func(d driver.DevicePtr, n uint) error {
				return d.CopyFromHostPtr(unsafe.Pointer(&v), 8)
			})
		})
	}
	getProf := func(m *cuda.Module) (v uint64, err error) {
		err = s.dev.WithContext(func() error {
			return m.WithGlobal("serve_iket_prof", func(d driver.DevicePtr, n uint) error {
				return d.CopyToHostPtr(unsafe.Pointer(&v), 8)
			})
		})
		return v, err
	}
	if err := setProf(s.mod, sentinel); err != nil {
		t.Fatal(err)
	}
	c := f.install(t, noopServeKernel(t, serveKernelsCUDA, "ServeEmbed"), "carry")
	if r, err := f.b.Check(ctx, c); err != nil || !r.Passed {
		t.Fatalf("check: %v %+v", err, r)
	}
	// The probe ran with the sentinel cleared; restore it on the live
	// module, which Check does not touch.
	if v, err := getProf(s.mod); err != nil || v != sentinel {
		t.Fatalf("live serve_iket_prof = %#x, %v before promote", v, err)
	}
	if _, err := f.b.Promote(ctx, c); err != nil {
		t.Fatal(err)
	}
	v, err := getProf(s.mod)
	if err != nil {
		t.Fatal(err)
	}
	if v != sentinel {
		t.Errorf("serve_iket_prof after promote = %#x, want %#x", v, sentinel)
	}
	if err := setProf(s.mod, 0); err != nil {
		t.Fatal(err)
	}
}

// TestKernelSandboxDeep plants a candidate whose decode attention ignores
// every position past 64 and checks that CheckDeep refuses it, and passes
// a candidate that computes the same thing. Check attends 25 positions and
// cannot see the difference; the test logs what it reports.
func TestKernelSandboxDeep(t *testing.T) {
	f := newSandboxFixture(t, 1, false)
	ctx := context.Background()
	const anchor = "        bool ok = p < n;\n"
	if strings.Count(serveKernelsCUDA, anchor) != 1 {
		t.Fatalf("serve.cu has %d decode attention position guards", strings.Count(serveKernelsCUDA, anchor))
	}
	short := strings.Replace(serveKernelsCUDA, anchor, "        bool ok = p < n && lo + p < 64;\n", 1)

	c := f.install(t, short, "short-attention")
	r, err := f.b.Check(ctx, c)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("check (%d positions, %v): passed %t %s", r.Positions, r.Probe, r.Passed, r.Reason)
	r, err = f.b.CheckDeep(ctx, c)
	if err != nil {
		t.Fatal(err)
	}
	if r.Passed {
		t.Fatalf("deep check (%d positions) passed a candidate that ignores positions past 64", r.Positions)
	}
	t.Logf("deep check (%d positions, %v) refused: %s", r.Positions, r.Probe, r.Reason)

	c = f.install(t, noopServeKernel(t, serveKernelsCUDA, "ServeRMSNorm"), "noop")
	if r, err = f.b.CheckDeep(ctx, c); err != nil {
		t.Fatal(err)
	}
	if !r.Passed {
		t.Fatalf("deep check refused a candidate that computes the same thing: %s", r.Reason)
	}
	if want := deepProbe(f.b.probe).positions(); r.Positions != want || !r.Deep {
		t.Errorf("deep check report: deep %t, %d positions, want %d", r.Deep, r.Positions, want)
	}
	t.Logf("deep check (%d positions) passed no-op: %v", r.Positions, r.Probe)
}

// TestKernelSandboxTargetedProbe edits one entry that only one probe shape
// launches and checks that Check reports that entry and Time times only
// that shape.
func TestKernelSandboxTargetedProbe(t *testing.T) {
	f := newSandboxFixture(t, 1, false)
	ctx := context.Background()
	// Build the probe with a first check, then ask it which entries each
	// probe shape launches.
	c := f.install(t, noopServeKernel(t, serveKernelsCUDA, "ServeEmbed"), "warm")
	if _, err := f.b.Check(ctx, c); err != nil {
		t.Fatal(err)
	}
	p := f.b.probe
	n := sandboxShortProbe.promptLen
	decode, err := p.launchedKernels([]serveRow{{token: 1, slot: 0, pos: n}}, []int{0})
	if err != nil {
		t.Fatal(err)
	}
	chunk := min(n, max(1, p.prefillRows))
	rows := make([]serveRow, chunk)
	for i := range rows {
		rows[i] = serveRow{token: 1, slot: 0, pos: i, prompt: true}
	}
	prompt, err := p.launchedKernels(rows, []int{chunk - 1})
	if err != nil {
		t.Fatal(err)
	}
	var only string
	var onlyRows int
	for _, name := range serveEntryNames() {
		switch {
		case decode[name] && !prompt[name]:
			only, onlyRows = name, 1
		case prompt[name] && !decode[name]:
			only, onlyRows = name, chunk
		}
		if only != "" {
			break
		}
	}
	if only == "" {
		t.Skipf("every entry is launched by both probe shapes or neither (decode %v, prompt %v)", decode, prompt)
	}
	c = f.install(t, noopServeKernel(t, serveKernelsCUDA, only), "targeted")
	r, err := f.b.Check(ctx, c)
	if err != nil {
		t.Fatal(err)
	}
	if !r.Passed {
		t.Fatalf("check: %s", r.Reason)
	}
	if len(r.Shapes) != 0 {
		t.Errorf("check timed shapes %+v, want none until Time", r.Shapes)
	}
	if r, err = f.b.Time(ctx, c); err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(r.Changed, []string{only}) {
		t.Errorf("changed = %v, want [%s]", r.Changed, only)
	}
	if len(r.Shapes) != 1 || r.Shapes[0].Rows != onlyRows {
		t.Errorf("timed shapes %+v, want only the %d-row shape", r.Shapes, onlyRows)
	}
	t.Logf("%s: %+v", only, r.Shapes)
}

func TestServeEntryNames(t *testing.T) {
	names := serveEntryNames()
	if len(names) != reflect.TypeFor[serveKernels]().NumField() {
		t.Fatalf("serveEntryNames = %v, want one per serveKernels field", names)
	}
	if !slices.Contains(names, "ServeArgmax") {
		t.Errorf("serveEntryNames = %v, lacks ServeArgmax", names)
	}
}
