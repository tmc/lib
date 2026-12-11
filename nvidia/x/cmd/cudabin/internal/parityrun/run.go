package parityrun

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"slices"
	"sort"
	"strconv"
	"strings"
	"sync/atomic"
	"time"

	"github.com/tmc/lib/nvidia/x/cmd/cudabin/internal/paritydriver"
	"github.com/tmc/lib/nvidia/x/cuda/lock"
)

// DefaultRunTimeout bounds one driver process when Options.RunTimeout is
// zero. It covers a cold load_inline build.
const DefaultRunTimeout = 30 * time.Minute

// runtimeEnv lists the variables the runner passes from its own
// environment, besides a subject's pinned env. driver.py documents the
// same list.
var runtimeEnv = []string{"PATH", "HOME", "CUDA_HOME", "TORCH_EXTENSIONS_DIR", "CUDA_VISIBLE_DEVICES"}

// pythonInjected lists variables the Python runtime may add to its own
// environment before the driver reads it (PEP 538 locale coercion).
var pythonInjected = []string{"LC_CTYPE"}

// Options configures a Runner.
type Options struct {
	// Python is the runtime interpreter. It is run with -I.
	Python string
	// CUDAHome is the CUDA toolkit load_inline uses. Its bin directory
	// goes first on PATH.
	CUDAHome string
	// WorkDir holds case directories and logs. If empty, the runner
	// makes a private directory under the default temporary directory.
	WorkDir string
	// TorchExtDir is the torch extension cache. If empty, it is
	// WorkDir/ext.
	TorchExtDir string
	// RunTimeout bounds each driver process; zero means
	// DefaultRunTimeout.
	RunTimeout time.Duration
	// Files supplies programs by digest.
	Files Files
	// EnvOverride replaces or adds variables in every subject's pinned
	// env. It exists to plant mutants; a verifier never sets it.
	EnvOverride map[string]string
	// CheckLock is called before every GPU run. If nil, the runner
	// requires an inherited gpu-lock (GPU_LOCK_HELD).
	CheckLock func() error
	// Log, if set, receives one line per run.
	Log io.Writer

	// Command, if set, is the interpreter command line, run in place of
	// Python; the driver's arguments follow it.
	Command []string

	// driver overrides the driver path, for tests.
	driver string
}

// A Runner runs subjects and oracles. Close removes the private files
// it made.
type Runner struct {
	opts    Options
	driver  string
	cleanup []func()
	seq     atomic.Int64
}

// New returns a Runner with the embedded driver installed.
func New(opts Options) (*Runner, error) {
	r := &Runner{opts: opts}
	if r.opts.RunTimeout == 0 {
		r.opts.RunTimeout = DefaultRunTimeout
	}
	if r.opts.CheckLock == nil {
		// Default GPU lock admission is handled via lock.Ensure in run().
	}
	if r.opts.WorkDir == "" {
		d, err := os.MkdirTemp("", "parityrun-")
		if err != nil {
			return nil, fmt.Errorf("parity runner: %w", err)
		}
		r.opts.WorkDir = d
		r.cleanup = append(r.cleanup, func() { os.RemoveAll(d) })
	}
	if r.opts.TorchExtDir == "" {
		r.opts.TorchExtDir = filepath.Join(r.opts.WorkDir, "ext")
	}
	if opts.driver != "" {
		r.driver = opts.driver
	} else {
		p, cleanup, err := paritydriver.Install(r.opts.WorkDir)
		if err != nil {
			r.Close()
			return nil, err
		}
		r.driver = p
		r.cleanup = append(r.cleanup, cleanup)
	}
	return r, nil
}

// Close removes the runner's private files.
func (r *Runner) Close() error {
	for i := len(r.cleanup) - 1; i >= 0; i-- {
		r.cleanup[i]()
	}
	r.cleanup = nil
	return nil
}

// DriverDigest returns the digest of the driver the runner uses.
func (r *Runner) DriverDigest() string {
	if r.opts.driver != "" {
		data, err := os.ReadFile(r.opts.driver)
		if err != nil {
			return ""
		}
		return Digest(data)
	}
	return paritydriver.Digest()
}

// RunSubject runs s on c for s.Calls calls in one fresh process and
// returns the outputs per call (1-based).
func (r *Runner) RunSubject(ctx context.Context, s Subject, c Case) (map[int][]Tensor, *Info, error) {
	if s.Calls < 1 {
		return nil, nil, fmt.Errorf("subject %s: calls %d, want at least 1", s.ID, s.Calls)
	}
	if len(s.Init) == 0 {
		return nil, nil, fmt.Errorf("subject %s: no init", s.ID)
	}
	src, err := port(r.opts.Files, &s)
	if err != nil {
		return nil, nil, err
	}
	env := mergeEnv(s.Env, r.opts.EnvOverride)
	args := []string{"subject", "--entry", s.Entry, "--init", string(s.Init),
		"--calls", strconv.Itoa(s.Calls), "--device", "cuda:0"}
	info, outs, err := r.run(ctx, "subject", s.ID, s.Hint, src, env, args, c, s.Outputs, s.Calls, s.Runtime, true)
	if err != nil {
		return nil, nil, err
	}
	return outs, info, nil
}

// RunOracle runs o on c and returns its outputs.
func (r *Runner) RunOracle(ctx context.Context, o Oracle, c Case) ([]Tensor, *Info, error) {
	src, err := fetch(r.opts.Files, o.SHA256)
	if err != nil {
		return nil, nil, fmt.Errorf("oracle %s: %w", o.ID, err)
	}
	dev := "cuda:0"
	switch o.Device {
	case "gpu":
	case "cpu":
		dev = "cpu"
	default:
		return nil, nil, fmt.Errorf("oracle %s: device %q, want gpu or cpu", o.ID, o.Device)
	}
	args := []string{"oracle", "--entry", o.Entry, "--device", dev}
	if o.Init != nil {
		args = append(args, "--init", string(o.Init))
	}
	info, outs, err := r.run(ctx, "oracle", o.ID, o.Hint, src, nil, args, c, o.Outputs, 1, o.Runtime, dev != "cpu")
	if err != nil {
		return nil, nil, err
	}
	return outs[1], info, nil
}

var unsafeName = regexp.MustCompile(`[^A-Za-z0-9._-]+`)

// run writes the program and the case into a fresh directory, runs the
// driver, and checks and reads what it wrote.
func (r *Runner) run(ctx context.Context, mode, id, hint string, src []byte, env map[string]string, args []string,
	c Case, outputs []Output, calls int, pin Runtime, gpu bool) (*Info, map[int][]Tensor, error) {
	what := fmt.Sprintf("%s %s on %s", mode, id, c.ID)
	if gpu {
		if r.opts.CheckLock != nil {
			if err := r.opts.CheckLock(); err != nil {
				return nil, nil, fmt.Errorf("%s: %w", what, err)
			}
		} else {
			lease, err := lock.Ensure(ctx, lock.WithLabel("parityrun"))
			if err != nil {
				return nil, nil, fmt.Errorf("%s: acquire gpu lock: %w", what, err)
			}
			defer lease.Close()
		}
	}
	if len(outputs) == 0 {
		return nil, nil, fmt.Errorf("%s: no outputs declared", what)
	}
	runs := filepath.Join(r.opts.WorkDir, "runs")
	if err := os.MkdirAll(runs, 0o755); err != nil {
		return nil, nil, err
	}
	dir, err := os.MkdirTemp(runs, fmt.Sprintf("%04d-%s-%s-%s-", r.seq.Add(1),
		mode, unsafeName.ReplaceAllString(id, "_"), unsafeName.ReplaceAllString(c.ID, "_")))
	if err != nil {
		return nil, nil, fmt.Errorf("%s: fresh case dir: %w", what, err)
	}
	name := filepath.Base(hint)
	if name == "" || name == "." || name == "/" || !strings.HasSuffix(name, ".py") {
		name = "program.py"
	}
	prog := filepath.Join(dir, "src", unsafeName.ReplaceAllString(name, "_"))
	if err := writeFile(prog, src); err != nil {
		return nil, nil, err
	}
	caseDir := filepath.Join(dir, "case")
	if err := writeCase(caseDir, c, outputs); err != nil {
		return nil, nil, fmt.Errorf("%s: %w", what, err)
	}

	cmdEnv, err := r.environ(env)
	if err != nil {
		return nil, nil, fmt.Errorf("%s: %w", what, err)
	}
	argv := append([]string{"-I", r.driver}, args...)
	argv = append(argv, "--file", prog, "--case", caseDir)
	start := time.Now()
	logPath := filepath.Join(dir, "driver.log")
	runErr := r.exec(ctx, argv, cmdEnv, logPath)
	if r.opts.Log != nil {
		fmt.Fprintf(r.opts.Log, "parityrun: %s: %.1fs err=%v\n", what, time.Since(start).Seconds(), runErr)
	}

	info, infoErr := readInfo(filepath.Join(caseDir, "run.json"))
	if runErr != nil {
		msg := runErr.Error()
		if infoErr == nil && info.ErrorType != "" {
			msg += ": " + info.ErrorType
		}
		return nil, nil, fmt.Errorf("%s: %s (log %s)%s", what, msg, logPath, logTail(logPath))
	}
	if infoErr != nil {
		return nil, nil, fmt.Errorf("%s: %w (log %s)", what, infoErr, logPath)
	}
	if err := checkInfo(info, mode, calls, cmdEnv, r.DriverDigest()); err != nil {
		return nil, nil, fmt.Errorf("%s: %w", what, err)
	}
	if err := checkRuntime(pin, info.Runtime()); err != nil {
		return nil, nil, fmt.Errorf("%s: %w", what, err)
	}
	outs, err := readOutputs(caseDir, info, outputs, calls)
	if err != nil {
		return nil, nil, fmt.Errorf("%s: %w", what, err)
	}
	info.Env = make(map[string]string, len(cmdEnv))
	for _, kv := range cmdEnv {
		k, v, _ := strings.Cut(kv, "=")
		info.Env[k] = v
	}
	return info, outs, nil
}

// environ builds the driver's environment from empty.
func (r *Runner) environ(pinned map[string]string) ([]string, error) {
	env := make(map[string]string)
	for _, k := range runtimeEnv {
		if v, ok := os.LookupEnv(k); ok {
			env[k] = v
		}
	}
	if r.opts.CUDAHome != "" {
		env["CUDA_HOME"] = r.opts.CUDAHome
	}
	var path []string
	if h := env["CUDA_HOME"]; h != "" {
		path = append(path, filepath.Join(h, "bin"))
	}
	if r.opts.Python != "" && filepath.IsAbs(r.opts.Python) {
		path = append(path, filepath.Dir(r.opts.Python))
	}
	if p := env["PATH"]; p != "" {
		path = append(path, p)
	}
	env["PATH"] = strings.Join(path, string(os.PathListSeparator))
	env["TORCH_EXTENSIONS_DIR"] = r.opts.TorchExtDir
	for k, v := range pinned {
		if slices.Contains(runtimeEnv, k) {
			return nil, fmt.Errorf("pinned env sets runtime variable %s", k)
		}
		env[k] = v
	}
	out := make([]string, 0, len(env))
	for k, v := range env {
		out = append(out, k+"="+v)
	}
	sort.Strings(out)
	return out, nil
}

func (r *Runner) exec(ctx context.Context, argv, env []string, logPath string) error {
	ctx, cancel := context.WithTimeout(ctx, r.opts.RunTimeout)
	defer cancel()
	cmdline := r.opts.Command
	if cmdline == nil {
		python := r.opts.Python
		if python == "" {
			python = "python3"
		}
		cmdline = []string{python}
	}
	log, err := os.Create(logPath)
	if err != nil {
		return err
	}
	defer log.Close()
	cmd := exec.CommandContext(ctx, cmdline[0], append(slices.Clone(cmdline[1:]), argv...)...)
	cmd.Env = env
	cmd.Dir = filepath.Dir(logPath)
	cmd.Stdout = log
	cmd.Stderr = log
	setProcessGroup(cmd)
	cmd.WaitDelay = 10 * time.Second
	err = cmd.Run()
	if ctx.Err() == context.DeadlineExceeded {
		return fmt.Errorf("timeout after %v", r.opts.RunTimeout)
	}
	if err != nil {
		return fmt.Errorf("driver failed: %w", err)
	}
	return nil
}

func logTail(path string) string {
	data, err := os.ReadFile(path)
	if err != nil || len(data) == 0 {
		return ""
	}
	if len(data) > 1500 {
		data = data[len(data)-1500:]
	}
	return "\n" + string(bytes.TrimRight(data, "\n"))
}

func writeFile(path string, data []byte) error {
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return err
	}
	return os.WriteFile(path, data, 0o644)
}

type caseFile struct {
	Dims    map[string]int64 `json:"dims"`
	Inputs  []Tensor         `json:"inputs"`
	Outputs []caseOutput     `json:"outputs"`
}

type caseOutput struct {
	Name string `json:"name"`
}

func writeCase(dir string, c Case, outputs []Output) error {
	cf := caseFile{Dims: c.Dims, Inputs: c.Inputs}
	if cf.Dims == nil {
		cf.Dims = map[string]int64{}
	}
	for _, t := range c.Inputs {
		n, err := byteSize(t.DType, t.Shape)
		if err != nil {
			return fmt.Errorf("input %s: %w", t.Name, err)
		}
		if int64(len(t.Data)) != n {
			return fmt.Errorf("input %s: %d bytes, want %d", t.Name, len(t.Data), n)
		}
		if t.SHA256 != "" && Digest(t.Data) != t.SHA256 {
			return fmt.Errorf("input %s: bytes do not match %s", t.Name, t.SHA256)
		}
		if err := writeFile(filepath.Join(dir, "in", t.Name+".bin"), t.Data); err != nil {
			return err
		}
	}
	for _, o := range outputs {
		cf.Outputs = append(cf.Outputs, caseOutput{Name: o.Name})
	}
	data, err := json.MarshalIndent(cf, "", " ")
	if err != nil {
		return err
	}
	return writeFile(filepath.Join(dir, "case.json"), append(data, '\n'))
}

func readInfo(path string) (*Info, error) {
	data, err := os.ReadFile(path)
	if errors.Is(err, os.ErrNotExist) {
		return nil, errors.New("driver wrote no run.json")
	}
	if err != nil {
		return nil, err
	}
	var info Info
	if err := json.Unmarshal(data, &info); err != nil {
		return nil, fmt.Errorf("run.json: %w", err)
	}
	return &info, nil
}

func checkInfo(info *Info, mode string, calls int, env []string, driver string) error {
	if info.Exit != 0 {
		return fmt.Errorf("run.json exit %d: %s", info.Exit, info.ErrorType)
	}
	if info.DriverVersion != paritydriver.Version {
		return fmt.Errorf("run.json driver_version %q, want %q", info.DriverVersion, paritydriver.Version)
	}
	if info.DriverSHA256 != driver {
		return fmt.Errorf("run.json driver_sha256 %s, want %s", info.DriverSHA256, driver)
	}
	if info.Mode != mode {
		return fmt.Errorf("run.json mode %q, want %q", info.Mode, mode)
	}
	if info.Calls != calls {
		return fmt.Errorf("run.json calls %d, want %d", info.Calls, calls)
	}
	passed := make(map[string]bool)
	for _, kv := range env {
		k, _, _ := strings.Cut(kv, "=")
		passed[k] = true
	}
	for _, k := range info.EnvKeys {
		if !passed[k] && !slices.Contains(pythonInjected, k) {
			return fmt.Errorf("driver saw environment variable %s the runner did not pass", k)
		}
	}
	return nil
}

func readOutputs(caseDir string, info *Info, outputs []Output, calls int) (map[int][]Tensor, error) {
	res := make(map[int][]Tensor)
	for call := 1; call <= calls; call++ {
		recs := info.Outputs[strconv.Itoa(call)]
		byName := make(map[string]Tensor)
		for _, t := range recs {
			byName[t.Name] = t
		}
		for _, o := range outputs {
			rec, ok := byName[o.Name]
			if !ok {
				return nil, fmt.Errorf("call %d: missing output %s in run.json", call, o.Name)
			}
			if o.DType != "" && rec.DType != o.DType {
				return nil, fmt.Errorf("call %d: output %s has dtype %s, want %s", call, o.Name, rec.DType, o.DType)
			}
			if o.Shape != nil && !slices.Equal(rec.Shape, o.Shape) {
				return nil, fmt.Errorf("call %d: output %s has shape %v, want %v", call, o.Name, rec.Shape, o.Shape)
			}
			data, err := os.ReadFile(filepath.Join(caseDir, "out", strconv.Itoa(call), o.Name+".bin"))
			if err != nil {
				return nil, fmt.Errorf("call %d: missing output %s: %w", call, o.Name, err)
			}
			n, err := byteSize(rec.DType, rec.Shape)
			if err != nil {
				return nil, fmt.Errorf("call %d: output %s: %w", call, o.Name, err)
			}
			if int64(len(data)) != n {
				return nil, fmt.Errorf("call %d: output %s has %d bytes, want %d", call, o.Name, len(data), n)
			}
			if d := Digest(data); d != rec.SHA256 {
				return nil, fmt.Errorf("call %d: output %s has digest %s, run.json records %s", call, o.Name, d, rec.SHA256)
			}
			rec.Data = data
			res[call] = append(res[call], rec)
		}
	}
	return res, nil
}

// mergeEnv returns a copy of base with over applied.
func mergeEnv(base, over map[string]string) map[string]string {
	m := make(map[string]string, len(base)+len(over))
	for k, v := range base {
		m[k] = v
	}
	for k, v := range over {
		m[k] = v
	}
	return m
}
