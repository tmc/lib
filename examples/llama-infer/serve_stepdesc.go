//go:build !tpu

package main

import (
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"slices"
	"sort"
	"strings"
	"time"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
	"github.com/tmc/lib/nvidia/x/tile/mega"
)

// Flags of the descriptor-driven serving step. With none set, serving runs
// exactly as it does without them.
var (
	serveDescriptorsFlag = flag.Bool("serve-descriptors", false,
		"drive each bfloat16 serving step only through its step descriptor")
	serveDescriptorLogFlag = flag.String("serve-descriptor-log", "",
		"append every step descriptor and its result to this file (implies -serve-descriptors)")
	serveDescriptorLogMaxFlag = flag.Int64("serve-descriptor-log-max-bytes", 256<<20,
		"rotate the descriptor log once a file passes this size")
	serveDescriptorLogKeepFlag = flag.Int("serve-descriptor-log-keep", 4,
		"rotated descriptor log files to keep besides the current one")
)

// serveDescriptorOptions are the startup settings of descriptor-driven
// serving.
type serveDescriptorOptions struct {
	enabled  bool
	logPath  string
	maxBytes int64
	keep     int
}

func serveDescriptorOptionsFromFlags() serveDescriptorOptions {
	return serveDescriptorOptions{
		enabled:  *serveDescriptorsFlag || *serveDescriptorLogFlag != "",
		logPath:  *serveDescriptorLogFlag,
		maxBytes: *serveDescriptorLogMaxFlag,
		keep:     *serveDescriptorLogKeepFlag,
	}
}

// A serveStepControl is a step's settings as its descriptor states them.
// runWith takes them from it instead of from the step or the process.
type serveStepControl struct {
	eager       bool
	correlating func() bool
	graphKey    uint64
}

// serveLiveCorrelating reports whether the process is pushing profiler
// correlation ranges now. Only the live path and the planner call it.
func serveLiveCorrelating() bool {
	return cudaprof.CorrelationDisposition() != cudaprof.CorrelationOff
}

func serveCorrelateOn() bool  { return true }
func serveCorrelateOff() bool { return false }

// serveStepControlOf returns the settings d states for its step.
func serveStepControlOf(d *mega.Descriptor) *serveStepControl {
	c := &serveStepControl{eager: d.Flags&mega.Eager != 0, correlating: serveCorrelateOff, graphKey: d.GraphKey}
	if d.Flags&mega.Correlate != 0 {
		c.correlating = serveCorrelateOn
	}
	return c
}

// serveGraphKey returns the graph key of a step padded to rows rows with
// outputs output rows, singles rows attended one at a time, and attention
// tiles if tiles is set: the key of the step's captured graph.
func serveGraphKey(rows, outputs, singles int, tiles bool) uint64 {
	return mega.Geometry{Rows: rows, Outputs: outputs, Singles: singles, Tiles: tiles}.Key()
}

// checkGraphKey reports whether key, a descriptor's graph key, names sh,
// the geometry the executor laid the step's rows out in.
func checkGraphKey(key uint64, sh serveShape) error {
	if k := serveGraphKey(sh.rows, sh.outputs, sh.singles, sh.tiles); k != key {
		return fmt.Errorf("serve step: graph key %#x, rows lay out as %#x", key, k)
	}
	return nil
}

// servePlanGraphKey returns the graph key of a step of rows with outputs
// output rows, grouping rows into attention tiles of up to tile rows as
// the executor's layout does when tiled is set.
func servePlanGraphKey(rows []mega.Row, outputs int, tiled bool, tile int) uint64 {
	if !tiled {
		tile = 0
	}
	return mega.Layout(rows, outputs, tile).Key()
}

// A serveDescPlanner writes the descriptor of each serving step. It holds
// every setting the executor applies per step; the executor reads them only
// from the descriptors it is given.
type serveDescPlanner struct {
	eager bool // LLAMA_SERVE_EAGER at startup
	trace bool // whether the executor was built with in-kernel tracing
	tiled bool
	tile  int
	// correlating reads the profiler's correlation state for each step.
	correlating func() bool

	epoch uint64
	step  uint64
	desc  mega.Descriptor
	log   *mega.Log
}

// flags returns the settings of the next step.
func (p *serveDescPlanner) flags() mega.Flags {
	var f mega.Flags
	if p.eager {
		f |= mega.Eager
	}
	if p.trace {
		f |= mega.Trace
	}
	if p.correlating != nil && p.correlating() {
		f |= mega.Correlate
	}
	return f
}

// plan returns the descriptor of a step over rows producing the next token
// of the rows listed in outputs. The descriptor is reused by the next call.
func (p *serveDescPlanner) plan(rows []mega.Row, outputs []int) (*mega.Descriptor, error) {
	p.step++
	d := &p.desc
	d.Header = mega.Header{Epoch: p.epoch, StepID: p.step, Flags: p.flags()}
	d.SetActive(0, uint32(len(rows)))
	d.Rows = append(d.Rows[:0], rows...)
	d.Outputs = d.Outputs[:0]
	for _, o := range outputs {
		if o < 0 || o >= len(rows) {
			return nil, fmt.Errorf("serve descriptor: output row %d of %d", o, len(rows))
		}
		d.Outputs = append(d.Outputs, uint32(o))
	}
	d.GraphKey = servePlanGraphKey(rows, len(outputs), p.tiled, p.tile)
	if err := d.Validate(); err != nil {
		return nil, fmt.Errorf("serve descriptor: %w", err)
	}
	return d, nil
}

// record logs a step's descriptor and what the executor returned for it.
func (p *serveDescPlanner) record(d *mega.Descriptor, next []int32, err error) error {
	if p.log == nil {
		return nil
	}
	r := mega.Result{StepID: d.StepID, Failed: err != nil}
	if err == nil {
		r.Tokens = next
	}
	if err := p.log.WriteStep(d, r); err != nil {
		return fmt.Errorf("serve descriptor log: %w", err)
	}
	return nil
}

func (p *serveDescPlanner) close() error {
	if p == nil || p.log == nil {
		return nil
	}
	err := p.log.Close()
	p.log = nil
	return err
}

// serveDescSettings is the settings snapshot a descriptor log records at
// startup: the serving step's construction settings and the environment
// that configures serving.
type serveDescSettings struct {
	Slots       int               `json:"slots"`
	MaxRows     int               `json:"max_rows"`
	PrefillRows int               `json:"prefill_rows"`
	Eager       bool              `json:"eager"`
	Tiled       bool              `json:"tiled"`
	FP8         bool              `json:"fp8"`
	NVFP4KV     bool              `json:"nvfp4_kv,omitempty"`
	Trace       bool              `json:"trace"`
	MaxSeqLen   int               `json:"max_seq_len"`
	Env         map[string]string `json:"env,omitempty"`
}

// serveSettingsEnv returns the environment variables that configure
// serving and profiling.
func serveSettingsEnv(environ []string) map[string]string {
	env := map[string]string{}
	for _, kv := range environ {
		k, v, _ := strings.Cut(kv, "=")
		if strings.HasPrefix(k, "LLAMA_") || strings.HasPrefix(k, "CUDAPROF_") {
			env[k] = v
		}
	}
	return env
}

// compatible reports why a log recorded under s cannot be replayed on an
// executor built with t, or nil if it can. The environment is not compared:
// what it configured is in the other fields.
func (s serveDescSettings) compatible(t serveDescSettings) error {
	var diffs []string
	for _, f := range []struct {
		name string
		a, b any
	}{
		{"slots", s.Slots, t.Slots},
		{"max_rows", s.MaxRows, t.MaxRows},
		{"tiled", s.Tiled, t.Tiled},
		{"fp8", s.FP8, t.FP8},
		{"nvfp4_kv", s.NVFP4KV, t.NVFP4KV},
		{"trace", s.Trace, t.Trace},
		{"max_seq_len", s.MaxSeqLen, t.MaxSeqLen},
	} {
		if f.a != f.b {
			diffs = append(diffs, fmt.Sprintf("%s %v, executor %v", f.name, f.a, f.b))
		}
	}
	if len(diffs) > 0 {
		return fmt.Errorf("settings differ: %s", strings.Join(diffs, "; "))
	}
	return nil
}

// serveModelHash identifies a model by its configuration and the headers
// of its safetensors files: tensor names, dtypes, shapes and offsets, and
// each file's size. It reads no weight bytes, so two checkpoints that
// differ only in weight values hash the same.
func serveModelHash(dir string, cfg ModelConfig) (string, error) {
	h := sha256.New()
	js, err := json.Marshal(cfg)
	if err != nil {
		return "", fmt.Errorf("model hash: %w", err)
	}
	h.Write(js)
	if dir != "" {
		files, err := filepath.Glob(filepath.Join(dir, "*.safetensors"))
		if err != nil {
			return "", fmt.Errorf("model hash: %w", err)
		}
		if len(files) == 0 {
			return "", fmt.Errorf("model hash: no safetensors files in %s", dir)
		}
		sort.Strings(files)
		for _, name := range files {
			if err := hashSafetensorsHeader(h, name); err != nil {
				return "", fmt.Errorf("model hash: %w", err)
			}
		}
	}
	return "sha256:" + hex.EncodeToString(h.Sum(nil)), nil
}

// maxSafetensorsHeader bounds the header serveModelHash reads.
const maxSafetensorsHeader = 100 << 20

func hashSafetensorsHeader(w io.Writer, name string) error {
	f, err := os.Open(name)
	if err != nil {
		return err
	}
	defer f.Close()
	fi, err := f.Stat()
	if err != nil {
		return err
	}
	var n [8]byte
	if _, err := io.ReadFull(f, n[:]); err != nil {
		return fmt.Errorf("%s: read header size: %w", name, err)
	}
	size := binary.LittleEndian.Uint64(n[:])
	if size > maxSafetensorsHeader || int64(size) > fi.Size()-8 {
		return fmt.Errorf("%s: header of %d bytes in a file of %d", name, size, fi.Size())
	}
	fmt.Fprintf(w, "%s\x00%d\x00", filepath.Base(name), fi.Size())
	if _, err := io.CopyN(w, f, int64(size)); err != nil {
		return fmt.Errorf("%s: read header: %w", name, err)
	}
	return nil
}

// newServeDescPreamble returns the preamble of a descriptor log.
func newServeDescPreamble(modelHash string, settings serveDescSettings) (mega.Preamble, error) {
	js, err := json.Marshal(settings)
	if err != nil {
		return mega.Preamble{}, fmt.Errorf("serve descriptor settings: %w", err)
	}
	return mega.Preamble{ModelHash: modelHash, Settings: js, StartUnixNano: time.Now().UnixNano()}, nil
}

// checkServeDescPreamble reports whether a log with preamble p can be
// replayed on a model with hash modelHash and an executor built with
// settings.
func checkServeDescPreamble(p mega.Preamble, modelHash string, settings serveDescSettings) error {
	if p.ModelHash != modelHash {
		return fmt.Errorf("log model %s, executor model %s", p.ModelHash, modelHash)
	}
	var logged serveDescSettings
	if err := json.Unmarshal(p.Settings, &logged); err != nil {
		return fmt.Errorf("log settings: %w", err)
	}
	return logged.compatible(settings)
}

// serveReplayFiles returns the files of a rotated descriptor log at path,
// oldest first.
func serveReplayFiles(path string) ([]string, error) {
	files := []string{path}
	for i := 1; ; i++ {
		name := fmt.Sprintf("%s.%d", path, i)
		if _, err := os.Stat(name); err != nil {
			if errors.Is(err, os.ErrNotExist) {
				break
			}
			return nil, err
		}
		files = append(files, name)
	}
	slices.Reverse(files)
	return files, nil
}
