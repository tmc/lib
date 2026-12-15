// Package parity provides a hermetic Go test harness, hash-bound receipt
// validation, Linux /proc memory sampling, and an ergonomics-hardened agent
// renderer over [github.com/tmc/lib/nvidia/x/obs/cudaprof/diff].
package parity

import (
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"os"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/diff"
)

// PresetParity is the capture preset name for hermetic parity-gated runs.
const PresetParity = "parity"

// Receipt is an inline hash-bound correctness proof for a profiled run.
type Receipt struct {
	diff.ParityInput
	GitSHA        string   `json:"git_sha,omitempty"`
	GitDirty      bool     `json:"git_dirty,omitempty"`
	OverrideFlags []string `json:"override_flags,omitempty"`
	ProcessWallMS float64  `json:"process_wall_ms"`
}

// Config controls a hermetic parity-gated capture and diff run.
type Config struct {
	Preset, BinaryPath, BinarySHA256, PromptSHA256, CapturePath, CaptureSHA256, GitSHA string
	PromptData                                                                         []byte
	GitDirty, AllowMTimeOnly, UnifiedMemory, DisableMemSampler, RequireFinalize        bool
	OverrideFlags                                                                      []string
	MemFloorGiB                                                                        *float64
	SampleInterval                                                                     time.Duration
	FinalizeFunc                                                                       func() bool
}

// SHA256Bytes returns the lowercase hex SHA-256 digest of b.
func SHA256Bytes(b []byte) string { sum := sha256.Sum256(b); return hex.EncodeToString(sum[:]) }

// SHA256File computes the lowercase hex SHA-256 digest of path.
func SHA256File(path string) (string, error) { b, err := os.ReadFile(path); return SHA256Bytes(b), err }

// CaptureArgs returns the deterministic capture flags for cfg.
func CaptureArgs(cfg Config) []string {
	args := []string{"--preset=" + orDefault(cfg.Preset, PresetParity)}
	if cfg.CapturePath != "" {
		return append(args, "-o", cfg.CapturePath)
	}
	return args
}

// ValidateReceipt converts r into a diff.ParityInput, enforcing hash binding
// and rejecting 60s mtime-only matching when strict is true.
func ValidateReceipt(r *Receipt, expBin, expPrompt, expCap string, strict bool) *diff.ParityInput {
	if r == nil {
		return &diff.ParityInput{Status: diff.StatusUnmeasured, Detail: "no parity receipt attached", HowToMeasure: "attach hash-bound parity.Receipt via parity.RecordAndDiff"}
	}
	out := r.ParityInput
	out.Status, out.BinarySHA256, out.PromptSHA256, out.CaptureSHA256 = diff.StatusMeasured, strings.TrimSpace(out.BinarySHA256), strings.TrimSpace(out.PromptSHA256), strings.TrimSpace(out.CaptureSHA256)
	if !strict {
		return &out
	}
	if out.MTimeOnly {
		out.Passed, out.Detail = false, "mtime-only parity receipt rejected in strict mode"
		return &out
	}
	for _, c := range [3]struct{ name, got, want string }{{"binary_sha256", out.BinarySHA256, expBin}, {"prompt_sha256", out.PromptSHA256, expPrompt}, {"capture_sha256", out.CaptureSHA256, expCap}} {
		if c.got == "" {
			out.Passed, out.Detail = false, "missing required hash-bound receipt field: "+c.name
			return &out
		}
		if c.want != "" && c.got != c.want {
			out.Passed, out.Detail = false, c.name+" mismatch between receipt and snapshot"
			return &out
		}
	}
	return &out
}

// RecordAndDiff runs fn in a hermetic Go test harness and returns diff.Compare(base, prev, cand).
func RecordAndDiff(tb testing.TB, base, prev *diff.Snapshot, cfg Config, fn func() (*diff.Snapshot, *Receipt, error)) (*diff.Diff, *diff.Snapshot) {
	tb.Helper()
	d, cand, err := RunAndDiff(base, prev, cfg, fn)
	if err != nil {
		tb.Fatalf("parity.RecordAndDiff: %v", err)
	}
	return d, cand
}

// RunAndDiff is the non-testing.TB core of RecordAndDiff.
func RunAndDiff(base, prev *diff.Snapshot, cfg Config, fn func() (*diff.Snapshot, *Receipt, error)) (*diff.Diff, *diff.Snapshot, error) {
	if fn == nil {
		return nil, nil, errors.New("nil run function")
	}
	var sampler *MemSampler
	if !cfg.DisableMemSampler {
		sampler = NewMemSampler(os.Getpid(), cfg.SampleInterval)
		sampler.Start()
	}
	start := time.Now()
	cand, r, err := fn()
	wall := float64(time.Since(start).Nanoseconds()) / 1e6
	var sampled diff.MemoryInput
	if sampler != nil {
		sampled = sampler.Stop()
	}
	if err != nil {
		return nil, nil, fmt.Errorf("run candidate: %w", err)
	}
	if cand == nil {
		cand = &diff.Snapshot{}
	}
	for _, f := range [2]struct {
		dst          *string
		preset, path string
	}{{&cand.BinarySHA256, cfg.BinarySHA256, cfg.BinaryPath}, {&cand.CaptureSHA256, cfg.CaptureSHA256, cfg.CapturePath}} {
		if *f.dst = orDefault(*f.dst, f.preset); *f.dst == "" && f.path != "" {
			if *f.dst, err = SHA256File(f.path); err != nil {
				return nil, nil, err
			}
		}
	}
	if cand.PromptSHA256 = orDefault(cand.PromptSHA256, cfg.PromptSHA256); cand.PromptSHA256 == "" && len(cfg.PromptData) > 0 {
		cand.PromptSHA256 = SHA256Bytes(cfg.PromptData)
	}
	cand.GitSHA, cand.GitDirty, cand.UnifiedMemory = orDefault(cand.GitSHA, cfg.GitSHA), cand.GitDirty || cfg.GitDirty, cand.UnifiedMemory || cfg.UnifiedMemory
	if cand.MemFloorGiB == nil && cfg.MemFloorGiB != nil {
		v := *cfg.MemFloorGiB
		cand.MemFloorGiB = &v
	}
	if cand.ProcessWallMS != nil {
		wall = max(wall, *cand.ProcessWallMS)
	}
	flags := slices.Clone(cfg.OverrideFlags)
	if r != nil {
		cand.GitSHA, cand.GitDirty, wall = orDefault(cand.GitSHA, r.GitSHA), cand.GitDirty || r.GitDirty, max(wall, r.ProcessWallMS)
		flags = append(flags, r.OverrideFlags...)
	}
	for _, f := range flags {
		if f != "" && !slices.Contains(cand.OverrideFlags, f) {
			cand.OverrideFlags = append(cand.OverrideFlags, f)
		}
	}
	cand.ProcessWallMS = &wall
	if sampler != nil {
		m := &cand.Memory
		if m.MinMemAvailStatus == "" || (m.MinMemAvailStatus == diff.StatusUnmeasured && sampled.MinMemAvailStatus == diff.StatusMeasured) {
			m.MinMemAvailStatus, m.MinMemAvailGiB = sampled.MinMemAvailStatus, sampled.MinMemAvailGiB
		}
		if m.RssFileStatus == "" || (m.RssFileStatus == diff.StatusUnmeasured && sampled.RssFileStatus == diff.StatusMeasured) {
			m.RssFileStatus, m.RssFileDeltaGiB = sampled.RssFileStatus, sampled.RssFileDeltaGiB
		}
		if m.MajFltStatus == "" || (m.MajFltStatus == diff.StatusUnmeasured && sampled.MajFltStatus == diff.StatusMeasured) {
			m.MajFltStatus, m.MajFlt = sampled.MajFltStatus, sampled.MajFlt
		}
		m.TopAllocsStatus, m.HowToMeasure = diff.Status(orDefault(string(m.TopAllocsStatus), string(sampled.TopAllocsStatus))), orDefault(m.HowToMeasure, sampled.HowToMeasure)
	}
	if cand.Telemetry.CollectorFinalized == nil && (cfg.RequireFinalize || cfg.FinalizeFunc != nil) {
		fin := cfg.FinalizeFunc
		if fin == nil {
			fin = cudaprof.Finalize
		}
		ok := fin()
		cand.Telemetry.CollectorFinalized, cand.Telemetry.Status = &ok, diff.Status(orDefault(string(cand.Telemetry.Status), string(diff.StatusMeasured)))
	}
	if r != nil || cand.Parity == nil {
		cand.Parity = ValidateReceipt(r, cand.BinarySHA256, cand.PromptSHA256, cand.CaptureSHA256, !cfg.AllowMTimeOnly)
	}
	return diff.Compare(base, prev, cand), cand, nil
}
