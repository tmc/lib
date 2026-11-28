// Package windowattest binds an explicitly approved site verifier to the
// exact campaign, plan, device and independently acquired receipt.
package windowattest

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	jsonv2 "encoding/json/v2"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"time"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
	"github.com/tmc/lib/nvidia/x/obs/cuptix/benchfmt"
)

const maxBytes = 32 << 20

// Options identifies the executable approved by the site operator and the
// observer receipt. The expected hash must come from that approval.
type Options struct {
	Executable       string
	ExecutableSHA256 string
	Receipt          string
	GPU              string
}

// Flags registers the site adapter arguments on an existing command.
func (o *Options) Flags(fs *flag.FlagSet) {
	fs.StringVar(&o.Executable, "window-verifier", "", "explicitly approved site verifier executable")
	fs.StringVar(&o.ExecutableSHA256, "window-verifier-sha256", "", "expected SHA-256 from site approval")
	fs.StringVar(&o.Receipt, "window-receipt", "", "independently collected site window receipt")
	fs.StringVar(&o.GPU, "window-gpu", "", "expected physical GPU UUID for the site window")
}

// Requested reports whether an operator supplied any site adapter inputs.
func (o Options) Requested() bool { return o != (Options{}) }

// Binding records the exact verified inputs. A Binding from JSON is only
// retained provenance. Evidence must come from Verify for a new promotion.
type Binding struct {
	VerifierSHA256           string `json:"verifier_sha256"`
	ReceiptSHA256            string `json:"receipt_sha256"`
	CampaignSHA256           string `json:"campaign_sha256"`
	PlanSHA256               string `json:"plan_sha256"`
	GPU                      string `json:"gpu_uuid"`
	PairedLoadEvidenceSHA256 string `json:"paired_load_evidence_sha256,omitempty"`
}

// Evidence represents a successful invocation of an explicitly pinned
// verifier on exact inputs. Its zero value is unverified.
type Evidence struct {
	binding Binding
	trials  []trial
}

type trial struct {
	id, arm, capture, output, binary, ptx, cubin string
	ns                                           int64
}

// Binding returns the retained input identity after verification.
func (e Evidence) Binding() Binding { return e.binding }

// Valid reports whether all required digests and the physical GPU UUID are
// present. It does not rerun the verifier.
func (b Binding) Valid() bool {
	return validSHA(b.VerifierSHA256) && validSHA(b.ReceiptSHA256) &&
		validSHA(b.CampaignSHA256) && validSHA(b.PlanSHA256) && physicalUUID(b.GPU) &&
		(b.PairedLoadEvidenceSHA256 == "" || validSHA(b.PairedLoadEvidenceSHA256))
}

// Matches checks provenance emitted by campaign-evidence against the binding.
func (b Binding) Matches(p map[string]string) bool {
	return b.Valid() && b.VerifierSHA256 == p["site_window_verifier_sha256"] &&
		b.ReceiptSHA256 == p["site_window_receipt_sha256"] && b.CampaignSHA256 == p["campaign_sha256"] &&
		b.PlanSHA256 == p["optimizer_plan_sha256"] && b.GPU == p["device_uuid"]
}

// CheckBench binds the ordered benchmark measurements and artifacts to
// the same campaign bytes reviewed by the independent verifier.
func (e Evidence) CheckBench(run benchfmt.Run) error {
	if !e.binding.Valid() || len(e.trials) != 24 || len(run.Samples) != len(e.trials) {
		return errors.New("optimizer benchmark lacks the verified six-block window")
	}
	if e.binding.PairedLoadEvidenceSHA256 != "" {
		digest, err := PairedLoadEvidenceSHA256(run)
		if err != nil || digest != e.binding.PairedLoadEvidenceSHA256 {
			return errors.New("paired-load PC and diagnostic evidence differs from independent review")
		}
	}
	for i, s := range run.Samples {
		want := e.trials[i]
		p := s.Provenance
		if s.ID != want.id || p["arm"] != want.arm || p["capture_sha256"] != want.capture ||
			p["output_sha256"] != want.output || p["binary_sha256"] != want.binary ||
			p["ptx_sha256"] != want.ptx || p["cubin_sha256"] != want.cubin ||
			!e.binding.Matches(p) || s.Operations != 1 || len(s.Measurements) != 1 {
			return fmt.Errorf("optimizer trial %d differs from the site-verified campaign", i+1)
		}
		m := s.Measurements[0]
		if m.Unit != "gpu-ns/op" || m.Kind != "device-elapsed" || m.Basis != "total" || m.Value == nil || *m.Value != float64(want.ns) {
			return fmt.Errorf("optimizer trial %d timing differs from the site-verified campaign", i+1)
		}
	}
	return nil
}

// Verify applies the site adapter contract VERIFIER CAMPAIGN RECEIPT GPU_UUID.
// It executes a private copy of the exact pinned verifier with private copies
// of both inputs. A conforming verifier is self-contained or has separately
// approved dependencies. The local sampled observer is not such an adapter.
func Verify(ctx context.Context, opts Options, campaign, plan []byte) (Evidence, error) {
	var proposal struct {
		Recipe string `json:"source_recipe"`
	}
	if err := jsonv2.Unmarshal(plan, &proposal); err != nil {
		return Evidence{}, fmt.Errorf("decode independently reviewed plan: %w", err)
	}
	var reply bytes.Buffer
	e, err := verify(ctx, opts, campaign, plan, func(ctx context.Context, path string, args []string) error {
		ctx, cancel := context.WithTimeout(ctx, 2*time.Minute)
		defer cancel()
		cmd := exec.CommandContext(ctx, path, args...)
		if proposal.Recipe != "" {
			// Execute the reviewed paired adapter without caller-controlled
			// loader, interpreter or temporary-directory settings.
			cmd.Env = []string{"LC_ALL=C", "PATH=/usr/bin:/bin"}
			cmd.Stdout = &boundedReply{buf: &reply}
		}
		return cmd.Run()
	})
	if err != nil || proposal.Recipe == "" {
		return e, err
	}
	if err := bindPairedLoadReview(&e, reply.Bytes()); err != nil {
		return Evidence{}, err
	}
	return e, nil
}

func verify(ctx context.Context, opts Options, campaign, plan []byte, run func(context.Context, string, []string) error) (Evidence, error) {
	var e Evidence
	if opts.Executable == "" || opts.Receipt == "" || !validSHA(opts.ExecutableSHA256) || !physicalUUID(opts.GPU) {
		return e, errors.New("site window requires an approved verifier path and SHA-256, an independent receipt and a physical GPU UUID")
	}
	if len(campaign) == 0 || len(campaign) > maxBytes || len(plan) == 0 || len(plan) > maxBytes {
		return e, errors.New("invalid campaign or plan size")
	}
	b := Binding{CampaignSHA256: hash(campaign), PlanSHA256: hash(plan), GPU: opts.GPU}
	trials, err := validateCampaign(campaign, b)
	if err != nil {
		return e, err
	}
	raw, err := readBounded(opts.Receipt, false)
	if err != nil {
		return e, fmt.Errorf("read site window receipt: %w", err)
	}
	var local struct{ Schema, Method string }
	if json.Unmarshal(raw, &local) == nil && (local.Schema == "cudaprof-campaign-window/v1" || local.Method == "local-nvidia-smi-sampled-residency") {
		return e, errors.New("local sampled residency cannot supply independent site qualification")
	}
	b.ReceiptSHA256 = hash(raw)
	executable, err := readBounded(opts.Executable, true)
	if err != nil {
		return e, fmt.Errorf("read approved site verifier: %w", err)
	}
	b.VerifierSHA256 = hash(executable)
	if b.VerifierSHA256 != opts.ExecutableSHA256 {
		return e, errors.New("site verifier differs from its approved SHA-256")
	}
	dir, err := os.MkdirTemp("", "cudaprof-site-window-*")
	if err != nil {
		return e, err
	}
	defer os.RemoveAll(dir)
	verifier := filepath.Join(dir, "verifier")
	c := filepath.Join(dir, "campaign.json")
	r := filepath.Join(dir, "window.receipt")
	if err := os.WriteFile(verifier, executable, 0500); err != nil {
		return e, err
	}
	if err := os.WriteFile(c, campaign, 0400); err != nil {
		return e, err
	}
	if err := os.WriteFile(r, raw, 0400); err != nil {
		return e, err
	}
	if err := run(ctx, verifier, []string{c, r, opts.GPU}); err != nil {
		return e, fmt.Errorf("approved site window verifier refused the campaign: %w", err)
	}
	for path, want := range map[string]string{verifier: b.VerifierSHA256, c: b.CampaignSHA256, r: b.ReceiptSHA256} {
		actual, err := readBounded(path, path == verifier)
		if err != nil || hash(actual) != want {
			return e, errors.New("site verifier changed a staged input")
		}
	}
	return Evidence{binding: b, trials: trials}, nil
}

func validateCampaign(data []byte, b Binding) ([]trial, error) {
	var c struct {
		Version    int               `json:"version"`
		Plan       string            `json:"optimizer_plan_sha256"`
		GPU        string            `json:"window_gpu"`
		Process    *cudaprof.Process `json:"window_process"`
		Stopped    string            `json:"stopped"`
		Refused    string            `json:"refused"`
		Expected   string            `json:"expected_output_sha256"`
		Artifacts  map[string]string `json:"artifact_sha256"`
		Diagnostic bool              `json:"diagnostic"`
		ShapeGate  string            `json:"shape_gate"`
		Blocks     []struct {
			Number      int      `json:"number"`
			Excluded    []string `json:"excluded"`
			Unevaluable []string `json:"shape_unevaluable"`
			Effect      *float64 `json:"device_window_effect_pct"`
			Runs        []struct {
				Arm      string                    `json:"arm"`
				Profiled bool                      `json:"profiled"`
				Outcome  string                    `json:"outcome"`
				WallNS   int64                     `json:"wall_ns"`
				WindowNS int64                     `json:"window_ns"`
				Capture  string                    `json:"capture_sha256"`
				Output   string                    `json:"output_sha256"`
				Window   *cudaprof.IsolationWindow `json:"host_window"`
			} `json:"runs"`
		} `json:"blocks"`
	}
	if err := json.Unmarshal(data, &c); err != nil {
		return nil, err
	}
	if c.Version != 1 || c.Plan != b.PlanSHA256 || c.GPU != b.GPU || c.Process == nil ||
		c.Process.PID <= 0 || c.Process.Host == "" || c.Process.Start == "" || c.Stopped != "" ||
		c.Refused != "" || c.Diagnostic || c.ShapeGate != "nvtx" || len(c.Blocks) != 6 || !validSHA(c.Expected) {
		return nil, errors.New("site window campaign is not bound to the exact plan, GPU and process generation with six complete blocks")
	}
	arms := [...]string{"C1", "G1", "G2", "C2"}
	var end int64
	trials := make([]trial, 0, 24)
	for i, block := range c.Blocks {
		if block.Number != i+1 || len(block.Excluded) != 0 || len(block.Unevaluable) != 0 || block.Effect == nil || len(block.Runs) != 8 {
			return nil, fmt.Errorf("site window block %d is incomplete", i+1)
		}
		for j, run := range block.Runs {
			w := run.Window
			if run.Arm != arms[j/2] || run.Profiled != ((j%2 == 1) != (j/2 >= 2)) || run.Outcome != "passed" || run.WallNS <= 0 || run.Output != c.Expected ||
				w == nil || w.Domain != "CLOCK_MONOTONIC" || w.Uncertainty != 0 || w.Start <= 0 ||
				w.Start < end || w.End <= w.Start {
				return nil, fmt.Errorf("site window block %d run %d lacks an ordered observation window", i+1, j+1)
			}
			end = w.End
			if !run.Profiled {
				continue
			}
			arm, role := "A", "base"
			if j/2 == 1 || j/2 == 2 {
				arm, role = "B", "target"
			}
			t := trial{
				id: fmt.Sprintf("block-%03d-%s", block.Number, run.Arm), arm: arm, capture: run.Capture, output: run.Output,
				ns: run.WindowNS, binary: c.Artifacts[role+"_binary"], ptx: c.Artifacts[role+"_ptx"], cubin: c.Artifacts[role+"_cubin"],
			}
			if t.ns <= 0 || !validSHA(t.capture) || !validSHA(t.binary) || !validSHA(t.ptx) || (t.cubin != "" && !validSHA(t.cubin)) {
				return nil, fmt.Errorf("site window block %d run %d lacks measured capture and artifact digests", i+1, j+1)
			}
			trials = append(trials, t)
		}
	}
	return trials, nil
}

func readBounded(path string, executable bool) ([]byte, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	fi, err := f.Stat()
	if err != nil {
		return nil, err
	}
	if !fi.Mode().IsRegular() || executable && fi.Mode().Perm()&0111 == 0 {
		return nil, errors.New("expected a regular input with the required executable permission")
	}
	data, err := io.ReadAll(io.LimitReader(f, maxBytes+1))
	if err == nil && (len(data) == 0 || len(data) > maxBytes) {
		err = errors.New("site verifier input is empty or exceeds the byte limit")
	}
	return data, err
}

func hash(data []byte) string { return fmt.Sprintf("%x", sha256.Sum256(data)) }

func validSHA(s string) bool {
	b, err := hex.DecodeString(s)
	return err == nil && len(b) == sha256.Size && s == strings.ToLower(s)
}

func physicalUUID(s string) bool {
	if len(s) != 40 || !strings.HasPrefix(s, "GPU-") ||
		s[12] != '-' || s[17] != '-' || s[22] != '-' || s[27] != '-' {
		return false
	}
	b, err := hex.DecodeString(strings.ReplaceAll(s[4:], "-", ""))
	return err == nil && len(b) == 16 && [16]byte(b) != [16]byte{}
}
