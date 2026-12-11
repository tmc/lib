package main

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"os"
	"os/exec"
	"os/signal"
	"path/filepath"
	"strconv"
	"strings"
	"syscall"
	"time"

	"github.com/tmc/lib/nvidia/x/cuda/lock"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
	"github.com/tmc/lib/nvidia/x/obs/diag"
)

const optimizerWindowRunUsage = `Usage: cudaprof window-run RECEIPT GPU_UUID -- cudaprof optimizer-campaign -native -plan FILE

Observe the optimizer campaign under an inherited lease with local sampled
GPU residency. The result is operator audit evidence, without independent
site approval or continuous coverage.`

const optimizerWindowVerifyUsage = `Usage: cudaprof window-verify CAMPAIGN RECEIPT GPU_UUID

Check six complete ABBA blocks against local sampled residency and command
ownership. Outputs the observed coverage and always holds qualification
until an approved independent site adapter supplies its own evidence.`

const (
	optimizerWindowClock      = "CLOCK_MONOTONIC"
	optimizerWindowInterval   = 250 * time.Millisecond
	optimizerWindowMaxGap     = time.Second
	optimizerWindowMaxSamples = 32768
)

type optimizerWindowReceipt struct {
	Schema         string                  `json:"schema"`
	Method         string                  `json:"method"`
	GPU            string                  `json:"gpu_uuid"`
	Clock          string                  `json:"clock"`
	Target         cudaprof.Process        `json:"target"`
	Lease          cudaprof.Process        `json:"lease"`
	PlanSHA256     string                  `json:"plan_sha256"`
	CampaignSHA256 string                  `json:"campaign_sha256,omitempty"`
	Start          int64                   `json:"start_ns"`
	End            int64                   `json:"end_ns"`
	Exit           int                     `json:"exit_code"`
	Samples        []optimizerWindowSample `json:"samples"`
	Errors         []string                `json:"errors,omitempty"`
}

type optimizerWindowSample struct {
	Start   int64              `json:"start_ns"`
	End     int64              `json:"end_ns"`
	Owned   int                `json:"owned,omitempty"`
	Outside []cudaprof.Process `json:"outside,omitempty"`
	Error   string             `json:"error,omitempty"`
}

type optimizerWindowDisposition struct {
	State              string `json:"state"`
	SampledWindowValid bool   `json:"sampled_window_valid"`
	Independent        bool   `json:"independent"`
	Arms               int    `json:"observed_arms"`
	MaxGapNS           int64  `json:"max_gap_ns"`
	Reason             string `json:"reason"`
}

func optimizerWindowNow() int64 {
	n, ok := monotonicNanos()
	if !ok || n > math.MaxInt64 {
		return 0
	}
	return int64(n)
}

func optimizerWindowGPU(uuid string) bool {
	return strings.HasPrefix(uuid, "GPU-") && len(uuid) > len("GPU-") &&
		!strings.ContainsAny(uuid, " \t\n\r,")
}

func runOptimizerWindow(args []string, stdin io.Reader, stdout, stderr io.Writer) error {
	if len(args) != 8 || args[2] != "--" || args[4] != "optimizer-campaign" || args[5] != "-native" ||
		args[6] != "-plan" || !optimizerWindowGPU(args[1]) {
		return errors.New(optimizerWindowRunUsage)
	}
	out, gpu := args[0], args[1]
	if _, err := os.Lstat(out); !errors.Is(err, os.ErrNotExist) {
		return errors.New("window-run requires an unused receipt path")
	}
	handle, err := lock.Ensure(context.Background(), lock.WithLabel("cudaprof-window-run"))
	if err != nil {
		return err
	}
	defer handle.Close()
	owner := handle.Owner()
	var lease cudaprof.Process
	if !lock.Disabled(os.Getenv) {
		lease = captureProcessIdentity(owner.PID)
		if owned, known := isolationDescendant(os.Getpid(), lease); !known || !owned || lease.Host != owner.Host {
			return errors.New("window-run cannot establish its inherited lease generation and ancestry")
		}
	} else {
		lease = captureProcessIdentity(os.Getpid())
	}
	data, err := readOptimizerWindowFile(args[7])
	if err != nil {
		return err
	}
	opts, err := parseOptimizerCampaign(data, io.Discard)
	if err != nil {
		return err
	}
	if opts.blocks != 6 {
		return errors.New("window-run requires exactly six ABBA blocks")
	}
	device, err := singleCaptureDevice()
	if err != nil {
		return fmt.Errorf("window-run CUDA-visible device: %w", err)
	}
	if device.UUID != gpu {
		return errors.New("window-run CUDA-visible device UUID differs from the pinned GPU")
	}
	campaignPath := filepath.Join(opts.dir, "campaign.json")
	if _, err := os.Lstat(campaignPath); !errors.Is(err, os.ErrNotExist) {
		return errors.New("window-run requires an unused campaign receipt path")
	}
	r := optimizerWindowReceipt{
		Schema: "cudaprof-campaign-window/v1", Method: "local-nvidia-smi-sampled-residency",
		GPU: gpu, Clock: optimizerWindowClock, Lease: lease, PlanSHA256: opts.optimizer.planDigest, Exit: -1,
	}
	checkLease := func() bool {
		if lock.Disabled(os.Getenv) {
			return true
		}
		now, err := lock.Inherited(os.Getenv)
		return err == nil && now.String() == owner.String() && captureProcessIdentity(owner.PID) == lease
	}
	r.Samples = append(r.Samples, sampleOptimizerWindow(gpu, cudaprof.Process{}, isolationQuery))
	if r.Samples[0].Error != "" || len(r.Samples[0].Outside) != 0 || !checkLease() {
		r.Errors = append(r.Errors, "admission could not establish an idle sampled GPU and live lease")
		return errors.Join(errors.New(r.Errors[0]), writeOptimizerWindow(out, r))
	}
	cmd := exec.Command(args[3], args[4:]...)
	cmd.Stdin, cmd.Stdout, cmd.Stderr = stdin, stdout, stderr
	// Inherited grouping leaves the existing site lease in charge of
	// descendant teardown. Do not create an independent process group.
	if err := configureCaptureProcess(cmd, "inherited"); err != nil {
		return err
	}
	sigs := make(chan os.Signal, 1)
	signal.Notify(sigs, os.Interrupt, syscall.SIGTERM)
	defer signal.Stop(sigs)
	r.Start = optimizerWindowNow()
	if r.Start == 0 {
		return errors.New("window-run cannot read CLOCK_MONOTONIC")
	}
	if err := cmd.Start(); err != nil {
		return errors.Join(err, writeOptimizerWindow(out, r))
	}
	r.Target = captureProcessIdentity(cmd.Process.Pid)
	ticker := time.NewTicker(optimizerWindowInterval)
	defer ticker.Stop()
	wait := make(chan error, 1)
	go func() { wait <- cmd.Wait() }()
	var waitErr error
observe:
	for {
		select {
		case sig := <-sigs:
			if err := cmd.Process.Signal(sig); err != nil && !errors.Is(err, os.ErrProcessDone) {
				r.Errors = appendBounded(r.Errors, "cannot forward supervisor signal")
			}
		case waitErr = <-wait:
			r.End = optimizerWindowNow()
			if cmd.ProcessState != nil {
				r.Exit = cmd.ProcessState.ExitCode()
			}
			break observe
		case <-ticker.C:
			if len(r.Samples) >= optimizerWindowMaxSamples-1 {
				r.Errors = appendBounded(r.Errors, "window sample retention limit exceeded")
				continue
			}
			sample := sampleOptimizerWindow(gpu, r.Target, isolationQuery)
			if !checkLease() {
				sample.Error = "lease generation unavailable during sample"
			}
			r.Samples = append(r.Samples, sample)
		}
	}
	r.Samples = append(r.Samples, sampleOptimizerWindow(gpu, cudaprof.Process{}, isolationQuery))
	if !checkLease() {
		r.Errors = appendBounded(r.Errors, "lease changed before the post-campaign boundary")
	}
	r.CampaignSHA256, err = campaignHash(campaignPath)
	if err != nil {
		r.Errors = appendBounded(r.Errors, "campaign report could not be hashed")
	}
	publishErr := writeOptimizerWindow(out, r)
	if waitErr != nil {
		code := r.Exit
		if code <= 0 {
			code = 1
		}
		return &exitCodeError{Code: code, Err: errors.Join(waitErr, publishErr)}
	}
	return publishErr
}

func sampleOptimizerWindow(gpu string, target cudaprof.Process, query func(string) ([][]string, error)) (r optimizerWindowSample) {
	r.Start = optimizerWindowNow()
	defer func() {
		r.End = optimizerWindowNow()
		if r.Start == 0 || r.End <= r.Start {
			r.Error = "query clock unavailable"
		}
	}()
	devices, err := query("--query-gpu=uuid")
	if err != nil {
		r.Error = "physical GPU query failed"
		return
	}
	found := false
	for _, row := range devices {
		if len(row) == 1 && row[0] == gpu {
			found = true
		}
	}
	if !found {
		r.Error = "pinned GPU UUID was not observed"
		return
	}
	rows, err := query("--query-compute-apps=gpu_uuid,pid,used_gpu_memory")
	if err != nil {
		r.Error = "GPU residency query failed"
		return
	}
	for _, row := range rows {
		if len(row) != 3 || !optimizerWindowGPU(row[0]) {
			r.Error = "malformed GPU residency observation"
			return
		}
		if row[0] != gpu {
			continue
		}
		pid, err := strconv.Atoi(row[1])
		if err != nil || pid <= 0 {
			r.Error = "invalid GPU process ID"
			return
		}
		p := captureProcessIdentity(pid)
		if target.Start != "" {
			owned, known := isolationDescendant(pid, target)
			if !known || p.Start == "" || captureProcessIdentity(pid) != p {
				r.Error = "unresolved GPU process generation or ancestry"
				return
			}
			if owned {
				r.Owned++
				continue
			}
		}
		if len(r.Outside) >= 256 {
			r.Error = "foreign GPU process retention limit exceeded"
			return
		}
		r.Outside = append(r.Outside, p)
	}
	return
}

func writeOptimizerWindow(path string, r optimizerWindowReceipt) error {
	f, err := os.CreateTemp(filepath.Dir(path), ".campaign-window-*")
	if err != nil {
		return err
	}
	defer os.Remove(f.Name())
	err = json.NewEncoder(f).Encode(r)
	if err := errors.Join(err, f.Sync(), f.Close()); err != nil {
		return err
	}
	return os.Link(f.Name(), path)
}

func readOptimizerWindowFile(path string) ([]byte, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	const max = 32 << 20
	data, err := io.ReadAll(io.LimitReader(f, max+1))
	if err == nil && len(data) > max {
		err = errors.New("campaign window input exceeds the retention limit")
	}
	return data, err
}

func runVerifyOptimizerWindow(args []string, out io.Writer) error {
	if len(args) != 3 || !optimizerWindowGPU(args[2]) {
		return errors.New(optimizerWindowVerifyUsage)
	}
	campaignData, err := readOptimizerWindowFile(args[0])
	if err != nil {
		return err
	}
	receiptData, err := readOptimizerWindowFile(args[1])
	if err != nil {
		return err
	}
	var campaign campaignReport
	if err := json.Unmarshal(campaignData, &campaign); err != nil {
		return err
	}
	var receipt optimizerWindowReceipt
	if err := json.Unmarshal(receiptData, &receipt); err != nil {
		return err
	}
	disposition := verifyOptimizerWindow(campaign, campaignDigest(campaignData), receipt, args[2])
	if err := json.NewEncoder(out).Encode(disposition); err != nil {
		return err
	}
	return errors.New(disposition.Reason)
}

func verifyOptimizerWindow(c campaignReport, digest string, r optimizerWindowReceipt, gpu string) (d optimizerWindowDisposition) {
	d.State = "hold"
	if r.Schema != "cudaprof-campaign-window/v1" || r.Method != "local-nvidia-smi-sampled-residency" ||
		r.Clock != optimizerWindowClock || r.GPU != gpu || c.WindowGPU != gpu ||
		r.CampaignSHA256 == "" || r.CampaignSHA256 != digest || r.PlanSHA256 == "" || r.PlanSHA256 != c.OptimizerPlanSHA256 ||
		c.WindowProcess == nil || r.Target != *c.WindowProcess || r.Target.PID <= 0 || r.Target.Start == "" ||
		r.Lease.PID <= 0 || r.Lease.Start == "" || r.Lease.Host == "" || r.Lease.Host != r.Target.Host {
		d.Reason = "campaign, plan, GPU or process generation is unbound"
		return
	}
	if r.Exit != 0 || len(r.Errors) != 0 || r.Start <= 0 || r.End <= r.Start || len(r.Samples) < 3 ||
		len(r.Samples) > optimizerWindowMaxSamples {
		d.Reason = "campaign observer did not finish with a complete successful bracket"
		return
	}
	first, last := r.Samples[0], r.Samples[len(r.Samples)-1]
	if first.End > r.Start || last.Start < r.End || first.Owned != 0 || last.Owned != 0 {
		d.Reason = "GPU observation does not bracket the supervised command"
		return
	}
	for i, s := range r.Samples {
		if s.Error != "" || len(s.Outside) != 0 || s.Owned < 0 || s.Start <= 0 || s.End <= s.Start ||
			(i > 0 && s.Start < r.Samples[i-1].End) {
			d.Reason = "GPU sample contains loss, ambiguity or observed foreign compute"
			return
		}
		d.MaxGapNS = max(d.MaxGapNS, s.End-s.Start)
		if i > 0 {
			p := r.Samples[i-1]
			d.MaxGapNS = max(d.MaxGapNS, s.Start-p.Start, s.End-p.End)
		}
	}
	if d.MaxGapNS > int64(optimizerWindowMaxGap) {
		d.Reason = "GPU sampling has gaps beyond the local coverage bound"
		return
	}
	if c.Version != 1 || c.Stopped != "" || c.Refused != "" || c.Diagnostic || c.ShapeGate != "nvtx" ||
		c.ExpectedSHA256 == "" || len(c.Blocks) != 6 {
		d.Reason = "campaign did not retain six complete clean ABBA blocks"
		return
	}
	lastEnd := r.Start
	for i, block := range c.Blocks {
		if block.Number != i+1 || len(block.Excluded) != 0 || len(block.ShapeUnevaluable) != 0 ||
			block.DeviceWindowEffectPct == nil || len(block.Runs) != 8 {
			d.Reason = fmt.Sprintf("ABBA block %d is malformed or unqualified", i+1)
			return
		}
		for j, run := range block.Runs {
			arm := j / 2
			profiled := (j%2 == 1) != (arm >= 2)
			w := run.HostWindow
			if run.Arm != qualifyArms[arm] || run.Profiled != profiled || run.Outcome != diag.Passed ||
				run.OutputSHA256 != c.ExpectedSHA256 || run.WallNanos <= 0 ||
				profiled && (run.WindowNanos <= 0 || run.CaptureSHA256 == "") ||
				w == nil || w.Domain != r.Clock || w.Uncertainty != 0 || w.Start < lastEnd || w.End <= w.Start || w.End > r.End {
				d.Reason = fmt.Sprintf("block %d arm %d lacks qualified run and time binding", i+1, j+1)
				return
			}
			seen := false
			for _, s := range r.Samples[1 : len(r.Samples)-1] {
				if s.Start >= w.Start && s.End <= w.End {
					seen = true
					break
				}
			}
			if !seen {
				d.Reason = fmt.Sprintf("block %d arm %d has no in-arm GPU residency sample", i+1, j+1)
				return
			}
			d.Arms++
			lastEnd = w.End
		}
	}
	d.SampledWindowValid = true
	d.Reason = "local sampled residency passed structural checks but lacks independent site qualification"
	return
}
