package main

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"math"
	"slices"
	"strings"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/limiter"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/timeline"
)

// trialLimiterEvidence identifies the separately profiled execution that
// supplied a single-pass report. Its device interval is diagnostic evidence.
type trialLimiterEvidence struct {
	CaptureSHA256 string   `json:"capture_sha256"`
	ModuleSHA256  string   `json:"module_sha256"`
	BinarySHA256  string   `json:"binary_sha256"`
	OutputDigest  string   `json:"output_digest,omitempty"`
	Command       []string `json:"command"`
	DeviceUUID    string   `json:"device_uuid"`
	DriverVersion string   `json:"driver_version"`
	CUDAVersion   string   `json:"cuda_version"`
	Session       string   `json:"session"`
	Source        string   `json:"source"`
	Journal       string   `json:"journal"`
	Sequence      uint64   `json:"sequence"`
	PID           uint64   `json:"pid"`
	Generation    uint64   `json:"generation"`
	Correlation   uint32   `json:"correlation"`
	Grid          [3]int   `json:"grid"`
	Block         [3]int   `json:"block"`
	DeviceNanos   int64    `json:"diagnostic_device_ns"`
}

func runTrialLimiter(args []string, stdout io.Writer) error {
	fs := flag.NewFlagSet("cudaprof kernel trial", flag.ContinueOnError)
	fs.SetOutput(stdout)
	kernel := fs.String("kernel", "", "exact eager kernel symbol")
	arch := fs.String("arch", "", "target architecture of the retained module")
	module := fs.String("module-sha256", "", "expected loaded image digest")
	if err := fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return nil
		}
		return err
	}
	if *kernel == "" || *arch == "" || *module == "" || fs.NArg() != 1 {
		return errors.New("use cudaprof kernel trial -kernel NAME -arch ARCH -module-sha256 DIGEST DIAGNOSTIC_CAPTURE")
	}
	cap, digest, err := readAlignmentCapture(fs.Arg(0), cudaprof.Limits{})
	if err != nil {
		return err
	}
	report, err := buildTrialLimiterReport(cap, digest, *kernel, *arch, *module)
	if err != nil {
		return err
	}
	return json.NewEncoder(stdout).Encode(report)
}

// buildTrialLimiterReport reads a separate diagnostic capture whose raw
// digest was computed while decoding it. The counter set and activity must
// have exactly one possible join. PC sampling in this capture is folded over
// the run and cannot serve as launch-bound evidence.
func buildTrialLimiterReport(cap *cudaprof.Capture, captureSHA, kernel, arch, moduleSHA string) (*KernelProfileReport, error) {
	if cap == nil || !trialDigest(captureSHA) || !trialDigest(moduleSHA) || kernel == "" || arch == "" {
		return nil, errors.New("trial report requires a retained capture, kernel, target and module digest")
	}
	isolation := captureIsolation(cap)
	if err := cudaprof.Require(isolation, true); err != nil {
		return nil, err
	}
	status, records, err := decodeCompleteCapture(cap, 0, 0)
	if err != nil {
		return nil, err
	}
	info := cap.SystemInfo
	if info == nil || info.GPUName == "" || info.UUID == "" || info.DriverVersion == "" || info.GPUIndex < 0 {
		return nil, errors.New("trial report requires captured device and driver provenance")
	}
	cuda := info.CUDARuntimeVersion
	if cuda == "" {
		cuda = info.CUDADriverVersion
	}
	if cuda == "" {
		return nil, errors.New("trial report requires captured CUDA version")
	}
	baseArch := func(a string) string { return strings.TrimRight(a, "af") }
	if info.SMArch != "" && baseArch(info.SMArch) != baseArch(arch) {
		return nil, errors.New("diagnostic device architecture differs from the module target")
	}
	if isolation.Receipt == nil || !slices.Contains(isolation.Receipt.Binding.GPUs, info.UUID) {
		return nil, errors.New("diagnostic isolation does not bind the captured GPU")
	}
	if status.Session == "" || status.CaptureError != "" || len(status.UnfinalizedChildPIDs) != 0 ||
		status.Target == nil || len(status.Target.Command) == 0 || status.Target.Executable == nil ||
		!trialDigest(status.Target.Executable.SHA256) || status.OutputDigestError != "" {
		return nil, errors.New("trial report requires a finalized capture with target command and executable digest")
	}
	activity, process, counters, err := trialCounterLaunch(status.Metrics, records, kernel)
	if err != nil {
		return nil, err
	}
	if uint64(activity.Device) != uint64(info.GPUIndex) {
		return nil, errors.New("sampled launch was on a different device than the captured hardware")
	}
	if err := verifyTrialModule(cap, status.Modules, activity.Module, moduleSHA); err != nil {
		return nil, err
	}

	// The sampled activity's device interval may differ from a clean timing
	// run. metricSet.Nanos is host time around the profiler and launch.
	duration := activity.End - activity.Start
	if counters["gpu__time_duration.sum"] <= 0 && counters["gpu__time_duration.avg"] <= 0 {
		counters["gpu__time_duration.sum"] = float64(duration)
	}
	validity := BuildValidity(cap)
	if validity.CaptureError != "" || validity.LivenessControls.Passed == 0 || validity.LivenessControls.Failed != 0 ||
		validity.Contention.Status != "uncontended" || validity.Contention.HostCPUContended ||
		validity.Contention.ForeignIntervals != 0 || len(validity.Contention.ForeignPIDs) != 0 ||
		len(validity.UnfinalizedChildPIDs) != 0 {
		return nil, errors.New("diagnostic capture validity checks failed")
	}
	report, err := BuildKernelReport(KernelReportInput{
		KernelName: kernel, DeviceName: info.GPUName, Arch: arch,
		Counters: counters, Validity: &validity,
	})
	if err != nil {
		return nil, err
	}
	if report.Limiter == nil || report.Limiter.Limiter == limiter.Unknown || report.Limiter.Confidence <= 0 {
		return nil, errors.New("single-pass counters do not qualify a kernel limiter")
	}
	report.TrialEvidence = &trialLimiterEvidence{
		CaptureSHA256: captureSHA, ModuleSHA256: moduleSHA, BinarySHA256: status.Target.Executable.SHA256,
		OutputDigest: status.OutputDigest, Command: status.Target.Command,
		DeviceUUID: info.UUID, DriverVersion: info.DriverVersion, CUDAVersion: cuda,
		Session: status.Session, Source: "eager-single-pass-range-counter",
		Journal: activity.Journal, Sequence: activity.Sequence, PID: process.PID, Generation: process.Generation,
		Correlation: activity.Correlation, Grid: activity.Grid, Block: activity.Block, DeviceNanos: duration,
	}
	return report, nil
}

func trialCounterLaunch(m *captureMetrics, records timeline.Records, kernel string) (timeline.Activity, metricsProcess, map[string]float64, error) {
	var a timeline.Activity
	var p metricsProcess
	supply := func(err string) (timeline.Activity, metricsProcess, map[string]float64, error) {
		return a, p, nil, errors.New(err)
	}
	if m == nil || m.Passes != 1 || m.Sampled != 1 || m.Sets != 1 || m.Resets != 0 || len(m.Names) == 0 {
		return supply("trial report requires exactly one completed single-pass counter sample")
	}
	for _, process := range m.Processes {
		if process.SampledIDsTruncated || process.ProfilerPoisoned != "" {
			return supply("trial report cannot attribute truncated or poisoned profiler data")
		}
		if process.Sampled == 0 && len(process.SampledCorrelationIDs) == 0 && process.Sets == 0 {
			continue
		}
		if p.PID != 0 || process.PID == 0 || process.Generation == 0 || process.Sampled != 1 ||
			process.Sets != 1 || len(process.SampledCorrelationIDs) != 1 || process.Contended != 0 || process.CaptureAbandons != 0 {
			return supply("trial report requires one unique sampled correlation and process generation")
		}
		p = process
	}
	if p.PID == 0 || p.SampledCorrelationIDs[0] == 0 || p.SampledCorrelationIDs[0] > math.MaxUint32 {
		return supply("trial report lacks a usable sampled correlation")
	}
	var set *metricSet
	for _, km := range m.Kernels {
		for i := range km.Sets {
			if set != nil || km.Name != kernel || km.State != "ok" || km.Error != "" ||
				km.Discarded != 0 || km.Abandoned != 0 || km.Sets[i].PID != p.PID || km.Sets[i].Error != "" {
				return supply("sampled counter set does not uniquely name the requested kernel")
			}
			set = &km.Sets[i]
		}
	}
	if set == nil || len(m.Names) != len(set.Values) {
		return supply("sampled counter names and values are absent or inconsistent")
	}
	journal := ""
	for _, j := range records.Journals {
		if j.NoCUDA {
			continue
		}
		if j.Process != p.PID || j.Generation != p.Generation || journal != "" {
			return supply("sampled process generation lacks a sole CUDA journal")
		}
		journal = j.Name
	}
	if journal == "" {
		return supply("sampled process generation lacks a journal")
	}
	for _, activity := range records.Activities {
		if activity.Journal != journal || activity.Correlation != uint32(p.SampledCorrelationIDs[0]) ||
			activity.Name != kernel || activity.Subtype != "" && activity.Subtype != "kernel" {
			continue
		}
		if a.Journal != "" || activity.GraphID != 0 || activity.GraphNodeID != 0 ||
			activity.Module == 0 || activity.End <= activity.Start {
			return supply("sampled correlation lacks one unambiguous timed eager launch")
		}
		a = activity
	}
	if a.Journal == "" {
		return supply("sampled correlation did not join to the requested eager launch")
	}
	for i := range a.Grid {
		if a.Grid[i] <= 0 || a.Block[i] <= 0 {
			return supply("sampled launch has incomplete grid or block dimensions")
		}
	}
	counters := make(map[string]float64, len(m.Names)+1)
	for i, n := range m.Names {
		v := set.Values[i]
		if n == "" || math.IsNaN(v) || math.IsInf(v, 0) || v < 0 {
			return supply("sampled counters contain an invalid name or value")
		}
		if _, dup := counters[n]; dup {
			return supply("sampled counter names are ambiguous")
		}
		counters[n] = v
	}
	return a, p, counters, nil
}

func verifyTrialModule(cap *cudaprof.Capture, census []captureModule, id uint32, digest string) error {
	var count int
	for _, m := range census {
		if m.ID == id {
			count++
			if !m.Stored || m.Unchecked || m.SHA256 != digest {
				return errors.New("sampled launch module census disagrees with expected artifact")
			}
		}
	}
	if count != 1 {
		return errors.New("sampled launch module census is absent or ambiguous")
	}
	var file string
	for _, m := range cap.Modules {
		if m.DriverID != id {
			continue
		}
		if file != "" || m.Code.CUBIN == "" || m.ImageSHA256 != digest {
			return errors.New("sampled launch module is ambiguous or differs from expected artifact")
		}
		file = m.Code.CUBIN
	}
	data := cap.Files[file]
	if file == "" || len(data) == 0 || fmt.Sprintf("%x", sha256.Sum256(data)) != digest {
		return errors.New("sampled launch module bytes are missing or differ from expected artifact")
	}
	return nil
}

func trialDigest(s string) bool {
	b, err := hex.DecodeString(s)
	return err == nil && len(b) == sha256.Size && s == strings.ToLower(s)
}
