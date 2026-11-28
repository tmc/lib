package main

import (
	"bytes"
	"debug/elf"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"path/filepath"
	"slices"
	"strconv"

	"github.com/tmc/lib/nvidia/internal/cudainject/wire"
	cudaelf "github.com/tmc/lib/nvidia/x/host/elf"
	"github.com/tmc/lib/nvidia/x/isa/sass"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/limiter"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/timeline"
)

type optimizerPCConfiguration struct {
	period, runtimeCUPTI uint32
	hardwareBytes        uint64
	launches             int
	grid, block          [3]int
}

type optimizerPCEvidence struct {
	session, journalSHA256                   string
	period, runtimeCUPTI                     uint32
	hardwareBytes                            uint64
	launches                                 int
	selected, longScoreboard, stalled, total uint64
	reasons                                  map[string]uint64
}

func (e optimizerPCEvidence) addProvenance(p map[string]string, captureSHA string) error {
	reasons, err := json.Marshal(e.reasons)
	if err != nil {
		return err
	}
	p["pc_evidence"] = "raw-pc-sampling/v1"
	p["pc_capture_sha256"] = captureSHA
	p["pc_journal_sha256"] = e.journalSHA256
	p["pc_session"] = e.session
	p["pc_sampling_period"] = strconv.FormatUint(uint64(e.period), 10)
	p["pc_runtime_cupti"] = strconv.FormatUint(uint64(e.runtimeCUPTI), 10)
	p["pc_hardware_bytes"] = strconv.FormatUint(e.hardwareBytes, 10)
	p["pc_launches"] = strconv.Itoa(e.launches)
	p["pc_total_samples"] = strconv.FormatUint(e.total, 10)
	p["pc_selected_samples"] = strconv.FormatUint(e.selected, 10)
	p["pc_stall_samples"] = strconv.FormatUint(e.stalled, 10)
	p["pc_long_scoreboard_samples"] = strconv.FormatUint(e.longScoreboard, 10)
	p["pc_reason_samples"] = string(reasons)
	return nil
}

func optimizerPCTrial(root string, trial optimizerTrialReport, kernel, arch, module string, timing campaignMeasurement, run campaignRun, counter *trialLimiterEvidence) (optimizerPCEvidence, error) {
	if trial.PCCapture == "" || !trialDigest(trial.PCCaptureSHA256) || !trialDigest(module) {
		return optimizerPCEvidence{}, errors.New("latency evidence requires a separate pinned PC capture and exact CUBIN")
	}
	path := trial.PCCapture
	if !filepath.IsAbs(path) {
		path = filepath.Join(root, path)
	}
	cap, sha, err := readAlignmentCapture(path, cudaprof.Limits{})
	if err != nil {
		return optimizerPCEvidence{}, err
	}
	if sha != trial.PCCaptureSHA256 {
		return optimizerPCEvidence{}, errors.New("retained PC capture differs from its original SHA-256 pin")
	}
	return verifyOptimizerPCTrial(cap, kernel, arch, module, timing, run, counter)
}

func verifyOptimizerPCTrial(cap *cudaprof.Capture, kernel, arch, module string, timing campaignMeasurement, run campaignRun, counter *trialLimiterEvidence) (optimizerPCEvidence, error) {
	var out optimizerPCEvidence
	status, records, err := decodeCompleteCapture(cap, 0, 0)
	if err != nil {
		return out, err
	}
	isolation := captureIsolation(cap)
	if err := cudaprof.Require(isolation, true); err != nil {
		return out, err
	}
	info := cap.SystemInfo
	if info == nil || isolation.Receipt == nil || !status.IsolationBinding.CompletionKnown ||
		status.IsolationBinding.Session != status.Session || !slices.Contains(isolation.Receipt.Binding.GPUs, info.UUID) {
		return out, errors.New("PC capture lacks a matching isolated GPU")
	}
	cuda := info.CUDARuntimeVersion
	if cuda == "" {
		cuda = info.CUDADriverVersion
	}
	if info.UUID != timing.hardware.uuid || info.GPUName != timing.hardware.name || info.DriverVersion != timing.hardware.driver ||
		cuda != timing.hardware.cuda || info.GPUIndex < 0 {
		return out, errors.New("PC capture hardware differs from its matched timing trial")
	}
	if counter == nil || !status.CaptureSuccess || !status.CollectorFinalized || status.CaptureError != "" || status.Cancelled ||
		len(status.UnfinalizedChildPIDs) != 0 || status.UnqualifiedGenerations != 0 || status.Target == nil || status.Target.Executable == nil ||
		status.Target.Executable.SHA256 != counter.BinarySHA256 || !slices.Equal(status.Target.Command, run.Command) ||
		status.OutputDigestError != "" || status.OutputDigest != run.OutputSHA256 ||
		status.PMSampling != nil || status.Metrics == nil || status.Metrics.Requested != metricsOff || status.Metrics.Sampled != 0 || status.Metrics.Sets != 0 {
		return out, errors.New("PC capture lacks closed, PC-only evidence for the identical command, binary and output")
	}
	var caps pcReplayCapability
	if json.Unmarshal(status.Capability, &caps) != nil || !caps.valid() {
		return out, errors.New("PC capture lacks an explicit CUPTI sampling configuration")
	}
	if !validPCSession(status.Session) || status.Session == counter.Session {
		return out, errors.New("PC capture lacks a separate injector session")
	}
	journal, err := optimizerCUDAJournal(records.Journals, status.TargetPID)
	if err != nil {
		return out, err
	}
	if len(records.Graphs) != 0 || len(timing.Records.Graphs) != 0 {
		return out, errors.New("PC comparison cannot bind opaque or mixed graph launches")
	}
	moduleID, launches, err := optimizerPCLaunchCensus(records.Activities, timing.Records.Activities, journal.Name, kernel, uint32(info.GPUIndex), counter.Grid, counter.Block)
	if err != nil {
		return out, err
	}
	if err := verifyTrialModule(cap, status.Modules, moduleID, module); err != nil {
		return out, err
	}
	var cubin []byte
	for _, m := range cap.Modules {
		if m.DriverID == moduleID {
			cubin = cap.Files[m.Code.CUBIN]
			break
		}
	}
	target, err := sass.ReadTarget(bytes.NewReader(cubin))
	if err != nil || target.String() != arch {
		return out, errors.New("PC capture retained CUBIN target differs from the plan")
	}
	image, err := cudaelf.OpenCubin(bytes.NewReader(cubin))
	if err != nil {
		return out, err
	}
	defer image.Close()
	section := image.Section(".text." + kernel)
	if section == nil || section.Size == 0 || section.Size%16 != 0 || section.Flags&elf.SHF_EXECINSTR == 0 {
		return out, errors.New("PC capture CUBIN has no exact executable instruction span")
	}
	journals, err := requireJournals(cap)
	if err != nil {
		return out, err
	}
	raw := journals[journal.Name]
	maxRecords, maxBytes := decodeLimits(cap, 0, 0)
	id := wire.Identity{Process: journal.Process, Generation: journal.Generation}
	_, _ = hex.Decode(id.Session[:], []byte(status.Session))
	var details pcReplayDetails
	points, total, err := replayPCJournalWithSummary(raw, maxRecords, maxBytes, id, kernel, moduleID, module, len(cubin), &details)
	if err != nil {
		return out, err
	}
	if total != details.counts.Total || details.counts.Period != caps.Period || details.counts.HardwareBytes == 0 || details.capability != caps {
		return out, errors.New("PC samples or sampling period disagree with the selected workload and summary, or the buffer size is unmeasured")
	}
	reasons, selected, longScoreboard, err := optimizerPCReasons(points, section.Size, total)
	if err != nil {
		return out, err
	}
	return optimizerPCEvidence{
		session: status.Session, journalSHA256: campaignDigest(raw), period: caps.Period, runtimeCUPTI: caps.RuntimeCUPTI,
		launches: launches, hardwareBytes: details.counts.HardwareBytes, selected: selected, longScoreboard: longScoreboard, stalled: total - selected, total: total, reasons: reasons,
	}, nil
}

func optimizerCUDAJournal(journals []timeline.Journal, targetPID int) (timeline.Journal, error) {
	var journal timeline.Journal
	for _, j := range journals {
		if j.NoCUDA {
			continue
		}
		if journal.Name != "" || j.Process == 0 || j.Generation == 0 || targetPID <= 0 || j.Process != uint64(targetPID) {
			return timeline.Journal{}, errors.New("capture has ambiguous CUDA journal identity")
		}
		journal = j
	}
	if journal.Name == "" {
		return timeline.Journal{}, errors.New("capture lacks its target CUDA journal")
	}
	return journal, nil
}

func checkOptimizerScopeSession(cap *cudaprof.Capture, journal timeline.Journal, session string) error {
	if !validPCSession(session) {
		return errors.New("capture has an invalid injector session")
	}
	journals, err := requireJournals(cap)
	if err != nil {
		return err
	}
	maxRecords, maxBytes := decodeLimits(cap, 0, 0)
	r, err := timeline.OpenJournal(journals[journal.Name], maxBytes)
	if err != nil {
		return err
	}
	defer r.Close()
	id := wire.Identity{Process: journal.Process, Generation: journal.Generation}
	_, _ = hex.Decode(id.Session[:], []byte(session))
	d := wire.NewDecoder(r, wire.Limits{MaxRecords: uint32(min(maxRecords, math.MaxUint32))})
	d.ExpectSession(id.Session)
	first, err := d.Next()
	if err != nil || first.Identity != id || first.Sequence != 1 || first.Kind != wire.KindBootstrap {
		return errors.Join(errors.New("raw capture bootstrap differs from the reported injector session or process"), err)
	}
	for {
		rec, err := d.Next()
		if errors.Is(err, io.EOF) {
			break
		}
		if err != nil {
			return err
		}
		if rec.Identity != id {
			return errors.New("raw capture changes injector generation")
		}
		if rec.Kind == wire.KindPCSample || rec.Kind == wire.KindPMSample {
			return errors.New("raw timing or counter capture contains PC or PM sampling")
		}
	}
	return nil
}

func validPCSession(id string) bool {
	session, err := hex.DecodeString(id)
	return err == nil && len(session) == 16 && hex.EncodeToString(session) == id &&
		slices.ContainsFunc(session, func(b byte) bool { return b != 0 })
}

func optimizerPCLaunchCensus(pc, timing []timeline.Activity, journal, kernel string, device uint32, grid, block [3]int) (uint32, int, error) {
	var module uint32
	var count, expected int
	for _, a := range timing {
		if a.Subtype != "kernel" {
			continue
		}
		if a.Name != kernel || a.End <= a.Start || a.GraphID != 0 || a.GraphNodeID != 0 || a.Grid != grid || a.Block != block {
			return 0, 0, errors.New("matched timing capture lacks the exact eager launch geometry")
		}
		expected++
	}
	for _, a := range pc {
		if a.Subtype != "kernel" {
			continue
		}
		if a.Name != kernel || a.Journal != journal || a.Device != device || a.Module == 0 ||
			(module != 0 && a.Module != module) || a.End <= a.Start || a.GraphID != 0 || a.GraphNodeID != 0 ||
			a.Grid != grid || a.Block != block {
			return 0, 0, errors.New("PC launch identity or geometry differs from the matched workload")
		}
		module = a.Module
		count++
	}
	if count == 0 || count != expected {
		return 0, 0, errors.New("PC launch count differs from the matched timing workload")
	}
	return module, count, nil
}

func optimizerPCShape(dim [3]int) string {
	return strconv.Itoa(dim[0]) + "," + strconv.Itoa(dim[1]) + "," + strconv.Itoa(dim[2])
}

func optimizerPCReasons(points []limiter.PCSample, textSize, total uint64) (map[string]uint64, uint64, uint64, error) {
	reasons := make(map[string]uint64)
	var replayed uint64
	for _, point := range points {
		if point.Offset >= textSize || point.Offset%16 != 0 {
			return nil, 0, 0, fmt.Errorf("PC %#x is outside the exact CUBIN instruction span", point.Offset)
		}
		for name, n := range point.Stalls {
			short, ok := limiter.ReasonName(name)
			if !ok || n > total-replayed {
				return nil, 0, 0, errors.New("invalid or inconsistent PC reason accounting")
			}
			reasons[short] += n
			replayed += n
		}
	}
	selected := reasons["selected"]
	if replayed != total || total <= selected {
		return nil, 0, 0, errors.New("PC capture lacks a measurable non-selected stall denominator")
	}
	return reasons, selected, reasons["long_scoreboard"], nil
}
