package main

import (
	"bytes"
	"crypto/sha256"
	"encoding/binary"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"path/filepath"
	"strconv"
	"strings"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/limiter"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/stallmap"
	"github.com/tmc/lib/nvidia/x/obs/iket"
)

type pairedTPGPUVisRun struct {
	Launch         serveTPGPUVisLaunch `json:"launch"`
	TimelineSHA256 string              `json:"timeline_sha256"`
	Timeline       json.RawMessage     `json:"timeline"`
}

type pairedTPGPUVisReport struct {
	Schema      string            `json:"schema"`
	Device      string            `json:"device"`
	Entry       string            `json:"entry"`
	CubinSHA256 string            `json:"cubin_sha256"`
	PC          pairedTPGPUVisRun `json:"pc"`
	Counters    pairedTPGPUVisRun `json:"counters"`
}

func runPairTPGPUVis(args []string, out io.Writer) error {
	fs := flag.NewFlagSet("pair-tp-gpuvis", flag.ContinueOnError)
	pcTimeline := fs.String("pc-timeline", "", "original rank-0 PC GPUVis timeline JSON")
	pcJournal := fs.String("pc-journal-dir", "", "producer directory containing the PC journal, modules and acquisition")
	counterTimeline := fs.String("counter-timeline", "", "original rank-0 counter GPUVis timeline JSON")
	counterJournal := fs.String("counter-journal-dir", "", "producer directory containing the counter journal and modules")
	counterMetrics := fs.String("counter-metrics-dir", "", "producer directory containing the native counter report and image")
	if err := fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return nil
		}
		return err
	}
	if fs.NArg() != 0 || *pcTimeline == "" || *pcJournal == "" || *counterTimeline == "" || *counterJournal == "" || *counterMetrics == "" {
		return errors.New("pair-tp-gpuvis requires both timelines, both producer journal directories and the counter metrics directory")
	}
	pc, err := readPairedTPGPUVisRun(*pcTimeline, *pcJournal, "")
	if err != nil {
		return fmt.Errorf("PC run: %w", err)
	}
	counter, err := readPairedTPGPUVisRun(*counterTimeline, *counterJournal, *counterMetrics)
	if err != nil {
		return fmt.Errorf("counter run: %w", err)
	}
	if pc.Launch.CaptureID == counter.Launch.CaptureID || pc.Launch.Session == counter.Launch.Session {
		return errors.New("paired GPUVis runs must retain distinct capture IDs and injector sessions")
	}
	if pc.Launch.Device != counter.Launch.Device || pc.Launch.Entry != counter.Launch.Entry ||
		pc.Launch.CubinSHA256 != counter.Launch.CubinSHA256 {
		return errors.New("paired GPUVis runs used different device UUID, kernel entry or loaded CUBIN")
	}
	return json.NewEncoder(out).Encode(pairedTPGPUVisReport{
		Schema: "llama-infer-tp-gpuvis-pair/v1", Device: pc.Launch.Device, Entry: pc.Launch.Entry,
		CubinSHA256: pc.Launch.CubinSHA256, PC: pc, Counters: counter,
	})
}

func readPairedTPGPUVisRun(timeline, dir, metricsDir string) (pairedTPGPUVisRun, error) {
	raw, err := readTPProfileFile(timeline)
	if err != nil {
		return pairedTPGPUVisRun{}, err
	}
	var t struct {
		Format      string            `json:"format"`
		OtherData   map[string]string `json:"otherData"`
		TraceEvents []struct {
			Name     string          `json:"name"`
			Category string          `json:"cat"`
			Phase    string          `json:"ph"`
			Args     json.RawMessage `json:"args"`
		} `json:"traceEvents"`
	}
	if err := json.Unmarshal(raw, &t); err != nil {
		return pairedTPGPUVisRun{}, err
	}
	if t.Format != iket.GPUVisTimelineFormat {
		return pairedTPGPUVisRun{}, errors.New("unsupported GPUVis timeline format")
	}
	var event struct {
		Kernel   string                      `json:"kernel"`
		Cubin    string                      `json:"cubin_sha256"`
		Receipt  *serveTPGPUVisLaunchReceipt `json:"launch_evidence"`
		StallMap *stallmap.Map               `json:"stallmap"`
		Limiter  *limiter.Verdict            `json:"limiter"`
	}
	found := false
	for _, e := range t.TraceEvents {
		if e.Name != "kernel_profile" || e.Category != "profiler,capture_evidence" || e.Phase != "M" {
			continue
		}
		if found {
			return pairedTPGPUVisRun{}, errors.New("ambiguous GPUVis kernel profile")
		}
		if err := json.Unmarshal(e.Args, &event); err != nil {
			return pairedTPGPUVisRun{}, err
		}
		found = true
	}
	if !found || event.Receipt == nil || event.Receipt.Schema != tpGPUVisLaunchReceiptSchema {
		return pairedTPGPUVisRun{}, errors.New("GPUVis timeline lacks producer launch provenance")
	}
	r := *event.Receipt
	id := r.Launch
	rank := serveTPGPUVisRank{
		CaptureID: t.OtherData["capture_id"], Device: t.OtherData["device"], Rank: id.Rank, Ordinal: id.Ordinal,
	}
	rank.StartNS, err = strconv.ParseInt(t.OtherData["capture_start_ns"], 10, 64)
	if err != nil {
		return pairedTPGPUVisRun{}, err
	}
	rank.EndNS, err = strconv.ParseInt(t.OtherData["capture_end_ns"], 10, 64)
	if err != nil {
		return pairedTPGPUVisRun{}, err
	}
	if !rank.containsLaunch(id) || id.Rank != 0 || id.Ordinal < 0 || rank.StartNS <= 0 || rank.EndNS <= rank.StartNS ||
		id.Entry != tpPublisherEntry || event.Kernel != id.Entry || event.Cubin != id.CubinSHA256 ||
		!tpPublisherHex(id.CubinSHA256, 32) || !tpPublisherHex(r.ReceiptSHA256, 32) || !tpPublisherHex(id.Session, 16) ||
		!strings.HasPrefix(id.Device, "cuda:") || !tpPublisherHex(strings.TrimPrefix(id.Device, "cuda:"), 16) {
		return pairedTPGPUVisRun{}, errors.New("GPUVis provenance does not match its rank timeline or artifact")
	}
	if metricsDir == "" {
		if r.CounterImage != nil || r.CounterImageSHA256 != "" || event.Limiter != nil || event.StallMap == nil || event.StallMap.Schema != stallmap.Schema ||
			event.StallMap.Kernel != id.Entry || event.StallMap.CubinSHA256 != id.CubinSHA256 ||
			event.StallMap.TotalSamples == 0 || event.StallMap.UnknownSamples != 0 ||
			(event.StallMap.Device != "" && event.StallMap.Device != id.Device) {
			return pairedTPGPUVisRun{}, errors.New("GPUVis PC run lacks a verified stall map")
		}
	} else if r.CounterImage == nil || !tpPublisherHex(r.CounterImageSHA256, 32) || event.StallMap != nil || event.Limiter == nil || event.Limiter.Kernel != id.Entry {
		return pairedTPGPUVisRun{}, errors.New("GPUVis counter run lacks a single limiter measurement")
	}
	key := sha256.Sum256([]byte(rank.CaptureID))
	source, err := newServeTPGPUVisSource(dir, id.Session, id.Process, binary.BigEndian.Uint64(key[:8]), rank)
	if err != nil {
		return pairedTPGPUVisRun{}, err
	}
	journal, err := source.readJournal()
	if err != nil {
		return pairedTPGPUVisRun{}, err
	}
	in := serveTPGPUVisAcquisition{
		Identity:  cudaprof.InjectIdentity{Session: source.session, Process: id.Process, Generation: id.ProcessGeneration},
		CaptureID: id.CaptureID, Device: id.Device, Rank: id.Rank, Ordinal: id.Ordinal, StartNS: id.CaptureStartNS, EndNS: id.CaptureEndNS,
		Correlation: id.Correlation, ModuleSequence: id.Generation,
	}
	var counter *serveTPGPUVisCounterRequest
	if metricsDir != "" {
		counter = &serveTPGPUVisCounterRequest{
			config: serveTPGPUVisPublisherConfig{Entry: id.Entry}, contextID: id.Context, streamID: id.Stream,
			start: id.NativeStart, end: id.NativeEnd,
		}
	}
	launch, module, err := source.joinJournal(journal.Records, in, counter)
	if err != nil {
		return pairedTPGPUVisRun{}, err
	}
	if launch.Identity != id {
		return pairedTPGPUVisRun{}, errors.New("GPUVis launch differs from its finalized producer journal")
	}
	if _, err := source.readModule(module); err != nil {
		return pairedTPGPUVisRun{}, err
	}
	if metricsDir == "" {
		err = verifyPairedTPGPUVisPC(dir, in, r, event.StallMap.TotalSamples)
	} else {
		err = verifyPairedTPGPUVisCounter(metricsDir, r)
	}
	if err != nil {
		return pairedTPGPUVisRun{}, err
	}
	return pairedTPGPUVisRun{Launch: id, TimelineSHA256: fmt.Sprintf("%x", sha256.Sum256(raw)), Timeline: bytes.TrimSpace(raw)}, nil
}

func verifyPairedTPGPUVisPC(dir string, key serveTPGPUVisAcquisition, r serveTPGPUVisLaunchReceipt, samples uint64) error {
	raw, err := readTPProfileFile(filepath.Join(dir, "acquisition.json"))
	if err != nil {
		return err
	}
	var in serveTPGPUVisAcquisition
	if err := json.Unmarshal(raw, &in); err != nil {
		return err
	}
	digest, err := tpGPUVisPCReceiptDigest(in)
	if err != nil {
		return err
	}
	if digest != r.ReceiptSHA256 || in.Identity != key.Identity || in.CaptureID != key.CaptureID ||
		in.Device != key.Device || in.Rank != key.Rank || in.Ordinal != key.Ordinal ||
		in.StartNS != key.StartNS || in.EndNS != key.EndNS || in.Correlation != key.Correlation ||
		in.ModuleSequence != key.ModuleSequence || in.Phase.Named != samples {
		return errors.New("PC acquisition does not match the GPUVis receipt")
	}
	pcs, err := tpGPUVisPCSamples(in)
	if err != nil {
		return err
	}
	for _, pc := range pcs {
		if pc.CRC == 0 || pc.CRC != pcs[0].CRC || pc.FunctionIndex != pcs[0].FunctionIndex || pc.CorrelationID != key.Correlation || pc.Name != r.Launch.Entry {
			return errors.New("PC acquisition includes data from another launch or entry")
		}
	}
	return nil
}

func verifyPairedTPGPUVisCounter(dir string, r serveTPGPUVisLaunchReceipt) error {
	id := r.Launch
	base := filepath.Join(dir, fmt.Sprintf("metrics-%d-%d", id.Process, id.ProcessGeneration))
	data, err := readTPProfileFile(base + ".json")
	if err != nil {
		return err
	}
	if fmt.Sprintf("%x", sha256.Sum256(data)) != r.ReceiptSHA256 {
		return errors.New("counter report does not match the GPUVis receipt")
	}
	report, err := cudaprof.ParseNativeCounterReport(data)
	if err != nil {
		return err
	}
	if report.PID != id.Process || report.Generation != id.ProcessGeneration {
		return errors.New("counter report is from another GPUVis generation")
	}
	for _, set := range report.Sets {
		if set.Image != *r.CounterImage || set.ContextID != id.Context || set.CorrelationID != id.Correlation || set.Symbol != id.Entry {
			continue
		}
		raw, err := readTPProfileFile(fmt.Sprintf("%s-%d.cdi", base, set.Image))
		if err != nil {
			return err
		}
		if fmt.Sprintf("%x", sha256.Sum256(raw)) != r.CounterImageSHA256 {
			return errors.New("counter image bytes differ from the measured GPUVis receipt")
		}
		chip, version, _, err := cudaprof.ParseNativeCounterImage(raw)
		if err != nil {
			return err
		}
		if chip != report.Chip || version != report.CUPTI {
			return errors.New("counter image is from another native capture configuration")
		}
		return nil
	}
	return errors.New("counter report lacks the measured GPUVis launch")
}
