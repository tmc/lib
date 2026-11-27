package main

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log"
	"os"
	"path/filepath"
	"sync"

	"github.com/tmc/lib/nvidia/cupti"
	"github.com/tmc/lib/nvidia/x/isa/sass"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/limiter"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/stallmap"
	"github.com/tmc/lib/nvidia/x/obs/cuptix"
)

const (
	tpProfileExternalKind = cupti.ExternalCorrelationKindCustom2
	tpProfileFileLimit    = 64 << 20
)

// serveTPGPUVisAcquisition is one retained native serialized PC acquisition.
// It is published atomically by its owner after closing and draining CUPTI.
// The stock agent's aggregate PC wire records cannot produce this input.
type serveTPGPUVisAcquisition struct {
	Identity          cudaprof.InjectIdentity
	CaptureID, Device string
	Rank, Ordinal     int
	StartNS, EndNS    int64
	Correlation       uint32
	ModuleSequence    uint64
	Source, PTX, SASS []byte
	Inventory         cuptix.ReasonInventory
	Batch             cuptix.Batch
	Batches           []cuptix.Batch
	Phase             cuptix.PhaseManifest
}

var errTPJournalNotFinalized = errors.New("TP GPUVis journal has not finalized")

type serveTPGPUVisSource struct {
	dir              string
	rank             serveTPGPUVisRank
	session          [16]byte
	pid              uint64
	external         uint64
	identify         func([]byte, int) (cuptix.CubinIdentity, error)
	evaluateCounters func(string, string, cudaprof.NativeCounterReport, cudaprof.NativeCounterSet, *serveTPGPUVisRangePlan) (map[string]float64, string, error)

	mu           sync.Mutex
	launch       *serveTPGPUVisObservedLaunch
	profile      *serveTPGPUVisProfile
	failure      error
	pending      *serveTPGPUVisPending
	publishOwned bool
	counter      *serveTPGPUVisCounterRequest
	counterPlan  *cuptix.RangePlan
}

func newServeTPGPUVisSource(dir, session string, pid, external uint64, rank serveTPGPUVisRank) (*serveTPGPUVisSource, error) {
	s := &serveTPGPUVisSource{
		dir: dir, rank: rank, pid: pid, external: external, identify: cuptix.IdentifyCubin,
	}
	b, err := hex.DecodeString(session)
	if err != nil || len(b) != len(s.session) || pid == 0 || external == 0 || rank.Rank != 0 {
		return nil, errors.New("TP GPUVis source requires a session, process and rank-0 launch marker")
	}
	copy(s.session[:], b)
	if s.session == [16]byte{} {
		return nil, errors.New("TP GPUVis source requires a nonzero session")
	}
	s.evaluateCounters = s.evaluateTPGPUMetrics
	return s, nil
}

func (s *serveTPGPUVisSource) observe(ctx context.Context, read func(context.Context) (serveTPGPUVisEvidence, error)) (serveTPGPUVisEvidence, error) {
	e, err := read(ctx)
	if err != nil {
		return e, err
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.failure != nil {
		return e, s.failure
	}
	if s.launch == nil {
		if err := s.load(ctx); err != nil {
			return e, err
		}
	}
	if s.launch != nil {
		e.Launches = []serveTPGPUVisObservedLaunch{*s.launch}
	}
	return e, nil
}

func (s *serveTPGPUVisSource) fail(err error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.failure == nil {
		s.failure = err
		log.Printf("TP GPUVis profiling unavailable: %v", err)
	}
}

func (s *serveTPGPUVisSource) profiles(context.Context) ([]serveTPGPUVisProfile, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.profile == nil {
		return nil, nil
	}
	return []serveTPGPUVisProfile{*s.profile}, nil
}

func (s *serveTPGPUVisSource) load(ctx context.Context) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	if s.counter != nil {
		return s.publishCounter(*s.counter)
	}
	if s.publishOwned {
		if s.pending != nil {
			return s.publishPending(*s.pending)
		}
		return nil
	}
	b, err := readTPProfileFile(filepath.Join(s.dir, "acquisition.json"))
	if errors.Is(err, os.ErrNotExist) {
		return nil
	}
	if err != nil {
		return err
	}
	var in serveTPGPUVisAcquisition
	if err := json.Unmarshal(b, &in); err != nil {
		return fmt.Errorf("decode TP GPUVis acquisition: %w", err)
	}
	if in.Identity.Session != s.session || in.Identity.Process != s.pid || in.Identity.Generation == 0 ||
		in.CaptureID != s.rank.CaptureID || in.Device != s.rank.Device || in.Rank != s.rank.Rank || in.Ordinal != s.rank.Ordinal ||
		in.StartNS != s.rank.StartNS || in.EndNS != s.rank.EndNS || in.Correlation == 0 || in.ModuleSequence == 0 {
		return errors.New("incompatible TP GPUVis acquisition scope")
	}
	journal, err := s.readJournal()
	if err != nil {
		return err
	}
	launch, module, err := s.launchInJournal(journal.Records, in)
	if err != nil {
		return err
	}
	cubin, err := s.readModule(module)
	if err != nil {
		return err
	}
	p, err := s.buildProfile(in, launch.Identity, cubin)
	if err != nil {
		return err
	}
	s.launch, s.profile = &launch, &p
	return nil
}

func (s *serveTPGPUVisSource) readJournal() (cudaprof.Recovery, error) {
	journal, err := cudaprof.ReadJournal(filepath.Join(s.dir, "capture.journal"), cudaprof.InjectLimits{
		MaxRecords: 4096, MaxPayload: 16 << 10,
	})
	if err != nil {
		return journal, err
	}
	if !journal.Complete || journal.Truncated || journal.Stats.Gaps != 0 || journal.Stats.Dropped != 0 {
		return journal, errors.New("incomplete or lossy TP GPUVis journal")
	}
	return journal, requireTPGPUVisFinalization(journal.Records)
}

func (s *serveTPGPUVisSource) readModule(module serveTPGPUVisJournalModule) ([]byte, error) {
	if module.File == "" || !filepath.IsLocal(module.File) || filepath.Base(module.File) != module.File {
		return nil, errors.New("invalid TP GPUVis module filename")
	}
	cubin, err := readTPProfileFile(filepath.Join(s.dir, "modules", module.File))
	if err != nil {
		return nil, err
	}
	if len(cubin) != module.Size || fmt.Sprintf("%x", sha256.Sum256(cubin)) != module.SHA256 {
		return nil, errors.New("TP GPUVis retained module image mismatch")
	}
	return cubin, nil
}

func requireTPGPUVisFinalization(records []cudaprof.InjectRecord) error {
	if len(records) == 0 || records[len(records)-1].Kind != cudaprof.KindFinalized {
		return errTPJournalNotFinalized
	}
	for _, r := range records[:len(records)-1] {
		if r.Kind == cudaprof.KindFinalized {
			return errors.New("TP GPUVis journal has multiple final records")
		}
	}
	var final struct {
		State      string  `json:"state"`
		Activity   *uint64 `json:"activity"`
		Dropped    *uint64 `json:"dropped"`
		Native     *uint64 `json:"native_dropped"`
		Queue      *uint64 `json:"queue_dropped"`
		Oversize   *uint64 `json:"queue_oversize_dropped"`
		Contention *uint64 `json:"queue_contention_dropped"`
		Capacity   *uint64 `json:"queue_capacity_dropped"`
	}
	if err := json.Unmarshal(records[len(records)-1].Payload, &final); err != nil {
		return fmt.Errorf("decode TP GPUVis finalization: %w", err)
	}
	if final.State != "collected" || final.Activity == nil || *final.Activity == 0 {
		return errors.New("TP GPUVis journal did not finalize with activity")
	}
	for _, count := range []*uint64{final.Dropped, final.Native, final.Queue, final.Oversize, final.Contention, final.Capacity} {
		if count == nil || *count != 0 {
			return errors.New("TP GPUVis journal final losses were unknown or nonzero")
		}
	}
	return nil
}

type serveTPGPUVisJournalModule struct {
	Sequence, Stamp uint64 `json:"-"`
	ID              uint32 `json:"module_id"`
	File            string `json:"module_file"`
	Size            int    `json:"module_size"`
	SHA256          string `json:"module_sha256"`
	Stored          bool   `json:"module_stored"`
}

func (s *serveTPGPUVisSource) launchInJournal(records []cudaprof.InjectRecord, in serveTPGPUVisAcquisition) (serveTPGPUVisObservedLaunch, serveTPGPUVisJournalModule, error) {
	return s.joinJournal(records, in, nil)
}

func (s *serveTPGPUVisSource) joinJournal(records []cudaprof.InjectRecord, in serveTPGPUVisAcquisition, counter *serveTPGPUVisCounterRequest) (serveTPGPUVisObservedLaunch, serveTPGPUVisJournalModule, error) {
	var launch serveTPGPUVisObservedLaunch
	var module serveTPGPUVisJournalModule
	var capability, link bool
	var moduleCounts = make(map[uint32]int)
	modules := make(map[uint32]serveTPGPUVisJournalModule)
	for _, r := range records {
		if r.Identity != in.Identity || r.Kind == cudaprof.KindFailure {
			return launch, module, errors.New("foreign or failed TP GPUVis journal generation")
		}
		switch r.Kind {
		case cudaprof.KindCapability:
			var c struct {
				Unified bool   `json:"clocks_unified"`
				Clock   string `json:"cupti_clock"`
			}
			if err := json.Unmarshal(r.Payload, &c); err != nil || capability || !c.Unified || c.Clock != "monotonic" {
				return launch, module, errors.New("TP GPUVis journal lacks unified CLOCK_MONOTONIC")
			}
			capability = true
		case cudaprof.KindExternal:
			var x struct {
				Kind        uint32 `json:"external_kind"`
				ID          uint64 `json:"external_id"`
				Correlation uint32 `json:"correlation"`
			}
			if err := json.Unmarshal(r.Payload, &x); err != nil {
				return launch, module, err
			}
			if x.Correlation == in.Correlation && x.Kind == uint32(tpProfileExternalKind) {
				if link || x.ID != s.external {
					return launch, module, errors.New("ambiguous or foreign TP GPUVis launch marker")
				}
				link = true
			}
		case cudaprof.KindActivity:
			var a cudaprof.ActivityRecord
			if err := json.Unmarshal(r.Payload, &a); err != nil {
				return launch, module, err
			}
			if a.Subtype != "kernel" || a.Correlation != in.Correlation {
				continue
			}
			if counter != nil {
				// The profiler can emit WaitNs under the workload correlation.
				if a.Name == "WaitNs" && a.ModuleID == 0 {
					continue
				}
				if a.Name != counter.config.Entry || a.Context != counter.contextID || a.Stream != counter.streamID ||
					a.Start < counter.start || a.End > counter.end {
					return launch, module, errors.New("counter set does not identify the marked eager ServeEmbed launch")
				}
			}
			if launch.Activity.Correlation != 0 || !a.Valid || int64(a.Device) != int64(in.Ordinal) || a.Context == 0 ||
				a.GraphID != 0 || a.GraphNodeID != 0 || (a.DeviceLaunched != nil && *a.DeviceLaunched) ||
				a.ModuleID == 0 || a.Name == "" ||
				a.Start != r.Timestamp || a.Start < uint64(in.StartNS) || a.End > uint64(in.EndNS) || a.End <= a.Start ||
				(a.Process != 0 && a.Process != s.pid) {
				return launch, module, errors.New("ambiguous or invalid eager TP GPUVis launch")
			}
			a.Process = s.pid
			launch.Activity = a
		case cudaprof.KindModule:
			var m serveTPGPUVisJournalModule
			if err := json.Unmarshal(r.Payload, &m); err != nil {
				return launch, module, err
			}
			moduleCounts[m.ID]++
			m.Sequence, m.Stamp = r.Sequence, r.Timestamp
			modules[m.ID] = m
		}
	}
	a := launch.Activity
	module = modules[a.ModuleID]
	if !capability || !link || a.Correlation == 0 || !module.Stored ||
		module.ID != a.ModuleID || moduleCounts[module.ID] != 1 || module.Stamp == 0 || module.Stamp > a.Start ||
		(in.ModuleSequence != 0 && in.ModuleSequence != module.Sequence) {
		return launch, module, errors.New("TP GPUVis launch lacks an exact clock, marker or loaded module")
	}
	a.ModuleSHA256 = module.SHA256
	launch.Activity = a
	launch.Identity = serveTPGPUVisLaunch{
		CaptureID: in.CaptureID, Device: in.Device, Rank: in.Rank, Ordinal: in.Ordinal,
		CaptureStartNS: in.StartNS, CaptureEndNS: in.EndNS, LaunchStartNS: int64(a.Start), LaunchEndNS: int64(a.End), Clock: "host_monotonic_ns",
		Session: hex.EncodeToString(in.Identity.Session[:]), Process: a.Process, ProcessGeneration: in.Identity.Generation, Context: a.Context, Stream: a.Stream, Correlation: a.Correlation, NativeStart: a.Start, NativeEnd: a.End,
		Module: fmt.Sprintf("module-%d", module.ID), DriverModule: module.ID, Generation: module.Sequence,
		CubinSHA256: module.SHA256, Entry: a.Name,
	}
	return launch, module, nil
}

func tpGPUVisPCSamples(in serveTPGPUVisAcquisition) ([]cuptix.PC, error) {
	batches := in.Batches
	if len(batches) == 0 {
		batches = []cuptix.Batch{in.Batch}
	} else if in.Batch.Valid || len(in.Batch.PCs) != 0 || in.Batch.TotalSamples != 0 {
		return nil, errors.New("TP GPUVis acquisition has two batch representations")
	}
	raw, allPCs, err := tpGPUVisSerializedBatches(batches, in.Inventory, in.Phase)
	if err != nil {
		return nil, err
	}
	phase := in.Phase
	if !phase.Complete || !phase.FinalDrain || !phase.PeriodVerified || phase.Batches != len(batches) ||
		phase.Cleanup != cuptix.CleanupReleased || phase.Coverage != cuptix.CoverageMeasured ||
		phase.SessionFailed || phase.DrainLimited || phase.HardwareFull || phase.RemainingPCs != 0 ||
		phase.LostSamples != 0 || phase.Named == 0 || phase.Unattributed != 0 || phase.Unreported != 0 ||
		phase.NonUserSamples > phase.TotalSamples || phase.EligibleSamples != phase.TotalSamples-phase.NonUserSamples ||
		phase.Named != phase.EligibleSamples || phase.RawSHA256 != sha256.Sum256(raw) {
		return nil, errors.New("TP GPUVis native profile lacks a sealed loss-free phase")
	}
	return allPCs, nil
}

func (s *serveTPGPUVisSource) buildProfile(in serveTPGPUVisAcquisition, launch serveTPGPUVisLaunch, cubin []byte) (serveTPGPUVisProfile, error) {
	allPCs, err := tpGPUVisPCSamples(in)
	if err != nil {
		return serveTPGPUVisProfile{}, err
	}
	cu, err := s.identify(cubin, tpProfileFileLimit)
	if err != nil {
		return serveTPGPUVisProfile{}, err
	}
	if cu.CRC == 0 || cu.CUPTIVersion != in.Inventory.CUPTIVersion || fmt.Sprintf("%x", cu.SHA256) != launch.CubinSHA256 {
		return serveTPGPUVisProfile{}, errors.New("TP GPUVis native CUBIN identity mismatch")
	}
	var pcs []limiter.PCSample
	for _, pc := range allPCs {
		if pc.CRC != cu.CRC || pc.CorrelationID != launch.Correlation || pc.Name != launch.Entry ||
			pc.FunctionIndex != allPCs[0].FunctionIndex {
			return serveTPGPUVisProfile{}, errors.New("TP GPUVis PC row belongs to another launch or CUBIN")
		}
		counts := make(map[string]uint64, len(pc.Reasons))
		for _, reason := range pc.Reasons {
			name := in.Inventory.Lookup(reason.Index)
			if name == "" {
				return serveTPGPUVisProfile{}, errors.New("TP GPUVis PC row lacks a native reason")
			}
			counts[name] += uint64(reason.Samples)
		}
		pcs = append(pcs, limiter.PCSample{Function: launch.Entry, Offset: pc.Offset, Stalls: counts})
	}
	dis, err := sass.ParseString(string(in.SASS))
	if err != nil {
		return serveTPGPUVisProfile{}, err
	}
	m, err := stallmap.Build(launch.Entry, pcs, dis.Function(launch.Entry), cubin)
	if err != nil || m.TotalSamples != in.Phase.Named || m.UnknownSamples != 0 {
		return serveTPGPUVisProfile{}, errors.New("TP GPUVis PC rows did not resolve against the retained disassembly")
	}
	receipt, err := tpGPUVisPCReceiptDigest(in)
	if err != nil {
		return serveTPGPUVisProfile{}, err
	}
	return serveTPGPUVisProfile{Launch: launch, Code: tpGPUVisCode(in, launch, cubin), StallMap: m, ReceiptSHA256: receipt}, nil
}

func tpGPUVisPCReceiptDigest(in serveTPGPUVisAcquisition) (string, error) {
	data, err := json.Marshal(in)
	if err != nil {
		return "", err
	}
	return fmt.Sprintf("%x", sha256.Sum256(data)), nil
}

func tpGPUVisCode(in serveTPGPUVisAcquisition, launch serveTPGPUVisLaunch, cubin []byte) *cudaprof.Capture {
	f := cudaprof.CodeFiles{Source: "kernel.cu", PTX: "kernel.ptx", SASS: "kernel.sass", CUBIN: "kernel.cubin"}
	return &cudaprof.Capture{
		Files:   map[string][]byte{f.Source: in.Source, f.PTX: in.PTX, f.SASS: in.SASS, f.CUBIN: cubin},
		Modules: []cudaprof.Module{{ID: launch.Module, DriverID: launch.DriverModule, ImageSHA256: launch.CubinSHA256, Generation: launch.Generation, Code: f}},
	}
}

func readTPProfileFile(path string) ([]byte, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	b, err := io.ReadAll(io.LimitReader(f, tpProfileFileLimit+1))
	if len(b) > tpProfileFileLimit {
		return nil, errors.New("TP GPUVis evidence file exceeds limit")
	}
	return b, err
}
