package main

import (
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"time"

	"github.com/tmc/lib/nvidia/cupti"
	"github.com/tmc/lib/nvidia/x/obs/cuptix"
)

type serveTPGPUVisPublisherConfig struct {
	Schema, Session, Device string
	Rank, Ordinal           int
	Entry, Module           string
	Generation              uint64
	DriverModule            uint32
	CubinSHA256             string
	Source, PTX, SASS       []byte
	CodeSHA256              [3]string
	CounterOnly             bool `json:",omitempty"`
	metricsDir              string
	rangePlan               *serveTPGPUVisRangePlan
	Period                  uint32
	ReasonIDs               []uint32
	Inventory               cuptix.ReasonInventory
}

type serveTPGPUVisPending struct {
	acquisition serveTPGPUVisAcquisition
	cubinSHA256 string
	entry       string
}

func tpGPUVisSerializedBatches(batches []cuptix.Batch, inventory cuptix.ReasonInventory, phase cuptix.PhaseManifest) ([]byte, []cuptix.PC, error) {
	if len(batches) == 0 || len(batches) > 64 || inventory.CUPTIVersion == 0 {
		return nil, nil, errors.New("invalid TP GPUVis sampling batches")
	}
	var raw []byte
	var pcs []cuptix.PC
	var total, nonUser, rangeID uint64
	for _, b := range batches {
		if !b.Valid || b.CollectionMode != cupti.PcSamplingCollectionModeKernelSerialized ||
			b.CUPTIVersion != inventory.CUPTIVersion || b.DroppedSamples != 0 || b.HardwareBufferFull != 0 ||
			b.TotalSamples > phase.TotalSamples-total || b.NonUserSamples > phase.NonUserSamples-nonUser {
			return nil, nil, errors.New("TP GPUVis requires complete serialized native PC batches")
		}
		if len(b.PCs) != 0 {
			if b.RangeID == 0 || (rangeID != 0 && rangeID != b.RangeID) || len(b.PCs) > 65536-len(pcs) {
				return nil, nil, errors.New("TP GPUVis sampled ranges are ambiguous or exceed the budget")
			}
			pcs = append(pcs, b.PCs...)
			rangeID = b.RangeID
		}
		total += b.TotalSamples
		nonUser += b.NonUserSamples
		var err error
		raw, err = b.AppendBinary(raw)
		if err != nil {
			return nil, nil, err
		}
	}
	if len(pcs) == 0 || total != phase.TotalSamples || nonUser != phase.NonUserSamples || batches[len(batches)-1].RemainingPCs != 0 {
		return nil, nil, errors.New("TP GPUVis serialized phase is incomplete or has no PC samples")
	}
	return raw, pcs, nil
}

func (s *serveTPGPUVisSource) sealReportedPhase(cfg serveTPGPUVisPublisherConfig, req cuptix.PhaseRequest, report cuptix.PhaseReport, start, end time.Time) error {
	if cfg.Inventory.CUPTIVersion != report.Info.Inventory.CUPTIVersion ||
		!slices.Equal(cfg.Inventory.Reasons, report.Info.Inventory.Reasons) {
		return errors.New("actual CUPTI reason inventory differs from publisher configuration")
	}
	var raw []byte
	for _, b := range report.Batches {
		var err error
		raw, err = b.AppendBinary(raw)
		if err != nil {
			return err
		}
	}
	phase, err := cuptix.SealPhase(req, report, cuptix.PhaseObservation{Start: start, End: end, Raw: raw})
	if err != nil {
		return err
	}
	if phase.Coverage != cuptix.CoverageMeasured || phase.Cleanup != cuptix.CleanupReleased {
		return errors.New("TP GPUVis serialized phase did not finish loss-free")
	}
	_, pcs, err := tpGPUVisSerializedBatches(report.Batches, report.Info.Inventory, phase)
	if err != nil {
		return err
	}
	correlation := pcs[0].CorrelationID
	if correlation == 0 {
		return errors.New("CUPTI serialized phase provided no native launch correlation")
	}
	for _, pc := range pcs {
		if pc.CorrelationID != correlation {
			return errors.New("TP GPUVis serialized phase sampled multiple launches")
		}
	}
	i := serveTPGPUVisAcquisition{
		CaptureID: s.rank.CaptureID, Rank: s.rank.Rank, Ordinal: s.rank.Ordinal, Device: s.rank.Device,
		StartNS: s.rank.StartNS, EndNS: s.rank.EndNS, Correlation: correlation,
		Source: cfg.Source, PTX: cfg.PTX, SASS: cfg.SASS,
		Inventory: report.Info.Inventory, Batches: report.Batches, Phase: phase,
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	s.pending = &serveTPGPUVisPending{acquisition: i, cubinSHA256: cfg.CubinSHA256, entry: cfg.Entry}
	return nil
}

// publishPending runs under the source lock. The activity owner may finalize
// after the serialized PC capture; until then the HTTP route remains phase-only.
func (s *serveTPGPUVisSource) publishPending(p serveTPGPUVisPending) error {
	journal, err := s.readJournal()
	if errors.Is(err, errTPJournalNotFinalized) || errors.Is(err, os.ErrNotExist) {
		return nil
	}
	if err != nil {
		return err
	}
	i := p.acquisition
	i.Identity = journal.Records[0].Identity
	if i.Identity.Process != s.pid || i.Identity.Session != s.session || i.Identity.Generation == 0 {
		return errors.New("TP GPUVis publisher journal is from another process or session")
	}
	launch, module, err := s.launchInJournal(journal.Records, i)
	if err != nil {
		return err
	}
	if module.SHA256 != p.cubinSHA256 || (p.entry != "" && launch.Identity.Entry != p.entry) {
		return errors.New("TP GPUVis publisher code describes a different loaded CUBIN")
	}
	i.ModuleSequence = module.Sequence
	cubin, err := s.readModule(module)
	if err != nil {
		return err
	}
	profile, err := s.buildProfile(i, launch.Identity, cubin)
	if err != nil {
		return err
	}
	if _, err := s.rank.bindProfiles([]serveTPGPUVisObservedLaunch{launch}, []serveTPGPUVisProfile{profile}); err != nil {
		return err
	}
	if err := writeTPGPUVisAcquisition(s.dir, i); err != nil {
		return err
	}
	s.launch, s.profile, s.pending = &launch, &profile, nil
	return nil
}

func writeTPGPUVisAcquisition(dir string, in serveTPGPUVisAcquisition) error {
	return writeTPGPUVisJSON(dir, "acquisition.json", in)
}

func writeTPGPUVisJSON(dir, name string, value any) error {
	b, err := json.Marshal(value)
	if err != nil {
		return err
	}
	if len(b) > tpProfileFileLimit {
		return fmt.Errorf("TP GPUVis %s exceeds the transport budget", name)
	}
	f, err := os.CreateTemp(dir, "."+name+"-*")
	if err != nil {
		return err
	}
	defer os.Remove(f.Name())
	_, writeErr := f.Write(b)
	if err := errors.Join(writeErr, f.Sync(), f.Close()); err != nil {
		return err
	}
	// Link publishes the complete file without replacing an existing owner.
	if err := os.Link(f.Name(), filepath.Join(dir, name)); err != nil {
		return fmt.Errorf("publish TP GPUVis %s: %w", name, err)
	}
	return nil
}
