package main

import (
	"bytes"
	"crypto/sha256"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"

	"github.com/tmc/lib/nvidia/cupti"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/limiter"
	"github.com/tmc/lib/nvidia/x/obs/cuptix"
)

type serveTPGPUVisCounterRequest struct {
	config              serveTPGPUVisPublisherConfig
	dir, chip           string
	contextID, streamID uint32
	start, end          uint64
}

type serveTPGPUVisRangePlan struct {
	digest       string
	Schema       string            `json:"schema"`
	Session      string            `json:"session"`
	Entry        string            `json:"entry"`
	Chip         string            `json:"chip"`
	CUPTIVersion uint32            `json:"cupti_version"`
	Passes       uint              `json:"passes"`
	Files        map[string]string `json:"files"`
}

func readTPGPUVisRangePlan(dir, session string) (*serveTPGPUVisRangePlan, error) {
	data, err := readTPProfileFile(filepath.Join(dir, "plan.json"))
	if errors.Is(err, os.ErrNotExist) {
		// Older producer-owned metric requests have no preparation receipt.
		return nil, nil
	}
	if err != nil {
		return nil, err
	}
	var plan serveTPGPUVisRangePlan
	if err := json.Unmarshal(data, &plan); err != nil {
		return nil, err
	}
	if plan.Schema != "cudaprof-serve-range-plan/v1" || plan.Session != session || !tpPublisherHex(plan.Session, 16) ||
		plan.Entry != tpPublisherEntry || plan.Passes != 1 || plan.CUPTIVersion == 0 || !tpGPUVisChipName(plan.Chip) {
		return nil, errors.New("incompatible prepared ServeEmbed counter plan")
	}
	for _, name := range []string{"request.txt", filepath.Join(plan.Chip, "request.txt"),
		filepath.Join(plan.Chip, "names.txt"), filepath.Join(plan.Chip, "config.bin")} {
		raw, err := readTPProfileFile(filepath.Join(dir, name))
		if err != nil {
			return nil, err
		}
		if fmt.Sprintf("%x", sha256.Sum256(raw)) != plan.Files[name] {
			return nil, fmt.Errorf("prepared counter file %q differs from its receipt", name)
		}
	}
	plan.digest = fmt.Sprintf("%x", sha256.Sum256(data))
	return &plan, nil
}

func (p *serveTPGPUVisRangePlan) sha256() string {
	if p == nil {
		return ""
	}
	return p.digest
}

func verifyTPGPUVisRangePlan(dir, session, digest string, report cudaprof.NativeCounterReport) (*serveTPGPUVisRangePlan, error) {
	plan, err := readTPGPUVisRangePlan(dir, session)
	if err != nil {
		return nil, err
	}
	if plan.sha256() != digest {
		return nil, errors.New("prepared counter plan differs from the startup plan digest")
	}
	if plan == nil {
		return nil, nil
	}
	if report.Chip != plan.Chip || report.CUPTI != plan.CUPTIVersion {
		return nil, errors.New("counter report differs from the prepared chip or CUPTI version")
	}
	if report.InputsSHA256 == nil {
		return nil, errors.New("native counter report does not attest the consumed request and config bytes")
	}
	want := cudaprof.NativeCounterInputs{
		Request: plan.Files["request.txt"], ChipRequest: plan.Files[filepath.Join(plan.Chip, "request.txt")],
		Names: plan.Files[filepath.Join(plan.Chip, "names.txt")], Config: plan.Files[filepath.Join(plan.Chip, "config.bin")],
	}
	if *report.InputsSHA256 != want {
		return nil, errors.New("native counter input bytes differ from the startup plan")
	}
	return plan, nil
}

func tpGPUVisChipName(chip string) bool {
	return chip != "" && len(chip) <= 31 && strings.Trim(chip, "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_") == ""
}

func (s *serveTPGPUVisSource) publishCounter(req serveTPGPUVisCounterRequest) error {
	if s.counterPlan != nil {
		return errors.New("counter evaluator still owns native state")
	}
	journal, err := s.readJournal()
	if errors.Is(err, errTPJournalNotFinalized) || errors.Is(err, os.ErrNotExist) {
		return nil
	}
	if err != nil {
		return err
	}
	id := journal.Records[0].Identity
	if id.Session != s.session || id.Process != s.pid || id.Generation == 0 {
		return errors.New("counter journal belongs to another process or session")
	}
	base := filepath.Join(req.dir, fmt.Sprintf("metrics-%d-%d", id.Process, id.Generation))
	data, err := readTPProfileFile(base + ".json")
	if err != nil {
		return err
	}
	report, err := cudaprof.ParseNativeCounterReport(data)
	if err != nil {
		return err
	}
	in, set, launch, module, err := s.joinCounterReport(journal.Records, report, req)
	if err != nil {
		return err
	}
	cubin, err := s.readModule(module)
	if err != nil {
		return err
	}
	code := tpGPUVisCode(in, launch.Identity, cubin)
	if _, err := cudaprof.VerifyModule(code, launch.Identity.Module, launch.Identity.CubinSHA256, []string{req.config.Entry}); err != nil {
		return err
	}
	rangePlan, err := verifyTPGPUVisRangePlan(req.dir, req.config.Session, req.config.rangePlan.sha256(), report)
	if err != nil {
		return err
	}
	metrics, imageSHA, err := s.evaluateCounters(req.dir, base, report, set, rangePlan)
	if err != nil {
		return err
	}
	v, err := limiter.Diagnose(limiter.Input{Kernel: launch.Identity.Entry, Metrics: metrics})
	if err != nil {
		return err
	}
	profile := serveTPGPUVisProfile{
		Launch: launch.Identity, Code: code, Limiter: v,
		ReceiptSHA256: fmt.Sprintf("%x", sha256.Sum256(data)), CounterImage: &set.Image, CounterImageSHA256: imageSHA, RangePlanSHA256: rangePlan.sha256(),
	}
	if _, err := s.rank.bindProfiles([]serveTPGPUVisObservedLaunch{launch}, []serveTPGPUVisProfile{profile}); err != nil {
		return err
	}
	s.launch, s.profile = &launch, &profile
	return nil
}

func (s *serveTPGPUVisSource) joinCounterReport(records []cudaprof.InjectRecord, report cudaprof.NativeCounterReport, req serveTPGPUVisCounterRequest) (in serveTPGPUVisAcquisition, set cudaprof.NativeCounterSet, launch serveTPGPUVisObservedLaunch, module serveTPGPUVisJournalModule, err error) {
	if len(records) == 0 || req.contextID == 0 || req.start == 0 || req.end <= req.start {
		err = errors.New("counter set has no bounded serving request")
		return
	}
	id := records[0].Identity
	if id.Session != s.session || id.Process != s.pid || id.Generation == 0 ||
		id.Process != report.PID || id.Generation != report.Generation || report.Chip != req.chip {
		err = errors.New("counter set is from another serving generation or chip")
		return
	}
	marked := make(map[uint32]int)
	for _, r := range records {
		if r.Kind != cudaprof.KindExternal {
			continue
		}
		var x struct {
			Kind        uint32 `json:"external_kind"`
			ID          uint64 `json:"external_id"`
			Correlation uint32 `json:"correlation"`
		}
		if err = json.Unmarshal(r.Payload, &x); err != nil {
			return
		}
		if x.Kind == uint32(tpProfileExternalKind) && x.ID == s.external {
			marked[x.Correlation]++
		}
	}
	found := false
	for _, candidate := range report.Sets {
		if candidate.Symbol != req.config.Entry || candidate.ContextID != req.contextID || candidate.CorrelationID == 0 ||
			marked[candidate.CorrelationID] == 0 {
			continue
		}
		if found || marked[candidate.CorrelationID] != 1 {
			err = errors.New("counter report has ambiguous request markers")
			return
		}
		set, found = candidate, true
	}
	if !found {
		err = errors.New("no complete counter set matches the marked ServeEmbed launch")
		return
	}
	rank := s.rank
	in = serveTPGPUVisAcquisition{
		Identity: id, CaptureID: rank.CaptureID, Rank: rank.Rank, Ordinal: rank.Ordinal, Device: rank.Device,
		StartNS: rank.StartNS, EndNS: rank.EndNS, Correlation: set.CorrelationID,
		Source: req.config.Source, PTX: req.config.PTX, SASS: req.config.SASS,
	}
	launch, module, err = s.joinJournal(records, in, &req)
	if err == nil && module.SHA256 != req.config.CubinSHA256 {
		err = errors.New("counter launch loaded a different CUBIN")
	}
	return
}

type tpGPUVisCounterEvaluator func(dir string, report cudaprof.NativeCounterReport, image []byte, prepared *serveTPGPUVisRangePlan) (map[string]float64, error)

// evaluateTPGPUMetrics reopens the publisher's selected counter image.
func (s *serveTPGPUVisSource) evaluateTPGPUMetrics(dir, base string, report cudaprof.NativeCounterReport, set cudaprof.NativeCounterSet, prepared *serveTPGPUVisRangePlan) (map[string]float64, string, error) {
	data, err := readTPProfileFile(fmt.Sprintf("%s-%d.cdi", base, set.Image))
	if err != nil {
		return nil, "", err
	}
	chip, version, image, err := cudaprof.ParseNativeCounterImage(data)
	if err != nil || chip != report.Chip || version != report.CUPTI {
		return nil, "", errors.Join(errors.New("counter image does not match the native report"), err)
	}
	metrics, err := s.evaluateTPGPUVisCounterImage(dir, report, image, prepared)
	return metrics, fmt.Sprintf("%x", sha256.Sum256(data)), err
}

// evaluateTPGPUVisCounterImage regenerates the collecting one-pass
// configuration before evaluating the given payload with CUPTI.
func (s *serveTPGPUVisSource) evaluateTPGPUVisCounterImage(dir string, report cudaprof.NativeCounterReport, image []byte, prepared *serveTPGPUVisRangePlan) (metrics map[string]float64, err error) {
	chip := report.Chip
	if !tpGPUVisChipName(chip) {
		return nil, errors.New("invalid counter chip name")
	}
	version, err := cupti.GetVersion()
	if err != nil || version != report.CUPTI {
		return nil, errors.Join(errors.New("counter evaluator requires the collecting CUPTI version"), err)
	}
	path := filepath.Join(dir, chip)
	b, err := readTPProfileFile(filepath.Join(path, "names.txt"))
	if err != nil {
		return nil, err
	}
	if prepared != nil && fmt.Sprintf("%x", sha256.Sum256(b)) != prepared.Files[filepath.Join(chip, "names.txt")] {
		return nil, errors.New("counter inventory differs from the startup plan")
	}
	names := strings.Split(strings.TrimSuffix(string(b), "\n"), "\n")
	if len(names) == 0 || len(names) > 128 {
		return nil, errors.New("invalid counter metric inventory")
	}
	config, err := readTPProfileFile(filepath.Join(path, "config.bin"))
	if err != nil {
		return nil, err
	}
	if prepared != nil && fmt.Sprintf("%x", sha256.Sum256(config)) != prepared.Files[filepath.Join(chip, "config.bin")] {
		return nil, errors.New("counter configuration differs from the startup plan")
	}
	plan, err := cuptix.NewPlan(chip, nil, names, 16<<20)
	defer func() {
		if closeErr := plan.Close(); closeErr != nil {
			s.counterPlan = plan
			err = errors.Join(err, closeErr)
		}
	}()
	if err != nil {
		return nil, err
	}
	actual, passes := plan.Configuration()
	if passes != 1 || !bytes.Equal(actual, config) {
		return nil, errors.New("counter configuration does not match the collecting one-pass plan")
	}
	values, err := plan.Evaluate(image, 0)
	if err != nil {
		return nil, err
	}
	metrics = make(map[string]float64, len(values))
	for i, value := range values {
		if value < 0 || names[i] == "" {
			return nil, errors.New("counter values or names are invalid")
		}
		if _, duplicate := metrics[names[i]]; duplicate {
			return nil, errors.New("duplicate counter name")
		}
		metrics[names[i]] = value
	}
	return metrics, nil
}

// closeCounterPlan retries cleanup of host profiler state before server exit.
func (s *serveTPGPUVisSource) closeCounterPlan() error {
	if s == nil {
		return nil
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if err := s.counterPlan.Close(); err != nil {
		return err
	}
	s.counterPlan = nil
	return nil
}
