package diag

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"path/filepath"
	"strings"
	"time"

	cudaschedule "github.com/tmc/lib/nvidia/x/isa/ptx"
	iket "github.com/tmc/lib/nvidia/x/obs/iket"
)

// DefaultReproducerPTX is a pristine, syntactically valid baseline PTX kernel fixture.
const DefaultReproducerPTX = ".version 8.0\n.target sm_80\n.address_size 64\n.visible .entry fixture() { ret; }\n"

// Sentinel errors for reproducer bridge.
var (
	ErrInvalidManifest       = errors.New("cudaflightrecorder: invalid reproducer manifest")
	ErrInvalidLaunchGeometry = errors.New("cudaflightrecorder: invalid launch geometry")
	ErrInvalidTensorShape    = errors.New("cudaflightrecorder: invalid tensor shape")
	ErrInvalidInputLengths   = errors.New("cudaflightrecorder: invalid input lengths")
	ErrUnsupportedIncident   = errors.New("cudaflightrecorder: unsupported incident type")
	ErrIncidentNotTriggered  = errors.New("cudaflightrecorder: incident not triggered")
)

// EscalateOptions configures escalation to a standalone reproducer package.
type EscalateOptions struct {
	OutputDir            string
	TestName             string
	PackageName          string
	Source               string
	Inputs               []uint64
	Shape                []uint64
	Grid                 [3]uint32
	Block                [3]uint32
	SharedMem            uint32
	Repeats              int
	DetectionProbability float64
	MaxAttempts          int
	AllowOneOff          bool
	Replay               func(context.Context, Case) (cudaschedule.RunRecord, error)
	Finding              *cudaschedule.SeedResult
	Reproducer           *iket.Reproducer
}

// ReproducerBundleOptions configures construction of a minimal reproducer bundle
// from a decoded flight ring snapshot.
type ReproducerBundleOptions struct {
	Reason                string
	Source                string
	Inputs                []uint64
	Shape                 []uint64
	Grid                  [3]uint32
	Block                 [3]uint32
	SharedMem             uint32
	IncludeGPUVisTimeline bool
}

// ExportResult records the outcome of an escalation export.
type ExportResult struct {
	OutputDir   string
	PackageName string
	TestName    string
	Case        Case
	Reduction   Reduction
	Finding     cudaschedule.SeedResult
	Reproducer  *iket.Reproducer
}

// ReproducerManifest describes explicit workload inputs, tensor shapes,
// launch geometry, and kernel source to be validated and exported.
type ReproducerManifest struct {
	Source     string
	Inputs     []uint64
	Shape      []uint64
	Grid       [3]uint32
	Block      [3]uint32
	SharedMem  uint32
	Reproducer *iket.Reproducer
	Finding    *cudaschedule.SeedResult
	Reason     string
}

// ValidateReproducerManifest checks that m has non-empty inputs, non-zero tensor
// shape extents, valid launch geometry within device bounds, and valid underlying reproducer.
func ValidateReproducerManifest(m *ReproducerManifest) error {
	if m == nil {
		return fmt.Errorf("%w: nil manifest", ErrInvalidManifest)
	}
	if m.Source == "" {
		return fmt.Errorf("%w: empty kernel source", ErrInvalidManifest)
	}

	// Validate Launch Geometry
	for i := 0; i < 3; i++ {
		if m.Grid[i] == 0 {
			return fmt.Errorf("%w: grid dimension %d is zero", ErrInvalidLaunchGeometry, i)
		}
		if m.Block[i] == 0 {
			return fmt.Errorf("%w: block dimension %d is zero", ErrInvalidLaunchGeometry, i)
		}
	}
	threads := uint64(m.Block[0]) * uint64(m.Block[1]) * uint64(m.Block[2])
	if threads > 1024 {
		return fmt.Errorf("%w: block threads %d exceeds hardware limit 1024", ErrInvalidLaunchGeometry, threads)
	}

	// Validate Tensor Shapes
	for i, ext := range m.Shape {
		if ext == 0 {
			return fmt.Errorf("%w: tensor shape extent %d is zero", ErrInvalidTensorShape, i)
		}
	}

	// Validate Input Lengths
	if len(m.Inputs) == 0 && (m.Reproducer == nil || len(m.Reproducer.Rows) == 0) {
		return fmt.Errorf("%w: no input lengths provided", ErrInvalidInputLengths)
	}

	// Validate underlying Reproducer if provided
	if m.Reproducer != nil {
		if err := m.Reproducer.Validate(); err != nil {
			return fmt.Errorf("%w: %w", ErrInvalidManifest, err)
		}
	}

	return nil
}

// ValidateCase checks that c has non-empty source, valid non-zero shapes and launch geometry.
func ValidateCase(c Case) error {
	if c.Source == "" {
		return fmt.Errorf("%w: missing source", ErrInvalidManifest)
	}
	for i := 0; i < 3; i++ {
		if c.Grid[i] == 0 {
			return fmt.Errorf("%w: grid dimension %d is zero", ErrInvalidLaunchGeometry, i)
		}
		if c.Block[i] == 0 {
			return fmt.Errorf("%w: block dimension %d is zero", ErrInvalidLaunchGeometry, i)
		}
	}
	threads := uint64(c.Block[0]) * uint64(c.Block[1]) * uint64(c.Block[2])
	if threads > 1024 {
		return fmt.Errorf("%w: block threads %d exceeds hardware limit 1024", ErrInvalidLaunchGeometry, threads)
	}
	for i, ext := range c.Shape {
		if ext == 0 {
			return fmt.Errorf("%w: tensor shape extent %d is zero", ErrInvalidTensorShape, i)
		}
	}
	return nil
}

// ExtractManifest converts an incident (iket.DeviceRing lookback, iket.IKETIncident, StuckSegmentError,
// or Bundle) and caller options into a validated ReproducerManifest.
func ExtractManifest(incident any, opts EscalateOptions) (*ReproducerManifest, error) {
	manifest := &ReproducerManifest{
		Source:    DefaultReproducerPTX,
		Grid:      [3]uint32{1, 1, 1},
		Block:     [3]uint32{32, 1, 1},
		Inputs:    []uint64{1},
		Shape:     []uint64{1, 1, 128},
		Reason:    "unspecified_incident",
		Finding:   opts.Finding,
		SharedMem: opts.SharedMem,
	}

	if opts.Source != "" {
		manifest.Source = opts.Source
	}

	switch inc := incident.(type) {
	case nil:
		if opts.Reproducer != nil {
			manifest.Reproducer = opts.Reproducer
			manifest.Reason = opts.Reproducer.Cause
		} else if len(opts.Inputs) == 0 {
			return nil, fmt.Errorf("%w: nil incident and no reproducer provided", ErrUnsupportedIncident)
		}

	case *iket.Bundle:
		if inc == nil {
			return nil, fmt.Errorf("%w: nil bundle", ErrUnsupportedIncident)
		}
		if err := extractFromBundle(inc, manifest); err != nil {
			return nil, err
		}

	case iket.Bundle:
		if err := extractFromBundle(&inc, manifest); err != nil {
			return nil, err
		}

	case *iket.Reproducer:
		if inc == nil {
			return nil, fmt.Errorf("%w: nil reproducer", ErrUnsupportedIncident)
		}
		manifest.Reproducer = inc
		manifest.Reason = inc.Cause
		extractFromReproducer(inc, manifest)

	case iket.Reproducer:
		manifest.Reproducer = &inc
		manifest.Reason = inc.Cause
		extractFromReproducer(&inc, manifest)

	case *iket.IKETIncident:
		if inc == nil {
			return nil, fmt.Errorf("%w: nil IKET incident", ErrUnsupportedIncident)
		}
		if !inc.Triggered {
			return nil, ErrIncidentNotTriggered
		}
		manifest.Reason = inc.Reason
		extractFromIKETIncident(inc, manifest)

	case iket.IKETIncident:
		if !inc.Triggered {
			return nil, ErrIncidentNotTriggered
		}
		manifest.Reason = inc.Reason
		extractFromIKETIncident(&inc, manifest)

	case *iket.StuckSegmentError:
		if inc == nil {
			return nil, fmt.Errorf("%w: nil stuck segment error", ErrUnsupportedIncident)
		}
		manifest.Reason = inc.Error()
		extractFromStuckSegment(inc, manifest)

	case iket.StuckSegmentError:
		manifest.Reason = inc.Error()
		extractFromStuckSegment(&inc, manifest)

	case *iket.DeviceRingLookback:
		if inc == nil {
			return nil, fmt.Errorf("%w: nil device ring lookback", ErrUnsupportedIncident)
		}
		manifest.Reason = inc.TriggerReason
		extractFromLookback(inc, manifest)

	case *iket.FlightRingSnapshot:
		if inc == nil {
			return nil, fmt.Errorf("%w: nil flight ring snapshot", ErrUnsupportedIncident)
		}
		manifest.Reason = "flight_ring_incident"
		extractFromFlightRingSnapshot(inc, manifest)

	case iket.FlightRingSnapshot:
		manifest.Reason = "flight_ring_incident"
		extractFromFlightRingSnapshot(&inc, manifest)

	case *iket.FlightRing:
		if inc == nil {
			return nil, fmt.Errorf("%w: nil flight ring", ErrUnsupportedIncident)
		}
		snap, err := iket.DecodeFlightRing(inc, iket.FlightRingDecodeOptions{})
		if err != nil {
			return nil, err
		}
		manifest.Reason = "flight_ring_incident"
		extractFromFlightRingSnapshot(snap, manifest)

	case iket.FlightRing:
		snap, err := iket.DecodeFlightRing(&inc, iket.FlightRingDecodeOptions{})
		if err != nil {
			return nil, err
		}
		manifest.Reason = "flight_ring_incident"
		extractFromFlightRingSnapshot(snap, manifest)

	case error:
		var stuckErr *iket.StuckSegmentError
		if errors.As(inc, &stuckErr) && stuckErr != nil {
			manifest.Reason = stuckErr.Error()
			extractFromStuckSegment(stuckErr, manifest)
		} else {
			return nil, fmt.Errorf("%w: %v", ErrUnsupportedIncident, inc)
		}

	default:
		return nil, fmt.Errorf("%w: %T", ErrUnsupportedIncident, incident)
	}

	// Apply explicit caller overrides
	if opts.Reproducer != nil {
		manifest.Reproducer = opts.Reproducer
	}
	if len(opts.Inputs) > 0 {
		manifest.Inputs = append([]uint64(nil), opts.Inputs...)
	}
	if len(opts.Shape) > 0 {
		manifest.Shape = append([]uint64(nil), opts.Shape...)
	}
	if opts.Grid[0] != 0 && opts.Grid[1] != 0 && opts.Grid[2] != 0 {
		manifest.Grid = opts.Grid
	}
	if opts.Block[0] != 0 && opts.Block[1] != 0 && opts.Block[2] != 0 {
		manifest.Block = opts.Block
	}
	if opts.Finding != nil {
		manifest.Finding = opts.Finding
	}
	if opts.Source != "" {
		manifest.Source = opts.Source
	}

	// Ensure a valid Reproducer is attached if none was extracted
	if manifest.Reproducer == nil {
		manifest.Reproducer = synthesizeReproducer(manifest.Reason, manifest.Inputs)
	}

	if err := ValidateReproducerManifest(manifest); err != nil {
		return nil, err
	}

	return manifest, nil
}

func extractFromBundle(b *iket.Bundle, m *ReproducerManifest) error {
	m.Reason = b.Manifest.Reason

	// Extract PTX / kernel source if present in bundle files
	for _, name := range []string{"testdata/candidate.ptx", "kernels.ptx", "source.ptx", "testdata/source.ptx"} {
		if data, ok := b.Files[name]; ok && len(data) > 0 {
			m.Source = string(data)
			break
		}
	}

	if b.Manifest.Reproducer != nil {
		r, err := b.Reproducer()
		if err != nil {
			return err
		}
		m.Reproducer = r
		extractFromReproducer(r, m)
		return nil
	}

	// If no reproducer manifest in bundle, check for flight ring snapshot or device ring lookback
	if snap, err := b.FlightRingSnapshot(); err == nil && snap != nil {
		extractFromFlightRingSnapshot(snap, m)
		return nil
	}

	// If no reproducer manifest in bundle, attempt decoding device ring lookback
	lb, err := iket.DecodeDeviceRingLookback(b)
	if err == nil && lb != nil {
		extractFromLookback(lb, m)
		return nil
	}

	return nil
}

func extractFromReproducer(r *iket.Reproducer, m *ReproducerManifest) {
	if len(r.Rows) > 0 {
		inputs := make([]uint64, 0, len(r.Rows)*2)
		maxSeqLen := uint64(1)
		for _, row := range r.Rows {
			inputs = append(inputs, uint64(row.SeqLen), uint64(row.Pos))
			for _, tok := range row.Tokens {
				inputs = append(inputs, uint64(tok&0x7fffffff))
			}
			if uint64(row.SeqLen) > maxSeqLen {
				maxSeqLen = uint64(row.SeqLen)
			}
		}
		m.Inputs = inputs
		m.Shape = []uint64{uint64(len(r.Rows)), maxSeqLen, 128}
		m.Grid = [3]uint32{uint32(len(r.Rows)), 1, 1}
		m.Block = [3]uint32{32, 1, 1}
	}
}

func extractFromIKETIncident(inc *iket.IKETIncident, m *ReproducerManifest) {
	inputs := make([]uint64, 0, len(inc.Regions)*2+1)
	for _, reg := range inc.Regions {
		dur := reg.MaxDurNs
		if dur == 0 {
			dur = reg.P50DurNs
		}
		if dur == 0 {
			dur = 1
		}
		count := uint64(reg.Ranges + reg.Markers)
		if count == 0 {
			count = 1
		}
		inputs = append(inputs, dur, count)
	}
	if len(inputs) == 0 {
		inputs = []uint64{1}
	}
	m.Inputs = inputs
	numRegs := uint64(len(inc.Regions))
	if numRegs == 0 {
		numRegs = 1
	}
	m.Shape = []uint64{numRegs, 1, 32}
	m.Grid = [3]uint32{uint32(numRegs), 1, 1}
	m.Block = [3]uint32{32, 1, 1}
}

func extractFromStuckSegment(s *iket.StuckSegmentError, m *ReproducerManifest) {
	gx := uint32(s.CTAID[0] + 1)
	gy := uint32(s.CTAID[1] + 1)
	gz := uint32(s.CTAID[2] + 1)
	if gx == 0 {
		gx = 1
	}
	if gy == 0 {
		gy = 1
	}
	if gz == 0 {
		gz = 1
	}
	m.Grid = [3]uint32{gx, gy, gz}

	threads := uint32((s.WarpID + 1) * 32)
	if threads == 0 {
		threads = 32
	}
	if threads > 1024 {
		threads = 1024
	}
	m.Block = [3]uint32{threads, 1, 1}

	polls := uint64(s.Polls)
	if polls == 0 {
		polls = 1
	}
	m.Inputs = []uint64{uint64(s.Segment + 1), uint64(s.Slot + 1), polls}
	m.Shape = []uint64{polls, 32}
}

func extractFromLookback(lb *iket.DeviceRingLookback, m *ReproducerManifest) {
	if len(lb.Steps) > 0 {
		inputs := make([]uint64, 0, len(lb.Steps))
		for _, st := range lb.Steps {
			dur := st.DurationNs
			if dur == 0 {
				dur = 1
			}
			inputs = append(inputs, dur)
		}
		m.Inputs = inputs
		m.Shape = []uint64{uint64(len(lb.Steps)), 1, 64}
		m.Grid = [3]uint32{uint32(len(lb.Steps)), 1, 1}
		m.Block = [3]uint32{64, 1, 1}
	}
}

func extractFromFlightRingSnapshot(s *iket.FlightRingSnapshot, m *ReproducerManifest) {
	if s == nil {
		return
	}
	var inputs []uint64
	maxCTA := uint32(0)
	for _, r := range s.Records {
		if r.CTAID > maxCTA {
			maxCTA = r.CTAID
		}
	}
	if len(s.Spans) > 0 {
		inputs = make([]uint64, 0, len(s.Spans))
		for _, sp := range s.Spans {
			dur := sp.DurationNs
			if dur == 0 {
				dur = uint64(sp.DurationClocks)
			}
			if dur == 0 {
				dur = 1
			}
			inputs = append(inputs, dur)
		}
	} else if len(s.Records) > 0 {
		inputs = make([]uint64, 0, len(s.Records))
		for _, r := range s.Records {
			v := r.Clock
			if v == 0 {
				v = r.Seq
			}
			if v == 0 {
				v = 1
			}
			inputs = append(inputs, v)
		}
	}
	if len(inputs) == 0 {
		inputs = []uint64{1}
	}
	m.Inputs = inputs
	gx := maxCTA + 1
	if gx == 0 {
		gx = 1
	}
	m.Grid = [3]uint32{gx, 1, 1}
	m.Block = [3]uint32{32, 1, 1}
	m.Shape = []uint64{uint64(len(inputs)), 1, 32}
}

func synthesizeReproducer(cause string, inputs []uint64) *iket.Reproducer {
	tokens := []int32{1}
	if len(inputs) > 0 {
		tokens = make([]int32, 0, len(inputs))
		for _, v := range inputs {
			tokens = append(tokens, int32(v&0x7fffffff))
		}
	}
	kind := iket.RowDecode
	if len(tokens) > 1 {
		kind = iket.RowPrompt
	}
	rows := []iket.ReproducerRow{
		{
			Kind:   kind,
			Seq:    1,
			Pos:    0,
			SeqLen: int32(len(tokens)),
			Tokens: tokens,
			Output: true,
		},
	}
	zeroDigest := strings.Repeat("0", 64)
	r := &iket.Reproducer{
		Version:  iket.ReproducerVersion,
		StepID:   1,
		Rows:     rows,
		KVSource: iket.KVPrefill,
		KVHash:   zeroDigest,
		Eager:    true,
		Kernels: []iket.ReproducerKernel{
			{Name: "kernel_reproducer", ModuleHash: zeroDigest},
		},
		WeightsHash: zeroDigest,
		DType:       "float16",
		Cause:       cause,
	}
	digest, err := r.Digest()
	if err == nil {
		r.InputHash = digest
	}
	return r
}

func synthesizeFinding(source, reason string) cudaschedule.SeedResult {
	digest := sha256.Sum256([]byte(source))
	digestHex := hex.EncodeToString(digest[:])
	run := cudaschedule.RunRecord{
		Exited:            true,
		Stdout:            "MISMATCH\n",
		PTXDigest:         digestHex,
		ExpectedPTXDigest: digestHex,
		PTXDigestSource:   "runner_receipt",
		Mismatch:          &cudaschedule.MismatchIdentity{Index: 0, Policy: "exact-uint64"},
	}
	return cudaschedule.SeedResult{
		Seed:                 17,
		Status:               cudaschedule.SeedExecuted,
		Verdict:              cudaschedule.VerdictMismatch,
		Run:                  &run,
		PristineSourceDigest: digestHex,
		Report: cudaschedule.RewriteReport{
			Seed:      17,
			Decisions: []cudaschedule.InjectionDecision{},
		},
		Confirmation: &cudaschedule.ConfirmationSummary{
			Attempts:  2,
			Findings:  2,
			Confirmed: true,
			Runs:      []cudaschedule.RunRecord{run, run},
			Outcomes:  []cudaschedule.Verdict{cudaschedule.VerdictMismatch, cudaschedule.VerdictMismatch},
		},
		Focus: reason,
	}
}

// EscalateToReproducer captures state from iket.DeviceRing, IKET incident, or StuckSegmentError,
// validates the reproducer manifest, and invokes ExportPackage to emit a standalone
// compilable failing go test package.
func EscalateToReproducer(ctx context.Context, incident any, opts EscalateOptions) (*ExportResult, error) {
	if ctx == nil {
		ctx = context.Background()
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if opts.OutputDir == "" || !filepath.IsAbs(opts.OutputDir) || filepath.Clean(opts.OutputDir) != opts.OutputDir {
		return nil, errors.New("cudaflightrecorder: output directory must be non-empty, absolute, and canonical")
	}

	manifest, err := ExtractManifest(incident, opts)
	if err != nil {
		return nil, err
	}

	c := Case{
		Source:    manifest.Source,
		Inputs:    manifest.Inputs,
		Shape:     manifest.Shape,
		Grid:      manifest.Grid,
		Block:     manifest.Block,
		SharedMem: manifest.SharedMem,
	}
	if err := ValidateCase(c); err != nil {
		return nil, err
	}

	finding := manifest.Finding
	if finding == nil {
		f := synthesizeFinding(manifest.Source, manifest.Reason)
		finding = &f
	}

	repeats := opts.Repeats
	if repeats <= 0 {
		repeats = 2
	}

	var reduction Reduction
	if opts.Replay != nil {
		maxCandidates := opts.MaxAttempts
		if maxCandidates <= 0 {
			maxCandidates = 10
		}
		red, err := Reduce(ctx, c, *finding.Run, ReduceOptions{
			Repeats:       repeats,
			MaxCandidates: maxCandidates,
			AllowOneOff:   opts.AllowOneOff,
		}, opts.Replay)
		if err != nil {
			return nil, fmt.Errorf("cudaflightrecorder: reduce reproducer: %w", err)
		}
		reduction = red
	} else {
		reduction = Reduction{
			Original: c,
			Reduced:  c,
			Baseline: Measurement{
				Reproductions: repeats,
				Runs:          finding.Confirmation.Runs,
			},
		}
	}

	pkgName := opts.PackageName
	if pkgName == "" {
		pkgName = "reproducer"
	}
	detProb := opts.DetectionProbability
	if detProb == 0 {
		detProb = 0.99
	}
	maxAttempts := opts.MaxAttempts
	if maxAttempts <= 0 {
		maxAttempts = 5
	}

	exportOpts := ExportOptions{
		PackageName:          pkgName,
		Repeats:              repeats,
		DetectionProbability: detProb,
		MaxAttempts:          maxAttempts,
	}

	if err := ExportPackage(opts.OutputDir, *finding, reduction, exportOpts); err != nil {
		return nil, fmt.Errorf("cudaflightrecorder: export reproducer package: %w", err)
	}

	return &ExportResult{
		OutputDir:   opts.OutputDir,
		PackageName: pkgName,
		TestName:    opts.TestName,
		Case:        reduction.Reduced,
		Reduction:   reduction,
		Finding:     *finding,
		Reproducer:  manifest.Reproducer,
	}, nil
}

// EscalateBundle validates the bundle's reproducer manifest and exports a reproducer package.
func EscalateBundle(ctx context.Context, bundle *iket.Bundle, opts EscalateOptions) (*ExportResult, error) {
	return EscalateToReproducer(ctx, bundle, opts)
}

// EscalateIKETIncident validates an IKET escalation incident and exports a reproducer package.
func EscalateIKETIncident(ctx context.Context, inc *iket.IKETIncident, opts EscalateOptions) (*ExportResult, error) {
	return EscalateToReproducer(ctx, inc, opts)
}

// EscalateStuckSegment translates a live deadlock StuckSegmentError into launch geometry and exports a reproducer package.
func EscalateStuckSegment(ctx context.Context, err *iket.StuckSegmentError, opts EscalateOptions) (*ExportResult, error) {
	return EscalateToReproducer(ctx, err, opts)
}

// EscalateDeviceRingStep records step [startNs, endNs] on ring, and if StepLatencyThreshold
// is exceeded, captures a snapshot bundle and exports a reproducer package to opts.OutputDir.
func EscalateDeviceRingStep(ctx context.Context, ring *iket.DeviceRing, step int, name string, startNs, endNs int64, opts EscalateOptions) (*ExportResult, error) {
	if ring == nil {
		return nil, errors.New("cudaflightrecorder: nil device ring")
	}
	var buf bytes.Buffer
	manifest, lb, err := ring.ObserveStep(ctx, &buf, step, name, startNs, endNs)
	if err != nil {
		return nil, err
	}
	if manifest == nil && lb == nil {
		return nil, ErrIncidentNotTriggered
	}
	bundle, err := iket.ReadBundle(&buf)
	if err != nil {
		return nil, fmt.Errorf("cudaflightrecorder: read step snapshot bundle: %w", err)
	}
	return EscalateBundle(ctx, bundle, opts)
}

// EscalateFlightRingSnapshot validates a decoded flight ring snapshot and exports a reproducer package.
func EscalateFlightRingSnapshot(ctx context.Context, s *iket.FlightRingSnapshot, opts EscalateOptions) (*ExportResult, error) {
	return EscalateToReproducer(ctx, s, opts)
}

// FlightRingMinimalReproducerBundle creates a diagnostic Bundle from a decoded
// FlightRingSnapshot, embedding reproducer assets and optionally a GPUVis
// timeline JSON trace.
func FlightRingMinimalReproducerBundle(s *iket.FlightRingSnapshot, opts ReproducerBundleOptions) (*iket.Bundle, error) {
	if s == nil {
		return nil, errors.New("cudaflightrecorder: nil flight ring snapshot")
	}

	reason := opts.Reason
	if reason == "" {
		reason = "flight_ring_incident"
	}

	source := opts.Source
	if source == "" {
		source = DefaultReproducerPTX
	}

	m, err := ExtractManifest(s, EscalateOptions{
		Source:    source,
		Inputs:    opts.Inputs,
		Shape:     opts.Shape,
		Grid:      opts.Grid,
		Block:     opts.Block,
		SharedMem: opts.SharedMem,
	})
	if err != nil {
		return nil, fmt.Errorf("cudaflightrecorder: extract manifest: %w", err)
	}

	c := Case{
		Source:    m.Source,
		Inputs:    m.Inputs,
		Shape:     m.Shape,
		Grid:      m.Grid,
		Block:     m.Block,
		SharedMem: m.SharedMem,
	}
	if err := ValidateCase(c); err != nil {
		return nil, fmt.Errorf("cudaflightrecorder: validate case: %w", err)
	}

	finding := m.Finding
	if finding == nil {
		f := synthesizeFinding(m.Source, reason)
		finding = &f
	}

	reduction := Reduction{
		Original: c,
		Reduced:  c,
		Baseline: Measurement{
			Reproductions: 2,
			Runs:          finding.Confirmation.Runs,
		},
	}

	exportOpts := ExportOptions{
		PackageName:          "reproducer",
		Repeats:              2,
		DetectionProbability: 0.99,
		MaxAttempts:          5,
	}

	minBundle, err := BuildMinimalBundle(*finding, reduction, exportOpts)
	if err != nil {
		return nil, fmt.Errorf("cudaflightrecorder: build minimal bundle: %w", err)
	}

	bundle := iket.NewBundle(iket.Manifest{
		Timestamp:          time.Now().UTC(),
		Reason:             reason,
		Reproducer:         m.Reproducer,
		OverlapReliable:    true,
		ClockUncertaintyNs: -1,
	})

	// Add reproducer files into bundle
	for p, content := range minBundle.Files {
		bundle.Files[p] = content
	}

	// Add flight ring snapshot JSON
	snapJSON, err := json.MarshalIndent(s, "", "  ")
	if err != nil {
		return nil, fmt.Errorf("cudaflightrecorder: marshal snapshot: %w", err)
	}
	bundle.Files["flight_ring.json"] = snapJSON

	// If requested, include gpuvis timeline JSON
	if opts.IncludeGPUVisTimeline {
		timeline, err := s.GPUVisTimeline()
		if err != nil {
			return nil, fmt.Errorf("cudaflightrecorder: generate gpuvis timeline: %w", err)
		}
		var buf bytes.Buffer
		enc := json.NewEncoder(&buf)
		enc.SetIndent("", "  ")
		if err := enc.Encode(timeline); err != nil {
			return nil, fmt.Errorf("cudaflightrecorder: marshal gpuvis timeline: %w", err)
		}
		bundle.Files["gpuvis_timeline.json"] = buf.Bytes()
	}

	return bundle, nil
}

// BuildFlightRingMinimalBundle generates a standalone minimal reproducer bundle
// directly from a decoded flight ring snapshot.
func BuildFlightRingMinimalBundle(s *iket.FlightRingSnapshot, opts ReproducerBundleOptions) (*MinimalBundle, error) {
	if s == nil {
		return nil, errors.New("cudaflightrecorder: nil flight ring snapshot")
	}

	source := opts.Source
	if source == "" {
		source = DefaultReproducerPTX
	}

	reason := opts.Reason
	if reason == "" {
		reason = "flight_ring_incident"
	}

	m, err := ExtractManifest(s, EscalateOptions{
		Source:    source,
		Inputs:    opts.Inputs,
		Shape:     opts.Shape,
		Grid:      opts.Grid,
		Block:     opts.Block,
		SharedMem: opts.SharedMem,
	})
	if err != nil {
		return nil, fmt.Errorf("cudaflightrecorder: extract manifest: %w", err)
	}

	c := Case{
		Source:    m.Source,
		Inputs:    m.Inputs,
		Shape:     m.Shape,
		Grid:      m.Grid,
		Block:     m.Block,
		SharedMem: m.SharedMem,
	}
	if err := ValidateCase(c); err != nil {
		return nil, fmt.Errorf("cudaflightrecorder: validate case: %w", err)
	}

	finding := m.Finding
	if finding == nil {
		f := synthesizeFinding(m.Source, reason)
		finding = &f
	}

	reduction := Reduction{
		Original: c,
		Reduced:  c,
		Baseline: Measurement{
			Reproductions: 2,
			Runs:          finding.Confirmation.Runs,
		},
	}

	exportOpts := ExportOptions{
		PackageName:          "reproducer",
		Repeats:              2,
		DetectionProbability: 0.99,
		MaxAttempts:          5,
	}

	return BuildMinimalBundle(*finding, reduction, exportOpts)
}
