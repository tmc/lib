package gate7timing

import (
	"bytes"
	"crypto/sha256"
	_ "embed"
	"encoding/json"
	"errors"
	"fmt"
	"slices"
	"time"

	"github.com/tmc/lib/nvidia/x/cmd/internal/kernelfuzz/gate7/experiment"
)

//go:embed protocol.json
var frozenProtocol []byte

const (
	leaseLimit      = 1200 * time.Second
	minFree         = 10 << 30
	nullNumerator   = 11
	nullDenominator = 10
)

type protocolFile struct {
	Version  int    `json:"version"`
	Purpose  string `json:"purpose"`
	Inputs   int    `json:"inputs_per_arm"`
	Batch    int    `json:"batch"`
	GCSeed   uint64 `json:"guided_constant_seed"`
	GSSeed   uint64 `json:"guided_shuffled_seed"`
	NullSeed uint64 `json:"null_seed"`
	Arms     []struct {
		ID       string `json:"id"`
		Selector string `json:"selector"`
	} `json:"arms"`
	PrimaryTimer string      `json:"primary_timer"`
	Includes     []string    `json:"timer_includes"`
	Separately   []string    `json:"timer_retained_separately"`
	RuntimeBuild buildPolicy `json:"runtime_build"`
	Null         nullPolicy  `json:"null"`
	Lease        leasePolicy `json:"lease"`
	Retry        bool        `json:"allow_retry"`
	Scoring      bool        `json:"allow_scoring"`
}

type buildPolicy struct {
	Phase                 string `json:"phase"`
	CountsTowardDeadlines bool   `json:"counts_toward_lease_deadlines"`
	IncludedInArmWall     bool   `json:"included_in_arm_wall"`
}

type nullPolicy struct {
	IdenticalBinary  bool `json:"identical_binary"`
	IdenticalWitness bool `json:"identical_ordered_witness"`
	Numerator        int  `json:"max_ratio_numerator"`
	Denominator      int  `json:"max_ratio_denominator"`
	BandCalibrated   bool `json:"band_calibrated"`
}

type leasePolicy struct {
	MaxSeconds      int    `json:"max_seconds"`
	CancelSeconds   int    `json:"cancel_seconds"`
	TeardownSeconds int    `json:"teardown_seconds"`
	MinFreeBytes    uint64 `json:"min_free_bytes"`
}

// Protocol is a validated frozen timing plan. Its zero value is invalid.
type Protocol struct {
	digest Digest
	file   protocolFile
}

// FrozenProtocol returns a copy of the exact source-controlled plan bytes.
func FrozenProtocol() []byte {
	return bytes.Clone(frozenProtocol)
}

// CheckProtocol verifies the exact frozen bytes and their timing semantics.
// Exact equality also rules out duplicate fields and alternate encodings.
func CheckProtocol(data []byte) (Protocol, error) {
	if !bytes.Equal(data, frozenProtocol) {
		return Protocol{}, errors.New("timing protocol differs from frozen bytes")
	}
	var file protocolFile
	dec := json.NewDecoder(bytes.NewReader(data))
	dec.DisallowUnknownFields()
	if err := dec.Decode(&file); err != nil {
		return Protocol{}, fmt.Errorf("decode frozen timing protocol: %w", err)
	}
	canonical, err := json.MarshalIndent(file, "", "  ")
	if err != nil || !bytes.Equal(append(canonical, '\n'), data) {
		return Protocol{}, errors.New("timing protocol is not a canonical manifest")
	}
	if err := validateProtocol(file); err != nil {
		return Protocol{}, err
	}
	return Protocol{digest: sha256.Sum256(data), file: file}, nil
}

// Digest returns the SHA-256 of the exact validated plan bytes.
func (p Protocol) Digest() Digest {
	return p.digest
}

// Config binds separately verified build artifacts and a lease to the frozen
// plan. The source preparation manifest pins the protocol before acquisition.
// The sealed runtime build runs inside the lease and supplies its verified
// artifact pins before the first arm starts.
func (p Protocol) Config(pins Pins, leaseID string, leaseStart time.Time, outputDir string) (Config, error) {
	if p.digest == (Digest{}) || !pins.complete() || pins.Protocol != p.digest {
		return Config{}, errors.New("timing artifact pins do not match frozen protocol")
	}
	cfg := p.planConfig()
	cfg.Pins, cfg.LeaseID, cfg.LeaseStart, cfg.OutputDir = pins, leaseID, leaseStart, outputDir
	return cfg, nil
}

func (p Protocol) planConfig() Config {
	return Config{
		ConstantSeed: p.file.GCSeed,
		ShuffledSeed: p.file.GSSeed,
		NullSeed:     p.file.NullSeed,
		Batch:        p.file.Batch,
	}
}

func validateProtocol(p protocolFile) error {
	if p.Version != 2 || p.Purpose != "unscored-timing-qualification" ||
		p.Inputs != InputsPerArm || p.Batch < 2 || p.Batch > 4096 || p.Batch > p.Inputs ||
		p.GCSeed == p.GSSeed || p.GCSeed == p.NullSeed || p.GSSeed == p.NullSeed ||
		p.Retry || p.Scoring {
		return errors.New("invalid timing protocol scope")
	}
	arms := schedule(Protocol{file: p}.planConfig(), p.Inputs)
	if len(p.Arms) != len(arms) {
		return errors.New("wrong frozen timing arm count")
	}
	names := map[experiment.Arm]string{
		experiment.Guided: "guided", experiment.Constant: "constant", experiment.Shuffled: "shuffled",
	}
	for i, a := range p.Arms {
		if a.ID != arms[i].Instance || a.Selector != names[arms[i].Selector] {
			return fmt.Errorf("wrong frozen timing arm %d", i+1)
		}
	}
	if p.PrimaryTimer != "monotonic-arm-wall" || !slices.Equal(p.Includes, []string{
		"fresh-child-start", "proposal-selection", "route-a-and-nvbit-launches",
		"ipc-join-and-validation", "durable-receipt-flush-and-finalization", "child-reap",
	}) || !slices.Equal(p.Separately, []string{
		"outside-lease-toolchain-and-test-binary-prep", "lease-setup-and-release",
		"in-lease-sealed-runtime-artifact-build",
	}) {
		return errors.New("wrong frozen timing boundaries")
	}
	if p.RuntimeBuild != (buildPolicy{"inside-lease-before-first-arm", true, false}) {
		return errors.New("wrong frozen timing runtime build policy")
	}
	if p.Null != (nullPolicy{true, true, nullNumerator, nullDenominator, false}) {
		return errors.New("wrong frozen timing null policy")
	}
	if p.Lease != (leasePolicy{
		int(leaseLimit / time.Second), int(stopAt / time.Second), int(teardownAt / time.Second), minFree,
	}) {
		return errors.New("wrong frozen timing lease policy")
	}
	return nil
}

// LeaseLimit is the outer supervisor's maximum lease duration.
func (p Protocol) LeaseLimit() time.Duration {
	return time.Duration(p.file.Lease.MaxSeconds) * time.Second
}

// MinFreeBytes is the required free storage at lease entry.
func (p Protocol) MinFreeBytes() uint64 {
	return p.file.Lease.MinFreeBytes
}

func checkFrozenConfig(cfg Config) error {
	p, err := CheckProtocol(frozenProtocol)
	if err != nil {
		return err
	}
	want := p.planConfig()
	if cfg.Pins.Protocol != p.Digest() || cfg.Batch != want.Batch ||
		cfg.ConstantSeed != want.ConstantSeed || cfg.ShuffledSeed != want.ShuffledSeed ||
		cfg.NullSeed != want.NullSeed {
		return errors.New("timing config differs from frozen protocol")
	}
	return nil
}
