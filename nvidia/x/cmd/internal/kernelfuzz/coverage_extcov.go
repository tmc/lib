//go:build extcoverage

package kernelfuzz

//go:generate sh -c "go run github.com/tmc/fuzztape/cmd/covgen -n 4608 -digest kernelfuzz:v1:l1=512:l2=4096 -pkg kernelfuzz -o zkernelcoverage_extcov.go kernelCoverage && { printf '//go:build extcoverage\n\n'; cat zkernelcoverage_extcov.go; } > zkernelcoverage_extcov.go.tmp && mv zkernelcoverage_extcov.go.tmp zkernelcoverage_extcov.go"

import (
	"fmt"
	"strings"

	"github.com/tmc/fuzztape/extcoverage"
	"github.com/tmc/lib/nvidia/x/nn/hostemu"
)

// Fixed counter-slot budgets matching zkernelcoverage_extcov.go (18 shards x 256 = 4608).
const (
	DefaultL1Slots    = 512
	DefaultL2Slots    = 4096
	DefaultTotalSlots = DefaultL1Slots + DefaultL2Slots
)

// ArmMode selects which external coverage signals are fed to go test -fuzz
// during paired calibration arms.
type ArmMode string

const (
	ArmL1L2   ArmMode = "l1+l2"
	ArmL1Only ArmMode = "l1-only"
	ArmL2Only ArmMode = "l2-only"
	ArmZero   ArmMode = "zeros"
)

// ParseArmMode parses KERNELFUZZ_ARM values; empty defaults to ArmL1L2.
func ParseArmMode(s string) (ArmMode, error) {
	switch strings.TrimSpace(s) {
	case "", string(ArmL1L2):
		return ArmL1L2, nil
	case string(ArmL1Only):
		return ArmL1Only, nil
	case string(ArmL2Only):
		return ArmL2Only, nil
	case string(ArmZero):
		return ArmZero, nil
	default:
		return "", fmt.Errorf("kernelfuzz: unknown KERNELFUZZ_ARM %q (want l1+l2, l1-only, l2-only, or zeros)", s)
	}
}

// NewWorkerTable binds the covgen-generated sharded Go counter table to a
// compiled DetWorker's deterministic layout and build digest. Calling Feed on
// the returned table validates exact counter count and SHA-256 build digest
// equality and fails closed on any drift.
func NewWorkerTable(layout hostemu.DetLayout) (*extcoverage.Table, error) {
	if layout.Digest == "" {
		return nil, fmt.Errorf("kernelfuzz: worker layout has empty build digest")
	}
	if layout.L1Counters < 0 || layout.L1Counters > DefaultL1Slots {
		return nil, fmt.Errorf("kernelfuzz: worker L1 counters %d out of range [0, %d]", layout.L1Counters, DefaultL1Slots)
	}
	if layout.L2Counters < 0 || layout.L2Counters > DefaultL2Slots {
		return nil, fmt.Errorf("kernelfuzz: worker L2 counters %d out of range [0, %d]", layout.L2Counters, DefaultL2Slots)
	}
	return extcoverage.NewTable(extcoverage.Layout{
		Counters: DefaultTotalSlots,
		Digest:   layout.Digest,
	}, func(i int) {
		kernelCoverageShards[i/256](i % 256)
	}), nil
}

// NewWorkerProviderForLayout constructs a WorkerProvider bound to layout's
// exact build digest and the fixed covgen table slot budgets.
func NewWorkerProviderForLayout(layout hostemu.DetLayout, mode ArmMode) (*WorkerProvider, error) {
	if layout.Digest == "" {
		return nil, fmt.Errorf("kernelfuzz: worker layout has empty build digest")
	}
	if layout.L1Counters < 0 || layout.L1Counters > DefaultL1Slots {
		return nil, fmt.Errorf("kernelfuzz: worker L1 counters %d out of range [0, %d]", layout.L1Counters, DefaultL1Slots)
	}
	if layout.L2Counters < 0 || layout.L2Counters > DefaultL2Slots {
		return nil, fmt.Errorf("kernelfuzz: worker L2 counters %d out of range [0, %d]", layout.L2Counters, DefaultL2Slots)
	}
	switch mode {
	case ArmL1L2, ArmL1Only, ArmL2Only, ArmZero:
	default:
		return nil, fmt.Errorf("kernelfuzz: unknown arm mode %q", mode)
	}
	return NewWorkerProvider(DefaultL1Slots, DefaultL2Slots, layout.Digest, mode), nil
}

// WorkerProvider implements [extcoverage.Provider] over a hostemu.DetWorker's
// L1 (clang inline 8-bit) and L2 (conflict-pair) counters, packed into a fixed
// [L1Slots | L2Slots] vector matching a covgen-generated [extcoverage.Table].
type WorkerProvider struct {
	layout   extcoverage.Layout
	l1Slots  int
	l2Slots  int
	mode     ArmMode
	counters []byte
	lastErr  error
}

// NewWorkerProvider constructs a provider matching a generated table of
// l1Slots + l2Slots counters for buildDigest.
func NewWorkerProvider(l1Slots, l2Slots int, buildDigest string, mode ArmMode) *WorkerProvider {
	return &WorkerProvider{
		layout: extcoverage.Layout{
			Counters: l1Slots + l2Slots,
			Digest:   buildDigest,
		},
		l1Slots:  l1Slots,
		l2Slots:  l2Slots,
		mode:     mode,
		counters: make([]byte, l1Slots+l2Slots),
	}
}

// Update copies the latest run's L1 and L2 counter arrays into the provider's
// fixed-layout buffer, zeroing any disabled layers according to mode.
func (p *WorkerProvider) Update(l1, l2 []byte) error {
	clear(p.counters)
	if len(l1) > p.l1Slots {
		p.lastErr = fmt.Errorf("kernelfuzz: L1 counters %d exceed table L1 slots %d", len(l1), p.l1Slots)
		return p.lastErr
	}
	if len(l2) > p.l2Slots {
		p.lastErr = fmt.Errorf("kernelfuzz: L2 counters %d exceed table L2 slots %d", len(l2), p.l2Slots)
		return p.lastErr
	}
	p.lastErr = nil
	switch p.mode {
	case ArmL1L2:
		copy(p.counters[:len(l1)], l1)
		copy(p.counters[p.l1Slots:p.l1Slots+len(l2)], l2)
	case ArmL1Only:
		copy(p.counters[:len(l1)], l1)
	case ArmL2Only:
		copy(p.counters[p.l1Slots:p.l1Slots+len(l2)], l2)
	case ArmZero:
		// All zeros (Go-only negative control).
	default:
		p.lastErr = fmt.Errorf("kernelfuzz: unknown arm mode %q", p.mode)
		return p.lastErr
	}
	return nil
}

// Layout returns the provider's deterministic counter layout.
func (p *WorkerProvider) Layout() extcoverage.Layout { return p.layout }

// Counters returns the current input's bucket-ready counter slice.
func (p *WorkerProvider) Counters() ([]byte, error) {
	if p.lastErr != nil {
		return nil, p.lastErr
	}
	return p.counters, nil
}
