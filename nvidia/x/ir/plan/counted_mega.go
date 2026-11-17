package plan

import (
	"encoding/binary"
	"fmt"
	"math"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
	cudair "github.com/tmc/lib/nvidia/x/ir/graph"
)

// countedSpinLimit and countedAbort* match the scalar worker protocol's
// constants in nvidia/x/tile/mega. mega imports cudamoe, whose stream
// completions import cudaplan, so importing mega here would create a cycle.
// counted_protocol_external_test.go checks every constant against mega.
const (
	countedSpinLimit          = 1 << 24
	countedAbortBadLaunch     = 2
	countedAbortSpinExhausted = 4
	countedAbortBadCompletion = 5
)

// WithCountedMega requests a cooperative FP32 worker with 2..1024 CTAs.
// Each CTA computes a disjoint stripe of every step, publishes its completion,
// and waits for all producers before consuming the next step. The graph subset
// is the same as WithFiniteMega. Graph replay and finite Mega are refused.
// Execution requires cooperative launch support and measured residency of the
// compiled worker; the SM count alone does not admit a launch.
func WithCountedMega(ctas uint32) PlanOption {
	return func(c *planConfig) error {
		if ctas < 2 || ctas > 1024 || c.finiteMega {
			return fmt.Errorf("%w: counted Mega requires 2..1024 CTAs and its own execution mode", ErrUnsupportedBackend)
		}
		c.finiteMega = true
		c.countedCTAs = ctas
		return nil
	}
}

// Only thread zero polls. Its verdict reaches the whole CTA through shared
// memory and a barrier, so observing an abort cannot strand sibling threads
// at the next barrier. Every thread releases its output before publication.

func countedWorkspace(scratch, names, limit int) (int, int, error) {
	bytes := (names + 1) * 4
	if names < 1 || names > 256 || scratch < 0 || scratch > math.MaxInt-3-bytes {
		return 0, 0, ErrWorkspaceBudgetExceeded
	}
	offset := (scratch + 3) &^ 3
	if offset > limit || bytes > limit-offset {
		return 0, 0, ErrWorkspaceBudgetExceeded
	}
	return offset, offset + bytes, nil
}

func countedResidency(ctas uint32, blocks, sm int32, cooperative int) (uint32, error) {
	if cooperative != 1 || blocks <= 0 || sm <= 0 || uint64(blocks)*uint64(sm) > math.MaxUint32 {
		return 0, fmt.Errorf("%w: counted worker has no measured cooperative residency", ErrUnsupportedBackend)
	}
	resident := uint32(blocks) * uint32(sm)
	if ctas < 2 || ctas > resident {
		return resident, fmt.Errorf("%w: %d CTAs exceed measured residency %d", ErrUnsupportedBackend, ctas, resident)
	}
	return resident, nil
}

func (p *ExecutablePlan) admitCounted(kernel *cuda.Kernel) error {
	return p.dev.WithContext(func() error {
		cooperative, err := p.dev.Attribute(driver.DevAttrCooperativeLaunch)
		if err != nil {
			return err
		}
		sm, err := p.dev.MultiprocessorCount()
		if err != nil {
			return err
		}
		blocks, err := kernel.Raw().MaxActiveBlocksPerMultiprocessor(256, 0)
		if err != nil {
			return err
		}
		if sm > math.MaxInt32 {
			return ErrUnsupportedBackend
		}
		_, err = countedResidency(p.countedCTAs, blocks, int32(sm), cooperative)
		return err
	})
}

func (p *ExecutablePlan) countedOutcome() error {
	bytes := make([]byte, (len(p.megaNames)+1)*4)
	if err := p.workspace.Buffer().Slice(p.megaStateOffset, p.megaStateOffset+len(bytes)).CopyToHost(bytes); err != nil {
		return fmt.Errorf("cudaplan: counted worker outcome: %w", err)
	}
	return p.validateCountedOutcome(bytes)
}

func (p *ExecutablePlan) validateCountedOutcome(bytes []byte) error {
	if len(bytes) != (len(p.megaNames)+1)*4 {
		return fmt.Errorf("cudaplan: truncated counted worker outcome")
	}
	if code := binary.LittleEndian.Uint32(bytes); code != 0 {
		return fmt.Errorf("cudaplan: counted worker aborted with code %d", code)
	}
	for i, n := range p.snap.Order() {
		want := p.countedCTAs
		if n.Kind == cudair.KindInput {
			want = 0
		}
		if got := binary.LittleEndian.Uint32(bytes[4*(i+1):]); got != want {
			return fmt.Errorf("cudaplan: counted worker node %s completed %d CTAs, want %d", n.Name, got, want)
		}
	}
	return nil
}
