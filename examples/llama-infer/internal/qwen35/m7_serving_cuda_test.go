//go:build linux && !tpu

package qwen35

import (
	"errors"
	"testing"
)

func TestPackedM7RetireInvalidatesOnlyPhysicalSlot(t *testing.T) {
	p := new(packedM7)
	slots := []int32{5, 3, 0, 7, 6, 1, 2}
	positions := []int32{10, 12, 13, 14, 15, 16, 19}
	if !p.ready.seed(slots, positions) {
		t.Fatal("failed to seed physical slots")
	}
	p.seed[5] = packedSeedPrompt{12, []int32{2, 3}}
	p.seed[3] = packedSeedPrompt{14, []int32{7}}
	p.RetireSlot(5)
	if p.ready.live[5] || p.seed[5].tokens != nil || !p.ready.live[3] || len(p.seed[3].tokens) != 1 {
		t.Fatal("retirement kept stale state or damaged another physical slot")
	}
	if p.ready.ready(slots, positions) || !p.ready.seed([]int32{5}, []int32{25}) {
		t.Fatal("retired slot was reused without rebuild")
	}
	positions[0] = 25
	if !p.ready.ready(slots, positions) {
		t.Fatal("fresh slot did not join the other live slots")
	}
}

func TestPackedM7FailedDrainQuarantinesEveryEntryPoint(t *testing.T) {
	failed := errors.New("drain failed")
	p := &packedM7{failed: failed}
	if _, err := p.PrefillBatch(nil, nil); !errors.Is(err, failed) {
		t.Fatalf("prefill error %v", err)
	}
	if _, _, err := p.ForwardBatch(nil, nil, nil, false); !errors.Is(err, failed) {
		t.Fatalf("ordinary decode error %v", err)
	}
	if _, used, err := p.ForwardPair(nil, nil, nil, nil, nil); !used || !errors.Is(err, failed) {
		t.Fatalf("paired decode used=%v err=%v", used, err)
	}
}
