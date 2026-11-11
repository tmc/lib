package cudalayer

import (
	"context"
	"errors"
	"testing"

	"github.com/tmc/lib/nvidia/x/cudahostemu"
	"github.com/tmc/lib/nvidia/x/stepdesc"
)

// TestLlamaDecodeMegakernelHostEmuAbort stops the decode megakernel at its
// first grid barrier, with a cause the host raised before the launch and
// with a barrier that cannot complete: cudahostemu runs CTAs one after
// another, so with two CTAs the first waits for a second that has not
// started. Neither run may accept a token or write a logit.
func TestLlamaDecodeMegakernelHostEmuAbort(t *testing.T) {
	if _, err := cudahostemu.Compiler(); err != nil {
		t.Skip(err)
	}
	cfg := smallLlamaTestConfig(WeightDTypeBF16)
	weights, err := NewSyntheticLlamaModelWeights(cfg, 7)
	if err != nil {
		t.Fatal(err)
	}
	tests := []struct {
		name string
		opts hostEmuOptions
		want uint32
	}{
		{"none", hostEmuOptions{}, stepdesc.AbortNone},
		{"host_request", hostEmuOptions{abort: stepdesc.AbortHostRequest}, stepdesc.AbortHostRequest},
		{"deadline", hostEmuOptions{gridCTAs: 2}, stepdesc.AbortDeadline},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			_, res, logits, _, _, err := traceLlamaDecodeMegakernelHostEmu(context.Background(), cfg, weights, 5, nil, 0, nil, nil, tt.opts)
			if tt.want == stepdesc.AbortNone {
				if err != nil {
					t.Fatal(err)
				}
				if res.AcceptedCount != 1 || res.NewPos != 1 {
					t.Fatalf("AcceptedCount, NewPos = %d, %d; want 1, 1", res.AcceptedCount, res.NewPos)
				}
				return
			}
			var ae *AbortError
			if !errors.As(err, &ae) || ae.Cause != tt.want {
				t.Fatalf("err = %v, want an *AbortError with cause %d", err, tt.want)
			}
			if res.AcceptedCount != 0 || res.NewPos != 0 {
				t.Errorf("AcceptedCount, NewPos = %d, %d after the abort; want 0, 0", res.AcceptedCount, res.NewPos)
			}
			for i, v := range logits {
				if v != 0 {
					t.Fatalf("logits[%d] = %g after the abort; want it unwritten", i, v)
				}
			}
		})
	}
}
