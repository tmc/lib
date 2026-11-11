package cudalayer

import (
	"context"
	"errors"
	"fmt"
	"slices"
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
			if timedOut := tt.want == stepdesc.AbortDeadline; errors.Is(err, ErrBarrierTimeout) != timedOut {
				t.Errorf("errors.Is(%v, ErrBarrierTimeout) = %v, want %v", err, !timedOut, timedOut)
			}
			if ae.Barrier != "embed" || ae.Layer != -1 {
				t.Errorf("stopped at barrier %q, layer %d; want the embed barrier, outside the layers", ae.Barrier, ae.Layer)
			}
			if tt.want == stepdesc.AbortDeadline {
				// cudahostemu runs CTA 0 alone: it arrives, CTA 1 never starts.
				if want := []BarrierCTA{{1, 0}}; ae.Epoch != 1 || ae.Arrived != 1 || !slices.Equal(ae.Missing, want) {
					t.Errorf("epoch %d, %d arrived, missing %v; want epoch 1, 1 arrived, missing %v", ae.Epoch, ae.Arrived, ae.Missing, want)
				}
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

func TestAbortErrorWhere(t *testing.T) {
	deadline := uint32(stepdesc.AbortDeadline)
	record := func(cause, where, epoch, arrived uint32, ctas ...uint32) []uint32 {
		return append([]uint32{cause, where, epoch, arrived}, ctas...)
	}
	tests := []struct {
		w       []uint32
		barrier string
		layer   int
		timeout bool
		missing []BarrierCTA
		msg     string
	}{
		{record(deadline, 0<<8|1, 1, 1, 1, 0), "embed", -1, true, []BarrierCTA{{1, 0}},
			fmt.Sprintf("cudalayer: decode megakernel aborted at the embed barrier: deadline (cause %d); 1 of 2 CTAs at barrier epoch 1; missing CTA 1 at epoch 0", deadline)},
		{record(deadline, 7<<8|5, 40, 2, 40, 39, 40), "attn", 7, true, []BarrierCTA{{1, 39}},
			fmt.Sprintf("cudalayer: decode megakernel aborted at the attn barrier of layer 7: deadline (cause %d); 2 of 3 CTAs at barrier epoch 40; missing CTA 1 at epoch 39", deadline)},
		{record(deadline, 0<<8|11, 9, 2, 9, 9), "lm_head", -1, true, nil, ""},
		{record(stepdesc.AbortHostRequest, 3<<8|9, 5, 0, 5, 5), "down", 3, false, nil, ""},
		{record(deadline, 0, 0, 0, 0, 0), "", -1, true, nil,
			fmt.Sprintf("cudalayer: decode megakernel aborted: deadline (cause %d)", deadline)},
		{record(deadline, 12, 3, 0, 3, 3), "", -1, true, nil, ""},
	}
	for _, tt := range tests {
		grid := len(tt.w) - 4
		e := abortError(tt.w, grid)
		if e.Barrier != tt.barrier || e.Layer != tt.layer {
			t.Errorf("abortError(%v) at %q layer %d, want %q layer %d", tt.w, e.Barrier, e.Layer, tt.barrier, tt.layer)
		}
		if got := errors.Is(e, ErrBarrierTimeout); got != tt.timeout {
			t.Errorf("abortError(%v): errors.Is ErrBarrierTimeout = %v, want %v", tt.w, got, tt.timeout)
		}
		if !slices.Equal(e.Missing, tt.missing) {
			t.Errorf("abortError(%v) missing %v, want %v", tt.w, e.Missing, tt.missing)
		}
		if tt.msg != "" && e.Error() != tt.msg {
			t.Errorf("abortError(%v) = %q, want %q", tt.w, e.Error(), tt.msg)
		}
	}
}
