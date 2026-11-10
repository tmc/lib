package main

import (
	"bytes"
	"errors"
	"fmt"
	"math"
	"reflect"
	"strings"
	"testing"
)

type warmPrefillBackend struct {
	values   []float32
	events   []string
	evalErr  error
	resetErr error
}

func (b *warmPrefillBackend) Eval(token, position int) error {
	b.events = append(b.events, fmt.Sprintf("eval %d@%d", token, position))
	if position == 1 {
		return b.evalErr
	}
	return nil
}

func (b *warmPrefillBackend) Logits() []float32 {
	b.events = append(b.events, "logits")
	return b.values
}

func (b *warmPrefillBackend) Reset() error {
	b.events = append(b.events, "reset")
	return b.resetErr
}

func TestWarmPrefill(t *testing.T) {
	// Independently encoded little-endian float32 values 1, -0, 0, -2.5.
	const digest = "0d532fef5715cec6771edfc4011fecbb270992dd0fc8f0a120837a0c2397f541"
	values := []float32{1, math.Float32frombits(1 << 31), 0, -2.5}
	syncErr := errors.New("sync failure")
	resetErr := errors.New("reset failure")
	for _, tt := range []struct {
		name         string
		values       []float32
		vocab        int
		want         string
		evalErr      error
		resetErr     error
		wantMeasured bool
		wantError    []string
		wantIs       []error
		wantLog      bool
		wantMismatch bool
	}{
		{
			name: "matching_digest", values: values, vocab: 4, want: digest,
			wantMeasured: true, wantLog: true,
		},
		{
			name: "unset_digest", values: values, vocab: 4,
			wantMeasured: true,
		},
		{
			name: "mismatched_digest", values: values, vocab: 4, want: strings.Repeat("0", 64),
			wantMeasured: true, wantLog: true, wantMismatch: true,
		},
		{
			name: "non_finite_with_digest", values: []float32{float32(math.NaN()), 0, 0, 0}, vocab: 4, want: digest,
			wantError: []string{"warm prefill: warmup logits: non-finite"},
		},
		{
			name: "non_finite_without_digest", values: []float32{1, float32(math.Inf(1)), 0, 0}, vocab: 4,
			wantError: []string{"warm prefill: warmup logits: non-finite"},
		},
		{
			name: "wrong_size_without_digest", values: values[:3], vocab: 4,
			wantError: []string{"warm prefill: warmup logits: got 3 values, want 4"},
		},
		{
			name:      "zero_vocabulary",
			wantError: []string{"warm prefill: invalid vocabulary size 0"},
		},
		{
			name: "negative_vocabulary", values: values, vocab: -1,
			wantError: []string{"warm prefill: invalid vocabulary size -1"},
		},
		{
			name: "sync_failure", values: values, vocab: 4, want: digest, evalErr: syncErr,
			wantError: []string{"warm prefill: evaluate token 1: sync failure"},
			wantIs:    []error{syncErr},
		},
		{
			name: "reset_failure", values: values, vocab: 4, want: digest, resetErr: resetErr,
			wantError: []string{"reset warm prefill: reset session: reset failure"},
			wantIs:    []error{resetErr}, wantLog: true,
		},
		{
			name: "digest_and_reset_failure", values: values, vocab: 4, want: strings.Repeat("0", 64), resetErr: resetErr,
			wantError: []string{"reset warm prefill: reset session: reset failure"},
			wantIs:    []error{resetErr}, wantLog: true, wantMismatch: true,
		},
		{
			name: "non_finite_and_reset_failure", values: []float32{float32(math.Inf(-1)), 0, 0, 0}, vocab: 4, resetErr: resetErr,
			wantError: []string{"warm prefill: warmup logits: non-finite", "reset warm prefill: reset session: reset failure"},
			wantIs:    []error{resetErr},
		},
	} {
		t.Run(tt.name, func(t *testing.T) {
			b := &warmPrefillBackend{values: tt.values, evalErr: tt.evalErr, resetErr: tt.resetErr}
			s, err := newSession(b, 8, stopSet{1: true})
			if err != nil {
				t.Fatal(err)
			}
			var log bytes.Buffer
			warmErr := warmPrefill(s, []int{10, 11}, tt.vocab, tt.want, &log)

			// Keep the caller's gate before the next real session Sync:
			// structural faults stop measured prefill; a digest mismatch permits it.
			measured := false
			if warmErr == nil {
				if len(s.tokens) != 0 || s.logits != nil {
					t.Fatal("successful warmup did not reset the session")
				}
				measured = true
				b.events = append(b.events, "measured")
				if err := s.Sync([]int{10, 11}); err != nil {
					t.Fatalf("measured prefill: %v", err)
				}
			}
			if measured != tt.wantMeasured {
				t.Fatalf("measured prefill entered = %t, want %t (warmup error: %v)", measured, tt.wantMeasured, warmErr)
			}
			if (warmErr != nil) != (len(tt.wantError) != 0) {
				t.Fatalf("warmPrefill error = %v, want error %t", warmErr, len(tt.wantError) != 0)
			}
			for _, text := range tt.wantError {
				if !strings.Contains(warmErr.Error(), text) {
					t.Errorf("warmPrefill error = %v, want %q", warmErr, text)
				}
			}
			for _, want := range tt.wantIs {
				if !errors.Is(warmErr, want) {
					t.Errorf("warmPrefill error = %v, want wrapped %v", warmErr, want)
				}
			}
			if tt.wantLog != strings.Contains(log.String(), digest) {
				t.Errorf("warmup log = %q, want digest present %t", log.String(), tt.wantLog)
			}

			mismatchLog := "ds4-min: warmup: warmup logits sha256=" + digest + ", want " + strings.Repeat("0", 64)
			if strings.Contains(log.String(), mismatchLog) != tt.wantMismatch {
				t.Errorf("warmup mismatch diagnostic = %q, want present %t", log.String(), tt.wantMismatch)
			}

			wantEvents := []string{"eval 10@0", "eval 11@1"}
			if tt.evalErr == nil {
				wantEvents = append(wantEvents, "logits", "reset")
			}
			if tt.wantMeasured {
				wantEvents = append(wantEvents, "measured", "eval 10@0", "eval 11@1", "logits")
			}
			if !reflect.DeepEqual(b.events, wantEvents) {
				t.Fatalf("events = %v, want %v", b.events, wantEvents)
			}
			if warmErr != nil && tt.evalErr == nil && tt.resetErr == nil && (len(s.tokens) != 0 || s.logits != nil) {
				t.Fatal("rejected warmup did not reset the session")
			}
		})
	}
}
