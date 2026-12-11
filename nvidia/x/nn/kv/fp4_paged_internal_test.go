// SPDX-License-Identifier: Apache-2.0

package kv

import (
	"errors"
	"testing"

	"github.com/tmc/lib/nvidia/x/cuda"
)

func TestFP4PagedTarget(t *testing.T) {
	tests := []struct {
		name    string
		sm      cuda.SM
		want    string
		wantErr bool
	}{
		{name: "ampere rejected", sm: cuda.SM{Major: 8, Minor: 0}, wantErr: true},
		{name: "ada rejected", sm: cuda.SM{Major: 8, Minor: 9}, wantErr: true},
		{name: "hopper rejected", sm: cuda.SM{Major: 9, Minor: 0}, wantErr: true},
		{name: "blackwell b200", sm: cuda.SM{Major: 10, Minor: 0}, want: "sm_100a"},
		{name: "blackwell ultra", sm: cuda.SM{Major: 10, Minor: 3}, want: "sm_103a"},
		{name: "blackwell rtx 5090", sm: cuda.SM{Major: 12, Minor: 0}, want: "sm_120a"},
		{name: "blackwell gb10", sm: cuda.SM{Major: 12, Minor: 1}, want: "sm_121a"},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got, err := fp4PagedTarget(tc.sm)
			if tc.wantErr {
				if !errors.Is(err, cuda.ErrUnsupported) {
					t.Fatalf("fp4PagedTarget(%v) err = %v, want ErrUnsupported", tc.sm, err)
				}
				return
			}
			if err != nil {
				t.Fatalf("fp4PagedTarget(%v) unexpected err: %v", tc.sm, err)
			}
			if got != tc.want {
				t.Fatalf("fp4PagedTarget(%v) = %q, want %q", tc.sm, got, tc.want)
			}
		})
	}
}
