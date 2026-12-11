package prefill

import (
	"errors"
	"testing"

	"github.com/tmc/lib/nvidia/x/cuda"
)

func TestParseBlockFP8Arch(t *testing.T) {
	for _, tc := range []struct {
		arch      int
		wantMajor int
		wantMinor int
		wantErr   bool
	}{
		{arch: 75, wantErr: true},
		{arch: 80, wantErr: true},
		{arch: 89, wantErr: true},
		{arch: 90, wantMajor: 9, wantMinor: 0},
		{arch: 100, wantMajor: 10, wantMinor: 0},
		{arch: 103, wantMajor: 10, wantMinor: 3},
		{arch: 120, wantMajor: 12, wantMinor: 0},
		{arch: 121, wantMajor: 12, wantMinor: 1},
	} {
		sm, err := parseBlockFP8Arch(tc.arch)
		if tc.wantErr {
			if !errors.Is(err, cuda.ErrUnsupported) {
				t.Errorf("parseBlockFP8Arch(%d) err = %v, want ErrUnsupported", tc.arch, err)
			}
			continue
		}
		if err != nil {
			t.Errorf("parseBlockFP8Arch(%d) unexpected err: %v", tc.arch, err)
			continue
		}
		if sm.Major != tc.wantMajor || sm.Minor != tc.wantMinor {
			t.Errorf("parseBlockFP8Arch(%d) = %v, want %d.%d", tc.arch, sm, tc.wantMajor, tc.wantMinor)
		}
	}
}

func TestCheckBlockFP8DeviceSM(t *testing.T) {
	for _, tc := range []struct {
		name    string
		prog    cuda.SM
		dev     cuda.SM
		wantErr error
		anyErr  bool
	}{
		{name: "hopper match", prog: cuda.SM{Major: 9, Minor: 0}, dev: cuda.SM{Major: 9, Minor: 0}},
		{name: "blackwell sm_100 match", prog: cuda.SM{Major: 10, Minor: 0}, dev: cuda.SM{Major: 10, Minor: 0}},
		{name: "blackwell sm_120 match", prog: cuda.SM{Major: 12, Minor: 0}, dev: cuda.SM{Major: 12, Minor: 0}},
		{name: "blackwell sm_121 match", prog: cuda.SM{Major: 12, Minor: 1}, dev: cuda.SM{Major: 12, Minor: 1}},
		{name: "pre-hopper rejected", prog: cuda.SM{Major: 9, Minor: 0}, dev: cuda.SM{Major: 8, Minor: 9}, wantErr: cuda.ErrUnsupported},
		{name: "mismatch rejected", prog: cuda.SM{Major: 10, Minor: 0}, dev: cuda.SM{Major: 12, Minor: 1}, anyErr: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			err := checkBlockFP8DeviceSM(tc.prog, tc.dev)
			if tc.wantErr != nil {
				if !errors.Is(err, tc.wantErr) {
					t.Fatalf("checkBlockFP8DeviceSM(%v, %v) = %v, want %v", tc.prog, tc.dev, err, tc.wantErr)
				}
				return
			}
			if tc.anyErr {
				if err == nil {
					t.Fatalf("checkBlockFP8DeviceSM(%v, %v) = nil, want error", tc.prog, tc.dev)
				}
				return
			}
			if err != nil {
				t.Fatalf("checkBlockFP8DeviceSM(%v, %v) unexpected err: %v", tc.prog, tc.dev, err)
			}
		})
	}
}
