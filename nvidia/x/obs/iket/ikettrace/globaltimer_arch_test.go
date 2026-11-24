package ikettrace

import (
	"errors"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cuda"
)

func TestLookupGlobalTimerResolution(t *testing.T) {
	tests := []struct {
		name         string
		arch         string
		wantArch     string
		wantNominal  uint64
		wantMeasured bool
		wantTick     uint64
		wantErr      error
	}{
		{
			name:         "sm_89_measured",
			arch:         "sm_89",
			wantArch:     "sm_89",
			wantNominal:  1024,
			wantMeasured: true,
			wantTick:     1024,
		},
		{
			name:         "sm_121a_measured",
			arch:         "sm_121a",
			wantArch:     "sm_121a",
			wantNominal:  32,
			wantMeasured: true,
			wantTick:     32,
		},
		{
			name:         "gb10_alias_measured",
			arch:         "GB10",
			wantArch:     "sm_121a",
			wantNominal:  32,
			wantMeasured: true,
			wantTick:     32,
		},
		{
			name:         "sm_103_blackwell_ultra_unmeasured",
			arch:         "sm_103",
			wantArch:     "sm_103",
			wantNominal:  32,
			wantMeasured: false,
			wantTick:     0,
		},
		{
			name:         "sm_103a_blackwell_ultra_unmeasured",
			arch:         "sm_103a",
			wantArch:     "sm_103a",
			wantNominal:  32,
			wantMeasured: false,
			wantTick:     0,
		},
		{
			name:         "sm103a_no_underscore",
			arch:         "SM103a",
			wantArch:     "sm_103a",
			wantNominal:  32,
			wantMeasured: false,
			wantTick:     0,
		},
		{
			name:         "gb300_alias_unmeasured",
			arch:         "gb300",
			wantArch:     "sm_103a",
			wantNominal:  32,
			wantMeasured: false,
			wantTick:     0,
		},
		{
			name:    "unknown_arch_unsupported",
			arch:    "sm_999",
			wantErr: cuda.ErrUnsupported,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			spec, err := LookupGlobalTimerResolution(tc.arch)
			if tc.wantErr != nil {
				if !errors.Is(err, tc.wantErr) {
					t.Fatalf("LookupGlobalTimerResolution(%q) err = %v, want %v", tc.arch, err, tc.wantErr)
				}
				return
			}
			if err != nil {
				t.Fatalf("LookupGlobalTimerResolution(%q) unexpected err: %v", tc.arch, err)
			}
			if spec.Arch != tc.wantArch {
				t.Errorf("Arch = %q, want %q", spec.Arch, tc.wantArch)
			}
			if spec.NominalTickNs != tc.wantNominal {
				t.Errorf("NominalTickNs = %d, want %d", spec.NominalTickNs, tc.wantNominal)
			}
			if spec.Measured != tc.wantMeasured {
				t.Errorf("Measured = %v, want %v", spec.Measured, tc.wantMeasured)
			}
			if spec.MeasuredTickNs != tc.wantTick {
				t.Errorf("MeasuredTickNs = %d, want %d", spec.MeasuredTickNs, tc.wantTick)
			}
			if spec.Provenance == "" {
				t.Errorf("Provenance is empty for %q", tc.arch)
			}
		})
	}
}

func TestMeasuredGlobalTimerTickNs(t *testing.T) {
	if got, err := MeasuredGlobalTimerTickNs("sm_121a"); err != nil || got != 32 {
		t.Fatalf("MeasuredGlobalTimerTickNs(sm_121a) = (%d, %v), want (32, nil)", got, err)
	}
	if got, err := MeasuredGlobalTimerTickNs("sm_89"); err != nil || got != 1024 {
		t.Fatalf("MeasuredGlobalTimerTickNs(sm_89) = (%d, %v), want (1024, nil)", got, err)
	}
	for _, arch := range []string{"sm_103", "sm_103a", "gb300", "b300"} {
		got, err := MeasuredGlobalTimerTickNs(arch)
		if !errors.Is(err, cuda.ErrHardwarePending) {
			t.Errorf("MeasuredGlobalTimerTickNs(%q) = (%d, %v), want ErrHardwarePending", arch, got, err)
		}
		if err != nil && !strings.Contains(err.Error(), "SummarizeDeviceTimerResolution") {
			t.Errorf("MeasuredGlobalTimerTickNs(%q) error %q should name measurement procedure", arch, err.Error())
		}
	}
	if _, err := MeasuredGlobalTimerTickNs("sm_999"); !errors.Is(err, cuda.ErrUnsupported) {
		t.Errorf("MeasuredGlobalTimerTickNs(sm_999) err = %v, want ErrUnsupported", err)
	}
}
