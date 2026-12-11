package cuda

import (
	"fmt"
	"testing"
)

func TestParseSM(t *testing.T) {
	tests := []struct {
		in      string
		want    SM
		wantErr bool
	}{
		{in: "sm_70", want: SM{Major: 7, Minor: 0}},
		{in: "sm_75", want: SM{Major: 7, Minor: 5}},
		{in: "sm_80", want: SM{Major: 8, Minor: 0}},
		{in: "sm_89", want: SM{Major: 8, Minor: 9}},
		{in: "sm_90", want: SM{Major: 9, Minor: 0}},
		{in: "sm_90a", want: SM{Major: 9, Minor: 0, Suffix: "a"}},
		{in: "SM_100A", want: SM{Major: 10, Minor: 0, Suffix: "a"}},
		{in: "  sm_107f  ", want: SM{Major: 10, Minor: 7, Suffix: "f"}},
		{in: "compute_120", want: SM{Major: 12, Minor: 0}},
		{in: "compute_121a", want: SM{Major: 12, Minor: 1, Suffix: "a"}},
		{in: "12.1", want: SM{Major: 12, Minor: 1}},
		{in: "12.1a", want: SM{Major: 12, Minor: 1, Suffix: "a"}},
		{in: "9.0", want: SM{Major: 9, Minor: 0}},
		{in: "10.7f", want: SM{Major: 10, Minor: 7, Suffix: "f"}},
		{in: "", wantErr: true},
		{in: "sm_", wantErr: true},
		{in: "sm_5", wantErr: true},
		{in: "sm_00", wantErr: true},
		{in: "sm_90x", wantErr: true},
		{in: "sm_90aa", wantErr: true},
		{in: "compute_", wantErr: true},
		{in: "90", wantErr: true},
		{in: "0.0", wantErr: true},
		{in: "12.10", wantErr: true},
		{in: "12.", wantErr: true},
		{in: ".1", wantErr: true},
		{in: "sm_12.1", wantErr: true},
		{in: "invalid", wantErr: true},
	}

	for _, tt := range tests {
		got, err := ParseSM(tt.in)
		if tt.wantErr {
			if err == nil {
				t.Errorf("ParseSM(%q) = %+v, want error", tt.in, got)
			}
			continue
		}
		if err != nil {
			t.Errorf("ParseSM(%q) unexpected error: %v", tt.in, err)
			continue
		}
		if got != tt.want {
			t.Errorf("ParseSM(%q) = %+v, want %+v", tt.in, got, tt.want)
		}
	}
}

func TestSMFormattingAndMethods(t *testing.T) {
	tests := []struct {
		sm          SM
		wantTarget  string
		wantBase    string
		wantCompute string
		wantAccel   SM
	}{
		{
			sm:          SM{Major: 7, Minor: 5},
			wantTarget:  "sm_75",
			wantBase:    "sm_75",
			wantCompute: "compute_75",
			wantAccel:   SM{Major: 7, Minor: 5},
		},
		{
			sm:          SM{Major: 8, Minor: 9},
			wantTarget:  "sm_89",
			wantBase:    "sm_89",
			wantCompute: "compute_89",
			wantAccel:   SM{Major: 8, Minor: 9},
		},
		{
			sm:          SM{Major: 9, Minor: 0},
			wantTarget:  "sm_90",
			wantBase:    "sm_90",
			wantCompute: "compute_90",
			wantAccel:   SM{Major: 9, Minor: 0, Suffix: "a"},
		},
		{
			sm:          SM{Major: 9, Minor: 0, Suffix: "a"},
			wantTarget:  "sm_90a",
			wantBase:    "sm_90",
			wantCompute: "compute_90a",
			wantAccel:   SM{Major: 9, Minor: 0, Suffix: "a"},
		},
		{
			sm:          SM{Major: 10, Minor: 0},
			wantTarget:  "sm_100",
			wantBase:    "sm_100",
			wantCompute: "compute_100",
			wantAccel:   SM{Major: 10, Minor: 0, Suffix: "a"},
		},
		{
			sm:          SM{Major: 10, Minor: 3},
			wantTarget:  "sm_103",
			wantBase:    "sm_103",
			wantCompute: "compute_103",
			wantAccel:   SM{Major: 10, Minor: 3, Suffix: "a"},
		},
		{
			sm:          SM{Major: 10, Minor: 7, Suffix: "f"},
			wantTarget:  "sm_107f",
			wantBase:    "sm_107",
			wantCompute: "compute_107f",
			wantAccel:   SM{Major: 10, Minor: 7, Suffix: "a"},
		},
		{
			sm:          SM{Major: 12, Minor: 0},
			wantTarget:  "sm_120",
			wantBase:    "sm_120",
			wantCompute: "compute_120",
			wantAccel:   SM{Major: 12, Minor: 0, Suffix: "a"},
		},
		{
			sm:          SM{Major: 12, Minor: 1, Suffix: "a"},
			wantTarget:  "sm_121a",
			wantBase:    "sm_121",
			wantCompute: "compute_121a",
			wantAccel:   SM{Major: 12, Minor: 1, Suffix: "a"},
		},
		{
			sm:          SM{},
			wantTarget:  "",
			wantBase:    "",
			wantCompute: "",
			wantAccel:   SM{},
		},
	}

	for _, tt := range tests {
		if got := tt.sm.Target(); got != tt.wantTarget {
			t.Errorf("%+v.Target() = %q, want %q", tt.sm, got, tt.wantTarget)
		}
		if got := tt.sm.String(); got != tt.wantTarget {
			t.Errorf("%+v.String() = %q, want %q", tt.sm, got, tt.wantTarget)
		}
		if got := tt.sm.Base(); got != tt.wantBase {
			t.Errorf("%+v.Base() = %q, want %q", tt.sm, got, tt.wantBase)
		}
		if got := tt.sm.Compute(); got != tt.wantCompute {
			t.Errorf("%+v.Compute() = %q, want %q", tt.sm, got, tt.wantCompute)
		}
		if got := tt.sm.ArchAccelerated(); got != tt.wantAccel {
			t.Errorf("%+v.ArchAccelerated() = %+v, want %+v", tt.sm, got, tt.wantAccel)
		}
	}
}

func TestSMNumberAndFamily(t *testing.T) {
	if got := (SM{}).Number(); got != 0 {
		t.Errorf("zero SM.Number() = %d, want 0", got)
	}
	if got := (SM{Major: 12, Minor: 1, Suffix: "a"}).Number(); got != 121 {
		t.Errorf("sm_121a.Number() = %d, want 121", got)
	}
	if got := (SM{Major: 8, Minor: 9}).Number(); got != 89 {
		t.Errorf("sm_89.Number() = %d, want 89", got)
	}

	tests := []struct {
		sm        SM
		cudaMajor int
		cudaMinor int
		want      SM
	}{
		{SM{Major: 8, Minor: 9}, 12, 9, SM{Major: 8, Minor: 9}},
		{SM{Major: 8, Minor: 0}, 13, 0, SM{Major: 8, Minor: 0}},
		{SM{Major: 9, Minor: 0}, 12, 9, SM{Major: 9, Minor: 0, Suffix: "a"}},
		{SM{Major: 9, Minor: 0}, 12, 8, SM{Major: 9, Minor: 0, Suffix: "a"}},
		{SM{Major: 10, Minor: 0}, 12, 8, SM{Major: 10, Minor: 0, Suffix: "a"}},
		{SM{Major: 10, Minor: 0}, 12, 9, SM{Major: 10, Minor: 0, Suffix: "f"}},
		{SM{Major: 10, Minor: 3, Suffix: "a"}, 12, 9, SM{Major: 10, Minor: 0, Suffix: "f"}},
		{SM{Major: 10, Minor: 3}, 13, 0, SM{Major: 10, Minor: 0, Suffix: "f"}},
		{SM{Major: 12, Minor: 0}, 12, 8, SM{Major: 12, Minor: 0, Suffix: "a"}},
		{SM{Major: 12, Minor: 0}, 12, 9, SM{Major: 12, Minor: 0, Suffix: "f"}},
		{SM{Major: 12, Minor: 1, Suffix: "a"}, 12, 9, SM{Major: 12, Minor: 0, Suffix: "f"}},
		{SM{Major: 12, Minor: 1}, 13, 1, SM{Major: 12, Minor: 0, Suffix: "f"}},
		{SM{}, 13, 0, SM{}},
	}
	for _, tt := range tests {
		if got := tt.sm.Family(tt.cudaMajor, tt.cudaMinor); got != tt.want {
			t.Errorf("%+v.Family(%d, %d) = %+v, want %+v", tt.sm, tt.cudaMajor, tt.cudaMinor, got, tt.want)
		}
	}
}

func TestSMAtLeast(t *testing.T) {
	sm := SM{Major: 9, Minor: 0, Suffix: "a"}
	if !sm.AtLeast(8, 9) {
		t.Error("sm_90a.AtLeast(8, 9) = false, want true")
	}
	if !sm.AtLeast(9, 0) {
		t.Error("sm_90a.AtLeast(9, 0) = false, want true")
	}
	if sm.AtLeast(9, 1) {
		t.Error("sm_90a.AtLeast(9, 1) = true, want false")
	}
	if sm.AtLeast(10, 0) {
		t.Error("sm_90a.AtLeast(10, 0) = true, want false")
	}
}

func TestMinPTXVersion(t *testing.T) {
	tests := []struct {
		target string
		want   string
	}{
		{"sm_70", "6.0"},
		{"sm_72", "6.1"},
		{"sm_75", "6.3"},
		{"sm_80", "7.0"},
		{"sm_86", "7.1"},
		{"sm_87", "7.4"},
		{"sm_89", "7.8"},
		{"sm_90", "7.8"},
		{"sm_90a", "8.0"},
		{"sm_100", "8.6"},
		{"sm_100a", "8.6"},
		{"sm_100f", "8.8"},
		{"sm_103", "8.8"},
		{"sm_103a", "8.8"},
		{"sm_103f", "8.8"},
		{"sm_107", "9.4"},
		{"sm_107a", "9.4"},
		{"sm_107f", "9.4"},
		{"sm_110a", "9.0"},
		{"sm_120", "8.7"},
		{"sm_120a", "8.7"},
		{"sm_120f", "8.8"},
		{"sm_121", "8.8"},
		{"sm_121a", "8.8"},
	}
	for _, tt := range tests {
		sm, err := ParseSM(tt.target)
		if err != nil {
			t.Fatalf("ParseSM(%q): %v", tt.target, err)
		}
		if got := MinPTXVersion(sm); got != tt.want {
			t.Errorf("MinPTXVersion(%s) = %q, want %q", tt.target, got, tt.want)
		}
		maj, min := sm.MinPTXVersion()
		if got := fmt.Sprintf("%d.%d", maj, min); got != tt.want {
			t.Errorf("%s.MinPTXVersion() = (%d, %d), want %s", tt.target, maj, min, tt.want)
		}
	}
	if got := MinPTXVersion(SM{}); got != "" {
		t.Errorf("MinPTXVersion(zero) = %q, want empty", got)
	}
	if maj, min := (SM{}).MinPTXVersion(); maj != 0 || min != 0 {
		t.Errorf("(SM{}).MinPTXVersion() = (%d, %d), want (0, 0)", maj, min)
	}
}

func TestDeviceSMNil(t *testing.T) {
	var d *Device
	if _, err := d.SM(); err == nil {
		t.Fatal("(*Device)(nil).SM() = nil error, want error")
	}
}
