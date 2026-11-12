package cudalower

import "testing"

// TestCostConfigDefaultSMs pins the SM count a CostConfig takes for each
// device or architecture it can resolve a ceiling for. Only an architecture
// of one product, GB10's sm_121, resolves; one shared by several products,
// or by none, is refused rather than priced as one of them. A config naming
// nothing is refused too.
func TestCostConfigDefaultSMs(t *testing.T) {
	tests := []struct {
		device  string
		want    int
		wantErr bool
	}{
		{device: "", wantErr: true},
		{device: "NVIDIA H200", want: 132},
		{device: "NVIDIA GB10", want: 48},
		{device: "NVIDIA L4", want: 58},
		{device: "sm_70", wantErr: true},
		{device: "sm_75", wantErr: true},
		{device: "sm_80", wantErr: true},
		{device: "sm_86", wantErr: true},
		{device: "sm_89", wantErr: true},
		{device: "sm_90", wantErr: true},
		{device: "sm_121", want: 48},
		{device: "sm_121a", want: 48},
	}
	for _, tt := range tests {
		c, err := CostConfig{Device: tt.device}.norm()
		if tt.wantErr {
			if err == nil {
				t.Errorf("%q: norm succeeded with SMs %d, want error", tt.device, c.SMs)
			}
			continue
		}
		if err != nil {
			t.Errorf("%q: %v", tt.device, err)
			continue
		}
		if c.SMs != tt.want {
			t.Errorf("%q: SMs = %d, want %d", tt.device, c.SMs, tt.want)
		}
	}
}
