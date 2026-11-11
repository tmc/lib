package cudalower

import "testing"

// TestCostConfigDefaultSMs pins the SM count a CostConfig takes for each
// device or architecture it can resolve a ceiling for. An architecture
// without a product takes its first listed product's count; sm_70 has no
// profile, so its count is unknown (0). A config naming nothing is
// refused rather than priced as some other device.
func TestCostConfigDefaultSMs(t *testing.T) {
	tests := []struct {
		device  string
		want    int
		wantErr bool
	}{
		{device: "", wantErr: true},
		{device: "NVIDIA H200", want: 132},
		{device: "NVIDIA GB10", want: 48},
		{device: "sm_70", want: 0},
		{device: "sm_75", want: 40},
		{device: "sm_80", want: 108},
		{device: "sm_86", want: 72},
		{device: "sm_89", want: 142},
		{device: "sm_90", want: 132},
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
