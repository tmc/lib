package afmoe

import (
	"strings"
	"testing"
)

func TestAfmoePrefillEnv(t *testing.T) {
	tests := []struct {
		name                       string
		serial, exact, mma, legacy string
		wantErr                    string
	}{
		{name: "default"},
		{name: "exact", exact: "1"},
		{name: "mma", mma: "1"},
		{name: "legacy mma", legacy: "1"},
		{name: "exact mma off", exact: "1", mma: "0"},
		{name: "serial", serial: "1"},
		{name: "serial mma", serial: "1", mma: "1", wantErr: "LLAMA_AFMOE_SERIAL_PREFILL=1"},
		{name: "exact mma", exact: "1", mma: "1", wantErr: "LLAMA_AFMOE_PREFILL_EXACT=1"},
		{name: "exact legacy mma", exact: "1", legacy: "1", wantErr: "LLAMA_AFMOE_PREFILL_EXACT=1"},
		{name: "bad exact", exact: "2", wantErr: "LLAMA_AFMOE_PREFILL_EXACT must be 0 or 1"},
		{name: "bad mma", mma: "yes", wantErr: "LLAMA_AFMOE_PREFILL_MMA must be 0 or 1"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Setenv("LLAMA_AFMOE_SERIAL_PREFILL", tt.serial)
			t.Setenv("LLAMA_AFMOE_PREFILL_EXACT", tt.exact)
			t.Setenv("LLAMA_AFMOE_PREFILL_MMA", tt.mma)
			t.Setenv("AFMOE_PREFILL_MMA", tt.legacy)
			_, _, _, err := afmoePrefillEnv()
			if tt.wantErr == "" {
				if err != nil {
					t.Fatalf("afmoePrefillEnv: %v", err)
				}
				return
			}
			if err == nil || !strings.Contains(err.Error(), tt.wantErr) {
				t.Fatalf("afmoePrefillEnv error = %v, want containing %q", err, tt.wantErr)
			}
		})
	}
}
