package main

import (
	"encoding/json"
	"os"
	"path/filepath"
	"testing"

	"github.com/tmc/lib/examples/internal/faultbench"
)

func TestReadHook(t *testing.T) {
	planted, err := json.Marshal(faultbench.HookFor(faultbench.Fault{Class: faultbench.L2Neighbour, Size: 48}))
	if err != nil {
		t.Fatal(err)
	}
	other, err := json.Marshal(faultbench.HookFor(faultbench.Fault{Class: faultbench.ExtraSync, Size: 4}))
	if err != nil {
		t.Fatal(err)
	}
	tests := []struct {
		name string
		data string
		want int64
		ok   bool
	}{
		{"neighbour", string(planted), 48 << 20, true},
		{"other fault", string(other), 0, true},
		{"no fault", `{}`, 0, true},
		{"unknown field", `{"mib":48}`, 0, false},
		{"negative", `{"faultbench_neighbour_mib":-1}`, 0, false},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			path := filepath.Join(t.TempDir(), "h.json")
			if err := os.WriteFile(path, []byte(tt.data), 0o600); err != nil {
				t.Fatal(err)
			}
			got, err := readHook(path)
			if (err == nil) != tt.ok || got != tt.want {
				t.Errorf("readHook(%s) = %d, %v; want %d ok %v", tt.data, got, err, tt.want, tt.ok)
			}
		})
	}
}
