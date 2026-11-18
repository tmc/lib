package main

import (
	"bytes"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestSASSBlameCommand(t *testing.T) {
	sassPath := writeTestSASSFile(t)
	badCubin := filepath.Join(t.TempDir(), "bad.cubin")
	if err := os.WriteFile(badCubin, []byte("not a cubin"), 0644); err != nil {
		t.Fatalf("WriteFile: %v", err)
	}

	tests := []struct {
		name     string
		args     []string
		wantErr  bool
		wantJSON bool
		wantSub  string
	}{
		{
			name:    "human",
			args:    []string{"-kernel", "addk", "-arch", "sm_121a", sassPath},
			wantSub: "0x0000 LDG.E.32 --(b2 write, regs=R4)--> 0x0010 FFMA",
		},
		{
			name:     "json",
			args:     []string{"-json", "-kernel", "addk", "-arch", "sm_121a", sassPath},
			wantJSON: true,
			wantSub:  `"WaiterOpcode": "FFMA"`,
		},
		{
			name:    "missing_kernel",
			args:    []string{"-kernel", "nonexistent", sassPath},
			wantErr: true,
		},
		{
			name:    "unsupported_arch",
			args:    []string{"-arch", "sm_90", sassPath},
			wantErr: true,
		},
		{
			name:    "malformed_cubin",
			args:    []string{badCubin},
			wantErr: true,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			var out bytes.Buffer
			err := runSASSBlameCommand(tc.args, &out)
			if tc.wantErr {
				if err == nil {
					t.Fatalf("expected error, got nil (output: %s)", out.String())
				}
				return
			}
			if err != nil {
				t.Fatalf("unexpected error: %v", err)
			}
			if tc.wantSub != "" && !strings.Contains(out.String(), tc.wantSub) {
				t.Fatalf("output missing %q:\n%s", tc.wantSub, out.String())
			}
			if tc.wantJSON {
				var rep sassBlameReport
				if err := json.Unmarshal(out.Bytes(), &rep); err != nil {
					t.Fatalf("json.Unmarshal: %v", err)
				}
				if rep.Function != "addk" || len(rep.Arcs) != 1 {
					t.Fatalf("unexpected report: %+v", rep)
				}
			}
		})
	}
}
