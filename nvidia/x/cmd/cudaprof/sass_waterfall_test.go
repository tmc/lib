package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	cudasass "github.com/tmc/lib/nvidia/x/isa/sass"
)

func writeTestSASSFile(t *testing.T) string {
	t.Helper()
	enc0, err := cudasass.EncodeControl(cudasass.Encoding{Lo: 0x0000000402047981}, cudasass.ControlCode{
		Stall:        5,
		Yield:        true,
		WriteBarrier: 2,
		ReadBarrier:  cudasass.NoBarrier,
	}, cudasass.SM121a)
	if err != nil {
		t.Fatalf("EncodeControl 0: %v", err)
	}
	enc1, err := cudasass.EncodeControl(cudasass.Encoding{Lo: 0x0000000604087423}, cudasass.ControlCode{
		Stall:        4,
		Yield:        true,
		WriteBarrier: cudasass.NoBarrier,
		ReadBarrier:  cudasass.NoBarrier,
		WaitMask:     1 << 2,
	}, cudasass.SM121a)
	if err != nil {
		t.Fatalf("EncodeControl 1: %v", err)
	}
	content := fmt.Sprintf("\t.target\tsm_121a\n"+
		"\t.section\t.text.addk,\"ax\",@progbits\n"+
		"addk:\n"+
		".text.addk:\n"+
		"        /*0000*/                   LDG.E.32 R4, [R2.64] ;                 /* 0x%016x */\n"+
		"                                                                          /* 0x%016x */\n"+
		"        /*0010*/                   FFMA R8, R4, R6, R8 ;                  /* 0x%016x */\n"+
		"                                                                          /* 0x%016x */\n",
		enc0.Lo, enc0.Hi, enc1.Lo, enc1.Hi)
	path := filepath.Join(t.TempDir(), "kernel.sass")
	if err := os.WriteFile(path, []byte(content), 0644); err != nil {
		t.Fatalf("WriteFile: %v", err)
	}
	return path
}

func TestSASSWaterfallCommand(t *testing.T) {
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
			wantSub: "Events: 2 instructions, 1 scoreboard flows",
		},
		{
			name:     "json",
			args:     []string{"-json", "-kernel", "addk", "-arch", "sm_121a", sassPath},
			wantJSON: true,
			wantSub:  `"function": "addk"`,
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
			err := runSASSWaterfallCommand(tc.args, &out)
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
				var tr cudasass.WaterfallTrace
				if err := json.Unmarshal(out.Bytes(), &tr); err != nil {
					t.Fatalf("json.Unmarshal: %v", err)
				}
				if tr.Metadata.Function != "addk" {
					t.Fatalf("Function = %q, want addk", tr.Metadata.Function)
				}
			}
		})
	}
}
