package main

import (
	"bytes"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// spinListing is a kernel named name that spins on the flag at R2:R3. With
// deadline set, it also leaves at a %globaltimer deadline, storing cause
// code 2 to R4:R5.
func spinListing(name string, deadline bool) string {
	s := "\t.section\t.text." + name + ",\"ax\",@progbits\n" +
		name + ":\n" +
		".text." + name + ":\n" +
		"        /*0000*/                   CS2R R8, SR_GLOBALTIMERLO ;\n" +
		".L_x_0:\n" +
		"        /*0010*/                   LDG.E.STRONG.SYS R0, [R2.64] ;\n" +
		"        /*0020*/                   ISETP.NE.AND P0, PT, R0, RZ, PT ;\n" +
		"        /*0030*/               @P0 EXIT ;\n"
	if deadline {
		s += "        /*0040*/                   CS2R R10, SR_GLOBALTIMERLO ;\n" +
			"        /*0050*/                   ISETP.GE.U32.AND P1, PT, R10, R8, PT ;\n" +
			"        /*0060*/              @!P1 BRA `(.L_x_0) ;\n" +
			"        /*0070*/                   MOV R13, 0x2 ;\n" +
			"        /*0080*/                   STG.E [R4.64], R13 ;\n" +
			"        /*0090*/                   EXIT ;\n"
	} else {
		s += "        /*0040*/                   BRA `(.L_x_0) ;\n"
	}
	return s + ".L_x_1:\n" +
		"        /*00a0*/                   BRA `(.L_x_1);\n"
}

func TestWaitsCommand(t *testing.T) {
	dir := t.TempDir()
	write := func(name, text string) string {
		path := filepath.Join(dir, name)
		if err := os.WriteFile(path, []byte(text), 0o644); err != nil {
			t.Fatal(err)
		}
		return path
	}
	bounded := write("bounded.sass", spinListing("step_wait", true))
	planted := write("planted.sass", spinListing("step_wait", false))
	nccl := write("nccl.sass", spinListing("ncclDevKernel_AllReduce_Sum_f32", false))
	tests := []struct {
		name    string
		paths   []string
		wantErr string
		want    []string
	}{
		{"bounded", []string{bounded}, "", []string{bounded}},
		{"planted unbounded spin", []string{bounded, planted}, "1 unbounded and 0 unclassified", []string{"step_wait\t0x10\tunbounded"}},
		{"library", []string{nccl}, "", []string{"ncclDevKernel_AllReduce_Sum_f32\t0x10\tlibrary: unbounded by us (unbounded)"}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var out bytes.Buffer
			err := runWaitsCommand(tt.paths, &out)
			if tt.wantErr == "" && err != nil || tt.wantErr != "" && (err == nil || !strings.Contains(err.Error(), tt.wantErr)) {
				t.Fatalf("err = %v, want %q", err, tt.wantErr)
			}
			// Columns are aligned with runs of spaces; compare words.
			text := strings.Join(strings.Fields(out.String()), " ")
			for _, w := range tt.want {
				if !strings.Contains(text, strings.Join(strings.Fields(w), " ")) {
					t.Errorf("output lacks %q:\n%s", w, out.String())
				}
			}
		})
	}
}

func TestWaitsCommandJSON(t *testing.T) {
	path := filepath.Join(t.TempDir(), "bounded.sass")
	if err := os.WriteFile(path, []byte(spinListing("step_wait", true)), 0o644); err != nil {
		t.Fatal(err)
	}
	var out bytes.Buffer
	if err := runWaitsCommand([]string{"-json", path}, &out); err != nil {
		t.Fatal(err)
	}
	var mods []waitModule
	if err := json.Unmarshal(out.Bytes(), &mods); err != nil {
		t.Fatal(err)
	}
	if len(mods) != 1 || mods[0].Functions != 1 || mods[0].Loops != 1 || mods[0].Counts["bounded"] != 1 || len(mods[0].SHA256) != 64 {
		t.Fatalf("census = %+v", mods)
	}
	if w := mods[0].Waits; len(w) != 1 || w[0].Address != 0x10 || len(w[0].Timers) != 1 || len(w[0].Causes) != 1 {
		t.Fatalf("waits = %+v", w)
	}
}
