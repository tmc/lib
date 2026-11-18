package main

import (
	"bytes"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func writeTempFile(t *testing.T, name, content string) string {
	t.Helper()
	p := filepath.Join(t.TempDir(), name)
	if err := os.WriteFile(p, []byte(content), 0644); err != nil {
		t.Fatalf("WriteFile(%s): %v", name, err)
	}
	return p
}

func TestSASSDeterminismCommand(t *testing.T) {
	cleanPath := writeTempFile(t, "clean.sass", `.section .text.rmsnorm_f16
.text.rmsnorm_f16:
/*0000*/ S2R R2, SR_CTAID.X ;
/*0010*/ FFMA R10, R8, R8, R10 ;
/*0020*/ EXIT ;
`)
	taintedPath := writeTempFile(t, "tainted.sass", `.section .text.splitk_moe
.text.splitk_moe:
/*0000*/ S2R R2, SR_NCTAID.X ;
/*0010*/ IMAD R4, R2, 0x4, RZ ;
/*0020*/ FFMA R10, R4, R8, R10 ;
/*0030*/ EXIT ;
`)
	badCubin := writeTempFile(t, "bad.cubin", "not-a-cubin")

	tests := []struct {
		name     string
		args     []string
		wantErr  bool
		wantJSON bool
		wantSub  string
	}{
		{name: "clean", args: []string{cleanPath}, wantSub: "Pass: true"},
		{name: "tainted", args: []string{taintedPath}, wantSub: "[grid-tainted-reduction]"},
		{name: "json", args: []string{"-json", taintedPath}, wantJSON: true, wantSub: `"Pass": false`},
		{name: "malformed_cubin", args: []string{badCubin}, wantErr: true},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			var out bytes.Buffer
			err := runSASSDeterminismCommand(tc.args, &out)
			if tc.wantErr {
				if err == nil {
					t.Fatalf("expected error, got nil")
				}
				return
			}
			if err != nil {
				t.Fatalf("unexpected error: %v", err)
			}
			if !strings.Contains(out.String(), tc.wantSub) {
				t.Fatalf("output missing %q:\n%s", tc.wantSub, out.String())
			}
			if tc.wantJSON {
				var rep sassDeterminismJSON
				if err := json.Unmarshal(out.Bytes(), &rep); err != nil {
					t.Fatalf("json.Unmarshal: %v", err)
				}
			}
		})
	}
}

func TestSASSOptableCommand(t *testing.T) {
	sassPath := writeTempFile(t, "sample.sass", `.section .text.sample_kernel
.text.sample_kernel:
/*0000*/ FFMA R8, R4, R6, R8 ;
/*0010*/ LDG.E.32 R4, [R2.64] ;
/*0020*/ EXIT ;
`)
	cleanClaims := writeTempFile(t, "clean.json", `[{"Opcode":"FFMA","Pipe":"fma_pipe","ScoreboardType":"fixed","MinWaitNeeded":5}]`)
	mutantClaims := writeTempFile(t, "mutant.json", `[{"Opcode":"FFMA","Pipe":"fma_pipe","ScoreboardType":"fixed","MinWaitNeeded":2}]`)
	badCubin := writeTempFile(t, "bad.cubin", "not-a-cubin")

	tests := []struct {
		name     string
		args     []string
		wantErr  bool
		wantJSON bool
		wantSub  string
	}{
		{name: "clean", args: []string{"-claims", cleanClaims, sassPath}, wantSub: "ptxas_obs=5"},
		{name: "mutant", args: []string{"-claims", mutantClaims, sassPath}, wantSub: "MISMATCH"},
		{name: "json", args: []string{"-json", "-claims", cleanClaims, sassPath}, wantJSON: true, wantSub: `"opcode": "FFMA"`},
		{name: "malformed_cubin", args: []string{badCubin}, wantErr: true},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			var out bytes.Buffer
			err := runSASSOptableCommand(tc.args, &out)
			if tc.wantErr {
				if err == nil {
					t.Fatalf("expected error, got nil")
				}
				return
			}
			if err != nil {
				t.Fatalf("unexpected error: %v", err)
			}
			if !strings.Contains(out.String(), tc.wantSub) {
				t.Fatalf("output missing %q:\n%s", tc.wantSub, out.String())
			}
			if tc.wantJSON {
				var rep sassOptableJSON
				if err := json.Unmarshal(out.Bytes(), &rep); err != nil {
					t.Fatalf("json.Unmarshal: %v", err)
				}
			}
		})
	}
}

func TestSASSEquivCommand(t *testing.T) {
	origPath := writeTempFile(t, "orig.sass", `.section .text.add_mul
.text.add_mul:
/*0000*/ LDC R2, c[0x0][0x160] ;
/*0010*/ LDC R3, c[0x0][0x164] ;
/*0020*/ FADD.FTZ.RN R4, R2, R3 ;
/*0030*/ STG.E [R0.64], R4 ;
/*0040*/ EXIT ;
`)
	mutantPath := writeTempFile(t, "mutant.sass", `.section .text.add_mul
.text.add_mul:
/*0000*/ LDC R2, c[0x0][0x160] ;
/*0010*/ LDC R3, c[0x0][0x164] ;
/*0020*/ FADD.FTZ.RZ R4, R2, R3 ;
/*0030*/ STG.E [R0.64], R4 ;
/*0040*/ EXIT ;
`)
	badCubin := writeTempFile(t, "bad.cubin", "not-a-cubin")

	tests := []struct {
		name     string
		args     []string
		wantErr  bool
		wantJSON bool
		wantSub  string
	}{
		{name: "equal_witness", args: []string{"-witness", origPath, origPath}, wantSub: "add_mul: equal"},
		{name: "different", args: []string{origPath, mutantPath}, wantSub: "add_mul: different"},
		{name: "scramble", args: []string{"-scramble", "-scramble-seed", "42", origPath}, wantSub: "ScrambleSeed: 42"},
		{name: "json", args: []string{"-json", "-witness", origPath, origPath}, wantJSON: true, wantSub: `"verdict": "equal"`},
		{name: "malformed_cubin", args: []string{badCubin, origPath}, wantErr: true},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			var out bytes.Buffer
			err := runSASSEquivCommand(tc.args, &out)
			if tc.wantErr {
				if err == nil {
					t.Fatalf("expected error, got nil")
				}
				return
			}
			if err != nil {
				t.Fatalf("unexpected error: %v", err)
			}
			if !strings.Contains(out.String(), tc.wantSub) {
				t.Fatalf("output missing %q:\n%s", tc.wantSub, out.String())
			}
			if tc.wantJSON {
				var rep sassEquivJSON
				if err := json.Unmarshal(out.Bytes(), &rep); err != nil {
					t.Fatalf("json.Unmarshal: %v", err)
				}
			}
		})
	}
}

func TestSASSFaultCommand(t *testing.T) {
	sassPath := writeTempFile(t, "paged.sass", `.section .text.paged_attn_decode_v2
.text.paged_attn_decode_v2:
/*0040*/ LDC.64 R2, c[0x0][0x178] ;
/*0240*/ LDG.E.S32 R4, [R10.64] ;
/*0290*/ IMAD.WIDE R6, R4, 0x80, R2 ;
/*02c0*/ LDG.E.128 R16, [R6.64+0x0] ;
/*02d0*/ EXIT ;
`)
	paramsPath := writeTempFile(t, "params.json", `[{"Ordinal":3,"Offset":24,"Size":8}]`)
	layoutPath := writeTempFile(t, "layout.json", `[{"Ordinal":3,"Name":"PagedKVArgs.BlockTable","GoType":"cuda.Slice[uint8]"}]`)
	badCubin := writeTempFile(t, "bad.cubin", "not-a-cubin")

	tests := []struct {
		name     string
		args     []string
		wantErr  bool
		wantJSON bool
		wantSub  string
	}{
		{name: "human", args: []string{"-pc", "0x02c0", "-param-bank", "0x160", "-params", paramsPath, "-layout", layoutPath, sassPath}, wantSub: "PagedKVArgs.BlockTable"},
		{name: "json", args: []string{"-json", "-pc", "0x02c0", "-param-bank", "0x160", "-params", paramsPath, "-layout", layoutPath, sassPath}, wantJSON: true, wantSub: `"param_ordinal": 3`},
		{name: "zero_param_bank", args: []string{"-pc", "0x02c0", "-params", paramsPath, sassPath}, wantErr: true},
		{name: "malformed_cubin", args: []string{"-pc", "0x02c0", badCubin}, wantErr: true},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			var out bytes.Buffer
			err := runSASSFaultCommand(tc.args, &out)
			if tc.wantErr {
				if err == nil {
					t.Fatalf("expected error, got nil")
				}
				return
			}
			if err != nil {
				t.Fatalf("unexpected error: %v", err)
			}
			if !strings.Contains(out.String(), tc.wantSub) {
				t.Fatalf("output missing %q:\n%s", tc.wantSub, out.String())
			}
			if tc.wantJSON {
				var rep sassFaultJSON
				if err := json.Unmarshal(out.Bytes(), &rep); err != nil {
					t.Fatalf("json.Unmarshal: %v", err)
				}
			}
		})
	}
}
