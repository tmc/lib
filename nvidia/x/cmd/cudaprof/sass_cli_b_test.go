package main

import (
	"bytes"
	"encoding/hex"
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cmd/internal/cmdwork"
	cudasass "github.com/tmc/lib/nvidia/x/isa/sass"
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
	cleanPath := writeTempFile(t, "clean.sass", `.target sm_121a
.section .text.rmsnorm_f16
.text.rmsnorm_f16:
/*0000*/ S2R R2, SR_CTAID.X ;
/*0010*/ FFMA R10, R8, R8, R10 ;
/*0020*/ EXIT ;
`)
	taintedPath := writeTempFile(t, "tainted.sass", `.target sm_121a
.section .text.splitk_moe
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
	sassPath := writeTempFile(t, "sample.sass", `.target sm_121a
.section .text.sample_kernel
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
	origPath := writeTempFile(t, "orig.sass", `.target sm_121a
.section .text.add_mul
.text.add_mul:
/*0000*/ LDC R2, c[0x0][0x160] ;
/*0010*/ LDC R3, c[0x0][0x164] ;
/*0020*/ FADD.FTZ.RN R4, R2, R3 ;
/*0030*/ STG.E [R0.64], R4 ;
/*0040*/ EXIT ;
`)
	mutantPath := writeTempFile(t, "mutant.sass", `.target sm_121a
.section .text.add_mul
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
	sassPath := writeTempFile(t, "paged.sass", `.target sm_121a
.section .text.paged_attn_decode_v2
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

func TestSASSCubinSidecarAndNvdisasmFallback(t *testing.T) {
	dir := t.TempDir()
	fakeBin := filepath.Join(dir, "bin")
	if err := os.MkdirAll(fakeBin, 0o755); err != nil {
		t.Fatal(err)
	}
	sentinel := filepath.Join(dir, "nvdisasm-called")
	failScript := "#!/bin/sh\necho called > '" + sentinel + "'\nexit 99\n"
	if err := os.WriteFile(filepath.Join(fakeBin, "nvdisasm"), []byte(failScript), 0o755); err != nil {
		t.Fatal(err)
	}
	origPath := os.Getenv("PATH")
	t.Setenv("PATH", fakeBin)
	t.Setenv("CUDA_HOME", dir)
	t.Setenv("CUDA_PATH", dir)

	rtHex := filepath.Join("..", "..", "isa", "sass", "testdata", "roundtrip", "sm121a-roundtrip.cubin.hex")
	rtSASS := filepath.Join("..", "..", "isa", "sass", "testdata", "roundtrip", "sm121a-roundtrip.sass")

	// 1. .cubin.hex with adjacent .sass sidecar succeeds without invoking nvdisasm.
	var out bytes.Buffer
	if err := runSASSEquivCommand([]string{rtHex, rtSASS}, &out); err != nil {
		t.Fatalf("sass-equiv(.cubin.hex, .sass): %v", err)
	}
	if !strings.Contains(out.String(), "intmix: equal") {
		t.Fatalf("unexpected sass-equiv output:\n%s", out.String())
	}

	// 2. Raw .cubin with adjacent .sass sidecar succeeds without invoking nvdisasm,
	// and rejects a tampered .text byte when sidecar verification runs.
	hexBytes, err := os.ReadFile(rtHex)
	if err != nil {
		t.Fatal(err)
	}
	rawCubin, err := hex.DecodeString(strings.Join(strings.Fields(string(hexBytes)), ""))
	if err != nil {
		t.Fatal(err)
	}
	sassBytes, err := os.ReadFile(rtSASS)
	if err != nil {
		t.Fatal(err)
	}
	cubinPath := filepath.Join(dir, "kernel.cubin")
	sidecarPath := filepath.Join(dir, "kernel.sass")
	if err := os.WriteFile(cubinPath, rawCubin, 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(sidecarPath, sassBytes, 0o600); err != nil {
		t.Fatal(err)
	}
	out.Reset()
	if err := runSASSEquivCommand([]string{cubinPath, rtSASS}, &out); err != nil {
		t.Fatalf("sass-equiv(.cubin+sidecar, .sass): %v", err)
	}
	if _, err := os.Stat(sentinel); err == nil {
		t.Fatal("nvdisasm was unexpectedly invoked when .sass sidecar was present")
	}

	if _, decErr := cudasass.DecodeCUBIN(rawCubin); errors.Is(decErr, cudasass.ErrNoISATables) {
		if cmdwork.ISATablesTracked(t) {
			t.Fatalf("ISA tables are tracked in this checkout but not linked: %v", decErr)
		}
		parsed, pErr := cudasass.ParseString(string(sassBytes))
		if pErr != nil {
			t.Fatal(pErr)
		}
		enc := parsed.Functions[0].Instructions[0].Encoding.Bytes()
		idx := bytes.Index(rawCubin, enc[:])
		if idx < 0 {
			t.Fatal("first instruction encoding not found in raw cubin")
		}
		tampered := bytes.Clone(rawCubin)
		tampered[idx] ^= 0x01
		tamperedCubin := filepath.Join(dir, "tampered.cubin")
		if err := os.WriteFile(tamperedCubin, tampered, 0o600); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(dir, "tampered.sass"), sassBytes, 0o600); err != nil {
			t.Fatal(err)
		}
		out.Reset()
		if err := runSASSEquivCommand([]string{tamperedCubin, rtSASS}, &out); err == nil || !strings.Contains(err.Error(), "disagrees with .text.") {
			t.Fatalf("tampered .cubin with mismatched sidecar got err=%v, want encoding disagreement", err)
		}
	}

	// 3. Standalone .cubin without sidecar falls back to nvdisasm -hex when ISA tables are absent.
	if runtime.GOOS != "windows" {
		standalone := filepath.Join(dir, "standalone.cubin")
		if err := os.WriteFile(standalone, rawCubin, 0o600); err != nil {
			t.Fatal(err)
		}
		sassFixture := filepath.Join(dir, "fixture_no_sidecar.txt")
		if err := os.WriteFile(sassFixture, sassBytes, 0o600); err != nil {
			t.Fatal(err)
		}
		realFake := "#!/bin/sh\ncase \"$1\" in --version|--help|-V|-h) exit 1;; esac\n" +
			"hex=0\nfor a in \"$@\"; do case \"$a\" in --print-instruction-encoding|-hex) hex=1;; esac; done\n" +
			"if [ \"$hex\" = 1 ]; then cat '" + sassFixture + "'; else sed -E 's#/\\* 0x[0-9a-fA-F]+ \\*/##g' '" + sassFixture + "'; fi\n"
		if err := os.WriteFile(filepath.Join(fakeBin, "nvdisasm"), []byte(realFake), 0o755); err != nil {
			t.Fatal(err)
		}
		t.Setenv("PATH", fakeBin+string(os.PathListSeparator)+origPath)
		out.Reset()
		if err := runSASSEquivCommand([]string{standalone, rtSASS}, &out); err != nil {
			t.Fatalf("standalone .cubin nvdisasm fallback: %v", err)
		}
		if !strings.Contains(out.String(), "intmix: equal") {
			t.Fatalf("standalone .cubin output:\n%s", out.String())
		}
	}
}
