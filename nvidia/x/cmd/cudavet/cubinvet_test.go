package main

import (
	"bytes"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cuda"
	elfinspect "github.com/tmc/lib/nvidia/x/host/elf"
	cudasass "github.com/tmc/lib/nvidia/x/isa/sass"
)

func TestThirdPartyFixturesProvenance(t *testing.T) {
	dir := "../testdata/thirdparty"
	for _, required := range []string{"LICENSES.md", "VERSIONS", "gen.sh", "triton_add.py", "cutedsl_add.py"} {
		b, err := os.ReadFile(filepath.Join(dir, required))
		if err != nil {
			t.Fatalf("read %s: %v", required, err)
		}
		if len(b) == 0 {
			t.Fatalf("%s is empty", required)
		}
	}
	licBytes, err := os.ReadFile(filepath.Join(dir, "LICENSES.md"))
	if err != nil {
		t.Fatal(err)
	}
	lic := string(licBytes)
	for _, want := range []string{"MIT License", "BSD-3-Clause", "triton_add.py", "cutedsl_add.py"} {
		if !strings.Contains(lic, want) {
			t.Errorf("LICENSES.md missing %q", want)
		}
	}

	stems := []string{
		"triton_add_vec4",
		"triton_add_scalar",
	}
	for _, optional := range []string{"cutedsl_add_vec4", "cutedsl_add_scalar"} {
		if _, err := os.Stat(filepath.Join(dir, optional+".cubin.hex")); err == nil {
			stems = append(stems, optional)
		}
	}
	for _, stem := range stems {
		cubinHexPath := filepath.Join(dir, stem+".cubin.hex")
		sassPath := filepath.Join(dir, stem+".sass")

		rawCubin, err := readCubinBytes(cubinHexPath)
		if err != nil {
			t.Fatalf("%s: readCubinBytes: %v", stem, err)
		}
		sassBytes, err := os.ReadFile(sassPath)
		if err != nil {
			t.Fatalf("%s: read sass: %v", stem, err)
		}

		for _, forbidden := range []string{"/home/", "/Users/", "/Volumes/", "FORMAT_PREDICATE"} {
			if bytes.Contains(rawCubin, []byte(forbidden)) {
				t.Errorf("%s.cubin.hex contains forbidden marker %q", stem, forbidden)
			}
			if bytes.Contains(sassBytes, []byte(forbidden)) {
				t.Errorf("%s.sass contains forbidden marker %q", stem, forbidden)
			}
		}

		rep, err := vetCubinFile(cubinHexPath, cubinOptions{SASSPath: sassPath, DynSmem: -1})
		if err != nil {
			t.Fatalf("%s: vetCubinFile: %v", stem, err)
		}
		if rep.Target != "sm_121a" || rep.SM != 121 {
			t.Errorf("%s: target=%q sm=%d, want sm_121a / 121", stem, rep.Target, rep.SM)
		}
		if !rep.EncodingsVerified {
			t.Errorf("%s: encodings_verified = false, want true", stem)
		}
		if !rep.OK || len(rep.Kernels) != 1 {
			t.Fatalf("%s: ok=%v kernels=%d, want true / 1", stem, rep.OK, len(rep.Kernels))
		}
	}

	// Negative control: corrupt one instruction byte in .text.add_kernel so the
	// sidecar .sass no longer matches the cubin; vetCubinFile must refuse it.
	tmp := t.TempDir()
	raw, err := readCubinBytes(filepath.Join(dir, "triton_add_vec4.cubin.hex"))
	if err != nil {
		t.Fatal(err)
	}
	sassBytes, err := os.ReadFile(filepath.Join(dir, "triton_add_vec4.sass"))
	if err != nil {
		t.Fatal(err)
	}
	dis, err := cudasass.ParseString(string(sassBytes))
	if err != nil {
		t.Fatal(err)
	}
	enc := dis.Functions[0].Instructions[0].Encoding.Bytes()
	idx := bytes.Index(raw, enc[:])
	if idx < 0 {
		t.Fatal("first instruction encoding not found in raw cubin")
	}
	mutated := bytes.Clone(raw)
	mutated[idx] ^= 0x01
	mutCubin := filepath.Join(tmp, "mut.cubin")
	if err := os.WriteFile(mutCubin, mutated, 0o600); err != nil {
		t.Fatal(err)
	}
	if _, err := vetCubinFile(mutCubin, cubinOptions{SASSPath: filepath.Join(dir, "triton_add_vec4.sass"), DynSmem: -1}); err == nil || !strings.Contains(err.Error(), "disagrees with .text.") {
		t.Fatalf("corrupted .text byte got err=%v, want encoding disagreement", err)
	}

	// Negative control: omitting an instruction (such as the trailing instruction
	// at 0x0270, where every remaining instruction's address and encoding still
	// equal .text[addr:addr+16]) must be refused because .text is not covered.
	var stripped []string
	skipNextHex := false
	for _, line := range strings.Split(string(sassBytes), "\n") {
		if strings.Contains(line, "/*0270*/") {
			skipNextHex = true
			continue
		}
		if skipNextHex {
			skipNextHex = false
			continue
		}
		stripped = append(stripped, line)
	}
	strippedSASS := filepath.Join(tmp, "stripped.sass")
	if err := os.WriteFile(strippedSASS, []byte(strings.Join(stripped, "\n")), 0o600); err != nil {
		t.Fatal(err)
	}
	if _, err := vetCubinFile(filepath.Join(dir, "triton_add_vec4.cubin.hex"), cubinOptions{SASSPath: strippedSASS, Offsets: "4,0,0", DynSmem: -1}); err == nil || !strings.Contains(err.Error(), "lists 39 instructions, .text.add_kernel has 40") {
		t.Fatalf("stripped .sass got err=%v, want instruction count mismatch", err)
	}
}

func TestCubinVetTritonAndCuTeDSL(t *testing.T) {
	dir := "../testdata/thirdparty"
	tritonVec := filepath.Join(dir, "triton_add_vec4.cubin.hex")
	tritonScalar := filepath.Join(dir, "triton_add_scalar.cubin.hex")
	alignFixture := "../../isa/sass/testdata/align/align.cubin.hex"

	cases := []struct {
		name     string
		args     []string
		wantCode int
		wantSub  string
	}{
		{
			name:     "triton_vec4_clean",
			args:     []string{"-json", "-params", "8,8,8,4,8,8", "-offsets", "0,0,0", "-block", "128", tritonVec},
			wantCode: 0,
			wantSub:  `"ok": true`,
		},
		{
			name:     "triton_vec4_16byte_offsets_clean",
			args:     []string{"-json", "-offsets", "16,32,48", tritonVec},
			wantCode: 0,
			wantSub:  `"ok": true`,
		},
		{
			name:     "triton_vec4_misaligned_4byte_slice",
			args:     []string{"-json", "-offsets", "4,0,0", tritonVec},
			wantCode: 1,
			wantSub:  `param 0 offset 4B is not 16-byte aligned: LDG.E.128 at add_kernel+0x120`,
		},
		{
			name:     "triton_scalar_control_admits_4byte_slice",
			args:     []string{"-json", "-offsets", "4,0,0", tritonScalar},
			wantCode: 0,
			wantSub:  `"ok": true`,
		},
		{
			name:     "triton_missing_hidden_scratch_params",
			args:     []string{"-json", "-params", "8,8,8,4", tritonVec},
			wantCode: 1,
			wantSub:  `host passes 4 params, cubin .nv.info has 6`,
		},
		{
			name:     "triton_wrong_reqntid_block",
			args:     []string{"-json", "-block", "64", tritonVec},
			wantCode: 1,
			wantSub:  `EIATTR_REQNTID [128 1 1]`,
		},
		{
			name:     "triton_register_budget_exceeded",
			args:     []string{"-json", "-regs", "16", tritonVec},
			wantCode: 1,
			wantSub:  `EIATTR_REGCOUNT=22 exceeds host register limit 16`,
		},
		{
			name:     "triton_vec4_misaligned_keyed_offset",
			args:     []string{"-json", "-offsets", "2=4", tritonVec},
			wantCode: 1,
			wantSub:  `param 2 offset 4B is not 16-byte aligned: STG.E.128`,
		},
		{
			name:     "align_fixture_scale4guarded_admits_4byte_slice",
			args:     []string{"-json", "-kernel", "scale4guarded", "-offsets", "4,0", alignFixture},
			wantCode: 0,
			wantSub:  `"ok": true`,
		},
		{
			name:     "align_fixture_scale4_refuses_4byte_slice",
			args:     []string{"-json", "-kernel", "scale4", "-offsets", "4,0", alignFixture},
			wantCode: 1,
			wantSub:  `LDG.E.128.CONSTANT at scale4+0xd0`,
		},
		{
			name:     "bad_negative_offset_refused",
			args:     []string{"-offsets", "-4,0", tritonVec},
			wantCode: 2,
			wantSub:  `invalid non-negative byte offset`,
		},
		{
			name:     "ordinal_out_of_range_refused",
			args:     []string{"-offsets", "9=16", tritonVec},
			wantCode: 2,
			wantSub:  `out of range`,
		},
		{
			name:     "unknown_kernel_refused",
			args:     []string{"-kernel", "no_such_kernel", tritonVec},
			wantCode: 2,
			wantSub:  `not found`,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			var stdout, stderr bytes.Buffer
			code := runCubinVet(tc.args, &stdout, &stderr)
			if code != tc.wantCode {
				t.Fatalf("exit code = %d, want %d\nstdout:\n%s\nstderr:\n%s", code, tc.wantCode, stdout.String(), stderr.String())
			}
			combined := stdout.String() + stderr.String()
			if !strings.Contains(combined, tc.wantSub) {
				t.Fatalf("output missing %q:\nstdout:\n%s\nstderr:\n%s", tc.wantSub, stdout.String(), stderr.String())
			}
			if tc.wantCode != 2 && slicesContains(tc.args, "-json") {
				var rep CubinVetReport
				if err := json.Unmarshal(stdout.Bytes(), &rep); err != nil {
					t.Fatalf("invalid JSON output: %v\n%s", err, stdout.String())
				}
				if rep.OK != (tc.wantCode == 0) {
					t.Fatalf("rep.OK = %v, want %v", rep.OK, tc.wantCode == 0)
				}
			}
		})
	}

	// Also verify raw .cubin bytes (decoded from .hex) with no .hex extension.
	tmp := t.TempDir()
	hexText, err := os.ReadFile(tritonVec)
	if err != nil {
		t.Fatal(err)
	}
	raw, err := hex.DecodeString(strings.TrimSpace(string(hexText)))
	if err != nil {
		t.Fatal(err)
	}
	rawPath := filepath.Join(tmp, "kernel.cubin")
	if err := os.WriteFile(rawPath, raw, 0o600); err != nil {
		t.Fatal(err)
	}
	var stdout, stderr bytes.Buffer
	if code := runCubinVet([]string{"-json", "-sass", filepath.Join(dir, "triton_add_vec4.sass"), "-offsets", "4,0,0", rawPath}, &stdout, &stderr); code != 1 {
		t.Fatalf("raw .cubin misaligned exit = %d, want 1; stderr=%s", code, stderr.String())
	}

	// Standalone .cubin with no .sass sidecar falls back to nvdisasm -hex
	// (--print-instruction-encoding) and verifies encodings when ISA tables are absent.
	if runtime.GOOS != "windows" {
		fakeBin := filepath.Join(tmp, "bin")
		if err := os.MkdirAll(fakeBin, 0o755); err != nil {
			t.Fatal(err)
		}
		sassText, err := os.ReadFile(filepath.Join(dir, "triton_add_vec4.sass"))
		if err != nil {
			t.Fatal(err)
		}
		sassFixture := filepath.Join(tmp, "fixture.sass")
		if err := os.WriteFile(sassFixture, sassText, 0o600); err != nil {
			t.Fatal(err)
		}
		script := "#!/bin/sh\ncase \"$1\" in --version|--help|-V|-h) exit 1;; esac\n" +
			"hex=0\nfor a in \"$@\"; do case \"$a\" in --print-instruction-encoding|-hex) hex=1;; esac; done\n" +
			"if [ \"$hex\" = 1 ]; then cat '" + sassFixture + "'; else sed -E 's#/\\* 0x[0-9a-fA-F]+ \\*/##g' '" + sassFixture + "'; fi\n"
		if err := os.WriteFile(filepath.Join(fakeBin, "nvdisasm"), []byte(script), 0o755); err != nil {
			t.Fatal(err)
		}
		t.Setenv("PATH", fakeBin+string(os.PathListSeparator)+os.Getenv("PATH"))

		stdout.Reset()
		stderr.Reset()
		if code := runCubinVet([]string{"-json", "-offsets", "4,0,0", rawPath}, &stdout, &stderr); code != 1 {
			t.Fatalf("standalone .cubin nvdisasm fallback exit = %d, want 1; stderr=%s", code, stderr.String())
		}
		var rep CubinVetReport
		if err := json.Unmarshal(stdout.Bytes(), &rep); err != nil {
			t.Fatalf("unmarshal standalone report: %v", err)
		}
		if !rep.EncodingsVerified {
			t.Fatal("standalone .cubin nvdisasm fallback left encodings_verified=false, want true")
		}
	}
}

func TestCubinVetFatbinAndContractHazards(t *testing.T) {
	tmp := t.TempDir()
	tritonHex := "../testdata/thirdparty/triton_add_vec4.cubin.hex"
	tritonSASS := "../testdata/thirdparty/triton_add_vec4.sass"
	sm90Hex := "../../isa/sass/testdata/effects-sm90.cubin.hex"
	sm90SASS := "../../isa/sass/testdata/effects-sm90.sass"

	tritonRaw, err := readCubinBytes(tritonHex)
	if err != nil {
		t.Fatal(err)
	}
	sm90Raw, err := readCubinBytes(sm90Hex)
	if err != nil {
		t.Fatal(err)
	}

	// Single-arch .fatbin unwraps automatically and checks sidecar .sass.
	fb121, err := elfinspect.WrapCubinFatbin(tritonRaw, true)
	if err != nil {
		t.Fatal(err)
	}
	singleFB := filepath.Join(tmp, "single.fatbin")
	if err := os.WriteFile(singleFB, fb121, 0o600); err != nil {
		t.Fatal(err)
	}
	sassCopy, err := os.ReadFile(tritonSASS)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(tmp, "single.sass"), sassCopy, 0o600); err != nil {
		t.Fatal(err)
	}

	var stdout, stderr bytes.Buffer
	if code := runCubinVet([]string{"-json", "-offsets", "4,0,0", singleFB}, &stdout, &stderr); code != 1 || !strings.Contains(stdout.String(), "LDG.E.128 at add_kernel+0x120") {
		t.Fatalf("single fatbin code=%d stdout=%s stderr=%s", code, stdout.String(), stderr.String())
	}

	// Multi-arch .fatbin (sm_90a + sm_121a): requires -arch, then selects exact cubin.
	fb90, err := elfinspect.WrapCubinFatbin(sm90Raw, true)
	if err != nil {
		t.Fatal(err)
	}
	multiFB := filepath.Join(tmp, "multi.fatbin")
	if err := os.WriteFile(multiFB, append(append([]byte{}, fb90...), fb121...), 0o600); err != nil {
		t.Fatal(err)
	}
	stdout.Reset()
	stderr.Reset()
	if code := runCubinVet([]string{"-json", multiFB}, &stdout, &stderr); code != 2 || !strings.Contains(stderr.String(), "contains 2 cubins (sm_90, sm_121a); select one with -arch") {
		t.Fatalf("multi fatbin without -arch: code=%d stderr=%s", code, stderr.String())
	}
	stdout.Reset()
	stderr.Reset()
	if code := runCubinVet([]string{"-json", "-arch", "sm_121a", "-sass", tritonSASS, "-offsets", "4,0,0", multiFB}, &stdout, &stderr); code != 1 || !strings.Contains(stdout.String(), "LDG.E.128 at add_kernel+0x120") {
		t.Fatalf("multi fatbin -arch sm_121a: code=%d stdout=%s stderr=%s", code, stdout.String(), stderr.String())
	}
	stdout.Reset()
	stderr.Reset()
	if code := runCubinVet([]string{"-json", "-arch", "sm_90", "-sass", sm90SASS, "-kernel", "_Z5scalePfPKff", multiFB}, &stdout, &stderr); code != 0 {
		t.Fatalf("multi fatbin -arch sm_90: code=%d stderr=%s", code, stderr.String())
	}

	// Over-1024 CTA block size is flagged.
	stdout.Reset()
	stderr.Reset()
	if code := runCubinVet([]string{"-json", "-block", "2048", tritonHex}, &stdout, &stderr); code != 1 || !strings.Contains(stdout.String(), "exceeds 1024-thread CTA limit") {
		t.Fatalf("block 2048: code=%d stdout=%s stderr=%s", code, stdout.String(), stderr.String())
	}

	// Build 40-instruction listings matching .text.add_kernel's 640B length to
	// exercise unresolved pointer alignment, MissingWaitError, and LDGSTS PC attribution.
	write40InstSASS := func(name string, head []string) string {
		var b strings.Builder
		b.WriteString("\t.target\tsm_121a\n\t.section\t.text.add_kernel,\"ax\",@progbits\nadd_kernel:\n")
		for i := range 40 {
			ins := "NOP ;"
			if i < len(head) {
				ins = head[i]
			}
			fmt.Fprintf(&b, "        /*%04x*/                   %s\n", i*16, ins)
		}
		p := filepath.Join(tmp, name)
		if err := os.WriteFile(p, []byte(b.String()), 0o600); err != nil {
			t.Fatal(err)
		}
		return p
	}

	unresolvedSASS := write40InstSASS("unresolved.sass", []string{
		"MOV R2, 0x0 ;",
		"MOV R3, 0x0 ;",
		"LDG.E.128 R4, [R2.64] ;",
		"EXIT ;",
	})
	stdout.Reset()
	stderr.Reset()
	if code := runCubinVet([]string{"-json", "-sass", unresolvedSASS, "-offsets", "4,0,0", tritonHex}, &stdout, &stderr); code != 1 || !strings.Contains(stdout.String(), "alignment clause not derived") {
		t.Fatalf("unresolved alignment with non-zero offset: code=%d stdout=%s stderr=%s", code, stdout.String(), stderr.String())
	}

	missingWaitSASS := write40InstSASS("missing_wait.sass", []string{
		"LDC.64 R2, c[0x0][0x380] ;",
		"MOV R0, 0x0 ;",
		"LDGSTS.E.128 [R0], [R2.64] ;",
		"LDS R4, [R0] ;",
		"EXIT ;",
	})
	stdout.Reset()
	stderr.Reset()
	if code := runCubinVet([]string{"-json", "-sass", missingWaitSASS, tritonHex}, &stdout, &stderr); code != 1 || !strings.Contains(stdout.String(), "asynchronous copy") {
		t.Fatalf("missing async wait: code=%d stdout=%s stderr=%s", code, stdout.String(), stderr.String())
	}

	ldgstsSASS := write40InstSASS("ldgsts.sass", []string{
		"S2R R0, SR_TID.X ;",
		"LDC.64 R2, c[0x0][0x380] ;",
		"SHF.L.U32 R0, R0, 0x2, RZ ;",
		"IMAD.WIDE R2, R0, 0x4, R2 ;",
		"LDGSTS.E.128 [R8], [R2.64] ;",
		"LDGDEPBAR ;",
		"DEPBAR.LE SB0, 0x0 ;",
		"EXIT ;",
	})
	stdout.Reset()
	stderr.Reset()
	if code := runCubinVet([]string{"-json", "-sass", ldgstsSASS, "-offsets", "4,0,0", tritonHex}, &stdout, &stderr); code != 1 || !strings.Contains(stdout.String(), "LDGSTS.E.128 at add_kernel+0x40") {
		t.Fatalf("ldgsts fault PC: code=%d stdout=%s stderr=%s", code, stdout.String(), stderr.String())
	}

	// Explicit empty -params or -offsets must be rejected (exit 2), never silently skipped.
	for _, flagName := range []string{"-params", "-offsets", "-block"} {
		stdout.Reset()
		stderr.Reset()
		if code := runCubinVet([]string{flagName, "", tritonHex}, &stdout, &stderr); code != 2 {
			t.Fatalf("empty %s got code=%d, want 2 (stderr=%s)", flagName, code, stderr.String())
		}
	}
}

func TestThirdPartyCubinClosedGate(t *testing.T) {
	if os.Getenv("CUDA_CUBINVET_NATIVE") == "1" {
		t.Skip("this control covers the closed case")
	}
	if err := thirdPartyHardwareVerdict("sm_121a", os.Getenv); !errors.Is(err, cuda.ErrHardwarePending) {
		t.Fatalf("closed gate for sm_121a = %v, want wrapping cuda.ErrHardwarePending", err)
	}
	if err := thirdPartyHardwareVerdict("sm_999x", os.Getenv); !errors.Is(err, cuda.ErrUnsupported) {
		t.Fatalf("unknown target = %v, want wrapping cuda.ErrUnsupported", err)
	}
	openEnv := func(k string) string {
		if k == "CUDA_CUBINVET_NATIVE" {
			return "1"
		}
		return ""
	}
	if err := thirdPartyHardwareVerdict("sm_121a", openEnv); err != nil {
		t.Fatalf("open gate for sm_121a = %v, want nil", err)
	}
}

func slicesContains(ss []string, target string) bool {
	for _, s := range ss {
		if s == target {
			return true
		}
	}
	return false
}
