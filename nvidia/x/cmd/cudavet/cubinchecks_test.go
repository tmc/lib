package main

import (
	"bytes"
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"regexp"
	"runtime"
	"slices"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/host/cubincheck"
	elfinspect "github.com/tmc/lib/nvidia/x/host/elf"
	cudasass "github.com/tmc/lib/nvidia/x/isa/sass"
)

const (
	asyncbufHex = "../../isa/sass/testdata/asyncbuf.sm121a.cubin.hex"
	plantHex    = "testdata/kernels/plant.sm_121a.cubin.hex"
)

// TestCubinChecks runs "cudavet cubin" with each check that has a planted
// defect, and with the same check on a kernel without one.
func TestCubinChecks(t *testing.T) {
	vec4 := "../testdata/thirdparty/triton_add_vec4.cubin.hex"
	scalar := "../testdata/thirdparty/triton_add_scalar.cubin.hex"
	tests := []struct {
		name     string
		args     []string
		wantCode int
		want     []string // findings, as check@posn:severity
	}{
		{
			name:     "asyncwait",
			args:     []string{"-checks", "asyncwait", asyncbufHex},
			wantCode: 1,
			want: []string{
				"asyncwait@asyncbuf.sm121a.cubin.hex:no_barrier+0x2c0:unknown",
				"asyncwait@asyncbuf.sm121a.cubin.hex:warp_stage+0x320:unknown",
				"asyncwait@asyncbuf.sm121a.cubin.hex:indirect_buffer+0x2d0:unknown",
				"asyncwait@asyncbuf.sm121a.cubin.hex:triple_buffer_late+0x2b0:error",
				"asyncwait@asyncbuf.sm121a.cubin.hex:double_buffer_same+0x270:error",
			},
		},
		{
			name:     "asyncwait-clean",
			args:     []string{"-checks", "asyncwait", "-kernel", "double_buffer", asyncbufHex},
			wantCode: 0,
		},
		{
			name:     "target",
			args:     []string{"-checks", "target", "-device", "9.0", vec4},
			wantCode: 1,
			want:     []string{"target@triton_add_vec4.cubin.hex:error"},
		},
		{
			name:     "target-runs",
			args:     []string{"-checks", "target", "-device", "sm_121", vec4},
			wantCode: 0,
		},
		{
			name:     "headroom-dynamic",
			args:     []string{"-checks", "headroom", "-dyn-smem", "101377", vec4},
			wantCode: 1,
			want:     []string{"headroom@triton_add_vec4.cubin.hex:add_kernel:error"},
		},
		{
			name:     "headroom-fits",
			args:     []string{"-checks", "headroom", "-dyn-smem", "101376", vec4},
			wantCode: 0,
		},
		{
			name:     "equiv-self",
			args:     []string{"-checks", "equiv", "-base", vec4, vec4},
			wantCode: 0,
		},
		{
			name:     "equiv-other",
			args:     []string{"-checks", "equiv", "-base", scalar, vec4},
			wantCode: 0,
			want:     []string{"equiv@triton_add_vec4.cubin.hex:add_kernel:unknown"},
		},
		{
			name:     "smembounds",
			args:     []string{"-checks", "smembounds", "-block", "256", "-dyn-smem", "0", plantHex},
			wantCode: 1,
			want:     []string{"smembounds@plant.sm_121a.cubin.hex:smem_off_by_one+0xa0:error"},
		},
		{
			// Without -block only thread 0 surely exists.
			name:     "smembounds-block-unknown",
			args:     []string{"-checks", "smembounds", "-dyn-smem", "0", "-kernel", "smem_off_by_one", plantHex},
			wantCode: 0,
			want:     []string{"smembounds@plant.sm_121a.cubin.hex:smem_off_by_one+0xa0:unknown"},
		},
		{
			// Dynamic shared memory may follow the static.
			name:     "smembounds-dynamic-unknown",
			args:     []string{"-checks", "smembounds", "-block", "256", "-kernel", "smem_off_by_one", plantHex},
			wantCode: 0,
			want:     []string{"smembounds@plant.sm_121a.cubin.hex:smem_off_by_one+0xa0:unknown"},
		},
		{
			name:     "smembounds-clean",
			args:     []string{"-checks", "smembounds", "-block", "256", "-dyn-smem", "0", "-kernel", "smem_ok", plantHex},
			wantCode: 0,
		},
		{
			name:     "barrier",
			args:     []string{"-checks", "barrier", "-block", "256", plantHex},
			wantCode: 1,
			want: []string{
				"barrier@plant.sm_121a.cubin.hex:bar_count+0xb0:error",
				"barrier@plant.sm_121a.cubin.hex:bar_in_if+0xd0:error",
			},
		},
		{
			name:     "barrier-every-thread",
			args:     []string{"-checks", "barrier", "-block", "64", "-kernel", "bar_in_if", plantHex},
			wantCode: 0,
		},
		{
			name:     "barrier-clean",
			args:     []string{"-checks", "barrier", "-block", "256", "-kernel", "bar_ok", plantHex},
			wantCode: 0,
		},
		{
			name:     "asyncbuf-barrier-smem-clean",
			args:     []string{"-checks", "barrier,smembounds", "-block", "128", "-dyn-smem", "0", asyncbufHex},
			wantCode: 0,
			want: []string{
				"smembounds@asyncbuf.sm121a.cubin.hex:warp_stage+0x300:unknown",
				"smembounds@asyncbuf.sm121a.cubin.hex:indirect_buffer+0x2d0:unknown",
			},
		},
		{
			name:     "unknown-check",
			args:     []string{"-checks", "nosuch", vec4},
			wantCode: 2,
		},
		{
			name:     "bad-device",
			args:     []string{"-device", "twelve", vec4},
			wantCode: 2,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var stdout, stderr bytes.Buffer
			code := runCubinVet(append([]string{"-json"}, tt.args...), &stdout, &stderr)
			if code != tt.wantCode {
				t.Fatalf("exit %d, want %d\nstdout:\n%s\nstderr:\n%s", code, tt.wantCode, stdout.String(), stderr.String())
			}
			if code == 2 {
				return
			}
			var rep CubinVetReport
			if err := json.Unmarshal(stdout.Bytes(), &rep); err != nil {
				t.Fatal(err)
			}
			var got []string
			for _, f := range rep.Findings {
				got = append(got, f.Check+"@"+f.Posn+":"+f.Severity)
				if f.Message == "" {
					t.Errorf("finding %v has no message", f)
				}
			}
			if !slices.Equal(got, tt.want) {
				t.Errorf("findings:\n\t%s\nwant:\n\t%s", strings.Join(got, "\n\t"), strings.Join(tt.want, "\n\t"))
			}
		})
	}
}

// TestCubinTextFindings checks the text form: one line per finding,
// position first.
func TestCubinTextFindings(t *testing.T) {
	var stdout, stderr bytes.Buffer
	if code := runCubinVet([]string{"-checks", "asyncwait", "-kernel", "double_buffer_same", asyncbufHex}, &stdout, &stderr); code != 1 {
		t.Fatalf("exit %d, want 1; stderr:\n%s", code, stderr.String())
	}
	want := "asyncbuf.sm121a.cubin.hex:double_buffer_same+0x270: asyncwait: double_buffer_same: shared read at 0x270 can run before the asynchronous copy at 0x250 completes\n"
	if !strings.HasSuffix(stdout.String(), want) {
		t.Errorf("output:\n%s\nwant suffix:\n%s", stdout.String(), want)
	}
}

func TestCheckHeadroomRegisters(t *testing.T) {
	tests := []struct {
		name  string
		k     elfinspect.Kernel
		block [3]int
		want  int // findings
	}{
		{"reqntid over", elfinspect.Kernel{Name: "k", Registers: 128, ReqNTID: [3]int{1024, 1, 1}}, [3]int{}, 1},
		{"block over", elfinspect.Kernel{Name: "k", Registers: 65}, [3]int{1024, 1, 1}, 1},
		{"block fits", elfinspect.Kernel{Name: "k", Registers: 64}, [3]int{1024, 1, 1}, 0},
		{"block unknown", elfinspect.Kernel{Name: "k", Registers: 255}, [3]int{}, 0},
		{"static over", elfinspect.Kernel{Name: "k", SharedBytes: 101376 + 1024 + 1}, [3]int{}, 1},
		{"static fits", elfinspect.Kernel{Name: "k", SharedBytes: 101376 + 1024}, [3]int{}, 0},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			u := &kernelUnit{file: "k.cubin", k: tt.k, sm: 121, target: cudasass.Target{SM: 121, Suffix: "a"},
				opts: &cubinOptions{DynSmem: -1, Spec: HostLaunchSpec{BlockDim: tt.block}}}
			checkHeadroom(u)
			if len(u.findings) != tt.want {
				t.Errorf("findings %v, want %d", u.findings, tt.want)
			}
		})
	}
}

func TestSelectChecks(t *testing.T) {
	tests := []struct {
		args     []string
		want     []string // analyzer names
		wantRest []string
	}{
		{args: []string{"./..."}, wantRest: []string{"./..."}},
		{args: []string{"-checks", "leak,cargalign", "-json", "./..."}, want: []string{"cargalign", "leak"}, wantRest: []string{"-json", "./..."}},
		{args: []string{"-json", "-checks=barrier,asyncwait", "./..."}, want: []string{"cubinkernel"}, wantRest: []string{"-cubinkernel.checks=asyncwait,barrier", "-json", "./..."}},
		{args: []string{"./...", "--checks=cubinkernel"}, want: []string{"cubinkernel"}, wantRest: []string{"./..."}},
	}
	for _, tt := range tests {
		as, rest, err := selectChecks(analyzers, tt.args)
		if err != nil {
			t.Fatalf("selectChecks(%q): %v", tt.args, err)
		}
		var got []string
		if tt.want != nil {
			for _, a := range as {
				got = append(got, a.Name)
			}
		} else if len(as) != len(analyzers) {
			t.Errorf("selectChecks(%q) = %d analyzers, want all %d", tt.args, len(as), len(analyzers))
		}
		if !slices.Equal(got, tt.want) || !slices.Equal(rest, tt.wantRest) {
			t.Errorf("selectChecks(%q) = %q, %q; want %q, %q", tt.args, got, rest, tt.want, tt.wantRest)
		}
	}
	if _, _, err := selectChecks(analyzers, []string{"-checks", "nosuch"}); err == nil {
		t.Error("selectChecks accepted an unknown check")
	}
}

// TestCubinChecksRealKernels runs every cubin check over kernels of our
// own that have no planted defect, the ds4 kernels among them, and wants
// no error.
func TestCubinChecksRealKernels(t *testing.T) {
	for _, path := range []string{
		"../../isa/sass/testdata/kernels.cubin.hex",
		"../../isa/sass/testdata/hierarchy/control.sm_121a.cubin.hex",
		"../../isa/sass/testdata/waits/bounded.sm_121a.cubin.hex",
		"../../obs/diag/hotcold/testdata/hotcold.sm_121a.cubin.hex",
		"../testdata/thirdparty/triton_add_vec4.cubin.hex",
	} {
		t.Run(filepath.Base(path), func(t *testing.T) {
			rep, err := vetCubinFile(path, cubinOptions{DynSmem: -1})
			if err != nil {
				t.Fatal(err)
			}
			for _, f := range rep.Findings {
				switch {
				case f.Check == "sass":
					t.Skipf("%s", f)
				case f.Severity == SeverityError:
					t.Errorf("%s", f)
				}
			}
		})
	}
}

// TestCubinChecksDecodeFallback corrupts one instruction word of smem_ok
// so that the native decoder has no class for it, and wants nvdisasm tried
// and, when both fail, one sass unknown instead of an error.
func TestCubinChecksDecodeFallback(t *testing.T) {
	raw, err := readCubinBytes(plantHex)
	if err != nil {
		t.Fatal(err)
	}
	f, err := elfinspect.OpenCubin(bytes.NewReader(raw))
	if err != nil {
		t.Fatal(err)
	}
	sec := f.Section(".text.smem_ok")
	if sec == nil {
		t.Fatal("no .text.smem_ok")
	}
	for i := range 16 {
		raw[sec.Offset+uint64(i)] = 0xff
	}
	path := filepath.Join(t.TempDir(), "corrupt.cubin")
	if err := os.WriteFile(path, raw, 0o666); err != nil {
		t.Fatal(err)
	}
	rep, err := vetCubinFile(path, cubinOptions{Checks: checkSet{"smembounds": true}, DynSmem: -1})
	if err != nil {
		t.Fatal(err)
	}
	var sass []Finding
	for _, f := range rep.Findings {
		if f.Severity == SeverityError {
			t.Errorf("error finding: %s", f)
		}
		if f.Check == "sass" && f.Kernel == "smem_ok" {
			sass = append(sass, f)
		}
	}
	if len(sass) != 1 || !strings.Contains(sass[0].Message, "nvdisasm") {
		t.Fatalf("sass findings for smem_ok %v, want one that names nvdisasm", sass)
	}
}

// TestCubinChecksNativeDecodeNote corrupts the first word of smem_ok and
// stands up an nvdisasm that lists it, and wants the checks run on that
// listing with one sass unknown naming the native decoder's failure.
func TestCubinChecksNativeDecodeNote(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("fake nvdisasm is a shell script")
	}
	raw, err := readCubinBytes(plantHex)
	if err != nil {
		t.Fatal(err)
	}
	f, err := elfinspect.OpenCubin(bytes.NewReader(raw))
	if err != nil {
		t.Fatal(err)
	}
	sec := f.Section(".text.smem_ok")
	if sec == nil {
		t.Fatal("no .text.smem_ok")
	}
	for i := range 16 {
		raw[sec.Offset+uint64(i)] = 0xff
	}
	if _, err := cudasass.DecodeCUBINFunction(raw, "smem_ok"); err == nil || errors.Is(err, cuda.ErrUnsupported) {
		t.Skipf("native decoder does not reject the word: %v", err)
	}
	// The listing nvdisasm would print, with the corrupted word.
	text, err := os.ReadFile(strings.TrimSuffix(plantHex, ".cubin.hex") + ".sass")
	if err != nil {
		t.Fatal(err)
	}
	head, tail, ok := strings.Cut(string(text), ".text.smem_ok:\n")
	if !ok {
		t.Fatal("no smem_ok in the listing")
	}
	enc := regexp.MustCompile(`/\* 0x[0-9a-f]{16} \*/`)
	n := 0
	tail = enc.ReplaceAllStringFunc(tail, func(m string) string {
		if n++; n > 2 {
			return m
		}
		return "/* 0xffffffffffffffff */"
	})
	dir := t.TempDir()
	listing := filepath.Join(dir, "listing.sass")
	if err := os.WriteFile(listing, []byte(head+".text.smem_ok:\n"+tail), 0o666); err != nil {
		t.Fatal(err)
	}
	script := "#!/bin/sh\nexec /bin/cat '" + listing + "'\n"
	if err := os.WriteFile(filepath.Join(dir, "nvdisasm"), []byte(script), 0o755); err != nil {
		t.Fatal(err)
	}
	t.Setenv("PATH", dir)
	t.Setenv("CUDA_HOME", dir)
	t.Setenv("CUDA_PATH", dir)
	path := filepath.Join(dir, "corrupt.cubin")
	if err := os.WriteFile(path, raw, 0o666); err != nil {
		t.Fatal(err)
	}
	rep, err := vetCubinFile(path, cubinOptions{Checks: checkSet{"smembounds": true}, DynSmem: -1})
	if err != nil {
		t.Fatal(err)
	}
	var notes []Finding
	for _, f := range rep.Findings {
		if f.Kernel == "smem_ok" && f.Check == "sass" {
			notes = append(notes, f)
		}
	}
	if len(notes) != 1 || !strings.Contains(notes[0].Message, "fell back to nvdisasm") || !strings.Contains(notes[0].Message, "ffffffffffffffffffffffffffffffff") {
		t.Fatalf("sass findings for smem_ok %v, want one naming the word and the fallback", notes)
	}
}

func TestSharedWindow(t *testing.T) {
	for _, tt := range []struct {
		name     string
		sm       int
		static   int
		dynamic  int64
		min, max int64
	}{
		{"static only", 121, 3088, 0, 3088, 3088},
		{"known dynamic after unaligned static", 121, 3088, 512, 3600, 4608},
		{"known dynamic after aligned static", 121, 4096, 512, 4608, 4608},
		{"dynamic only", 121, 0, 512, 1536, 1536},
		{"earlier target uncertain prefix", 86, 256, 0, 256, 1280},
	} {
		t.Run(tt.name, func(t *testing.T) {
			u := &kernelUnit{sm: tt.sm, k: elfinspect.Kernel{SharedBytes: tt.static}, opts: &cubinOptions{DynSmem: tt.dynamic}}
			limit, ok := cubincheck.SharedLimit(u.k, u.sm, u.opts.DynSmem, cudasass.DeviceProperties{}, [3]int{})
			min, max := limit.Bytes, limit.MaxBytes
			if !ok || min != tt.min || max != tt.max {
				t.Fatalf("sharedWindow() = %d, %d, %t; want %d, %d, true", min, max, ok, tt.min, tt.max)
			}
		})
	}
}

func TestSharedBoundsUndecidedWitnesses(t *testing.T) {
	u := kernelUnit{
		file: "kernel.cubin",
		k:    elfinspect.Kernel{Name: "kernel", SharedBytes: 256},
		sm:   80,
		opts: &cubinOptions{DynSmem: 0, Spec: HostLaunchSpec{BlockDim: [3]int{32, 1, 1}}},
		fn: &cudasass.Function{Name: "kernel", Instructions: []cudasass.Instruction{
			{Address: 0x00, Opcode: "LDC", Operands: "R0, c[0x0][0x160]"},
			{Address: 0x10, Opcode: "LDS", Operands: "R4, [R0]"},
			{Address: 0x20, Opcode: "MOV", Operands: "R0, RZ"},
			{Address: 0x30, Opcode: "LDS", Operands: "R4, [R0]"},
			{Address: 0x40, Opcode: "LDC", Operands: "R0, c[0x0][0x164]"},
			{Address: 0x50, Opcode: "STS.64", Operands: "[R0], R4"},
			{Address: 0x60, Opcode: "EXIT"},
		}},
	}
	checkSharedBounds(&u)
	if len(u.findings) != 1 {
		t.Fatalf("findings = %v, want one unknown", u.findings)
	}
	f := u.findings[0]
	if f.Severity != SeverityUnknown || f.Check != "smembounds" || f.PC != "0x10" ||
		!strings.HasPrefix(f.Message, "2 of 3 shared accesses not decided;") {
		t.Fatalf("unexpected summary: %v", f)
	}
	data, err := json.Marshal(f)
	if err != nil {
		t.Fatal(err)
	}
	var got struct {
		Witnesses []SharedAccessWitness `json:"undecided_shared"`
	}
	if err := json.Unmarshal(data, &got); err != nil {
		t.Fatal(err)
	}
	want := []SharedAccessWitness{
		{PC: "0x10", Opcode: "LDS", Bytes: 4, Reason: "address depends on c[0x0][0x160]"},
		{PC: "0x50", Opcode: "STS.64", Bytes: 8, Reason: "address depends on c[0x0][0x164]"},
	}
	if !slices.Equal(got.Witnesses, want) {
		t.Fatalf("undecided_shared = %+v, want %+v", got.Witnesses, want)
	}
}
