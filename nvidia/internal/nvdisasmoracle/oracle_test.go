package nvdisasmoracle_test

import (
	"bytes"
	"context"
	"debug/elf"
	"encoding/binary"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/internal/nvdisasmoracle"
	host_elf "github.com/tmc/lib/nvidia/x/host/elf"
)

func TestWrapCUBIN(t *testing.T) {
	nop := nvdisasmoracle.EncodeWord(0x0000000000007918, 0x000fc00000000000)
	exit := nvdisasmoracle.EncodeWord(0x000000000000794d, 0x000fea0003800000)
	var code []byte
	code = append(code, nop[:]...)
	code = append(code, exit[:]...)

	for _, bad := range []struct {
		name   string
		kernel string
		code   []byte
	}{
		{"empty kernel", "", code},
		{"blank kernel", "   ", code},
		{"nul in kernel", "bad\x00k", code},
		{"empty code", "k", nil},
		{"unaligned code", "k", code[:15]},
	} {
		t.Run(bad.name, func(t *testing.T) {
			if _, err := nvdisasmoracle.WrapCUBIN(nvdisasmoracle.EFlagsSM121a, bad.kernel, bad.code); err == nil {
				t.Fatalf("WrapCUBIN(%q, %d bytes) unexpectedly succeeded", bad.kernel, len(bad.code))
			}
		})
	}

	cubin, err := nvdisasmoracle.WrapCUBIN(nvdisasmoracle.EFlagsSM121a, "kern", code)
	if err != nil {
		t.Fatalf("WrapCUBIN: %v", err)
	}
	if cubin[elf.EI_OSABI] != nvdisasmoracle.OSABICUDA {
		t.Errorf("EI_OSABI = %#x, want %#x", cubin[elf.EI_OSABI], nvdisasmoracle.OSABICUDA)
	}
	if cubin[elf.EI_ABIVERSION] != nvdisasmoracle.ABIVersion1 {
		t.Errorf("EI_ABIVERSION = %d, want %d", cubin[elf.EI_ABIVERSION], nvdisasmoracle.ABIVersion1)
	}

	ef, err := host_elf.OpenCubin(bytes.NewReader(cubin))
	if err != nil {
		t.Fatalf("host_elf.OpenCubin: %v", err)
	}
	defer ef.Close()
	if ef.Machine != elf.EM_CUDA {
		t.Errorf("Machine = %v, want EM_CUDA", ef.Machine)
	}
	if gotFlags := binary.LittleEndian.Uint32(cubin[48:52]); gotFlags != nvdisasmoracle.EFlagsSM121a {
		t.Errorf("e_flags = %#x, want %#x", gotFlags, nvdisasmoracle.EFlagsSM121a)
	}
	sec := ef.Section(".text.kern")
	if sec == nil {
		t.Fatal("missing .text.kern section")
	}
	gotCode, err := sec.Data()
	if err != nil {
		t.Fatalf("read .text.kern: %v", err)
	}
	if !bytes.Equal(gotCode, code) {
		t.Errorf(".text.kern bytes mismatch: got %x, want %x", gotCode, code)
	}
	syms, err := ef.Symbols()
	if err != nil {
		t.Fatalf("Symbols: %v", err)
	}
	if len(syms) != 1 || syms[0].Name != "kern" || elf.ST_TYPE(syms[0].Info) != elf.STT_FUNC || syms[0].Size != uint64(len(code)) {
		t.Errorf("unexpected symbols: %+v", syms)
	}
}

func TestEFlags(t *testing.T) {
	want := []struct {
		target string
		flags  uint32
	}{
		{"sm_75", 0x4b00},
		{"sm_80", 0x5000},
		{"sm_86", 0x5600},
		{"sm_89", 0x5900},
		{"sm_90", 0x5a00},
		{"sm_90a", 0x5a08},
		{"sm_100", 0x6400},
		{"sm_100a", 0x6408},
		{"sm_103", 0x6700},
		{"sm_103a", 0x6708},
		{"sm_120", 0x7800},
		{"sm_120a", 0x7808},
		{"sm_121", 0x7900},
		{"sm_121a", nvdisasmoracle.EFlagsSM121a},
	}
	if len(nvdisasmoracle.EFlags) != len(want) {
		t.Fatalf("len(EFlags) = %d, want %d", len(nvdisasmoracle.EFlags), len(want))
	}

	nop := nvdisasmoracle.EncodeWord(0x0000000000007918, 0x000fc00000000000)
	for _, tc := range want {
		t.Run(tc.target, func(t *testing.T) {
			got, ok := nvdisasmoracle.EFlags[tc.target]
			if !ok || got != tc.flags {
				t.Fatalf("EFlags[%q] = (%#x, %v), want (%#x, true)", tc.target, got, ok, tc.flags)
			}
			for _, alias := range []string{
				tc.target,
				strings.ToUpper(tc.target),
				strings.Replace(tc.target, "_", "", 1),
				" " + strings.ToUpper(strings.Replace(tc.target, "_", "", 1)) + " ",
			} {
				if f, ok := nvdisasmoracle.EFlagsFor(alias); !ok || f != tc.flags {
					t.Errorf("EFlagsFor(%q) = (%#x, %v), want (%#x, true)", alias, f, ok, tc.flags)
				}
			}
			cubin, err := nvdisasmoracle.WrapCUBIN(got, "kern", nop[:])
			if err != nil {
				t.Fatalf("WrapCUBIN(%#x): %v", got, err)
			}
			if gotFlags := binary.LittleEndian.Uint32(cubin[48:52]); gotFlags != tc.flags {
				t.Errorf("cubin e_flags = %#x, want %#x", gotFlags, tc.flags)
			}
			ef, err := host_elf.OpenCubin(bytes.NewReader(cubin))
			if err != nil {
				t.Fatalf("OpenCubin(%s): %v", tc.target, err)
			}
			ef.Close()
		})
	}

	for _, bad := range []string{"", "sm_50", "sm_80a", "sm_99", "compute_90", "sm_121b"} {
		if f, ok := nvdisasmoracle.EFlagsFor(bad); ok {
			t.Errorf("EFlagsFor(%q) = (%#x, true), want false", bad, f)
		}
	}
}

func TestFromEnv(t *testing.T) {
	t.Setenv(nvdisasmoracle.EnvCommand, "")
	if o, ok := nvdisasmoracle.FromEnv(); ok || o != nil {
		t.Fatalf("FromEnv with empty env = (%v, %v), want (nil, false)", o, ok)
	}

	wantCache := filepath.Join(t.TempDir(), "cache")
	t.Setenv(nvdisasmoracle.EnvCommand, "limactl shell okcnvcc --")
	t.Setenv(nvdisasmoracle.EnvCacheDir, wantCache)
	o, ok := nvdisasmoracle.FromEnv()
	if !ok || o == nil {
		t.Fatal("FromEnv with limactl command returned false")
	}
	want := []string{"limactl", "shell", "okcnvcc", "--", "nvdisasm"}
	if len(o.Command) != len(want) {
		t.Fatalf("Command = %q, want %q", o.Command, want)
	}
	for i := range want {
		if o.Command[i] != want[i] {
			t.Errorf("Command[%d] = %q, want %q", i, o.Command[i], want[i])
		}
	}
	if o.CacheDir != wantCache {
		t.Errorf("CacheDir = %q, want %q", o.CacheDir, wantCache)
	}
}

func TestOracleWordsBatchAndCache(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("POSIX shell script fixture")
	}
	tmp := t.TempDir()
	countFile := filepath.Join(tmp, "runs.txt")
	fake := filepath.Join(tmp, "fake-nvdisasm.sh")
	script := `#!/bin/sh
echo x >> "` + countFile + `"
for last do :; done
python3 - "$last" "$@" <<'PY'
import json, struct, sys
path = sys.argv[1]
args = sys.argv[2:]
if "-b" in args:
    base = 0
    if "-base" in args:
        base = int(args[args.index("-base")+1], 0)
    data = open(path, "rb").read()
    insns = []
    for i in range(0, len(data), 16):
        lo, hi = struct.unpack("<QQ", data[i:i+16])
        if lo == 0xdead:
            sys.stderr.write(f"nvdisasm error : Unrecognized operation at address {hex(base+i)}\n")
            sys.exit(1)
        if lo == 0xbeef:
            insns.append({"opcode": ""})
        elif (lo & 0xfff) == 0x918:
            insns.append({"opcode": "NOP"})
        else:
            insns.append({"predicate": "@P0", "opcode": "EXIT", "operands": ""})
    json.dump([{}, [{"function-name": "Unknown", "sass-instructions": insns}]], sys.stdout)
else:
    sys.stdout.write("/*0000*/ NOP ;\n/*0010*/ EXIT ;\n")
PY
`
	if err := os.WriteFile(fake, []byte(script), 0o700); err != nil {
		t.Fatal(err)
	}

	cacheDir := filepath.Join(tmp, "cache")
	o := &nvdisasmoracle.Oracle{
		Command:  []string{"/bin/sh", fake},
		CacheDir: cacheDir,
	}

	words := [][16]byte{
		nvdisasmoracle.EncodeWord(0x0000000000007918, 0x000fc00000000000), // NOP -> OK
		nvdisasmoracle.EncodeWord(0xdead, 0),                              // stderr reject -> !OK
		nvdisasmoracle.EncodeWord(0xbeef, 0),                              // silent empty JSON -> !OK
		nvdisasmoracle.EncodeWord(0x000000000000094d, 0x000fea0003800000), // @P0 EXIT -> OK
	}
	res, err := o.Words(context.Background(), "SM121a", words)
	if err != nil {
		t.Fatalf("Words: %v", err)
	}
	if len(res) != 4 {
		t.Fatalf("len(res) = %d, want 4", len(res))
	}
	if !res[0].OK || res[0].Opcode != "NOP" {
		t.Errorf("res[0] = %+v, want OK NOP", res[0])
	}
	if res[1].OK {
		t.Errorf("res[1] = %+v, want rejected (!OK)", res[1])
	}
	if res[2].OK {
		t.Errorf("res[2] = %+v, want silent empty rejected (!OK)", res[2])
	}
	if !res[3].OK || res[3].Predicate != "@P0" || res[3].Opcode != "EXIT" {
		t.Errorf("res[3] = %+v, want OK @P0 EXIT", res[3])
	}

	runsAfterCold, err := os.ReadFile(countFile)
	if err != nil {
		t.Fatal(err)
	}
	coldCount := strings.Count(string(runsAfterCold), "x")
	if coldCount != 2 {
		t.Errorf("cold invocations = %d, want 2 (1 initial + 1 after isolating 0xdead)", coldCount)
	}

	// Second call must hit SHA-256 cache without invoking fake script again.
	res2, err := o.Words(context.Background(), "SM121a", words)
	if err != nil {
		t.Fatalf("Words (cached): %v", err)
	}
	if len(res2) != 4 || res2[3] != res[3] || res2[1].OK {
		t.Errorf("cached result mismatch: %+v", res2)
	}
	runsAfterWarm, err := os.ReadFile(countFile)
	if err != nil {
		t.Fatal(err)
	}
	if got := strings.Count(string(runsAfterWarm), "x"); got != coldCount {
		t.Errorf("warm cache invoked tool (%d vs %d)", got, coldCount)
	}

	// Also verify RunCUBIN and its SHA-256 cache.
	cubin, err := nvdisasmoracle.WrapCUBIN(nvdisasmoracle.EFlagsSM121a, "k", append(words[0][:], words[3][:]...))
	if err != nil {
		t.Fatal(err)
	}
	out1, err := o.RunCUBIN(context.Background(), cubin, "-c", "-hex")
	if err != nil {
		t.Fatalf("RunCUBIN: %v", err)
	}
	if !strings.Contains(string(out1), "EXIT") {
		t.Errorf("RunCUBIN stdout = %q, want EXIT", string(out1))
	}
	out2, err := o.RunCUBIN(context.Background(), cubin, "-c", "-hex")
	if err != nil {
		t.Fatalf("RunCUBIN (cached): %v", err)
	}
	if !bytes.Equal(out1, out2) {
		t.Error("RunCUBIN cached output differs")
	}
	runsAfterCUBIN, _ := os.ReadFile(countFile)
	if got := strings.Count(string(runsAfterCUBIN), "x"); got != coldCount+1 {
		t.Errorf("RunCUBIN warm cache invoked tool (%d vs %d)", got, coldCount+1)
	}
}

func TestOracleCacheIsolation(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("POSIX shell script fixture")
	}
	ctx := context.Background()
	tmp := t.TempDir()
	cacheDir := filepath.Join(tmp, "shared-cache")

	nop := nvdisasmoracle.EncodeWord(0x0000000000007918, 0x000fc00000000000)
	cubin, err := nvdisasmoracle.WrapCUBIN(nvdisasmoracle.EFlagsSM121a, "k", nop[:])
	if err != nil {
		t.Fatal(err)
	}

	echoBin, err := exec.LookPath("echo")
	if err != nil {
		t.Skipf("echo not found: %v", err)
	}
	falseBin, err := exec.LookPath("false")
	if err != nil {
		t.Skipf("false not found: %v", err)
	}

	t.Run("RunCUBIN_command_change_and_failing_tool", func(t *testing.T) {
		oEchoA := &nvdisasmoracle.Oracle{
			Command:  []string{echoBin, "tool-a"},
			CacheDir: cacheDir,
		}
		outA, err := oEchoA.RunCUBIN(ctx, cubin, "-c")
		if err != nil {
			t.Fatalf("RunCUBIN(echo tool-a): %v", err)
		}
		if !strings.HasPrefix(string(outA), "tool-a ") {
			t.Fatalf("unexpected echo output: %q", string(outA))
		}

		// A failing command sharing the exact same CacheDir, cubin, and flags
		// must miss cache and fail instead of inheriting tool-a's output.
		oFalse := &nvdisasmoracle.Oracle{
			Command:  []string{falseBin},
			CacheDir: cacheDir,
		}
		if got, err := oFalse.RunCUBIN(ctx, cubin, "-c"); err == nil {
			t.Fatalf("failing second command inherited cached output: %q", string(got))
		}

		// A different argument on the same executable must also miss cache.
		oEchoB := &nvdisasmoracle.Oracle{
			Command:  []string{echoBin, "tool-b"},
			CacheDir: cacheDir,
		}
		outB, err := oEchoB.RunCUBIN(ctx, cubin, "-c")
		if err != nil {
			t.Fatalf("RunCUBIN(echo tool-b): %v", err)
		}
		if !strings.HasPrefix(string(outB), "tool-b ") {
			t.Fatalf("RunCUBIN(echo tool-b) = %q, want prefix tool-b", string(outB))
		}
	})

	writeFake := func(path, opcode, textOut string) {
		t.Helper()
		script := `#!/bin/sh
for a in "$@"; do
  if [ "$a" = "-b" ]; then
    printf '[{},[{"function-name":"Unknown","sass-instructions":[{"opcode":"%s"}]}]]\n' "` + opcode + `"
    exit 0
  fi
done
printf '%s\n' "` + textOut + `"
`
		if err := os.WriteFile(path, []byte(script), 0o700); err != nil {
			t.Fatal(err)
		}
	}

	t.Run("Words_and_RunCUBIN_inplace_executable_replacement", func(t *testing.T) {
		tool := filepath.Join(tmp, "replaceable-tool.sh")
		writeFake(tool, "NOP", "version-1")

		o := &nvdisasmoracle.Oracle{
			Command:  []string{tool},
			CacheDir: cacheDir,
		}
		id1, err := o.ToolIdentity(ctx)
		if err != nil {
			t.Fatalf("ToolIdentity v1: %v", err)
		}
		if !strings.Contains(id1, "sha256=") {
			t.Fatalf("ToolIdentity v1 = %q, want sha256=", id1)
		}

		w1, err := o.Words(ctx, "SM121a", [][16]byte{nop})
		if err != nil || len(w1) != 1 || w1[0].Opcode != "NOP" {
			t.Fatalf("Words v1 = (%+v, %v), want NOP", w1, err)
		}
		c1, err := o.RunCUBIN(ctx, cubin, "-c")
		if err != nil || strings.TrimSpace(string(c1)) != "version-1" {
			t.Fatalf("RunCUBIN v1 = (%q, %v), want version-1", string(c1), err)
		}

		// Overwrite the exact same executable path in-place with a different
		// implementation and verify both the same Oracle and a fresh Oracle
		// miss the stale cache entries.
		writeFake(tool, "EXIT", "version-2")
		id2, err := o.ToolIdentity(ctx)
		if err != nil {
			t.Fatalf("ToolIdentity v2: %v", err)
		}
		if id2 == id1 {
			t.Fatalf("ToolIdentity did not change after in-place executable replacement: %q", id2)
		}

		w2, err := o.Words(ctx, "SM121a", [][16]byte{nop})
		if err != nil || len(w2) != 1 || w2[0].Opcode != "EXIT" {
			t.Fatalf("Words v2 (same Oracle) = (%+v, %v), want EXIT", w2, err)
		}
		c2, err := o.RunCUBIN(ctx, cubin, "-c")
		if err != nil || strings.TrimSpace(string(c2)) != "version-2" {
			t.Fatalf("RunCUBIN v2 (same Oracle) = (%q, %v), want version-2", string(c2), err)
		}

		oFresh := &nvdisasmoracle.Oracle{
			Command:  []string{tool},
			CacheDir: cacheDir,
		}
		w3, err := oFresh.Words(ctx, "SM121a", [][16]byte{nop})
		if err != nil || len(w3) != 1 || w3[0].Opcode != "EXIT" {
			t.Fatalf("Words v2 (fresh Oracle) = (%+v, %v), want EXIT", w3, err)
		}
	})

	t.Run("Words_command_change_and_ToolID_pin", func(t *testing.T) {
		toolA := filepath.Join(tmp, "tool-a.sh")
		toolB := filepath.Join(tmp, "tool-b.sh")
		writeFake(toolA, "NOP", "a")
		writeFake(toolB, "EXIT", "b")

		oA := &nvdisasmoracle.Oracle{Command: []string{"/bin/sh", toolA}, CacheDir: cacheDir}
		oB := &nvdisasmoracle.Oracle{Command: []string{"/bin/sh", toolB}, CacheDir: cacheDir}
		oFail := &nvdisasmoracle.Oracle{Command: []string{falseBin}, CacheDir: cacheDir}

		if got, err := oA.Words(ctx, "SM121a", [][16]byte{nop}); err != nil || got[0].Opcode != "NOP" {
			t.Fatalf("Words(toolA) = (%+v, %v), want NOP", got, err)
		}
		if got, err := oB.Words(ctx, "SM121a", [][16]byte{nop}); err != nil || got[0].Opcode != "EXIT" {
			t.Fatalf("Words(toolB) = (%+v, %v), want EXIT", got, err)
		}
		if got, err := oFail.Words(ctx, "SM121a", [][16]byte{nop}); err == nil {
			t.Fatalf("Words(/usr/bin/false) inherited cached output: %+v", got)
		}

		// Two Oracles with identical Command and CacheDir but distinct ToolID
		// pins must not share cache entries.
		countPath := filepath.Join(tmp, "pin-count.txt")
		counterTool := filepath.Join(tmp, "pin-tool.sh")
		counterScript := `#!/bin/sh
echo x >> "` + countPath + `"
printf 'ok\n'
`
		if err := os.WriteFile(counterTool, []byte(counterScript), 0o700); err != nil {
			t.Fatal(err)
		}
		oPin1 := &nvdisasmoracle.Oracle{Command: []string{counterTool}, CacheDir: cacheDir, ToolID: "cuda-13.4"}
		oPin2 := &nvdisasmoracle.Oracle{Command: []string{counterTool}, CacheDir: cacheDir, ToolID: "cuda-13.5"}
		if _, err := oPin1.RunCUBIN(ctx, cubin, "-c"); err != nil {
			t.Fatal(err)
		}
		if _, err := oPin2.RunCUBIN(ctx, cubin, "-c"); err != nil {
			t.Fatal(err)
		}
		data, err := os.ReadFile(countPath)
		if err != nil {
			t.Fatal(err)
		}
		if got := strings.Count(string(data), "x"); got != 2 {
			t.Fatalf("distinct ToolID pins shared cache: invocations = %d, want 2", got)
		}
	})
}

func TestWrapCUBINLiveNvdisasmModes(t *testing.T) {
	o, ok := nvdisasmoracle.FromEnv()
	if !ok {
		t.Skipf("set %s to verify WrapCUBIN against a live nvdisasm", nvdisasmoracle.EnvCommand)
	}
	if id, err := o.ToolIdentity(context.Background()); err != nil {
		t.Fatalf("ToolIdentity: %v", err)
	} else {
		t.Logf("nvdisasm oracle identity: %s", id)
	}
	// S2R R0, SR_TID.X; EXIT
	s2r := nvdisasmoracle.EncodeWord(0x0000000000007919, 0x000e220000002100)
	exit := nvdisasmoracle.EncodeWord(0x000000000000794d, 0x000fea0003800000)
	var code []byte
	code = append(code, s2r[:]...)
	code = append(code, exit[:]...)

	cubin, err := nvdisasmoracle.WrapCUBIN(nvdisasmoracle.EFlagsSM121a, "wrapcheck", code)
	if err != nil {
		t.Fatal(err)
	}
	ctx := context.Background()
	for _, tc := range []struct {
		name  string
		flags []string
		want  string
	}{
		{"text-hex", []string{"--print-code", "--print-instruction-encoding"}, "SR_TID.X"},
		{"json", []string{"--emit-json"}, `"function-name":"wrapcheck"`},
		{"lrm-count", []string{"--print-life-ranges", "--life-range-mode", "count", "--print-code"}, "SR_TID.X"},
		{"bbcfg", []string{"--output-control-flow-graph-with-basic-blocks", "--print-instr-offsets-cfg"}, "cluster_wrapcheck"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			out, err := o.RunCUBIN(ctx, cubin, tc.flags...)
			if err != nil {
				t.Fatalf("RunCUBIN(%v): %v", tc.flags, err)
			}
			if !strings.Contains(string(out), tc.want) {
				t.Errorf("RunCUBIN(%v) missing %q in:\n%s", tc.flags, tc.want, out)
			}
		})
	}
}
