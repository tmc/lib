package inspectcmd

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"

	"github.com/google/pprof/profile"
	elfinspect "github.com/tmc/lib/nvidia/x/host/elf"
	"github.com/tmc/lib/nvidia/x/isa/sass"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
)

func TestContractCommand(t *testing.T) {
	thirdParty := "../../../testdata/thirdparty"
	tritonVec := filepath.Join(thirdParty, "triton_add_vec4.cubin.hex")
	cuteVec := filepath.Join(thirdParty, "cutedsl_add_vec4.cubin.hex")
	boundedMutant := "../../../../isa/sass/testdata/waits/bounded.mutant.sm_121a.cubin.hex"
	boundedMutantSASS := "../../../../isa/sass/testdata/waits/bounded.mutant.sm_121a.sass"

	t.Run("triton_complete", func(t *testing.T) {
		var stdout, stderr bytes.Buffer
		code := run([]string{"contract", "-require", "all", tritonVec}, &stdout, &stderr)
		if code != exitOK {
			t.Fatalf("code = %d, want %d; stderr: %s", code, exitOK, stderr.String())
		}
		var rep ContractReport
		if err := json.Unmarshal(stdout.Bytes(), &rep); err != nil {
			t.Fatalf("unmarshal: %v\n%s", err, stdout.String())
		}
		if !rep.Complete || !rep.EncodingsVerified || rep.Target != "sm_121a" || len(rep.Kernels) != 1 {
			t.Fatalf("unexpected report: %+v", rep)
		}
		kc := rep.Kernels[0]
		if kc.Kernel != "add_kernel" || !kc.Complete || len(kc.Params) != 3 {
			t.Fatalf("unexpected kernel contract: %+v", kc)
		}
		for i, wantAccess := range []string{"r", "r", "w"} {
			if kc.Params[i].Access != wantAccess || kc.Params[i].RequiredAlign != 16 {
				t.Errorf("param[%d] = %+v, want access=%s align=16", i, kc.Params[i], wantAccess)
			}
		}
	})

	t.Run("cutedsl_complete", func(t *testing.T) {
		if _, err := os.Stat(cuteVec); err != nil {
			t.Skip("CuTeDSL compiled cubin fixture held back pending EULA review; run gen.sh locally")
		}
		var stdout, stderr bytes.Buffer
		code := run([]string{"contract", "-require", "target,resources,alignment,access,async,waits", cuteVec}, &stdout, &stderr)
		if code != exitOK {
			t.Fatalf("code = %d, want %d; stderr: %s", code, exitOK, stderr.String())
		}
		var rep ContractReport
		if err := json.Unmarshal(stdout.Bytes(), &rep); err != nil {
			t.Fatalf("unmarshal: %v", err)
		}
		if !rep.Complete || !rep.EncodingsVerified || len(rep.Kernels) != 1 {
			t.Fatalf("unexpected report: %+v", rep)
		}
		for i, wantAccess := range []string{"r", "r", "w"} {
			if rep.Kernels[0].Params[i].Access != wantAccess || rep.Kernels[0].Params[i].RequiredAlign != 16 {
				t.Errorf("param[%d] = %+v, want access=%s align=16", i, rep.Kernels[0].Params[i], wantAccess)
			}
		}
	})

	t.Run("unbounded_wait_fails_require", func(t *testing.T) {
		var stdout, stderr bytes.Buffer
		code := run([]string{"contract", "-symbol", "bounded", "-require", "waits", "-sass", boundedMutantSASS, boundedMutant}, &stdout, &stderr)
		if code != exitRequired {
			t.Fatalf("code = %d, want %d; stderr: %s", code, exitRequired, stderr.String())
		}
		var rep ContractReport
		if err := json.Unmarshal(stdout.Bytes(), &rep); err != nil {
			t.Fatalf("unmarshal: %v", err)
		}
		if rep.Complete || rep.Kernels[0].Clauses["waits"] == "" {
			t.Fatalf("expected incomplete waits clause, got %+v", rep.Kernels[0])
		}
		if !strings.Contains(stderr.String(), "required clause unavailable") {
			t.Errorf("stderr = %q, want required clause unavailable", stderr.String())
		}
	})

	t.Run("tampered_encoding_refused", func(t *testing.T) {
		tmp := t.TempDir()
		raw, err := readCubinBounded(tritonVec, 1<<20)
		if err != nil {
			t.Fatal(err)
		}
		sassText, err := os.ReadFile(filepath.Join(thirdParty, "triton_add_vec4.sass"))
		if err != nil {
			t.Fatal(err)
		}
		dis, err := sass.ParseString(string(sassText))
		if err != nil {
			t.Fatal(err)
		}
		enc := dis.Functions[0].Instructions[0].Encoding.Bytes()
		idx := bytes.Index(raw, enc[:])
		if idx < 0 {
			t.Fatal("encoding bytes not found in cubin")
		}
		raw[idx] ^= 0x01
		mutPath := filepath.Join(tmp, "tampered.cubin")
		if err := os.WriteFile(mutPath, raw, 0o600); err != nil {
			t.Fatal(err)
		}
		var stdout, stderr bytes.Buffer
		code := run([]string{"contract", "-sass", filepath.Join(thirdParty, "triton_add_vec4.sass"), mutPath}, &stdout, &stderr)
		if code != exitRefused || stdout.Len() != 0 || !strings.Contains(stderr.String(), "disagrees with .text.") {
			t.Fatalf("code=%d stdout=%q stderr=%q, want refused encoding mismatch", code, stdout.String(), stderr.String())
		}

		// Omitting an instruction line (such as LDG.E.128 at 0x0120) from .sass
		// must also be refused because .text.add_kernel is not covered.
		var stripped []string
		skipHex := false
		for _, line := range strings.Split(string(sassText), "\n") {
			if strings.Contains(line, "/*0120*/") {
				skipHex = true
				continue
			}
			if skipHex {
				skipHex = false
				continue
			}
			stripped = append(stripped, line)
		}
		strippedPath := filepath.Join(tmp, "stripped.sass")
		if err := os.WriteFile(strippedPath, []byte(strings.Join(stripped, "\n")), 0o600); err != nil {
			t.Fatal(err)
		}
		stdout.Reset()
		stderr.Reset()
		code = run([]string{"contract", "-sass", strippedPath, tritonVec}, &stdout, &stderr)
		if code != exitRefused || stdout.Len() != 0 || !strings.Contains(stderr.String(), "lists 39 instructions, .text.add_kernel has 40") {
			t.Fatalf("stripped .sass: code=%d stdout=%q stderr=%q, want refused instruction count", code, stdout.String(), stderr.String())
		}
	})

	t.Run("fatbin_and_help", func(t *testing.T) {
		for _, args := range [][]string{
			{"-h"},
			{"help"},
			{"report", "-h"},
			{"contract", "-h"},
		} {
			var stdout, stderr bytes.Buffer
			if code := run(args, &stdout, &stderr); code != exitOK {
				t.Errorf("help args %v: code=%d, want %d (stderr=%s)", args, code, exitOK, stderr.String())
			}
		}

		tmp := t.TempDir()
		raw121, err := readCubinBounded(tritonVec, 1<<20)
		if err != nil {
			t.Fatal(err)
		}
		raw90, err := readCubinBounded("../../../../isa/sass/testdata/effects-sm90.cubin.hex", 1<<20)
		if err != nil {
			t.Fatal(err)
		}
		fb121, err := elfinspect.WrapCubinFatbin(raw121, true)
		if err != nil {
			t.Fatal(err)
		}
		fb90, err := elfinspect.WrapCubinFatbin(raw90, true)
		if err != nil {
			t.Fatal(err)
		}
		multiFB := filepath.Join(tmp, "multi.fatbin")
		if err := os.WriteFile(multiFB, append(append([]byte{}, fb90...), fb121...), 0o600); err != nil {
			t.Fatal(err)
		}
		var stdout, stderr bytes.Buffer
		if code := run([]string{"contract", multiFB}, &stdout, &stderr); code != exitRefused || !strings.Contains(stderr.String(), "select one with -arch") {
			t.Fatalf("multi fatbin without -arch: code=%d stderr=%s", code, stderr.String())
		}
		stdout.Reset()
		stderr.Reset()
		if code := run([]string{"contract", "-arch", "sm_121a", "-require", "all", "-sass", filepath.Join(thirdParty, "triton_add_vec4.sass"), multiFB}, &stdout, &stderr); code != exitOK {
			t.Fatalf("multi fatbin -arch sm_121a: code=%d stderr=%s", code, stderr.String())
		}
	})

	t.Run("standalone_nvdisasm_fallback", func(t *testing.T) {
		if runtime.GOOS == "windows" {
			t.Skip("POSIX shell fixture")
		}
		tmp := t.TempDir()
		raw, err := readCubinBounded(tritonVec, 1<<20)
		if err != nil {
			t.Fatal(err)
		}
		standalonePath := filepath.Join(tmp, "standalone.cubin")
		if err := os.WriteFile(standalonePath, raw, 0o600); err != nil {
			t.Fatal(err)
		}
		sassText, err := os.ReadFile(filepath.Join(thirdParty, "triton_add_vec4.sass"))
		if err != nil {
			t.Fatal(err)
		}
		sassFixture := filepath.Join(tmp, "fixture.sass")
		if err := os.WriteFile(sassFixture, sassText, 0o600); err != nil {
			t.Fatal(err)
		}
		fakeBin := filepath.Join(tmp, "bin")
		if err := os.MkdirAll(fakeBin, 0o755); err != nil {
			t.Fatal(err)
		}
		script := "#!/bin/sh\ncase \"$1\" in --version|--help|-V|-h) exit 1;; esac\n" +
			"hex=0\nfor a in \"$@\"; do case \"$a\" in --print-instruction-encoding|-hex) hex=1;; esac; done\n" +
			"if [ \"$hex\" = 1 ]; then cat '" + sassFixture + "'; else sed -E 's#/\\* 0x[0-9a-fA-F]+ \\*/##g' '" + sassFixture + "'; fi\n"
		if err := os.WriteFile(filepath.Join(fakeBin, "nvdisasm"), []byte(script), 0o755); err != nil {
			t.Fatal(err)
		}
		t.Setenv("PATH", fakeBin+string(os.PathListSeparator)+os.Getenv("PATH"))

		var stdout, stderr bytes.Buffer
		code := run([]string{"contract", "-require", "all", standalonePath}, &stdout, &stderr)
		if code != exitOK {
			t.Fatalf("code = %d, want %d; stderr: %s", code, exitOK, stderr.String())
		}
		var rep ContractReport
		if err := json.Unmarshal(stdout.Bytes(), &rep); err != nil {
			t.Fatalf("unmarshal: %v", err)
		}
		if !rep.Complete || !rep.EncodingsVerified {
			t.Fatalf("standalone contract report: complete=%v encodings_verified=%v, want true/true", rep.Complete, rep.EncodingsVerified)
		}
	})

	t.Run("refusals", func(t *testing.T) {
		for _, args := range [][]string{
			{"contract"},
			{"contract", "-require", "bogus", tritonVec},
			{"contract", "-symbol", "missing_kernel", tritonVec},
			{"contract", "-max-bytes", "64", tritonVec},
			{"contract", "-max-bytes", "-1", tritonVec},
			{"contract", "-active-only", tritonVec},
		} {
			var stdout, stderr bytes.Buffer
			if code := run(args, &stdout, &stderr); code != exitRefused {
				t.Errorf("args %v: code=%d, want %d", args, code, exitRefused)
			}
		}
	})
}

func TestContractReachability(t *testing.T) {
	asyncHex := "../../../../isa/sass/testdata/asyncbuf.sm121a.cubin.hex"
	raw, err := readCubinBounded(asyncHex, 1<<20)
	if err != nil {
		t.Fatal(err)
	}
	sum := sha256.Sum256(raw)
	sha := hex.EncodeToString(sum[:])

	dir := t.TempDir()
	writeCapture := func(name, kernel string) string {
		p := &profile.Profile{
			SampleType: []*profile.ValueType{{Type: "kernel_time", Unit: "nanoseconds"}},
			Sample: []*profile.Sample{{
				Value: []int64{1},
				Label: map[string][]string{
					"subtype":       {"kernel"},
					"name":          {kernel},
					"module_sha256": {sha},
					"block":         {"128,1,1"},
					"smem":          {"4096"},
				},
			}},
		}
		var buf bytes.Buffer
		if err := cudaprof.Write(&buf, &cudaprof.Capture{
			Profile:         p,
			CodeUnavailable: map[string]string{"source": "unavailable", "ptx": "unavailable", "cubin": "unavailable", "sass": "unavailable"},
			Files:           map[string][]byte{"fixture.txt": []byte("fixture")},
		}); err != nil {
			t.Fatal(err)
		}
		out := filepath.Join(dir, name)
		if err := os.WriteFile(out, buf.Bytes(), 0o600); err != nil {
			t.Fatal(err)
		}
		return out
	}

	cleanProf := writeCapture("clean.pprof", "double_buffer")
	brokenProf := writeCapture("broken.pprof", "double_buffer_same")

	// 1. Without -active-only: annotates all kernels, still fails -require async due to linked-only incomplete kernels.
	var stdout, stderr bytes.Buffer
	code := run([]string{"contract", "-active-from", cleanProf, "-require", "async", asyncHex}, &stdout, &stderr)
	if code != exitRequired {
		t.Fatalf("without -active-only: code=%d, want %d; stderr=%s", code, exitRequired, stderr.String())
	}
	var fullRep ContractReport
	if err := json.Unmarshal(stdout.Bytes(), &fullRep); err != nil {
		t.Fatal(err)
	}
	if fullRep.ReachSummary == nil || fullRep.ReachSummary.ActiveKernels != 1 || fullRep.ReachSummary.LinkedOnlyKernels == 0 {
		t.Fatalf("unexpected reach summary: %+v", fullRep.ReachSummary)
	}

	// 2. With -active-only: passes -require async when only linked-only kernels are incomplete,
	// and propagates launch block + dyn_smem_min/max.
	stdout.Reset()
	stderr.Reset()
	code = run([]string{"contract", "-active-from", cleanProf, "-active-only", "-require", "async", asyncHex}, &stdout, &stderr)
	if code != exitOK {
		t.Fatalf("with -active-only on clean active kernel: code=%d, want %d; stderr=%s", code, exitOK, stderr.String())
	}
	var activeRep ContractReport
	if err := json.Unmarshal(stdout.Bytes(), &activeRep); err != nil {
		t.Fatal(err)
	}
	if !activeRep.Complete || len(activeRep.Kernels) != 1 {
		t.Fatalf("activeRep complete=%v kernels=%d, want true / 1", activeRep.Complete, len(activeRep.Kernels))
	}
	kc := activeRep.Kernels[0]
	if kc.Reachability == nil || kc.Reachability.Status != "active" || kc.Launch == nil || kc.Launch.Block == nil || *kc.Launch.Block != [3]int{128, 1, 1} || kc.Launch.DynSmemMin == nil || *kc.Launch.DynSmemMin != 4096 {
		t.Fatalf("unexpected active kernel contract: %+v launch=%+v", kc, kc.Launch)
	}

	// 3. With -active-only on an incomplete active kernel: fails -require async.
	stdout.Reset()
	stderr.Reset()
	code = run([]string{"contract", "-active-from", brokenProf, "-active-only", "-require", "async", asyncHex}, &stdout, &stderr)
	if code != exitRequired {
		t.Fatalf("with -active-only on incomplete active kernel: code=%d, want %d; stderr=%s", code, exitRequired, stderr.String())
	}
}
