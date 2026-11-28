package egcompilecmd

import (
	"bytes"
	"encoding/hex"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/fabric/ncclx"
	cudaelf "github.com/tmc/lib/nvidia/x/host/elf"
	"github.com/tmc/lib/nvidia/x/host/receipt"
	"github.com/tmc/lib/nvidia/x/ir/egraph"
	"github.com/tmc/lib/nvidia/x/ir/lower"
	"github.com/tmc/lib/nvidia/x/isa/tileir"
)

func TestCompileBinaryPack(t *testing.T) {
	hexData, err := os.ReadFile("../../../../isa/sass/testdata/roundtrip/sm121a-roundtrip.cubin.hex")
	if err != nil {
		t.Fatal(err)
	}
	image, err := hex.DecodeString(strings.TrimSpace(string(hexData)))
	if err != nil {
		t.Fatal(err)
	}
	dir := t.TempDir()
	fixture := filepath.Join(dir, "fixture")
	if err := os.WriteFile(fixture, image, 0600); err != nil {
		t.Fatal(err)
	}
	t.Setenv("AOT_FIXTURE_IMAGE", fixture)
	tools := make(map[string]string)
	for _, tool := range []string{"nvcc", "tileiras"} {
		path := filepath.Join(dir, tool)
		expect := "-arch=sm_121a"
		if tool == "tileiras" {
			expect = "--gpu-name=sm_121"
		}
		body := "#!/bin/sh\n" + `
if [ "$1" = --version ]; then
    echo 'Fixture CUDA tools release 13.5'
    exit 0
fi
case " $* " in *" ` + expect + ` "*) ;; *) exit 2;; esac
while [ "$1" != -o ]; do shift; done
if [ "${0##*/}" = tileiras ]; then
    case "$3" in *.tilebc) ;; *) exit 3;; esac
fi
/bin/cp "$AOT_FIXTURE_IMAGE" "$2"
`
		if err := os.WriteFile(path, []byte(body), 0700); err != nil {
			t.Fatal(err)
		}
		tools[tool] = path
	}
	launch := sourceLaunch{Entry: "addk", Grid: &[3]int{1, 1, 1}, Block: &[3]int{128, 1, 1},
		Args: []sourceArg{{"a", "f32*"}, {"b", "f32*"}, {"c", "f32*"}, {"n", "i32"}}}
	if _, _, _, err := compiledAOTArtifact(image, "sm_103a", artifactRecord{Kind: "cuda"}, launch); err == nil {
		t.Fatal("accepted wrong CUDA target")
	}
	missingEntry := launch
	missingEntry.Entry = "missing"
	if _, _, _, err := compiledAOTArtifact(image, "sm_121a", artifactRecord{Kind: "cuda"}, missingEntry); err == nil {
		t.Fatal("accepted absent entry")
	}
	for _, dual := range []bool{false, true} {
		src := []artifactRecord{{Path: "cuda/v.cu", Kind: "cuda", Variant: "v"}}
		files := map[string][]byte{"plan.json": []byte("unchanged"), "cuda/v.cu": []byte("cuda fixture")}
		if dual {
			src = append(src, artifactRecord{Path: "tileir/v.tileir", Kind: "tileir", Variant: "v"})
			m := &tileir.Module{Functions: []*tileir.Function{{Name: "addk", Entry: true,
				Operations: []*tileir.Operation{{OpCode: "cuda_tile.return"}}}}}
			files["tileir/v.tileir"] = []byte(m.String())
		}
		for i := range src {
			payload := files[src[i].Path]
			src[i].SHA256, src[i].Bytes = sha256Hex(payload), len(payload)
		}
		r := aotSourceReceipt{Format: "kernelreceipt/aot-source/v1", PlanSHA256: sha256Hex(files["plan.json"]), Target: "sm_121a", Variant: "v", Sources: src, Launch: launch, CUDALaunch: &launch}
		raw, err := json.Marshal(r)
		if err != nil {
			t.Fatal(err)
		}
		const path = "receipts/v.kernelreceipt.json"
		files[path] = raw
		plan := &aotPlan{Variants: []variantPlan{{Name: "v", ReceiptPath: path}}, Artifacts: src}
		if err := compileBinaryPack(files, plan, compileOptions{nvcc: tools["nvcc"], tileiras: tools["tileiras"]}); err != nil {
			t.Fatal(err)
		}
		for _, a := range src {
			stem, tool := "v", "nvcc"
			if dual {
				stem += "." + a.Kind
			}
			if a.Kind == "tileir" {
				tool = "tileiras"
			}
			if !bytes.Equal(files["cubin/"+stem+".cubin"], image) {
				t.Fatalf("wrong image for %s", stem)
			}
			r, err := receipt.Parse(files["receipts/"+stem+".runtime.kernelreceipt.json"])
			if err != nil {
				t.Fatal(err)
			}
			toolBytes, err := os.ReadFile(tools[tool])
			if err != nil {
				t.Fatal(err)
			}
			if err := r.Validate(); err != nil {
				t.Fatal(err)
			}
			if r.Verdict != receipt.Fail || r.Baseline.SHA256 != receipt.DigestBytes(image) ||
				r.Candidate.SHA256 != r.Baseline.SHA256 || r.Checks[0].DefinitionDigest != receipt.DigestBytes(raw) ||
				r.Checks[0].ToolSHA256 != receipt.DigestBytes(toolBytes) || r.Checks[0].Tool != tool ||
				r.Extensions.NVIDIA.SMTarget != "sm_121a" || r.Extensions.NVIDIA.ToolkitVersion != "Fixture CUDA tools release 13.5" {
				t.Fatalf("wrong runtime receipt for %s: %+v", stem, r)
			}
		}
		if string(files["plan.json"]) != "unchanged" || !bytes.Equal(files[path], raw) {
			t.Fatal("binary pack changed source identity")
		}
	}
}

func TestCompileMissingCompilerLeavesOutput(t *testing.T) {
	dir := t.TempDir()
	factsPath := filepath.Join(dir, "facts.json")
	writeFacts(t, factsPath, pl20Facts())
	deployPath := filepath.Join(dir, "deploy.yaml")
	if err := os.WriteFile(deployPath, []byte(pl20DeployYAML), 0600); err != nil {
		t.Fatal(err)
	}
	out := filepath.Join(dir, "out")
	if err := os.Mkdir(out, 0700); err != nil {
		t.Fatal(err)
	}
	marker := filepath.Join(out, "keep")
	if err := os.WriteFile(marker, []byte("unchanged"), 0600); err != nil {
		t.Fatal(err)
	}
	var stdout, stderr bytes.Buffer
	args := []string{"-facts", factsPath, "-deploy", deployPath, "-emit", "cuda", "-o", out,
		"-compile", "-nvcc", filepath.Join(dir, "absent")}
	if code := run(args, &stdout, &stderr); code == 0 || !strings.Contains(stderr.String(), "find nvcc") {
		t.Fatalf("missing compiler exited %d: %s", code, &stderr)
	}
	files, err := readTree(out)
	if err != nil || len(files) != 1 || string(files["keep"]) != "unchanged" {
		t.Fatalf("compiler failure changed destination: %v, %v", files, err)
	}
}

func TestCompileLaunchFromTileELF(t *testing.T) {
	source := sourceLaunch{Entry: "example", Buckets: []bucketLaunch{{Rows: 4, Grid: [3]int{4, 1, 1}}},
		Args: []sourceArg{{"%out", "!cuda_tile.tile<!cuda_tile.ptr<f32>>"}}}
	meta := cudaelf.Kernel{ReqNTID: [3]int{128, 1, 1}, Params: []cudaelf.Param{{Size: 8}}}
	launch, err := compiledAOTLaunch(source, meta)
	if err != nil || launch.Block != [3]uint32{128, 1, 1} || launch.Grid.Dims != [3]uint32{4, 1, 1} ||
		len(launch.Args) != 1 || launch.Args[0] != (receipt.ArgSpec{Name: "out", Kind: receipt.ArgGlobalPtr, DType: "f32", SizeBytes: 8}) {
		t.Fatalf("unexpected Tile IR launch: %+v, %v", launch, err)
	}
	meta.ReqNTID = [3]int{}
	if _, err := compiledAOTLaunch(source, meta); err == nil {
		t.Fatal("invented a Tile IR block")
	}
}

func TestCompileDefaultNeedsNoCompiler(t *testing.T) {
	dir := t.TempDir()
	t.Setenv("PATH", dir)
	called := filepath.Join(dir, "compiler-called")
	t.Setenv("AOT_COMPILER_CALLED", called)
	for _, name := range []string{"nvcc", "tileiras"} {
		if err := os.WriteFile(filepath.Join(dir, name), []byte("#!/bin/sh\n: > \"$AOT_COMPILER_CALLED\"\nexit 1\n"), 0700); err != nil {
			t.Fatal(err)
		}
	}
	facts, deploy, out := filepath.Join(dir, "facts.json"), filepath.Join(dir, "deploy.yaml"), filepath.Join(dir, "pack")
	writeFacts(t, facts, pl20Facts())
	if err := os.WriteFile(deploy, []byte(pl20DeployYAML), 0600); err != nil {
		t.Fatal(err)
	}
	args := []string{"-facts", facts, "-deploy", deploy, "-o", out}
	var stderr bytes.Buffer
	if code := run(args, &bytes.Buffer{}, &stderr); code != 0 {
		t.Fatalf("source-only compile exited %d: %s", code, &stderr)
	}
	if _, err := os.Stat(called); !os.IsNotExist(err) {
		t.Fatalf("source-only compile invoked an external compiler: %v", err)
	}
	if _, err := os.Stat(filepath.Join(out, "cubin")); !os.IsNotExist(err) {
		t.Fatalf("source-only compile wrote compiled artifacts: %v", err)
	}
}

func TestCompileTileIRUsesCollectiveBytecodeVersion(t *testing.T) {
	comm := egraph.CommAttr{
		Group:    egraph.RankGroup{Comm: "tp", Gen: 1, Axis: "tp", WorldSize: 4, Rank: 0},
		Topology: ncclx.TopologyNVSwitchMulticast, EffectToken: 1, Reduction: "sum",
		DType: "f32", Count: 16 * 64, Target: "sm_103a", HasMultimem: true, HasGIN: true,
	}
	k, err := lower.LowerMultimemAllReduce("tp_m16_multimem_allreduce", 16, 64, 16, 64, lower.F32, comm, false, false)
	if err != nil {
		t.Fatal(err)
	}
	dir := t.TempDir()
	bin := filepath.Join(dir, "tileiras")
	body := []byte(`#!/bin/sh
if [ "$1" = --version ]; then echo 'fixture 13.5'; exit 0; fi
test "$1" = "--gpu-name=sm_103" || exit 3
while [ "$1" != -o ]; do shift; done
/bin/cp "$3" "$2"
`)
	if err := os.WriteFile(bin, body, 0700); err != nil {
		t.Fatal(err)
	}
	tool, err := resolveAOTCompiler("tileiras", bin)
	if err != nil {
		t.Fatal(err)
	}
	data, err := tool.compile(dir, "sm_103a", "multimem.tileir", []byte(k.Module.String()), k.Descriptor.TileIRVersion)
	if err != nil {
		t.Fatal(err)
	}
	m, err := tileir.DecodeBytecodeBytes(data)
	if err != nil {
		t.Fatal(err)
	}
	if m.Version != lower.TileIRMultimemVersion {
		t.Fatalf("compiler received %v, want %v", m.Version, lower.TileIRMultimemVersion)
	}
}
