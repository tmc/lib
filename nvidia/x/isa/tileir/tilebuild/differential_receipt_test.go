package tilebuild_test

import (
	"bytes"
	"debug/elf"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"maps"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/internal/replayartifact"
	cudaelf "github.com/tmc/lib/nvidia/x/host/elf"
	"github.com/tmc/lib/nvidia/x/isa/tileir"
	"github.com/tmc/lib/nvidia/x/obs/sanpatch"
)

type generatedNativeControl struct {
	Output      string             `json:"output"`
	Guard       sanpatch.Range     `json:"allocated_guard"`
	Accesses    uint64             `json:"accesses"`
	ArmedRanges uint32             `json:"armed_ranges"`
	Violations  uint64             `json:"violations"`
	First       sanpatch.Violation `json:"first_violation"`
	Unchanged   bool               `json:"guard_unchanged"`
}

type generatedNativeReceipt struct {
	DeviceUUID     string                        `json:"device_uuid,omitempty"`
	ArtifactDir    string                        `json:"artifact_dir,omitempty"`
	Artifacts      map[string]replayartifact.Ref `json:"artifacts,omitempty"`
	Tape           string                        `json:"tape_hex"`
	Target         string                        `json:"target"`
	Lease          string                        `json:"lease"`
	Assembler      string                        `json:"tileiras,omitempty"`
	Compiler       string                        `json:"nvcc,omitempty"`
	Bytecode       string                        `json:"bytecode_version,omitempty"`
	BytecodeHash   string                        `json:"bytecode_sha256,omitempty"`
	CubinHash      string                        `json:"cubin_sha256,omitempty"`
	PatchHash      string                        `json:"patch_cubin_sha256,omitempty"`
	Device         string                        `json:"device,omitempty"`
	Driver         int                           `json:"driver_version,omitempty"`
	Grid           [3]int                        `json:"grid"`
	Block          [3]int                        `json:"block"`
	Expected       map[string][]uint32           `json:"expected,omitempty"`
	Observed       map[string][]uint32           `json:"observed,omitempty"`
	ModulesPatched int                           `json:"modules_patched"`
	PatchErrors    int                           `json:"patch_errors"`
	ArmedRanges    uint32                        `json:"armed_ranges"`
	Accesses       uint64                        `json:"accesses"`
	Violations     uint64                        `json:"violations"`
	Control        *generatedNativeControl       `json:"positive_control,omitempty"`
	Detail         string                        `json:"detail,omitempty"`
	Status         string                        `json:"status"`
}

// TestVerifyGeneratedNativeReceipts verifies the sealed default receipt set on
// the host after artifact custody checks. It does not probe CUDA or use a GPU lease.
//
//	TILEIR_VERIFY_RECEIPTS=/path/to/run/tile TILEIR_NATIVE_ARCH=sm_103 go test ./x/isa/tileir/tilebuild -run '^TestVerifyGeneratedNativeReceipts$'
func TestVerifyGeneratedNativeReceipts(t *testing.T) {
	dir := os.Getenv("TILEIR_VERIFY_RECEIPTS")
	if dir == "" {
		t.Skip("set TILEIR_VERIFY_RECEIPTS to an existing private receipt directory")
	}
	target := os.Getenv("TILEIR_NATIVE_ARCH")
	if !filepath.IsAbs(dir) || (target != "sm_103" && target != "sm_121") {
		t.Fatal("set absolute TILEIR_VERIFY_RECEIPTS and TILEIR_NATIVE_ARCH=sm_103 or sm_121")
	}
	custody, err := replayartifact.ReadCustody(dir, target)
	if err != nil {
		t.Fatal(err)
	}
	for i, stem := range []string{"sanpatch-positive", "case-0", "case-1"} {
		tape := generatedPositiveTape
		if i > 0 {
			tape = hex.EncodeToString(nativeGeneratedTapes[i-1])
		}
		var r generatedNativeReceipt
		body, err := os.ReadFile(filepath.Join(dir, stem+".json"))
		if err != nil {
			t.Fatal(err)
		}
		if err := json.Unmarshal(body, &r); err != nil {
			t.Fatal(err)
		}
		if err := custody.Check(r.Lease, r.DeviceUUID, true); err != nil {
			t.Fatalf("%s: %v", stem, err)
		}
		if err := checkGeneratedNativeReceipt(dir, stem, tape, target, i == 0, r); err != nil {
			t.Fatal(err)
		}
	}
}

func checkGeneratedNativeReceipt(dir, stem, tape, target string, positive bool, r generatedNativeReceipt) error {
	if r.Status != "passed" || r.Tape != tape || r.Target != target || r.Lease == "" || r.Device == "" || r.Driver <= 0 ||
		r.Assembler == "" || r.Compiler == "" || r.ModulesPatched <= 0 || r.PatchErrors != 0 ||
		r.Accesses == 0 || r.Violations != 0 || (r.Control != nil) != positive {
		return fmt.Errorf("%s: incomplete or failed native receipt", stem)
	}
	raw, err := hex.DecodeString(tape)
	if err != nil || len(raw) > 4096 {
		return fmt.Errorf("%s: invalid replay tape", stem)
	}
	version, err := tileir.ParseBytecodeVersion(r.Bytecode)
	if err != nil {
		return err
	}
	replay, err := replayGenerated(raw, version)
	if err != nil {
		return err
	}
	if r.Grid != replay.program.Grid || r.Block[0] <= 0 || r.Block[1] <= 0 || r.Block[2] <= 0 ||
		r.ArmedRanges != uint32(len(replay.program.Params)) {
		return fmt.Errorf("%s: geometry or armed range count differs from replay", stem)
	}
	if len(r.Expected) != len(replay.want) || len(r.Observed) != len(replay.want) {
		return fmt.Errorf("%s: unexpected output buffer set", stem)
	}
	if err := compareGeneratedOutputs(replay.program, replay.want, r.Expected); err != nil {
		return fmt.Errorf("%s: receipt oracle: %w", stem, err)
	}
	if err := compareGeneratedOutputs(replay.program, replay.want, r.Observed); err != nil {
		return fmt.Errorf("%s: receipt output: %w", stem, err)
	}
	if c := r.Control; c != nil {
		index, err := generatedControlOutput(replay)
		if err != nil {
			return err
		}
		p := replay.program.Params[index]
		if c.Output != p.Name || c.Accesses == 0 || c.ArmedRanges == 0 || c.ArmedRanges+1 != r.ArmedRanges ||
			c.Violations == 0 || !c.Unchanged || c.Guard.Lo >= c.Guard.Hi ||
			c.Guard.Hi-c.Guard.Lo != uint64(p.Elements)*4 ||
			c.First.Size == 0 || !c.Guard.Contains(c.First.Addr, c.First.Size) {
			return fmt.Errorf("%s: invalid sanpatch denial and guarded allocation evidence", stem)
		}
	}
	if r.ArtifactDir != stem+".artifacts" || len(r.Artifacts) != 3 {
		return fmt.Errorf("%s: incomplete artifact receipt", stem)
	}
	for _, a := range []struct{ role, name, digest string }{
		{"tileir", "case.tilebc", r.BytecodeHash}, {"cubin", "case.cubin", r.CubinHash}, {"sanpatch_cubin", "sanpatch.cubin", r.PatchHash},
	} {
		ref := r.Artifacts[a.role]
		if ref.File != a.name || ref.SHA256 != a.digest {
			return fmt.Errorf("%s: %s receipt file or digest mismatch", stem, a.role)
		}
		body, err := replayartifact.Read(filepath.Join(dir, r.ArtifactDir), ref)
		if err != nil {
			return err
		}
		switch a.role {
		case "tileir":
			if !bytes.Equal(body, replay.bytecode) {
				return fmt.Errorf("%s: retained Tile IR differs from tape replay", stem)
			}
		case "cubin":
			entry, err := checkGeneratedCUBIN(body, target, replay.program.Module.Functions[0].Name, len(replay.program.Params))
			if err != nil {
				return fmt.Errorf("%s: retained CUBIN: %w", stem, err)
			}
			if r.Block != entry.ReqNTID {
				return fmt.Errorf("%s: receipt block %v differs from CUBIN REQNTID %v", stem, r.Block, entry.ReqNTID)
			}
		case "sanpatch_cubin":
			info, err := sanpatch.VerifyPatchCubin(body, sanpatch.DefaultSymbol)
			if err != nil {
				return fmt.Errorf("%s: retained sanpatch CUBIN: %w", stem, err)
			}
			if fmt.Sprintf("sm_%d", info.Arch) != target {
				return fmt.Errorf("%s: sanpatch CUBIN target sm_%d differs from replay target %s", stem, info.Arch, target)
			}
			if err := checkCUBINFunction(body, sanpatch.DefaultSymbol, false); err != nil {
				return fmt.Errorf("%s: retained sanpatch CUBIN: %w", stem, err)
			}
		}
	}
	return nil
}

// checkGeneratedCUBIN binds both the native launch and offline replay to
// the executable entry and launch metadata of the same image.
func checkGeneratedCUBIN(image []byte, target, name string, params int) (cudaelf.Kernel, error) {
	sm, err := cudaelf.Arch(bytes.NewReader(image))
	if err != nil {
		return cudaelf.Kernel{}, err
	}
	// Preserve the native loader's accepted CUDA ELF ABI versions.
	if abi := image[elf.EI_ABIVERSION]; abi != 7 && abi != 8 {
		return cudaelf.Kernel{}, fmt.Errorf("unsupported CUDA ELF ABI %d", abi)
	}
	if fmt.Sprintf("sm_%d", sm) != target {
		return cudaelf.Kernel{}, fmt.Errorf("target sm_%d differs from replay target %s", sm, target)
	}
	if err := checkCUBINFunction(image, name, true); err != nil {
		return cudaelf.Kernel{}, err
	}
	f, err := cudaelf.OpenCubin(bytes.NewReader(image))
	if err != nil {
		return cudaelf.Kernel{}, err
	}
	defer f.Close()
	var sections, requiredBlocks int
	for _, section := range f.Sections {
		if section.Name != ".nv.info."+name {
			continue
		}
		sections++
		data, err := section.Data()
		if err != nil {
			return cudaelf.Kernel{}, err
		}
		records, err := cudaelf.NVInfoRecords(data)
		if err != nil {
			return cudaelf.Kernel{}, fmt.Errorf("CUBIN metadata for %s: %w", name, err)
		}
		for _, record := range records {
			if record.Attr == cudaelf.AttrReqNTID {
				requiredBlocks++
			}
		}
	}
	if sections > 1 || requiredBlocks > 1 {
		return cudaelf.Kernel{}, fmt.Errorf("CUBIN entry %s has duplicate launch metadata", name)
	}
	entries, err := cudaelf.Kernels(f)
	if err != nil {
		return cudaelf.Kernel{}, err
	}
	i := slices.IndexFunc(entries, func(e cudaelf.Kernel) bool { return e.Name == name })
	if i < 0 {
		return cudaelf.Kernel{}, fmt.Errorf("missing CUBIN launch metadata for %s", name)
	}
	entry := entries[i]
	if len(entry.Params) != params {
		return cudaelf.Kernel{}, fmt.Errorf("CUBIN ABI has %d parameters, replay has %d", len(entry.Params), params)
	}
	for i, p := range entry.Params {
		if p.Ordinal != i || p.Size != 8 {
			return cudaelf.Kernel{}, fmt.Errorf("CUBIN parameter %d: expected a device pointer, got %+v", i, p)
		}
	}
	if b := entry.ReqNTID; b[0] <= 0 || b[1] <= 0 || b[2] <= 0 {
		return cudaelf.Kernel{}, fmt.Errorf("CUBIN entry %s has no valid REQNTID", name)
	}
	return entry, nil
}

func checkCUBINFunction(image []byte, name string, kernelEntry bool) error {
	f, err := cudaelf.OpenCubin(bytes.NewReader(image))
	if err != nil {
		return err
	}
	defer f.Close()
	symbols, err := f.Symbols()
	if err != nil {
		return fmt.Errorf("read function symbols: %w", err)
	}
	count := 0
	for _, symbol := range symbols {
		if symbol.Name != name || elf.ST_TYPE(symbol.Info) != elf.STT_FUNC ||
			symbol.Section == elf.SHN_UNDEF || int(symbol.Section) >= len(f.Sections) {
			continue
		}
		entry := f.Sections[symbol.Section]
		if kernelEntry && entry.Name != ".text."+name {
			continue
		}
		if entry.Type == elf.SHT_PROGBITS && entry.Flags&elf.SHF_EXECINSTR != 0 &&
			entry.Size != 0 && entry.FileSize != 0 && entry.Offset <= uint64(len(image)) &&
			entry.FileSize <= uint64(len(image))-entry.Offset {
			count++
		}
	}
	if count != 1 {
		return fmt.Errorf("expected one defined executable function symbol for %s, got %d", name, count)
	}
	return nil
}

func TestGeneratedNativeReceiptOracle(t *testing.T) {
	const stem, target = "sanpatch-positive", "sm_103"
	dir := t.TempDir()
	replay, err := replayGenerated(nil, tileir.DefaultBytecodeVersion)
	if err != nil {
		t.Fatal(err)
	}
	i, err := generatedControlOutput(replay)
	if err != nil {
		t.Fatal(err)
	}
	param := replay.program.Params[i]
	n := uint32(len(replay.program.Params))
	block := [3]int{128, 1, 1}
	metadata := generatedLaunchMetadata(block, int(n), 8)
	r := generatedNativeReceipt{
		Status: "passed", Target: target, Lease: "fixture", Device: "fixture", Driver: 13050,
		Assembler: "fixture", Compiler: "fixture", Bytecode: tileir.DefaultBytecodeVersion.String(),
		Grid: replay.program.Grid, Block: block, Expected: replay.want, Observed: replay.want,
		ModulesPatched: 1, ArmedRanges: n, Accesses: 20, ArtifactDir: stem + ".artifacts",
		Control: &generatedNativeControl{
			Output: param.Name, Guard: sanpatch.Range{Lo: 100, Hi: 100 + uint64(param.Elements)*4},
			Accesses: 20, ArmedRanges: n - 1, Violations: 1, First: sanpatch.Violation{Addr: 100, Size: 4}, Unchanged: true,
		},
	}
	folder := filepath.Join(dir, r.ArtifactDir)
	if err := os.Mkdir(folder, 0700); err != nil {
		t.Fatal(err)
	}
	r.Artifacts = make(map[string]replayartifact.Ref)
	for _, a := range []struct {
		role, name string
		data       []byte
		digest     *string
	}{
		{"tileir", "case.tilebc", replay.bytecode, &r.BytecodeHash},
		{"cubin", "case.cubin", generatedCUBINFixture(elf.EM_CUDA, 103, replay.program.Module.Functions[0].Name, metadata), &r.CubinHash},
		{"sanpatch_cubin", "sanpatch.cubin", generatedCUBINFixture(elf.EM_CUDA, 103, sanpatch.DefaultSymbol, nil), &r.PatchHash},
	} {
		ref, err := replayartifact.Write(folder, a.name, a.data)
		if err != nil {
			t.Fatal(err)
		}
		r.Artifacts[a.role], *a.digest = ref, ref.SHA256
	}
	check := func(r generatedNativeReceipt) error {
		return checkGeneratedNativeReceipt(dir, stem, generatedPositiveTape, target, true, r)
	}
	if err := check(r); err != nil {
		t.Fatal(err)
	}
	t.Run("wrong receipt block", func(t *testing.T) {
		bad := r
		bad.Block = [3]int{64, 2, 1}
		if err := check(bad); err == nil || !strings.Contains(err.Error(), "differs from CUBIN REQNTID") {
			t.Fatalf("replay error = %v, want block mismatch", err)
		}
	})
	for _, role := range []string{"cubin", "sanpatch_cubin"} {
		t.Run(role, func(t *testing.T) {
			entry := replay.program.Module.Functions[0].Name
			if role == "sanpatch_cubin" {
				entry = sanpatch.DefaultSymbol
			}
			ref := r.Artifacts[role]
			path := filepath.Join(folder, ref.File)
			original, err := os.ReadFile(path)
			if err != nil {
				t.Fatal(err)
			}
			defer func() {
				if err := os.WriteFile(path, original, 0600); err != nil {
					t.Fatal(err)
				}
			}()
			type imageCase struct {
				name string
				body []byte
				want string
			}
			cases := []imageCase{
				{"host ELF", generatedCUBINFixture(elf.EM_AARCH64, 103, entry, nil), "not a little-endian CUDA ELF"},
				{"wrong target", generatedCUBINFixture(elf.EM_CUDA, 121, entry, nil), "target sm_121"},
				{"wrong entry", generatedCUBINFixture(elf.EM_CUDA, 103, "other", nil), entry},
				{"unbacked entry", brokenGeneratedCUBIN(entry, "section"), entry},
				{"undefined symbol", brokenGeneratedCUBIN(entry, "symbol"), entry},
			}
			if role == "cubin" {
				futureABI := generatedCUBINFixture(elf.EM_CUDA, 103, entry, metadata)
				futureABI[elf.EI_ABIVERSION] = 9
				cases = append(cases, imageCase{"unknown CUDA ELF ABI", futureABI, "unsupported CUDA ELF ABI"})
				for _, tc := range []struct {
					name string
					info []byte
					want string
				}{
					{"wrong block", generatedLaunchMetadata([3]int{64, 2, 1}, int(n), 8), "differs from CUBIN REQNTID"},
					{"missing block", generatedLaunchMetadata([3]int{}, int(n), 8), "no valid REQNTID"},
					{"wrong parameter count", generatedLaunchMetadata(block, int(n)-1, 8), "CUBIN ABI has"},
					{"wrong parameter size", generatedLaunchMetadata(block, int(n), 4), "expected a device pointer"},
					{"duplicate block", append(slices.Clone(metadata), generatedLaunchMetadata([3]int{64, 2, 1}, 0, 0)...), "duplicate launch metadata"},
					{"malformed metadata", metadata[:len(metadata)-1], "CUBIN metadata for"},
				} {
					cases = append(cases, imageCase{tc.name, generatedCUBINFixture(elf.EM_CUDA, 103, entry, tc.info), tc.want})
				}
			}
			for _, tc := range cases {
				t.Run(tc.name, func(t *testing.T) {
					if err := os.Remove(path); err != nil {
						t.Fatal(err)
					}
					badRef, err := replayartifact.Write(folder, ref.File, tc.body)
					if err != nil {
						t.Fatal(err)
					}
					bad := r
					bad.Artifacts = maps.Clone(r.Artifacts)
					bad.Artifacts[role] = badRef
					if role == "cubin" {
						bad.CubinHash = badRef.SHA256
					} else {
						bad.PatchHash = badRef.SHA256
					}
					if err := check(bad); err == nil || !strings.Contains(err.Error(), tc.want) {
						t.Fatalf("replay error = %v, want %q", err, tc.want)
					}
				})
			}
		})
	}

	for _, tc := range []struct {
		name   string
		mutate func(*generatedNativeReceipt)
	}{
		{"unarmed", func(r *generatedNativeReceipt) { r.ArmedRanges = 0 }},
		{"patch error", func(r *generatedNativeReceipt) { r.PatchErrors++ }},
		{"wrong guard", func(r *generatedNativeReceipt) { r.Control.Guard.Hi++ }},
		{"absent violation", func(r *generatedNativeReceipt) { r.Control.Violations = 0 }},
		{"forged matching outputs", func(r *generatedNativeReceipt) {
			r.Expected = make(map[string][]uint32)
			for name, words := range replay.want {
				r.Expected[name] = append([]uint32(nil), words...)
				r.Expected[name][0] ^= 1
			}
			r.Observed = r.Expected
		}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			bad, c := r, *r.Control
			bad.Control = &c
			tc.mutate(&bad)
			if err := check(bad); err == nil {
				t.Fatal("accepted invalid evidence")
			}
		})
	}
}
