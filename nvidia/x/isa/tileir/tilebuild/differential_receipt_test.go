package tilebuild_test

import (
	"bytes"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"testing"

	"github.com/tmc/lib/nvidia/internal/replayartifact"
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
		if a.role == "tileir" && !bytes.Equal(body, replay.bytecode) {
			return fmt.Errorf("%s: retained Tile IR differs from tape replay", stem)
		}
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
	r := generatedNativeReceipt{
		Status: "passed", Target: target, Lease: "fixture", Device: "fixture", Driver: 13050,
		Assembler: "fixture", Compiler: "fixture", Bytecode: tileir.DefaultBytecodeVersion.String(),
		Grid: replay.program.Grid, Block: [3]int{32, 1, 1}, Expected: replay.want, Observed: replay.want,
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
		{"cubin", "case.cubin", []byte("synthetic image"), &r.CubinHash},
		{"sanpatch_cubin", "sanpatch.cubin", []byte("synthetic patch"), &r.PatchHash},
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
