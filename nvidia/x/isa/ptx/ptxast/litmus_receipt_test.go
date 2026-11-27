package ptxast_test

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"reflect"
	"testing"

	"github.com/tmc/lib/nvidia/internal/replayartifact"
	"github.com/tmc/lib/nvidia/x/isa/ptx/ptxast"
)

type litmusNativeReceipt struct {
	ArtifactDir string                        `json:"artifact_dir,omitempty"`
	Artifacts   map[string]replayartifact.Ref `json:"artifacts,omitempty"`
	Replay      ptxast.LitmusReplay           `json:"replay"`
	Target      string                        `json:"requested_target"`
	Lease       string                        `json:"lease"`
	Assembler   string                        `json:"ptxas,omitempty"`
	CubinDigest string                        `json:"cubin_sha256,omitempty"`
	CLC         *ptxast.CLCObservation        `json:"clc,omitempty"`
	litmusObservation
	Status string `json:"status"`
	Detail string `json:"detail,omitempty"`
}

type litmusObservation struct {
	DeviceUUID string   `json:"device_uuid,omitempty"`
	Device     string   `json:"device,omitempty"`
	Driver     int      `json:"driver_version,omitempty"`
	Observed   []uint32 `json:"observed,omitempty"`
}

var nativeLitmusSeeds = [...]uint64{0, 1 << 16, 1, 2, 3}

func nativeLitmusReplay(seed uint64, target string) (ptxast.LitmusReplay, error) {
	if seed == 2 {
		return ptxast.BuildCLCWitnessReplay(seed, target)
	}
	return ptxast.BuildLitmusReplay(seed, target)
}

// TestVerifyLitmusNativeReceipts independently replays the retained outcomes
// on the host after artifact custody checks. It does not probe CUDA or use a GPU lease.
//
//	PTX_LITMUS_VERIFY_RECEIPTS=/path/to/run/ptx PTX_LITMUS_ARCH=sm_103a go test ./x/isa/ptx/ptxast -run '^TestVerifyLitmusNativeReceipts$'
func TestVerifyLitmusNativeReceipts(t *testing.T) {
	dir := os.Getenv("PTX_LITMUS_VERIFY_RECEIPTS")
	if dir == "" {
		t.Skip("set PTX_LITMUS_VERIFY_RECEIPTS to an existing private receipt directory")
	}
	target := os.Getenv("PTX_LITMUS_ARCH")
	if !filepath.IsAbs(dir) || (target != "sm_103a" && target != "sm_121a") {
		t.Fatal("set absolute PTX_LITMUS_VERIFY_RECEIPTS and PTX_LITMUS_ARCH=sm_103a or sm_121a")
	}
	custody, err := replayartifact.ReadCustody(dir, target)
	if err != nil {
		t.Fatal(err)
	}
	for _, seed := range nativeLitmusSeeds {
		base, err := ptxast.BuildLitmusReplay(seed, "")
		if err != nil {
			t.Fatal(err)
		}
		stem := fmt.Sprintf("%s-%d", base.Family, seed)
		var r litmusNativeReceipt
		if err := readLitmusJSON(filepath.Join(dir, stem+".json"), &r); err != nil {
			t.Fatal(err)
		}
		if err := custody.Check(r.Lease, r.DeviceUUID, r.Status != "unsupported"); err != nil {
			t.Fatalf("%s: %v", stem, err)
		}
		if err := checkLitmusNativeReceipt(dir, stem, target, seed, r); err != nil {
			t.Fatal(err)
		}
		if r.CLC != nil {
			t.Logf("CLC exact-once: %d completions, cancellation: %s (%d)", r.CLC.Completed, r.CLC.Coverage, r.CLC.Cancellations)
		}
	}
}

func readLitmusJSON(path string, dst any) error {
	body, err := os.ReadFile(path)
	if err != nil {
		return err
	}
	return json.Unmarshal(body, dst)
}

func checkLitmusNativeReceipt(dir, stem, target string, seed uint64, r litmusNativeReceipt) error {
	if r.Target != target || r.Lease == "" || r.Replay.Seed != seed {
		return fmt.Errorf("%s: wrong target, seed or lease", stem)
	}
	if target == "sm_121a" && seed == 3 {
		base, err := ptxast.BuildLitmusReplay(seed, "")
		if err != nil {
			return err
		}
		if r.Status != "unsupported" || !reflect.DeepEqual(r.Replay, base) || r.ArtifactDir != "" ||
			len(r.Artifacts) != 0 || r.CubinDigest != "" || r.Assembler != "" || r.Device != "" || r.Driver != 0 ||
			len(r.Observed) != 0 || r.CLC != nil || r.Detail == "" {
			return fmt.Errorf("%s: invalid unsupported receipt", stem)
		}
		return nil
	}
	if r.Status != "passed" || r.Replay.Target != target || r.Assembler == "" || r.Device == "" || r.Driver <= 0 ||
		r.Replay.CLCWitness != (seed == 2) || (r.CLC != nil) != r.Replay.CLCWitness {
		return fmt.Errorf("%s: incomplete or failed receipt", stem)
	}
	if err := r.Replay.CheckOutput(r.Observed); err != nil {
		return fmt.Errorf("%s: %w", stem, err)
	}
	if r.CLC != nil {
		obs, err := r.Replay.ObserveCLC(r.Observed)
		if err != nil {
			return err
		}
		if obs != *r.CLC {
			return fmt.Errorf("%s: cancellation claim differs from replay", stem)
		}
	}
	if r.ArtifactDir != stem+".artifacts" || len(r.Artifacts) != 2 {
		return fmt.Errorf("%s: incomplete artifact receipt", stem)
	}
	for _, a := range []struct{ role, name, digest string }{
		{"ptx", "case.ptx", r.Replay.PTXDigest}, {"cubin", "case.cubin", r.CubinDigest},
	} {
		ref := r.Artifacts[a.role]
		if ref.File != a.name || ref.SHA256 != a.digest {
			return fmt.Errorf("%s: %s receipt file or digest mismatch", stem, a.role)
		}
		body, err := replayartifact.Read(filepath.Join(dir, r.ArtifactDir), ref)
		if err != nil {
			return err
		}
		if a.role == "ptx" && string(body) != r.Replay.PTX {
			return fmt.Errorf("%s: retained PTX differs from replay", stem)
		}
	}
	var observed litmusObservation
	if err := readLitmusJSON(filepath.Join(dir, r.ArtifactDir, "device.json"), &observed); err != nil {
		return err
	}
	if !reflect.DeepEqual(observed, r.litmusObservation) {
		return fmt.Errorf("%s: child observations differ from receipt", stem)
	}
	return nil
}

func TestLitmusNativeReceiptOracle(t *testing.T) {
	const seed, target, stem = 1, "sm_103a", "mbarrier-1"
	dir := t.TempDir()
	replay, err := nativeLitmusReplay(seed, target)
	if err != nil {
		t.Fatal(err)
	}
	r := litmusNativeReceipt{Replay: replay, Target: target, Lease: "fixture", Status: "passed", Assembler: "fixture", ArtifactDir: stem + ".artifacts"}
	r.litmusObservation = litmusObservation{Device: "fixture", Driver: 13050, Observed: []uint32{0x1234}}
	folder := filepath.Join(dir, r.ArtifactDir)
	if err := os.Mkdir(folder, 0700); err != nil {
		t.Fatal(err)
	}
	source, err := replayartifact.Write(folder, "case.ptx", []byte(replay.PTX))
	if err != nil {
		t.Fatal(err)
	}
	image, err := replayartifact.Write(folder, "case.cubin", []byte("synthetic image"))
	if err != nil {
		t.Fatal(err)
	}
	r.CubinDigest = image.SHA256
	r.Artifacts = map[string]replayartifact.Ref{"ptx": source, "cubin": image}
	writeObservation := func() {
		t.Helper()
		raw, err := json.Marshal(r.litmusObservation)
		if err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(folder, "device.json"), raw, 0600); err != nil {
			t.Fatal(err)
		}
	}
	writeObservation()
	if err := checkLitmusNativeReceipt(dir, stem, target, seed, r); err != nil {
		t.Fatal(err)
	}
	r.Observed = []uint32{0x4321}
	writeObservation()
	if err := checkLitmusNativeReceipt(dir, stem, target, seed, r); err == nil {
		t.Fatal("matching parent and child receipts bypassed the oracle")
	}
}
