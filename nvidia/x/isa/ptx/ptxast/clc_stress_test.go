package ptxast_test

import (
	_ "embed"
	"encoding/json"
	"fmt"
	"github.com/tmc/lib/nvidia/internal/replayartifact"
	"os"
	"path/filepath"
	"reflect"
	"regexp"
	"testing"

	"github.com/tmc/lib/nvidia/x/isa/ptx"
	"github.com/tmc/lib/nvidia/x/isa/ptx/ptxast"
)

//go:embed testdata/clc_stress.ptx
var clcStressPTX string

const maxCLCStressGrid = 16384

func clcStressGrid(sms, blocksPerSM int) (uint32, error) {
	if sms <= 0 || blocksPerSM <= 0 || sms > (maxCLCStressGrid-1)/blocksPerSM {
		return 0, fmt.Errorf("unsupported CLC occupancy: %d SMs, %d blocks per SM", sms, blocksPerSM)
	}
	return uint32(sms*blocksPerSM + 1), nil
}

// The words are normal starts by CTA ID, retirements by CTA ID, and
// the success count. Both per-CTA counters must fit in one exact-once credit.
func observeCLCStress(grid uint32, words []uint32) (ptxast.CLCObservation, error) {
	if grid < 2 || grid > maxCLCStressGrid || len(words) != int(2*grid+1) {
		return ptxast.CLCObservation{}, fmt.Errorf("invalid CLC stress output shape: %d CTAs, %d words", grid, len(words))
	}
	var retired uint32
	for i := uint32(0); i < grid; i++ {
		start, cancel := words[i], words[grid+i]
		if start > 1 || cancel > 1 || start+cancel != 1 {
			return ptxast.CLCObservation{}, fmt.Errorf("CLC CTA %d: %d starts, %d retirements", i, start, cancel)
		}
		retired += cancel
	}
	success := words[2*grid]
	if success != retired || success > grid/2 {
		return ptxast.CLCObservation{}, fmt.Errorf("CLC cancel counter %d disagrees with %d retirements or exceeds %d pairs", success, retired, grid/2)
	}
	obs := ptxast.CLCObservation{Completed: grid, Cancellations: success, Coverage: "unmeasured"}
	if success > 0 {
		obs.Coverage = "witnessed"
	}
	return obs, nil
}

func TestCLCStressGrid(t *testing.T) {
	for _, tc := range []struct {
		sms, blocks int
		want        uint32
	}{
		{48, 16, 769}, {1, maxCLCStressGrid - 1, maxCLCStressGrid},
		{0, 16, 0}, {48, -1, 0}, {1, maxCLCStressGrid, 0},
		{maxCLCStressGrid, maxCLCStressGrid, 0},
	} {
		got, err := clcStressGrid(tc.sms, tc.blocks)
		if got != tc.want || (err == nil) != (tc.want > 0) {
			t.Errorf("clcStressGrid(%d, %d) = %d, %v, want %d", tc.sms, tc.blocks, got, err, tc.want)
		}
	}
}

func TestObserveCLCStress(t *testing.T) {
	for _, tc := range []struct {
		name  string
		words []uint32
		want  string
	}{
		{"no cancellation", []uint32{1, 1, 1, 0, 0, 0, 0}, "unmeasured"},
		{"positive", []uint32{1, 0, 1, 0, 1, 0, 1}, "witnessed"},
		{"duplicate", []uint32{1, 1, 1, 0, 1, 0, 1}, ""},
		{"missing", []uint32{1, 0, 1, 0, 0, 0, 0}, ""},
		{"mismatch", []uint32{1, 0, 1, 0, 1, 0, 0}, ""},
		{"too many pairs", []uint32{1, 0, 0, 0, 1, 1, 2}, ""},
		{"short record", []uint32{1, 0}, ""},
		{"overflow", []uint32{1, ^uint32(0), 1, 0, 2, 0, 2}, ""},
	} {
		t.Run(tc.name, func(t *testing.T) {
			got, err := observeCLCStress(3, tc.words)
			if got.Coverage != tc.want || (err == nil) != (tc.want != "") {
				t.Fatalf("observeCLCStress = %+v, %v, want %q", got, err, tc.want)
			}
		})
	}
}

func TestCLCStressPTX(t *testing.T) {
	if _, err := ptxast.Parse([]byte(clcStressPTX)); err != nil {
		t.Fatal(err)
	}
	mod, err := ptx.ParseString(clcStressPTX)
	if err != nil {
		t.Fatal(err)
	}
	if err := mod.AuditVersion(""); err != nil {
		t.Fatal(err)
	}
	if err := mod.AuditArchitecture(""); err != nil {
		t.Fatal(err)
	}
}

const clcStressTarget = "sm_121a"

var clcStressUUID = regexp.MustCompile(`^GPU-[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$`)

type clcStressRun struct {
	litmusObservation
	SMs         int                `json:"multiprocessors"`
	BlocksPerSM int                `json:"active_blocks_per_sm"`
	Launch      ptxast.LitmusShape `json:"launch_shape"`
}

type clcStressReceipt struct {
	clcStressRun
	ExpectedUUID string                        `json:"expected_device_uuid"`
	Target       string                        `json:"target"`
	Lease        string                        `json:"lease"`
	Assembler    string                        `json:"ptxas,omitempty"`
	Artifacts    map[string]replayartifact.Ref `json:"artifacts"`
	CLC          *ptxast.CLCObservation        `json:"clc,omitempty"`
	Status       string                        `json:"status"`
	Detail       string                        `json:"detail,omitempty"`
}

func verifyCLCStressRun(dir string, r *clcStressReceipt) (ptxast.CLCObservation, error) {
	if r.Target != clcStressTarget || r.Lease == "" || r.Assembler == "" ||
		r.Device != "NVIDIA GB10" || !clcStressUUID.MatchString(r.ExpectedUUID) ||
		r.DeviceUUID != r.ExpectedUUID || r.Driver <= 0 {
		return ptxast.CLCObservation{}, fmt.Errorf("missing or invalid CLC stress run identity")
	}
	for _, a := range []struct{ role, file string }{
		{"ptx", "clc-stress.ptx"}, {"cubin", "clc-stress.cubin"},
	} {
		ref := r.Artifacts[a.role]
		if ref.File != a.file {
			return ptxast.CLCObservation{}, fmt.Errorf("missing CLC stress %s artifact", a.role)
		}
		body, err := replayartifact.Read(dir, ref)
		if err != nil {
			return ptxast.CLCObservation{}, err
		}
		if a.role == "ptx" {
			if string(body) != clcStressPTX {
				return ptxast.CLCObservation{}, fmt.Errorf("retained PTX differs from CLC stress fixture")
			}
		} else if err := checkLitmusCUBIN(body, clcStressTarget); err != nil {
			return ptxast.CLCObservation{}, err
		}
	}
	var run clcStressRun
	if err := readLitmusJSON(filepath.Join(dir, "device.json"), &run); err != nil {
		return ptxast.CLCObservation{}, err
	}
	if !reflect.DeepEqual(run, r.clcStressRun) {
		return ptxast.CLCObservation{}, fmt.Errorf("CLC stress receipt differs from device observations")
	}
	grid, err := clcStressGrid(r.SMs, r.BlocksPerSM)
	if err != nil {
		return ptxast.CLCObservation{}, err
	}
	if r.Launch != (ptxast.LitmusShape{Grid: grid, Block: 1, Cluster: 1}) {
		return ptxast.CLCObservation{}, fmt.Errorf("CLC stress launch %+v differs from computed grid %d and scalar shape", r.Launch, grid)
	}
	return observeCLCStress(grid, r.Observed)
}

// TestVerifyCLCStressReceipt replays a retained receipt without CUDA or a lease.
// The parent of the receipt directory must contain the run's custody logs.
func TestVerifyCLCStressReceipt(t *testing.T) {
	dir := os.Getenv("PTX_CLC_STRESS_VERIFY")
	if dir == "" {
		t.Skip("set PTX_CLC_STRESS_VERIFY to the retained stress run directory")
	}
	custody, err := replayartifact.ReadCustody(dir, clcStressTarget)
	if err != nil {
		t.Fatal(err)
	}
	var r clcStressReceipt
	if err := readLitmusJSON(filepath.Join(dir, "clc-stress.json"), &r); err != nil {
		t.Fatal(err)
	}
	if err := custody.Check(r.Lease, r.DeviceUUID, true); err != nil {
		t.Fatal(err)
	}
	obs, err := verifyCLCStressRun(dir, &r)
	if err != nil {
		t.Fatal(err)
	}
	if r.Status != "passed" || r.CLC == nil || *r.CLC != obs {
		t.Fatalf("retained status or CLC observation disagrees with the replay: status=%q replay=%+v", r.Status, obs)
	}
}

func TestCLCStressReceiptOracle(t *testing.T) {
	dir := t.TempDir()
	const uuid = "GPU-12345678-1234-1234-1234-123456789abc"
	r := clcStressReceipt{
		Target: clcStressTarget, ExpectedUUID: uuid, Lease: "fixture", Assembler: "fixture",
		Artifacts: make(map[string]replayartifact.Ref),
		clcStressRun: clcStressRun{
			SMs: 1, BlocksPerSM: 2, Launch: ptxast.LitmusShape{Grid: 3, Block: 1, Cluster: 1},
			litmusObservation: litmusObservation{
				Device: "NVIDIA GB10", DeviceUUID: uuid, Driver: 13000,
				Observed: []uint32{1, 0, 1, 0, 1, 0, 1},
			},
		},
	}
	for _, a := range []struct {
		role, name string
		body       []byte
	}{
		{"ptx", "clc-stress.ptx", []byte(clcStressPTX)},
		{"cubin", "clc-stress.cubin", litmusCUBINFixture(t, clcStressTarget, "litmus")},
	} {
		ref, err := replayartifact.Write(dir, a.name, a.body)
		if err != nil {
			t.Fatal(err)
		}
		r.Artifacts[a.role] = ref
	}
	body, err := json.Marshal(r.clcStressRun)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "device.json"), body, 0600); err != nil {
		t.Fatal(err)
	}
	obs, err := verifyCLCStressRun(dir, &r)
	if err != nil || obs.Coverage != "witnessed" {
		t.Fatalf("verifyCLCStressRun = %+v, %v", obs, err)
	}
	r.Observed = []uint32{1, 1, 1, 0, 0, 0, 0}
	if _, err := verifyCLCStressRun(dir, &r); err == nil {
		t.Fatal("accepted a receipt whose valid observation differs from the retained child result")
	}
}
