package hotswap

import (
	"bytes"
	"crypto/sha256"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/internal/nativereceipt"
)

type continuityObservation struct {
	Phase         string
	State         State
	StagePath     string
	KernelVersion uint64
	CUBINSHA256   string
	Entry         string
	Function      uint64
	OutputSHA256  string
	First, Last   uint32
}

type continuityReceipt struct {
	Scope                              string
	Process                            nativereceipt.Process
	ApprovedStages                     map[string]string
	Observations                       []continuityObservation
	Published, RolledBack, Reverted    State
	PriorOwnerHeld, PriorOwnerReleased bool
	Cleanup                            bool
}

var continuityPhases = [...]struct {
	name          string
	first         uint32
	stage, kernel int
}{
	{"before-update", 1064, 0, 0},
	{"after-independent-kernel-update", 1064, 0, 0},
	{"during-selected-publication", 2128, 1, 1},
	{"prior-request-drained-after-publication", 1064, 0, 0},
	{"after-publication", 2128, 1, 1},
	{"rollback-candidate", 2064, 0, 1},
	{"after-rollback", 2128, 1, 1},
	{"after-revert", 1064, 0, 0},
}

// Match each observation to the mapping captured at that exact phase.
// Repeated uses of an unchanged library still require separate captures.
func validateContinuityMappings(process nativereceipt.Process, obs []continuityObservation, proof nativereceipt.Receipt) error {
	if len(obs) != len(continuityPhases) || len(proof.Stages) != len(continuityPhases) {
		return fmt.Errorf("continuity: need %d phase observations and mappings", len(continuityPhases))
	}
	if process != proof.Process || !proof.DriverObserved || !proof.NVRTCObserved {
		return fmt.Errorf("continuity: missing mapped process, driver or compiler identity")
	}
	for i, phase := range continuityPhases {
		o, s := obs[i], proof.Stages[i]
		if o.Phase != phase.name || s.Name != phase.name || s.SourceSHA256 != o.State.SourceDigest ||
			s.ArtifactSHA256 != o.State.ArtifactSHA256 {
			return fmt.Errorf("continuity: mapping at phase %s disagrees with observation", phase.name)
		}
		mapped := false
		for _, f := range proof.Files {
			if f.Path != o.StagePath || f.SHA256 != o.State.ArtifactSHA256 || f.Inode == 0 {
				continue
			}
			for _, m := range s.Mappings {
				mapped = mapped || m.Path == f.Path && m.Inode == f.Inode && m.Major == f.Major && m.Minor == f.Minor &&
					strings.Contains(m.Permissions, "x")
			}
		}
		if !mapped {
			return fmt.Errorf("continuity: %s has no retained stage mapping", phase.name)
		}
	}
	return nil
}

// TestVerifyQualifiedStageContinuityPacket verifies a previously captured
// packet without CUDA, NVRTC or a GPU lease. Point the environment variable
// at the retained qualified-continuity directory after the producer exits.
func TestVerifyQualifiedStageContinuityPacket(t *testing.T) {
	dir := os.Getenv("HOTSWAP_CONTINUITY_VERIFY_DIR")
	if dir == "" {
		t.Skip("set HOTSWAP_CONTINUITY_VERIFY_DIR to verify a retained packet")
	}
	if !filepath.IsAbs(dir) {
		t.Fatal("HOTSWAP_CONTINUITY_VERIFY_DIR must be absolute")
	}
	root, err := os.OpenRoot(dir)
	if err != nil {
		t.Fatal(err)
	}
	defer root.Close()
	if err := verifyContinuityPacket(root); err != nil {
		t.Fatal(err)
	}
}

func continuityRead(root *os.Root, name string, limit int64) ([]byte, error) {
	info, err := root.Lstat(name)
	if err != nil {
		return nil, err
	}
	if !info.Mode().IsRegular() || info.Size() < 1 || info.Size() > limit {
		return nil, fmt.Errorf("continuity: invalid file extent or type for %s", name)
	}
	f, err := root.Open(name)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	opened, err := f.Stat()
	if err != nil || !os.SameFile(info, opened) {
		return nil, fmt.Errorf("continuity: opened file changed for %s", name)
	}
	data, err := io.ReadAll(io.LimitReader(f, limit+1))
	if err != nil || int64(len(data)) != opened.Size() {
		return nil, fmt.Errorf("continuity: file read failed or changed for %s", name)
	}
	return data, nil
}

func continuityJSON(root *os.Root, name string, limit int64, dst any) error {
	data, err := continuityRead(root, name, limit)
	if err != nil {
		return err
	}
	d := json.NewDecoder(bytes.NewReader(data))
	if err := stageJSONValue(d, 0); err != nil {
		return fmt.Errorf("%s: %w", name, err)
	}
	if _, err := d.Token(); err != io.EOF {
		return fmt.Errorf("%s: trailing JSON data", name)
	}
	if err := json.Unmarshal(data, dst); err != nil {
		return fmt.Errorf("%s: %w", name, err)
	}
	return nil
}

type continuityLoad struct {
	Key, Entry, PTXSHA256, CUBINSHA256 string
	Function, Context                  uint64
}

func continuityDigest(data []byte) string {
	return fmt.Sprintf("%x", sha256.Sum256(data))
}

func verifyContinuityPacket(root *os.Root) error {
	const jsonLimit = 32 << 20
	var r continuityReceipt
	if err := continuityJSON(root, "continuity.json", jsonLimit, &r); err != nil {
		return err
	}
	if !r.Cleanup || !r.PriorOwnerHeld || !r.PriorOwnerReleased || r.Process.PID <= 0 || r.Process.ExecutableSHA256 == "" {
		return fmt.Errorf("continuity: missing request ownership, process or cleanup")
	}
	var proof, frame nativereceipt.Receipt
	if err := continuityJSON(root, "stage-library-mappings.json", jsonLimit, &proof); err != nil {
		return err
	}
	if err := validateContinuityMappings(r.Process, r.Observations, proof); err != nil {
		return err
	}
	if err := continuityJSON(root, "frame/native-libraries.json", jsonLimit, &frame); err != nil {
		return err
	}
	if frame.Process != r.Process || !frame.DriverObserved || !frame.NVRTCObserved {
		return fmt.Errorf("continuity: frame runtime identity differs")
	}
	var loads [2]continuityLoad
	for i := range loads {
		prefix := fmt.Sprintf("frame/compile-%03d/", i+1)
		l := &loads[i]
		if err := continuityJSON(root, prefix+"loaded.json", 1<<20, l); err != nil {
			return err
		}
		cubin, err := continuityRead(root, prefix+"module.cubin", 64<<20)
		if err != nil {
			return err
		}
		ptx, err := continuityRead(root, prefix+"module.ptx", 64<<20)
		if err != nil {
			return err
		}
		if l.Function == 0 || l.Context == 0 || l.Entry != "write_values" || l.Key == "" ||
			l.CUBINSHA256 != continuityDigest(cubin) || l.PTXSHA256 != continuityDigest(ptx) {
			return fmt.Errorf("continuity: load %d does not match retained kernel bytes", i+1)
		}
		bound := false
		for _, cap := range frame.Stages {
			bound = bound || cap.Name == "public-after-load" && cap.SourceSHA256 == l.PTXSHA256 && cap.ArtifactSHA256 == l.CUBINSHA256
		}
		if !bound {
			return fmt.Errorf("continuity: load %d missing from frame receipt", i+1)
		}
	}
	if loads[0].Context != loads[1].Context || loads[0].CUBINSHA256 == loads[1].CUBINSHA256 || loads[0].Function == loads[1].Function {
		return fmt.Errorf("continuity: expected distinct kernels in the same context")
	}
	// Reopen only paths anchored below the packet's stages directory. An
	// absolute path from the source site is provenance, never a read target.
	retained := make(map[string]string)
	readStage := func(path string) (string, error) {
		if digest, ok := retained[path]; ok {
			return digest, nil
		}
		_, relative, ok := strings.Cut(filepath.ToSlash(path), "/qualified-continuity/stages/")
		if !ok || !filepath.IsAbs(path) || filepath.Clean(path) != path || !filepath.IsLocal(relative) {
			return "", fmt.Errorf("continuity: stage outside retained packet")
		}
		raw, err := continuityRead(root, "stages/"+relative, 64<<20)
		if err != nil {
			return "", err
		}
		digest := continuityDigest(raw)
		retained[path] = digest
		return digest, nil
	}
	stageDigests := [2]string{r.Observations[0].State.ArtifactSHA256, r.Observations[2].State.ArtifactSHA256}
	if len(r.ApprovedStages) != 2 || stageDigests[0] == stageDigests[1] {
		return fmt.Errorf("continuity: need two distinct approved stages")
	}
	approved := make(map[string]bool)
	for path, want := range r.ApprovedStages {
		got, err := readStage(path)
		if err != nil {
			return err
		}
		if got != want {
			return fmt.Errorf("continuity: approved stage bytes differ")
		}
		approved[got] = true
	}
	old, new := r.Observations[0], r.Observations[2]
	if !approved[stageDigests[0]] || !approved[stageDigests[1]] ||
		old.State.Version == 0 || new.State.Version == 0 || old.State.Version == new.State.Version ||
		old.KernelVersion == 0 || new.KernelVersion == 0 || old.KernelVersion == new.KernelVersion ||
		r.Published.Version != new.State.Version || r.RolledBack.Version != new.State.Version ||
		r.Reverted.Version != old.State.Version || r.Published.ArtifactSHA256 != stageDigests[1] ||
		r.RolledBack.ArtifactSHA256 != stageDigests[1] || r.Reverted.ArtifactSHA256 != stageDigests[0] {
		return fmt.Errorf("continuity: publication, rollback or revert identity differs")
	}
	versions := [2]uint64{old.KernelVersion, new.KernelVersion}
	selected := [2]continuityObservation{old, new}
	for i, phase := range continuityPhases {
		o := r.Observations[i]
		l := loads[phase.kernel]
		got, err := readStage(o.StagePath)
		if err != nil {
			return err
		}
		_, approvalPath := r.ApprovedStages[o.StagePath]
		if approvalPath || got != stageDigests[phase.stage] || got != o.State.ArtifactSHA256 ||
			o.KernelVersion != versions[phase.kernel] || o.CUBINSHA256 != l.CUBINSHA256 || o.Entry != l.Entry || o.Function != l.Function {
			return fmt.Errorf("continuity: phase %s selected wrong stage or kernel", phase.name)
		}
		expected := selected[phase.stage]
		if phase.name == "rollback-candidate" {
			if o.State.Version == 0 || o.State.Version == old.State.Version || o.State.Version == new.State.Version ||
				o.StagePath == old.StagePath || o.StagePath == new.StagePath {
				return fmt.Errorf("continuity: rejected stage is not a distinct rebinding")
			}
		} else if o.State.Version != expected.State.Version || o.StagePath != expected.StagePath {
			return fmt.Errorf("continuity: phase %s did not retain the selected stage owner", phase.name)
		}
		if o.First != phase.first || o.Last != phase.first+255 {
			return fmt.Errorf("continuity: phase %s output range differs", phase.name)
		}
		out, err := continuityRead(root, phase.name+".u32le", 1024)
		if err != nil {
			return err
		}
		if len(out) != 1024 || continuityDigest(out) != o.OutputSHA256 {
			return fmt.Errorf("continuity: phase %s output digest differs", phase.name)
		}
		for j := range 256 {
			if binary.LittleEndian.Uint32(out[4*j:]) != phase.first+uint32(j) {
				return fmt.Errorf("continuity: phase %s output element %d differs", phase.name, j)
			}
		}
	}
	return nil
}

func TestContinuityPacketHostControls(t *testing.T) {
	for _, change := range []string{"valid", "missing phase", "reused phase", "wrong output", "wrong cubin", "wrong library", "wrong kernel", "wrong stage version", "wrong mapping inode", "unreleased owner"} {
		t.Run(change, func(t *testing.T) {
			dir := t.TempDir()
			write := func(name string, data []byte) {
				t.Helper()
				path := filepath.Join(dir, name)
				if err := os.MkdirAll(filepath.Dir(path), 0700); err != nil {
					t.Fatal(err)
				}
				if err := os.WriteFile(path, data, 0600); err != nil {
					t.Fatal(err)
				}
			}
			writeJSON := func(name string, v any) {
				t.Helper()
				data, err := json.Marshal(v)
				if err != nil {
					t.Fatal(err)
				}
				write(name, data)
			}
			process := nativereceipt.Process{PID: 7, Start: 3, ExecutableSHA256: continuityDigest([]byte("fixture binary"))}
			proof := nativereceipt.Receipt{Process: process, DriverObserved: true, NVRTCObserved: true}
			frame := proof
			var loads [2]continuityLoad
			for i := range loads {
				prefix := fmt.Sprintf("frame/compile-%03d/", i+1)
				cubin, ptx := []byte(fmt.Sprintf("fixture cubin %d", i)), []byte(fmt.Sprintf("fixture ptx %d", i))
				l := continuityLoad{Key: fmt.Sprint(i + 1), Entry: "write_values", Function: uint64(7 + i), Context: 3,
					CUBINSHA256: continuityDigest(cubin), PTXSHA256: continuityDigest(ptx)}
				loads[i] = l
				if change == "wrong cubin" && i == 1 {
					cubin = []byte("mutated")
				}
				write(prefix+"module.cubin", cubin)
				write(prefix+"module.ptx", ptx)
				writeJSON(prefix+"loaded.json", l)
				frame.Stages = append(frame.Stages, nativereceipt.Stage{Name: "public-after-load", SourceSHA256: l.PTXSHA256, ArtifactSHA256: l.CUBINSHA256})
			}
			writeJSON("frame/native-libraries.json", frame)
			const original = "/remote/run/qualified-continuity/"
			data := [2][]byte{[]byte("fixture baseline library"), []byte("fixture candidate library")}
			r := continuityReceipt{Process: process, ApprovedStages: make(map[string]string),
				Cleanup: true, PriorOwnerHeld: true, PriorOwnerReleased: change != "unreleased owner"}
			for i, body := range data {
				approval := fmt.Sprintf("stages/approval%d/stage.so", i)
				r.ApprovedStages[original+approval] = continuityDigest(body)
				write(approval, body)
			}
			for _, phase := range continuityPhases {
				i := phase.stage
				version := uint64(i + 1)
				if phase.name == "rollback-candidate" {
					version = 3
				}
				if change == "wrong stage version" && phase.name == "after-revert" {
					version = 4
				}
				path := fmt.Sprintf("stages/selected%d/stage.so", version)
				full := original + path
				body := data[i]
				stage := State{Name: "stage", Version: version, SourceDigest: continuityDigest(append([]byte("source"), body...)), ArtifactSHA256: continuityDigest(body)}
				if change == "wrong library" && phase.name == "after-revert" {
					body = []byte("mutated")
				}
				write(path, body)
				o := continuityObservation{Phase: phase.name, State: stage, StagePath: full,
					KernelVersion: uint64(phase.kernel + 1), CUBINSHA256: loads[phase.kernel].CUBINSHA256,
					Entry: "write_values", Function: loads[phase.kernel].Function, First: phase.first, Last: phase.first + 255}
				if change == "wrong kernel" && phase.name == "after-revert" {
					o.Function = loads[1].Function
				}
				vec := make([]byte, 1024)
				for j := range 256 {
					binary.LittleEndian.PutUint32(vec[4*j:], phase.first+uint32(j))
				}
				if change == "wrong output" && phase.name == "after-revert" {
					vec[8] ^= 1
				}
				o.OutputSHA256 = continuityDigest(vec)
				write(phase.name+".u32le", vec)
				r.Observations = append(r.Observations, o)
				proof.Files = append(proof.Files, nativereceipt.File{Path: full, SHA256: stage.ArtifactSHA256, Inode: version})
				proof.Stages = append(proof.Stages, nativereceipt.Stage{Name: phase.name, SourceSHA256: stage.SourceDigest,
					ArtifactSHA256: stage.ArtifactSHA256, Mappings: []nativereceipt.Mapping{{Path: full, Inode: version, Permissions: "r-xp"}}})
			}
			r.Published, r.RolledBack, r.Reverted = r.Observations[2].State, r.Observations[2].State, r.Observations[0].State
			if change == "missing phase" {
				proof.Stages = proof.Stages[:7]
			}
			if change == "reused phase" {
				proof.Stages[7] = proof.Stages[0]
			}
			if change == "wrong mapping inode" {
				proof.Stages[0].Mappings[0].Inode++
			}
			writeJSON("continuity.json", r)
			writeJSON("stage-library-mappings.json", proof)
			root, err := os.OpenRoot(dir)
			if err != nil {
				t.Fatal(err)
			}
			defer root.Close()
			if err := verifyContinuityPacket(root); (err == nil) != (change == "valid") {
				t.Fatalf("offline verifier returned %v", err)
			}
		})
	}
}
