package replayartifact

import (
	"encoding/csv"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"

	"github.com/tmc/lib/nvidia/x/cuda/lock"
)

// Custody binds a native receipt to the recorded run owner and GPU(s).
type Custody struct {
	owner     lock.Owner
	uuids     map[string]bool
	legacyRun string
}

// LeaseMetadata records structured Go-native GPU lease closure metadata
// written to lease.json in a run directory, replacing legacy shell
// gpu-lock-exit.txt and native.lease.log prose artifacts.
type LeaseMetadata struct {
	Label    string `json:"label"`
	Released bool   `json:"released"`
	ExitCode int    `json:"exit_code"`
	Disabled bool   `json:"disabled,omitempty"`
}

var (
	gpuUUID         = regexp.MustCompile(`^GPU-[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$`)
	smTargetPattern = regexp.MustCompile(`^sm_([1-9][0-9]*)([0-9])[af]?$`)
)

// DeviceUUID formats the CUDA device UUID as reported by nvidia-smi.
func DeviceUUID(b [16]byte) string {
	return fmt.Sprintf("GPU-%x-%x-%x-%x-%x", b[:4], b[4:6], b[6:8], b[8:10], b[10:])
}

func targetCapability(target string) (string, error) {
	m := smTargetPattern.FindStringSubmatch(target)
	if m == nil {
		return "", fmt.Errorf("unsupported custody target %q", target)
	}
	return m[1] + "." + m[2], nil
}

// ReadCustody reads the redacted owner and GPU preflight CSV from the
// sealed run containing the case directory dir.
func ReadCustody(dir, target string) (Custody, error) {
	capability, err := targetCapability(target)
	if err != nil {
		return Custody{}, err
	}
	run := filepath.Dir(dir)
	b, err := os.ReadFile(filepath.Join(run, "owner.txt"))
	if err != nil {
		return Custody{}, err
	}
	owner, err := parseCustodyOwner(string(b), true)
	if err != nil {
		return Custody{}, fmt.Errorf("owner.txt: %w", err)
	}
	// The lock publishes PGID after forking the command. The command also
	// records its own process group, covering an early read of owner.txt.
	b, err = os.ReadFile(filepath.Join(run, "job-pgid.txt"))
	if err != nil {
		return Custody{}, err
	}
	pgid, err := strconv.Atoi(strings.TrimSpace(string(b)))
	if err != nil || pgid <= 0 || owner.PGID != 0 && owner.PGID != pgid {
		return Custody{}, fmt.Errorf("invalid or inconsistent run process group")
	}
	var legacyRun string
	if owner.PGID == 0 {
		legacyRun = run
	}
	owner.PGID = pgid
	f, err := os.Open(filepath.Join(run, "device-before-lock.csv"))
	if err != nil {
		return Custody{}, err
	}
	defer f.Close()
	r := csv.NewReader(f)
	r.FieldsPerRecord = 6
	r.TrimLeadingSpace = true
	uuids := make(map[string]bool)
	for {
		row, err := r.Read()
		if err == io.EOF {
			break
		}
		if err != nil || !gpuUUID.MatchString(row[0]) {
			return Custody{}, fmt.Errorf("invalid GPU UUID or capability in device-before-lock.csv")
		}
		if row[2] == capability {
			uuids[row[0]] = true
		}
	}
	if len(uuids) == 0 {
		return Custody{}, fmt.Errorf("invalid GPU UUID or capability in device-before-lock.csv")
	}
	return Custody{owner: owner, uuids: uuids, legacyRun: legacyRun}, nil
}

// Check verifies the case lease and, for an executed case, its CUDA device ID.
func (c Custody) Check(lease, uuid string, executed bool) error {
	owner, err := parseCustodyOwner(lease, false)
	if err != nil {
		return fmt.Errorf("receipt lease differs from recorded run owner")
	}
	if owner.PGID == 0 && c.legacyRun != "" {
		// Older runners preserved the owner's original text without the group
		// field. Use the separately recorded group only for that exact owner.
		owner.PGID = c.owner.PGID
		if owner == c.owner {
			if err := checkLegacyClosure(c.legacyRun, owner.Label); err != nil {
				return err
			}
		}
	}
	if owner != c.owner {
		return fmt.Errorf("receipt lease differs from recorded run owner")
	}
	if executed && !c.uuids[uuid] || !executed && uuid != "" {
		return fmt.Errorf("receipt device UUID differs from recorded run device")
	}
	return nil
}

var closureFiles = []string{
	"survivors.txt",
	"group-survivors.txt",
	"compute-before-release.csv",
	"compute-after-release.csv",
}

func lockDisabledEnv(v string) bool {
	switch strings.ToLower(strings.TrimSpace(v)) {
	case "1", "true", "yes":
		return true
	default:
		return false
	}
}

// The caller verifies the row seal before replay. An omitted group is safe
// only if the run records structured lease metadata (lease.json), explicitly
// disables cooperative locking (GPU_LOCK_DISABLED), or carries a legacy
// shell gpu-lock release and process closure.
func checkLegacyClosure(run, label string) error {
	if b, err := os.ReadFile(filepath.Join(run, "lease.json")); err == nil {
		var meta LeaseMetadata
		if err := json.Unmarshal(b, &meta); err != nil {
			return fmt.Errorf("invalid lease.json: %w", err)
		}
		if meta.Disabled {
			return nil
		}
		if meta.ExitCode != 0 {
			return fmt.Errorf("lease.json records nonzero GPU lease exit (%d)", meta.ExitCode)
		}
		if !meta.Released || meta.Label != label {
			return fmt.Errorf("lease.json has no matching GPU lease release")
		}
		for _, name := range closureFiles {
			info, err := os.Lstat(filepath.Join(run, name))
			if errors.Is(err, os.ErrNotExist) {
				continue
			}
			if err != nil || !info.Mode().IsRegular() || info.Size() != 0 {
				return fmt.Errorf("run has unclear process closure in %s", name)
			}
		}
		return nil
	} else if !errors.Is(err, os.ErrNotExist) {
		return err
	}
	if lockDisabledEnv(os.Getenv("GPU_LOCK_DISABLED")) {
		return nil
	}
	status, err := os.ReadFile(filepath.Join(run, "gpu-lock-exit.txt"))
	if err != nil || strings.TrimSpace(string(status)) != "0" {
		return fmt.Errorf("legacy run has no successful GPU lease exit")
	}
	log, err := os.ReadFile(filepath.Join(run, "native.lease.log"))
	release := fmt.Sprintf("gpu-lock: released (label=%s, rc=0)", label)
	if err != nil || !strings.Contains("\n"+string(log)+"\n", "\n"+release+"\n") {
		return fmt.Errorf("legacy run has no matching GPU lease release")
	}
	for _, name := range closureFiles {
		info, err := os.Lstat(filepath.Join(run, name))
		if err != nil || !info.Mode().IsRegular() || info.Size() != 0 {
			return fmt.Errorf("legacy run has unclear process closure in %s", name)
		}
	}
	return nil
}

func parseCustodyOwner(line string, recorded bool) (lock.Owner, error) {
	line = strings.TrimSpace(line)
	invalid := fmt.Errorf("invalid lease owner identity")
	if strings.ContainsAny(line, "\r\n") {
		return lock.Owner{}, invalid
	}
	fields := make(map[string]bool)
	for _, f := range strings.Fields(line) {
		k, v, ok := strings.Cut(f, "=")
		if !ok || v == "" || fields[k] {
			return lock.Owner{}, invalid
		}
		switch k {
		case "pid", "host", "label", "epoch", "at", "pgid":
		case "token":
			if !recorded || v != "<redacted>" {
				return lock.Owner{}, fmt.Errorf("lease owner contains an unredacted token")
			}
		default:
			if !recorded {
				return lock.Owner{}, invalid
			}
		}
		fields[k] = true
	}
	o, err := lock.ParseOwner([]byte(line))
	if err != nil || o.Host == "" || o.Label == "" || o.Epoch <= 0 || o.At.IsZero() {
		return lock.Owner{}, invalid
	}
	o.At = o.At.UTC()
	return o, nil
}
