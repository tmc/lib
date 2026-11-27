package replayartifact

import (
	"encoding/csv"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"

	"github.com/tmc/lib/nvidia/x/cuda/lock"
)

// Custody binds a native receipt to the recorded run owner and GPU.
type Custody struct {
	owner lock.Owner
	uuid  string
}

var gpuUUID = regexp.MustCompile(`^GPU-[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$`)

// DeviceUUID formats the CUDA device UUID as reported by nvidia-smi.
func DeviceUUID(b [16]byte) string {
	return fmt.Sprintf("GPU-%x-%x-%x-%x-%x", b[:4], b[4:6], b[6:8], b[8:10], b[10:])
}

// ReadCustody reads the redacted owner and single-GPU preflight CSV from the
// sealed run containing the case directory dir.
func ReadCustody(dir, target string) (Custody, error) {
	var capability string
	switch target {
	case "sm_103", "sm_103a":
		capability = "10.3"
	case "sm_121", "sm_121a":
		capability = "12.1"
	default:
		return Custody{}, fmt.Errorf("unsupported custody target")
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
	owner.PGID = pgid
	f, err := os.Open(filepath.Join(run, "device-before-lock.csv"))
	if err != nil {
		return Custody{}, err
	}
	defer f.Close()
	r := csv.NewReader(f)
	r.FieldsPerRecord = 6
	r.TrimLeadingSpace = true
	row, err := r.Read()
	if err != nil || !gpuUUID.MatchString(row[0]) || row[2] != capability {
		return Custody{}, fmt.Errorf("invalid GPU UUID or capability in device-before-lock.csv")
	}
	if _, err := r.Read(); err != io.EOF {
		return Custody{}, fmt.Errorf("expected one GPU in device-before-lock.csv")
	}
	return Custody{owner: owner, uuid: row[0]}, nil
}

// Check verifies the case lease and, for an executed case, its CUDA device ID.
func (c Custody) Check(lease, uuid string, executed bool) error {
	owner, err := parseCustodyOwner(lease, false)
	if err != nil || owner != c.owner {
		return fmt.Errorf("receipt lease differs from recorded run owner")
	}
	if executed && uuid != c.uuid || !executed && uuid != "" {
		return fmt.Errorf("receipt device UUID differs from recorded run device")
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
