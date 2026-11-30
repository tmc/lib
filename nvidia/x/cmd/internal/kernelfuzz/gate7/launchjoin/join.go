// Package launchjoin verifies that separate Gate 7 tool passes covered the
// same independently pinned launch plan.
package launchjoin

import (
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"strings"
)

// Role identifies the tool used in a pass.
type Role string

const (
	RouteA Role = "route-a"
	NVBit  Role = "nvbit"
)

// Key identifies one launch by its kernel, dimensions, one-based ordinal,
// and SHA-256 digest of its input. Digests use lowercase hexadecimal.
type Key struct {
	Kernel      string    `json:"kernel"`
	Grid        [3]uint32 `json:"grid"`
	Block       [3]uint32 `json:"block"`
	Ordinal     uint64    `json:"ordinal"`
	InputSHA256 string    `json:"input_sha256"`
}

// Plan pins the fixture and expected launches in ordinal order. Construct it
// independently of the pass receipts.
type Plan struct {
	FixtureSHA256 string `json:"fixture_sha256"`
	Keys          []Key  `json:"keys"`
}

// Launch records the observed identity and whether the pass verified its
// required tool evidence for this launch.
type Launch struct {
	Key       Key  `json:"key"`
	Validated bool `json:"validated"`
}

// Receipt records a single-tool pass. Complete indicates that the process
// finished successfully and all pass-level checks passed.
type Receipt struct {
	Role             Role     `json:"role"`
	FixtureSHA256    string   `json:"fixture_sha256"`
	ExpectedLaunches uint64   `json:"expected_launches"`
	Complete         bool     `json:"complete"`
	Launches         []Launch `json:"launches"`
}

// Join checks both receipts against the pinned plan and returns the joined
// keys in plan order. A failed join returns no keys.
func Join(plan Plan, routeA, nvbit Receipt) ([]Key, error) {
	if !validDigest(plan.FixtureSHA256) || len(plan.Keys) == 0 {
		return nil, fmt.Errorf("invalid fixture digest or empty launch plan")
	}
	for i, key := range plan.Keys {
		if key.Ordinal != uint64(i)+1 {
			return nil, fmt.Errorf("plan entry %d has ordinal %d", i+1, key.Ordinal)
		}
		if strings.TrimSpace(key.Kernel) == "" || strings.ContainsAny(key.Kernel, "\x00\r\n") {
			return nil, fmt.Errorf("plan launch %d has invalid kernel name", key.Ordinal)
		}
		for axis := range key.Grid {
			if key.Grid[axis] == 0 || key.Block[axis] == 0 {
				return nil, fmt.Errorf("plan launch %d has zero dimension", key.Ordinal)
			}
		}
		if !validDigest(key.InputSHA256) {
			return nil, fmt.Errorf("plan launch %d has invalid input digest", key.Ordinal)
		}
	}
	if err := checkReceipt(plan, RouteA, routeA); err != nil {
		return nil, err
	}
	if err := checkReceipt(plan, NVBit, nvbit); err != nil {
		return nil, err
	}
	return append([]Key(nil), plan.Keys...), nil
}

func checkReceipt(plan Plan, role Role, receipt Receipt) error {
	if receipt.Role != role {
		return fmt.Errorf("expected %s receipt, got %q", role, receipt.Role)
	}
	if !receipt.Complete {
		return fmt.Errorf("%s pass is incomplete", role)
	}
	if receipt.FixtureSHA256 != plan.FixtureSHA256 {
		return fmt.Errorf("%s fixture digest differs from plan", role)
	}
	n := len(plan.Keys)
	if receipt.ExpectedLaunches != uint64(n) || len(receipt.Launches) != n {
		return fmt.Errorf("%s receipt declares %d launches and records %d, want %d", role, receipt.ExpectedLaunches, len(receipt.Launches), n)
	}
	seen := make([]bool, n)
	for _, launch := range receipt.Launches {
		key := launch.Key
		if key.Ordinal == 0 || key.Ordinal > uint64(n) {
			return fmt.Errorf("%s receipt has out-of-range ordinal %d", role, key.Ordinal)
		}
		i := key.Ordinal - 1
		if seen[i] {
			return fmt.Errorf("%s receipt repeats ordinal %d", role, key.Ordinal)
		}
		seen[i] = true
		if key != plan.Keys[i] {
			return fmt.Errorf("%s launch %d identity differs from plan", role, key.Ordinal)
		}
		if !launch.Validated {
			return fmt.Errorf("%s launch %d lacks validated evidence", role, key.Ordinal)
		}
	}
	return nil
}

func validDigest(s string) bool {
	if len(s) != 2*sha256.Size || s != strings.ToLower(s) {
		return false
	}
	_, err := hex.DecodeString(s)
	return err == nil
}
