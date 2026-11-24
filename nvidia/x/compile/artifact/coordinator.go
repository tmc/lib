package artifact

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
)

// InstallStatus describes the persisted state of a pod-local artifact install attempt.
type InstallStatus string

const (
	StatusAttempted InstallStatus = "attempted"
	StatusMiss      InstallStatus = "miss"
	StatusInstalled InstallStatus = "installed"
)

// InstallState is the JSON marker persisted by Coordinator.InstallOnce.
type InstallState struct {
	Status     InstallStatus `json:"status"`
	ArtifactID string        `json:"artifact_id,omitempty"`
	Transport  string        `json:"transport,omitempty"`
	OwnerPID   int           `json:"pid,omitempty"`
}

// Coordinator serializes pod-local install-once markers and non-blocking
// publication leases under lockDir using OS file locks.
type Coordinator struct {
	lockDir string
}

// NewCoordinator creates a Coordinator rooted at lockDir.
func NewCoordinator(lockDir string) (*Coordinator, error) {
	if lockDir == "" {
		return nil, errors.New("artifact: lock directory cannot be empty")
	}
	if err := os.MkdirAll(lockDir, 0o755); err != nil {
		return nil, fmt.Errorf("artifact: create lock dir: %w", err)
	}
	return &Coordinator{lockDir: lockDir}, nil
}

// InstallOnce serializes installation attempts for an opaque sourceID under an
// exclusive file lock.
//
// If a marker already records StatusInstalled, InstallOnce returns that state
// without invoking fn. Otherwise it passes the existing marker state (or nil if
// absent) to fn, atomically persists StatusAttempted before calling fn when no
// marker existed, and atomically persists the state returned by fn.
func (c *Coordinator) InstallOnce(ctx context.Context, sourceID string, fn func(context.Context, *InstallState) (InstallState, error)) (InstallState, error) {
	if c == nil {
		return InstallState{}, errors.New("artifact: nil coordinator")
	}
	if sourceID == "" {
		return InstallState{}, errors.New("artifact: sourceID cannot be empty")
	}
	if fn == nil {
		return InstallState{}, errors.New("artifact: install callback cannot be nil")
	}
	if err := ctx.Err(); err != nil {
		return InstallState{}, err
	}

	lockPath := c.keyPath("install", sourceID, ".lock")
	markerPath := c.keyPath("install", sourceID, ".done")

	unlock, err := lockFileExclusive(ctx, lockPath)
	if err != nil {
		return InstallState{}, err
	}
	defer func() { _ = unlock() }()

	var existing *InstallState
	if raw, err := os.ReadFile(markerPath); err == nil {
		st, parseErr := decodeInstallState(raw)
		if parseErr == nil {
			if st.Status == StatusInstalled {
				return st, nil
			}
			existing = &st
		}
	} else if !os.IsNotExist(err) {
		return InstallState{}, fmt.Errorf("artifact: read install marker: %w", err)
	}

	if existing == nil {
		attempted := InstallState{Status: StatusAttempted, OwnerPID: os.Getpid()}
		if err := writeInstallStateAtomically(markerPath, attempted); err != nil {
			return InstallState{}, err
		}
	}

	next, fnErr := fn(ctx, existing)
	if next.Status != "" {
		if err := validateInstallState(next); err != nil {
			if fnErr != nil {
				return InstallState{}, fnErr
			}
			return InstallState{}, err
		}
		if writeErr := writeInstallStateAtomically(markerPath, next); writeErr != nil {
			if fnErr != nil {
				return next, errors.Join(fnErr, writeErr)
			}
			return InstallState{}, writeErr
		}
	}
	return next, fnErr
}

// TryPublishLease attempts to acquire a non-blocking exclusive publish lease
// for an opaque sourceID. When another caller already holds the lease, it
// returns (nil, false, nil).
func (c *Coordinator) TryPublishLease(sourceID string) (release func() error, acquired bool, err error) {
	if c == nil {
		return nil, false, errors.New("artifact: nil coordinator")
	}
	if sourceID == "" {
		return nil, false, errors.New("artifact: sourceID cannot be empty")
	}
	leasePath := c.keyPath("publish", sourceID, ".lease")
	return tryLockFileExclusive(leasePath)
}

func (c *Coordinator) keyPath(prefix, sourceID, suffix string) string {
	sum := sha256.Sum256([]byte(prefix + "\x00" + sourceID))
	name := prefix + "-" + hex.EncodeToString(sum[:8]) + suffix
	return filepath.Join(c.lockDir, name)
}

func validateInstallState(st InstallState) error {
	switch st.Status {
	case StatusAttempted:
		return nil
	case StatusInstalled:
		if st.ArtifactID == "" {
			return errors.New("artifact: installed state requires artifact_id")
		}
		return nil
	case StatusMiss:
		return nil
	default:
		return fmt.Errorf("artifact: unknown install status %q", st.Status)
	}
}

func decodeInstallState(raw []byte) (InstallState, error) {
	trimmed := strings.TrimSpace(string(raw))
	if trimmed == "" || trimmed == string(StatusAttempted) {
		return InstallState{Status: StatusAttempted}, nil
	}
	var st InstallState
	if err := json.Unmarshal([]byte(trimmed), &st); err != nil {
		return InstallState{}, fmt.Errorf("artifact: decode install marker: %w", err)
	}
	if err := validateInstallState(st); err != nil {
		return InstallState{}, err
	}
	return st, nil
}

func writeInstallStateAtomically(markerPath string, st InstallState) error {
	data, err := json.Marshal(st)
	if err != nil {
		return fmt.Errorf("artifact: encode install marker: %w", err)
	}
	data = append(data, '\n')

	dir := filepath.Dir(markerPath)
	f, err := os.CreateTemp(dir, ".marker-*.tmp")
	if err != nil {
		return fmt.Errorf("artifact: create temp marker: %w", err)
	}
	tmpName := f.Name()
	defer os.Remove(tmpName)

	if _, err := f.Write(data); err != nil {
		_ = f.Close()
		return fmt.Errorf("artifact: write temp marker: %w", err)
	}
	if err := f.Sync(); err != nil {
		_ = f.Close()
		return fmt.Errorf("artifact: sync temp marker: %w", err)
	}
	if err := f.Close(); err != nil {
		return fmt.Errorf("artifact: close temp marker: %w", err)
	}
	if err := os.Rename(tmpName, markerPath); err != nil {
		return fmt.Errorf("artifact: rename marker: %w", err)
	}
	return nil
}
