package ckpt

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"strings"
	"sync"
	"time"
)

// DraftPrefix is the tensor name prefix isolating speculative draft tensors
// from main-model tensors in a shared manifest.
const DraftPrefix = "mx_draft::"

// IsDraftTensor reports whether name carries [DraftPrefix].
func IsDraftTensor(name string) bool {
	return strings.HasPrefix(name, DraftPrefix)
}

// DraftGate holds main-model source publication until [DraftGate.Release] is
// called or the configured grace duration elapses after [DraftGate.Arm].
// A non-positive grace disables expiry so the gate stays closed until Release.
//
// The zero value is not usable; construct one with [NewDraftGate].
type DraftGate struct {
	mu       sync.Mutex
	grace    time.Duration
	now      func() time.Time
	armed    bool
	deadline time.Time
	released bool
}

// NewDraftGate returns a DraftGate that opens upon Release or once grace has
// elapsed after Arm. If grace <= 0, expiry is disabled. If now is nil,
// [time.Now] is used.
func NewDraftGate(grace time.Duration, now func() time.Time) *DraftGate {
	if now == nil {
		now = time.Now
	}
	return &DraftGate{grace: grace, now: now}
}

// Arm starts the grace timer if grace > 0. Calling Arm on a gate with
// grace <= 0 leaves expiry disabled.
func (g *DraftGate) Arm() {
	g.mu.Lock()
	defer g.mu.Unlock()
	if g.grace > 0 {
		g.armed = true
		g.deadline = g.now().Add(g.grace)
	}
}

// Release opens the gate immediately.
func (g *DraftGate) Release() {
	g.mu.Lock()
	defer g.mu.Unlock()
	g.released = true
}

// Open reports whether main-model publication may proceed.
func (g *DraftGate) Open() bool {
	g.mu.Lock()
	defer g.mu.Unlock()
	if g.released {
		return true
	}
	if !g.armed {
		return false
	}
	return !g.now().Before(g.deadline)
}

// DraftNamespace returns a deterministic "mx_draft::<32-hex>::" prefix
// isolating draft tensor names from main-model tensors in a shared manifest.
// identityHash and draftClass must be non-empty.
func DraftNamespace(identityHash, draftClass, version, uri string) (string, error) {
	if identityHash == "" {
		return "", errors.New("ckpt: draft namespace requires non-empty identityHash")
	}
	if draftClass == "" {
		return "", errors.New("ckpt: draft namespace requires non-empty draftClass")
	}
	// Fields are declared in alphabetical JSON key order so encoding matches
	// canonical sort_keys=True, separators=(",",":") JSON without HTML escaping.
	payload := struct {
		DraftClass   string `json:"draft_class"`
		IdentityHash string `json:"identity_hash"`
		URI          string `json:"uri"`
		Version      string `json:"version"`
	}{
		DraftClass:   draftClass,
		IdentityHash: identityHash,
		URI:          uri,
		Version:      version,
	}
	var buf bytes.Buffer
	enc := json.NewEncoder(&buf)
	enc.SetEscapeHTML(false)
	if err := enc.Encode(payload); err != nil {
		return "", err
	}
	raw := bytes.TrimSuffix(buf.Bytes(), []byte("\n"))
	sum := sha256.Sum256(raw)
	return DraftPrefix + hex.EncodeToString(sum[:16]) + "::", nil
}
