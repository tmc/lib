package contract

import (
	"crypto/sha256"
	"crypto/subtle"
	"encoding/hex"
	"errors"
	"fmt"
	"time"
)

const (
	// ProverLean4 indicates the certificate was machine-checked by Lean 4 with
	// zero sorryAx axioms.
	ProverLean4 = "lean4"

	// ProverStructural indicates the certificate was checked only by the Go
	// structural pre-checker (not by Lean 4).
	ProverStructural = "structural"
)

// ProofCertificate cryptographically binds a verified Tile IR module (and
// optional compiled cubin) to its target architecture, proved clauses, and
// prover metadata.
type ProofCertificate struct {
	KernelName       string    `json:"kernel_name,omitempty"`
	IRSHA256         string    `json:"ir_sha256"`
	CubinSHA256      string    `json:"cubin_sha256,omitempty"`
	TargetArch       string    `json:"target_arch"`
	Clauses          []Clause  `json:"clauses"`
	Prover           string    `json:"prover"`
	ToolchainVersion string    `json:"toolchain_version"`
	ZeroSorryAx      bool      `json:"zero_sorry_ax"`
	VerifiedAt       time.Time `json:"verified_at"`
}

// SHA256Hex returns the lowercase hexadecimal SHA-256 digest of data.
func SHA256Hex(data []byte) string {
	sum := sha256.Sum256(data)
	return hex.EncodeToString(sum[:])
}

// Validate checks the structural invariants of p without verifying digests.
func (p *ProofCertificate) Validate() error {
	if p == nil {
		return errors.New("certificate: nil proof certificate")
	}
	if len(p.IRSHA256) != 64 {
		return fmt.Errorf("certificate: invalid ir_sha256 length %d", len(p.IRSHA256))
	}
	if p.CubinSHA256 != "" && len(p.CubinSHA256) != 64 {
		return fmt.Errorf("certificate: invalid cubin_sha256 length %d", len(p.CubinSHA256))
	}
	if p.TargetArch == "" {
		return errors.New("certificate: target_arch is required")
	}
	switch p.Prover {
	case ProverLean4:
		if !p.ZeroSorryAx {
			return errors.New("certificate: lean4 certificate must assert zero_sorry_ax=true")
		}
	case ProverStructural:
		// Structural pre-check does not assert Lean 4 zero_sorry_ax.
	default:
		return fmt.Errorf("certificate: unsupported prover %q", p.Prover)
	}
	for _, cl := range p.Clauses {
		if !cl.Valid() {
			return fmt.Errorf("certificate: unknown clause %q", cl)
		}
	}
	if p.VerifiedAt.IsZero() {
		return errors.New("certificate: verified_at is zero")
	}
	return nil
}

// VerifyDigest verifies that irBytes and cubinBytes match the digests recorded
// in p. If p.CubinSHA256 is empty and cubinBytes is empty, only irBytes is
// verified; if either is non-empty, both must be present and match.
func (p *ProofCertificate) VerifyDigest(irBytes, cubinBytes []byte) error {
	if err := p.Validate(); err != nil {
		return err
	}
	gotIR := SHA256Hex(irBytes)
	if subtle.ConstantTimeCompare([]byte(gotIR), []byte(p.IRSHA256)) != 1 {
		return fmt.Errorf("certificate: IR SHA-256 mismatch: got %s, want %s", gotIR, p.IRSHA256)
	}
	switch {
	case p.CubinSHA256 == "" && len(cubinBytes) == 0:
		return nil
	case p.CubinSHA256 == "" && len(cubinBytes) > 0:
		return errors.New("certificate: cubin bytes provided but certificate has no cubin_sha256")
	case p.CubinSHA256 != "" && len(cubinBytes) == 0:
		return errors.New("certificate: certificate binds cubin_sha256 but no cubin bytes were provided")
	default:
		gotCubin := SHA256Hex(cubinBytes)
		if subtle.ConstantTimeCompare([]byte(gotCubin), []byte(p.CubinSHA256)) != 1 {
			return fmt.Errorf("certificate: cubin SHA-256 mismatch: got %s, want %s", gotCubin, p.CubinSHA256)
		}
		return nil
	}
}
