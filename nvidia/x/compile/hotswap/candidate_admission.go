package hotswap

import (
	"context"
	"errors"

	"github.com/tmc/lib/nvidia/x/host/receipt"
)

// ErrAdmission identifies a candidate refused before acquiring a GPU lease.
var ErrAdmission = errors.New("candidate admission refused")

// AdmissionCandidate is the exact compilation and selected baseline for an
// admission check. CUBIN is a detached copy of the image.
type AdmissionCandidate struct {
	Baseline State
	// Geometry is a detached copy of an active fixed launch override.
	Geometry *LaunchGeometry
	Entry    string
	PTX      string
	CUBIN    []byte
}

// CandidateAdmission verifies a prepared candidate before it can load. On
// success it returns the accepted receipt's SHA-256 identity. The service
// checks the baseline generation and settings again before acquiring a lease.
type CandidateAdmission func(context.Context, AdmissionCandidate) (string, error)

func compilationDigest(c *Compilation) string {
	if b, err := c.CUBIN(); err == nil {
		return receipt.DigestBytes(b)
	}
	return ""
}
