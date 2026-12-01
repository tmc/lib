package receipt

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"strings"
)

// ScienceFormatVersion is the wire format for cross-silicon provenance.
const ScienceFormatVersion = "sciencereceipt/v1"

// ScienceReceipt binds a sealed hypothesis attempt to the provenance of its
// baseline and candidate observations. Digests use the format of [DigestBytes].
// Validation checks the pins' syntax. Checking the observations, execution
// profile contents, edge signature and endpoint membership requires the
// pinned artifacts.
type ScienceReceipt struct {
	Format                string          `json:"format"`
	Plugin                string          `json:"plugin"`
	Model                 string          `json:"model"`
	LineageID             string          `json:"lineage_id"`
	AttemptID             string          `json:"attempt_id"`
	SplitSalt             *uint64         `json:"split_salt"`
	SplitCommitment       string          `json:"split_commitment"`
	InputDigest           string          `json:"input_digest"`
	ModelDigest           string          `json:"model_digest"`
	CalibrationEdgeDigest string          `json:"calibration_edge_digest"`
	Baseline              ScienceEndpoint `json:"baseline"`
	Candidate             ScienceEndpoint `json:"candidate"`
}

// ScienceEndpoint identifies the architecture and backend that produced an
// observation and pins the exact execution profile and observation artifacts.
type ScienceEndpoint struct {
	Arch                   string `json:"arch"`
	Backend                string `json:"backend"`
	ExecutionProfileDigest string `json:"execution_profile_digest"`
	ObservationDigest      string `json:"observation_digest"`
}

// Validate checks that the cross-silicon provenance and sealed-attempt pins
// are present and well formed. A salt of zero is valid and must be explicit.
func (r ScienceReceipt) Validate() error {
	if r.Format != ScienceFormatVersion {
		return fmt.Errorf("format %q, want %q", r.Format, ScienceFormatVersion)
	}
	for _, field := range []struct{ name, value string }{
		{"plugin", r.Plugin}, {"model", r.Model}, {"lineage_id", r.LineageID},
		{"attempt_id", r.AttemptID},
		{"baseline.arch", r.Baseline.Arch}, {"baseline.backend", r.Baseline.Backend},
		{"candidate.arch", r.Candidate.Arch}, {"candidate.backend", r.Candidate.Backend},
	} {
		if field.value == "" || field.value != strings.TrimSpace(field.value) {
			return fmt.Errorf("%s must be non-empty and trimmed", field.name)
		}
		if marker, bad := containsHostPath(field.value); bad {
			return fmt.Errorf("%s contains host path %q", field.name, marker)
		}
	}
	if r.Baseline.Arch == r.Candidate.Arch {
		return errors.New("baseline and candidate architectures must differ")
	}
	if r.Baseline.ExecutionProfileDigest == r.Candidate.ExecutionProfileDigest {
		return errors.New("baseline and candidate execution profiles must differ")
	}
	if r.SplitSalt == nil {
		return errors.New("split_salt is missing")
	}
	for _, field := range []struct{ name, value string }{
		{"split_commitment", r.SplitCommitment}, {"input_digest", r.InputDigest},
		{"model_digest", r.ModelDigest}, {"calibration_edge_digest", r.CalibrationEdgeDigest},
		{"baseline.execution_profile_digest", r.Baseline.ExecutionProfileDigest},
		{"baseline.observation_digest", r.Baseline.ObservationDigest},
		{"candidate.execution_profile_digest", r.Candidate.ExecutionProfileDigest},
		{"candidate.observation_digest", r.Candidate.ObservationDigest},
	} {
		if !ValidDigest(field.value) {
			return fmt.Errorf("%s: invalid sha256 digest %q", field.name, field.value)
		}
	}
	return nil
}

// MarshalIndent validates r and encodes it as indented JSON with a trailing newline.
func (r ScienceReceipt) MarshalIndent() ([]byte, error) {
	if err := r.Validate(); err != nil {
		return nil, fmt.Errorf("marshal science receipt: %w", err)
	}
	var buf bytes.Buffer
	enc := json.NewEncoder(&buf)
	enc.SetEscapeHTML(false)
	enc.SetIndent("", "  ")
	if err := enc.Encode(r); err != nil {
		return nil, fmt.Errorf("marshal science receipt: %w", err)
	}
	return buf.Bytes(), nil
}

// ParseScience decodes and validates a cross-silicon receipt. It rejects
// unknown fields and trailing tokens.
func ParseScience(data []byte) (*ScienceReceipt, error) {
	dec := json.NewDecoder(bytes.NewReader(data))
	dec.DisallowUnknownFields()
	var r ScienceReceipt
	if err := dec.Decode(&r); err != nil {
		return nil, fmt.Errorf("parse science receipt: %w", err)
	}
	var extra any
	if err := dec.Decode(&extra); err != io.EOF {
		if err == nil {
			return nil, errors.New("parse science receipt: trailing JSON value")
		}
		return nil, fmt.Errorf("parse science receipt: trailing bytes: %w", err)
	}
	if err := r.Validate(); err != nil {
		return nil, fmt.Errorf("parse science receipt: %w", err)
	}
	return &r, nil
}
