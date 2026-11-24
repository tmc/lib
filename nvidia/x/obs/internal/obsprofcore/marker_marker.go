package obsprofcore

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"strings"
)

// Prefix identifies version 1 application metadata in an NVTX message.
const Prefix = "cudaprof:v1 "

const prefixV2 = "cudaprof:v2 "

// ErrNotMarker reports an NVTX message without the application marker prefix.
var ErrNotMarker = errors.New("not an application marker")

// Metadata describes application state observed through explicit instrumentation.
// Phase is required: prefill or decode, with cleanup also supported by v2.
// Version3 describes components separately from model tokens and caches.
// Version 2 requires RequestID and Role. Nil optional fields mean
// that the application did not supply a value; they do not imply zero or false.
// Operation is an application-defined name, not an inferred kernel identity.
type Metadata struct {
	// Component and its coordinates are available only in version3. Model token
	// and cache fields are not applicable and forbidden in that schema.
	Component  *ComponentContract `json:"component,omitempty"`
	Invocation *int               `json:"invocation,omitempty"`
	Batch      *int               `json:"batch,omitempty"`
	Root       *int               `json:"root,omitempty"`
	RootCount  *int               `json:"root_count,omitempty"`

	// Version is 0 or 1 for legacy metadata, 2 for model requests, or 3 for components.
	Version   int    `json:"marker_version,omitempty"`
	RequestID string `json:"request_id,omitempty"`
	Role      string `json:"role,omitempty"`
	Boundary  string `json:"boundary,omitempty"`
	// ExecutionUnit declares the unit of the optional cumulative counter.
	ExecutionUnit string `json:"execution_unit,omitempty"`
	// Executions counts cumulative successful application executions in this
	// request, including prefill, with ExecutionUnit logical_forward. Each
	// successful logical model forward counts once. Tracing callbacks and failed
	// calls are excluded; these are not GPU completion or kernel counts.
	Executions      *int    `json:"executions,omitempty"`
	Phase           string  `json:"phase"`
	Event           string  `json:"event,omitempty"`
	Token           *int    `json:"token,omitempty"`
	Layer           *int    `json:"layer,omitempty"`
	Operation       string  `json:"operation,omitempty"`
	DType           *string `json:"dtype,omitempty"`
	CacheLength     *int    `json:"cache_length,omitempty"`
	Lookahead       *bool   `json:"lookahead,omitempty"`
	Materialization *bool   `json:"materialization,omitempty"`
	DraftTokens     *int    `json:"draft_tokens,omitempty"`
	AcceptedTokens  *int    `json:"accepted_tokens,omitempty"`
	SpecAlgo        string  `json:"spec_algo,omitempty"`
	SpecStage       string  `json:"spec_stage,omitempty"`
}

// Encode validates m and returns an NVTX message.
func Encode(m Metadata) (string, error) {
	if err := validateMarker(m); err != nil {
		return "", err
	}
	prefix := Prefix
	if m.Version == 2 {
		prefix = prefixV2
	}
	if m.Version == 3 {
		prefix = prefixV3
	}
	// The wire prefix carries the version; JSON receipts retain it separately.
	m.Version = 0
	b, err := json.Marshal(m)
	if err != nil {
		return "", fmt.Errorf("encode marker: %w", err)
	}
	return prefix + string(b), nil
}

// Parse reads an application marker from the original NVTX message. It rejects
// unknown fields, duplicate fields, unsupported versions, and trailing data.
// Callers must retain the original message separately for capture identity.
func ParseMarker(message string) (Metadata, error) {
	var m Metadata
	prefix := Prefix
	version := 1
	if strings.HasPrefix(message, prefixV2) {
		prefix, version = prefixV2, 2
	}
	if strings.HasPrefix(message, prefixV3) {
		prefix, version = prefixV3, 3
	}
	if !strings.HasPrefix(message, prefix) {
		if strings.HasPrefix(message, "cudaprof:") {
			return m, errors.New("parse marker: unsupported version")
		}
		return m, ErrNotMarker
	}
	body := strings.TrimPrefix(message, prefix)
	// Reject duplicate keys instead of silently accepting the last observation.
	dec := json.NewDecoder(strings.NewReader(body))
	t, err := dec.Token()
	if err != nil || t != json.Delim('{') {
		return m, errors.New("parse marker: expected object")
	}
	seen := make(map[string]bool)
	for dec.More() {
		t, err := dec.Token()
		if err != nil {
			return m, fmt.Errorf("parse marker: %w", err)
		}
		key, ok := t.(string)
		if !ok || seen[key] {
			return m, errors.New("parse marker: duplicate or invalid field")
		}
		switch key {
		case "request_id", "role", "boundary", "executions", "execution_unit":
			if version != 2 && version != 3 {
				return m, fmt.Errorf("parse marker: unknown field %q", key)
			}
		case "component", "invocation", "batch", "root", "root_count":
			if version != 3 {
				return m, fmt.Errorf("parse marker: unknown field %q", key)
			}
		case "phase", "token", "layer", "operation", "dtype", "cache_length", "lookahead", "materialization", "event",
			"draft_tokens", "accepted_tokens", "spec_algo", "spec_stage":
		default:
			return m, fmt.Errorf("parse marker: unknown field %q", key)
		}
		seen[key] = true
		var value json.RawMessage
		if err := dec.Decode(&value); err != nil {
			return m, fmt.Errorf("parse marker: %w", err)
		}
		if key == "component" {
			if err := validateComponentJSON(value); err != nil {
				return m, fmt.Errorf("parse marker: %w", err)
			}
		}
		if bytes.Equal(bytes.TrimSpace(value), []byte("null")) {
			return m, fmt.Errorf("parse marker: null field %q", key)
		}
	}
	if _, err := dec.Token(); err != nil {
		return m, fmt.Errorf("parse marker: %w", err)
	}
	dec = json.NewDecoder(strings.NewReader(body))
	dec.DisallowUnknownFields()
	if err := dec.Decode(&m); err != nil {
		return Metadata{}, fmt.Errorf("parse marker: %w", err)
	}
	var extra any
	if err := dec.Decode(&extra); err != io.EOF {
		return Metadata{}, errors.New("parse marker: trailing data")
	}
	m.Version = version
	if err := validateMarker(m); err != nil {
		return Metadata{}, err
	}
	return m, nil
}

func validateMarker(m Metadata) error {
	if m.Version == 3 {
		return validateComponent(m)
	}
	if m.Component != nil || m.Invocation != nil || m.Batch != nil || m.Root != nil || m.RootCount != nil {
		return errors.New("component metadata requires marker version 3")
	}
	if m.Version != 0 && m.Version != 1 && m.Version != 2 {
		return errors.New("marker version must be 1, 2 or 3")
	}
	if m.Version != 2 && (m.RequestID != "" || m.Role != "" || m.Boundary != "" || m.Executions != nil || m.ExecutionUnit != "") {
		return errors.New("request metadata requires marker version 2")
	}
	if m.Version == 2 {
		if strings.TrimSpace(m.RequestID) == "" {
			return errors.New("marker request id must be nonempty")
		}
		if m.Role != "warmup" && m.Role != "measured" && m.Role != "control" {
			return errors.New("marker role must be warmup, measured or control")
		}
		if m.Boundary != "" && m.Boundary != "submission" && m.Boundary != "completion" && m.Boundary != "consumer_delivery" {
			return errors.New("marker boundary must be submission, completion or consumer_delivery")
		}
		if m.ExecutionUnit != "" && m.ExecutionUnit != "logical_forward" {
			return errors.New("marker execution unit must be logical_forward")
		}
		if m.Executions != nil && m.ExecutionUnit != "logical_forward" {
			return errors.New("marker executions require logical_forward unit")
		}
		if m.Executions != nil && *m.Executions < 0 {
			return errors.New("marker executions must be nonnegative")
		}
	}
	if m.Event != "" && m.Event != "delivered" && m.Event != "eos" && m.Event != "token_limit" && !(m.Version == 2 && (m.Event == "request_start" || m.Event == "request_end")) {
		return errors.New("marker event is unsupported for this version")
	}
	if m.Event != "" && m.Event != "request_start" && m.Event != "request_end" && m.Token == nil {
		return errors.New("marker event requires token")
	}
	if m.Phase != "prefill" && m.Phase != "decode" && m.Phase != "draft" && m.Phase != "verify" && m.Phase != "rollback" && !(m.Version == 2 && m.Phase == "cleanup") {
		return errors.New("marker phase is unsupported for this version")
	}
	if m.DraftTokens != nil && *m.DraftTokens < 0 {
		return errors.New("marker draft_tokens must be nonnegative")
	}
	if m.AcceptedTokens != nil && *m.AcceptedTokens < 0 {
		return errors.New("marker accepted_tokens must be nonnegative")
	}
	if m.SpecStage != "" && m.SpecStage != "draft" && m.SpecStage != "verify" && m.SpecStage != "rollback" {
		return errors.New("marker spec_stage must be draft, verify or rollback")
	}
	if m.Token != nil && *m.Token < 0 {
		return errors.New("marker token must be nonnegative")
	}
	if m.Layer != nil && *m.Layer < 0 {
		return errors.New("marker layer must be nonnegative")
	}
	if m.DType != nil && strings.TrimSpace(*m.DType) == "" {
		return errors.New("marker dtype must be nonempty")
	}
	if m.CacheLength != nil && *m.CacheLength < 0 {
		return errors.New("marker cache length must be nonnegative")
	}
	return nil
}

// ParseRange parses a timeline range name, which may prepend an NVTX domain
// followed by a slash. A domain-qualified name retains the same semantics as
// its original message. Ordinary range names return ErrNotMarker.
func ParseRange(name string) (Metadata, error) {
	if strings.HasPrefix(name, "cudaprof:") {
		return ParseMarker(name)
	}
	if i := strings.Index(name, "/cudaprof:"); i >= 0 {
		return ParseMarker(name[i+1:])
	}
	return Metadata{}, ErrNotMarker
}
