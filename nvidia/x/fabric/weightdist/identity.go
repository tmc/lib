package weightdist

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"sort"
	"strings"
)

// BackendFramework matches model_express.p2p.BackendFramework proto enum integers.
type BackendFramework int32

const (
	FrameworkUnknown BackendFramework = 0
	FrameworkVLLM    BackendFramework = 1
	FrameworkSGLang  BackendFramework = 2
	FrameworkTRTLLM  BackendFramework = 3
)

// SourceType matches model_express.p2p.MxSourceType proto enum integers.
type SourceType int32

const (
	SourceWeights           SourceType = 0
	SourceLoRA              SourceType = 1
	SourceCUDAGraph         SourceType = 2
	SourceTorchCompileCache SourceType = 3
	SourceTritonCache       SourceType = 4
	SourceDeepGEMMCache     SourceType = 5
	SourceTileLangCache     SourceType = 6
	SourceCuTeDSLCache      SourceType = 7
	SourceFlashInferCache   SourceType = 8
	SourceTVMFFICache       SourceType = 9
)

// SourceStatus matches model_express.p2p.SourceStatus proto enum integers.
type SourceStatus int32

const (
	StatusUnknown      SourceStatus = 0
	StatusInitializing SourceStatus = 1
	StatusReady        SourceStatus = 2
	StatusStale        SourceStatus = 3
)

// SourceIdentity holds all 17 fields of model_express.p2p.SourceIdentity hashed
// into mx_source_id. The first 11 fields are always included in the canonical
// JSON; the last 6 artifact-compatibility fields are omitted when empty.
type SourceIdentity struct {
	MXVersion               string            `json:"mx_version"`
	SourceType              SourceType        `json:"mx_source_type"`
	ModelName               string            `json:"model_name"`
	BackendFramework        BackendFramework  `json:"backend_framework"`
	TensorParallelSize      uint32            `json:"tensor_parallel_size"`
	PipelineParallelSize    uint32            `json:"pipeline_parallel_size"`
	ExpertParallelSize      uint32            `json:"expert_parallel_size"`
	DType                   string            `json:"dtype"`
	Quantization            string            `json:"quantization"`
	ExtraParameters         map[string]string `json:"extra_parameters"`
	Revision                string            `json:"revision"`
	BackendFrameworkVersion string            `json:"backend_framework_version,omitempty"`
	TorchVersion            string            `json:"torch_version,omitempty"`
	CUDAVersion             string            `json:"cuda_version,omitempty"`
	TritonVersion           string            `json:"triton_version,omitempty"`
	GPUArch                 string            `json:"gpu_arch,omitempty"`
	CompileConfigDigest     string            `json:"compile_config_digest,omitempty"`
}

const workerIDMaxLen = 63

// CanonicalJSON returns the deterministic compact JSON encoding of id matching
// ModelExpress's Rust (source_identity.rs) and Python (source_id.py) encoders.
// String fields are lowercased, ExtraParameters are sorted by original key in
// UTF-8 byte order before lowercasing with first-seen winning on case
// collisions, empty optional artifact fields are omitted, and HTML characters
// ('<', '>', '&') are not escaped.
func CanonicalJSON(id SourceIdentity) ([]byte, error) {
	keys := make([]string, 0, len(id.ExtraParameters))
	for k := range id.ExtraParameters {
		keys = append(keys, k)
	}
	sort.Strings(keys)

	sortedExtra := make(map[string]string, len(keys))
	for _, k := range keys {
		lk := strings.ToLower(k)
		if _, exists := sortedExtra[lk]; !exists {
			sortedExtra[lk] = strings.ToLower(id.ExtraParameters[k])
		}
	}

	payload := map[string]any{
		"mx_version":             strings.ToLower(id.MXVersion),
		"mx_source_type":         int32(id.SourceType),
		"model_name":             strings.ToLower(id.ModelName),
		"backend_framework":      int32(id.BackendFramework),
		"tensor_parallel_size":   id.TensorParallelSize,
		"pipeline_parallel_size": id.PipelineParallelSize,
		"expert_parallel_size":   id.ExpertParallelSize,
		"dtype":                  strings.ToLower(id.DType),
		"quantization":           strings.ToLower(id.Quantization),
		"extra_parameters":       sortedExtra,
		"revision":               strings.ToLower(id.Revision),
	}

	insertNonEmptyLower(payload, "backend_framework_version", id.BackendFrameworkVersion)
	insertNonEmptyLower(payload, "torch_version", id.TorchVersion)
	insertNonEmptyLower(payload, "cuda_version", id.CUDAVersion)
	insertNonEmptyLower(payload, "triton_version", id.TritonVersion)
	insertNonEmptyLower(payload, "gpu_arch", id.GPUArch)
	insertNonEmptyLower(payload, "compile_config_digest", id.CompileConfigDigest)

	var buf bytes.Buffer
	enc := json.NewEncoder(&buf)
	enc.SetEscapeHTML(false)
	if err := enc.Encode(payload); err != nil {
		return nil, fmt.Errorf("encode canonical source identity: %w", err)
	}
	out := bytes.TrimSuffix(buf.Bytes(), []byte("\n"))
	return out, nil
}

func insertNonEmptyLower(m map[string]any, key, value string) {
	if value != "" {
		m[key] = strings.ToLower(value)
	}
}

// ComputeSourceID returns the 16-character lowercase hex SHA-256 mx_source_id
// of id, bit-identical to ModelExpress Rust and Python.
func ComputeSourceID(id SourceIdentity) (string, error) {
	canonical, err := CanonicalJSON(id)
	if err != nil {
		return "", err
	}
	sum := sha256.Sum256(canonical)
	return hex.EncodeToString(sum[:8]), nil
}

// ValidateIdentity checks that id carries the required fields.
func ValidateIdentity(id SourceIdentity) error {
	if id.ModelName == "" {
		return fmt.Errorf("identity.model_name is required: %w", ErrInvalidArgument)
	}
	return nil
}

// ValidateWorkerID validates workerID against the intersection of Kubernetes
// DNS-1123 subdomain and label-value rules: non-empty, at most 63 bytes,
// ASCII lowercase alphanumerics, '-' and '.', with every dot-separated segment
// starting and ending with a lowercase ASCII alphanumeric.
func ValidateWorkerID(workerID string) error {
	if workerID == "" {
		return fmt.Errorf("worker_id is required: %w", ErrInvalidArgument)
	}
	if len(workerID) > workerIDMaxLen {
		return fmt.Errorf("worker_id must be at most %d bytes, got %d: %w", workerIDMaxLen, len(workerID), ErrInvalidArgument)
	}
	for i := 0; i < len(workerID); i++ {
		c := workerID[i]
		if !isLowerAlnum(c) && c != '-' && c != '.' {
			return fmt.Errorf("worker_id may only contain lowercase alphanumerics, '-' and '.', found %q: %w", c, ErrInvalidArgument)
		}
	}
	for _, seg := range strings.Split(workerID, ".") {
		if len(seg) == 0 || !isLowerAlnum(seg[0]) || !isLowerAlnum(seg[len(seg)-1]) {
			return fmt.Errorf("each dot-separated worker_id segment must start and end with a lowercase alphanumeric character: %w", ErrInvalidArgument)
		}
	}
	return nil
}

func isLowerAlnum(b byte) bool {
	return (b >= 'a' && b <= 'z') || (b >= '0' && b <= '9')
}

// Sentinel errors returned by weightdist operations.
var (
	ErrNotFound        = errors.New("weightdist: not found")
	ErrDraining        = errors.New("weightdist: tensor source is draining")
	ErrInvalidArgument = errors.New("weightdist: invalid argument")
)
