package weightipc

import (
	"cmp"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
)

const (
	// ProtocolVersion identifies the fetch_state_json manifest schema.
	ProtocolVersion = "weightipc/v1"

	// FetchStateOp is the wire request name sent over AF_UNIX to retrieve a
	// StateManifest and any accompanying SCM_RIGHTS file descriptors.
	FetchStateOp = "fetch_state_json"

	// DefaultAlign aligns every tensor inside a slab to 256 bytes, satisfying
	// Tensor Core and TMA alignment requirements.
	DefaultAlign int64 = 256

	// EnvSocket is the conventional environment variable holding a weightd
	// AF_UNIX socket path.
	EnvSocket = "WEIGHTIPC_SOCKET"

	// EnvManifest is the conventional environment variable holding a
	// StateManifest JSON file path.
	EnvManifest = "WEIGHTIPC_MANIFEST"
)

// Mode selects how GPU memory handles are shared between server and clients.
type Mode string

const (
	// ModeVMM shares a CUDA VMM physical allocation via a POSIX file descriptor
	// sent over an AF_UNIX socket with SCM_RIGHTS. Clients map it read-only by
	// default.
	ModeVMM Mode = "vmm"

	// ModeIPC shares a page-aligned linear device allocation via a base64-encoded
	// 64-byte CUipcMemHandle.
	ModeIPC Mode = "ipc"
)

// Access describes the requested memory protection for mapped VMM slabs.
type Access string

const (
	// AccessReadOnly maps VMM slabs with CU_MEM_ACCESS_FLAGS_PROT_READ.
	AccessReadOnly Access = "ro"

	// AccessReadWrite maps VMM slabs with CU_MEM_ACCESS_FLAGS_PROT_READWRITE.
	AccessReadWrite Access = "rw"
)

// StateManifest is the language-neutral JSON payload returned by
// fetch_state_json and written to manifest files. It is compatible with both
// the Go Server and external daemons (such as a Python weight cache daemon).
type StateManifest struct {
	Version       string       `json:"version"`
	ModelID       string       `json:"model_id"`
	DeviceUUID    string       `json:"device_uuid,omitempty"`
	DeviceOrdinal int          `json:"device_ordinal"`
	Mode          Mode         `json:"mode"`
	Access        Access       `json:"access"`
	SlabBytes     int64        `json:"slab_bytes"`
	DataBytes     int64        `json:"data_bytes,omitempty"`
	SlabSHA256    string       `json:"slab_sha256,omitempty"`
	AlignBytes    int64        `json:"align_bytes,omitempty"`
	IPCHandleB64  string       `json:"ipc_handle_b64,omitempty"`
	Slabs         []SlabDesc   `json:"slabs,omitempty"`
	Tensors       []TensorDesc `json:"tensors"`
}

// SlabDesc describes one contiguous GPU memory slab exported by a daemon.
type SlabDesc struct {
	Index        int    `json:"index"`
	Mode         Mode   `json:"mode,omitempty"`
	Access       Access `json:"access,omitempty"`
	SlabBytes    int64  `json:"slab_bytes"`
	DataBytes    int64  `json:"data_bytes,omitempty"`
	Granularity  int64  `json:"granularity,omitempty"`
	SlabSHA256   string `json:"slab_sha256,omitempty"`
	IPCHandleB64 string `json:"ipc_handle_b64,omitempty"`
	FDIndex      int    `json:"fd_index,omitempty"`
}

// TensorDesc describes one tensor's placement inside a slab or device catalog.
type TensorDesc struct {
	Name      string    `json:"name"`
	Dtype     string    `json:"dtype"`
	Shape     []int     `json:"shape"`
	SlabIndex int       `json:"slab_index"`
	Offset    int64     `json:"offset"`
	NBytes    int64     `json:"nbytes"`
	SHA256    string    `json:"sha256,omitempty"`
	Addr      DevicePtr `json:"addr,omitempty"`
	DeviceID  int       `json:"device_id,omitempty"`
	MemType   MemType   `json:"mem_type,omitempty"`
}

// effectiveSlabs returns the normalized slab list for m. If m.Slabs is empty,
// a single slab is synthesized from the top-level fields.
func (m *StateManifest) effectiveSlabs() []SlabDesc {
	if len(m.Slabs) > 0 {
		out := make([]SlabDesc, len(m.Slabs))
		for i, s := range m.Slabs {
			if s.Mode == "" {
				s.Mode = m.Mode
			}
			if s.Access == "" {
				s.Access = m.Access
			}
			if s.Access == "" {
				s.Access = AccessReadOnly
			}
			if s.SlabSHA256 == "" && len(m.Slabs) == 1 {
				s.SlabSHA256 = m.SlabSHA256
			}
			if s.IPCHandleB64 == "" && len(m.Slabs) == 1 {
				s.IPCHandleB64 = m.IPCHandleB64
			}
			if s.DataBytes == 0 && len(m.Slabs) == 1 && m.DataBytes > 0 {
				s.DataBytes = m.DataBytes
			}
			out[i] = s
		}
		return out
	}
	access := m.Access
	if access == "" {
		access = AccessReadOnly
	}
	return []SlabDesc{{
		Index:        0,
		Mode:         m.Mode,
		Access:       access,
		SlabBytes:    m.SlabBytes,
		DataBytes:    m.DataBytes,
		SlabSHA256:   m.SlabSHA256,
		IPCHandleB64: m.IPCHandleB64,
		FDIndex:      0,
	}}
}

// Validate checks manifest invariants fail-closed before mapping or slicing
// device pointers.
func (m *StateManifest) Validate() error {
	if m == nil {
		return errors.New("weightipc: nil manifest")
	}
	if m.Version != ProtocolVersion {
		return fmt.Errorf("weightipc: unsupported version %q (want %q)", m.Version, ProtocolVersion)
	}
	if m.DeviceOrdinal < 0 {
		return fmt.Errorf("weightipc: negative device_ordinal %d", m.DeviceOrdinal)
	}
	if m.Mode != "" && m.Mode != ModeVMM && m.Mode != ModeIPC {
		return fmt.Errorf("weightipc: unsupported mode %q", m.Mode)
	}
	if m.Access != "" && m.Access != AccessReadOnly && m.Access != AccessReadWrite {
		return fmt.Errorf("weightipc: unsupported access %q", m.Access)
	}
	align := m.AlignBytes
	if align == 0 {
		align = DefaultAlign
	}
	if align < 0 {
		return fmt.Errorf("weightipc: negative align_bytes %d", align)
	}

	slabs := m.effectiveSlabs()
	if len(slabs) == 0 {
		return errors.New("weightipc: manifest has no slabs")
	}
	for i, s := range slabs {
		if s.Index != i {
			return fmt.Errorf("weightipc: slab %d has index %d", i, s.Index)
		}
		if s.Mode != ModeVMM && s.Mode != ModeIPC {
			return fmt.Errorf("weightipc: slab %d has unsupported mode %q", i, s.Mode)
		}
		if s.Access != AccessReadOnly && s.Access != AccessReadWrite {
			return fmt.Errorf("weightipc: slab %d has unsupported access %q", i, s.Access)
		}
		if s.SlabBytes <= 0 {
			return fmt.Errorf("weightipc: slab %d slab_bytes must be > 0, got %d", i, s.SlabBytes)
		}
		if s.DataBytes < 0 || s.DataBytes > s.SlabBytes {
			return fmt.Errorf("weightipc: slab %d data_bytes %d out of range [0, %d]", i, s.DataBytes, s.SlabBytes)
		}
		if s.Mode == ModeIPC {
			if _, err := ParseIPCHandleBase64(s.IPCHandleB64); err != nil {
				return fmt.Errorf("weightipc: slab %d: %w", i, err)
			}
		}
		if s.Mode == ModeVMM && s.FDIndex < 0 {
			return fmt.Errorf("weightipc: slab %d has negative fd_index %d", i, s.FDIndex)
		}
	}

	seen := make(map[string]struct{}, len(m.Tensors))
	type byteRange struct {
		name  string
		start int64
		end   int64
	}
	rwRanges := make(map[int][]byteRange)

	for _, t := range m.Tensors {
		if t.Name == "" {
			return errors.New("weightipc: tensor has empty name")
		}
		if _, dup := seen[t.Name]; dup {
			return fmt.Errorf("weightipc: duplicate tensor %q", t.Name)
		}
		seen[t.Name] = struct{}{}
		if t.SlabIndex < 0 || t.SlabIndex >= len(slabs) {
			return fmt.Errorf("weightipc: tensor %q slab_index %d out of range [0, %d)", t.Name, t.SlabIndex, len(slabs))
		}
		slab := slabs[t.SlabIndex]
		if t.Offset < 0 || t.NBytes < 0 {
			return fmt.Errorf("weightipc: tensor %q has negative offset %d or nbytes %d", t.Name, t.Offset, t.NBytes)
		}
		if t.Offset%align != 0 {
			return fmt.Errorf("weightipc: tensor %q offset %d is not aligned to %d bytes", t.Name, t.Offset, align)
		}
		if t.Offset > slab.SlabBytes || t.NBytes > slab.SlabBytes-t.Offset {
			return fmt.Errorf("weightipc: tensor %q range [%d, +%d) exceeds slab %d size %d",
				t.Name, t.Offset, t.NBytes, t.SlabIndex, slab.SlabBytes)
		}
		if slab.Access == AccessReadWrite && t.NBytes > 0 {
			rwRanges[t.SlabIndex] = append(rwRanges[t.SlabIndex], byteRange{
				name:  t.Name,
				start: t.Offset,
				end:   t.Offset + t.NBytes,
			})
		}
	}

	// Reject overlapping writable tensor regions.
	for slabIdx, ranges := range rwRanges {
		slices.SortFunc(ranges, func(a, b byteRange) int {
			if c := cmp.Compare(a.start, b.start); c != 0 {
				return c
			}
			return cmp.Compare(a.end, b.end)
		})
		for i := 1; i < len(ranges); i++ {
			prev, cur := ranges[i-1], ranges[i]
			if cur.start < prev.end {
				return fmt.Errorf("weightipc: writable slab %d has overlapping tensors %q [%d,%d) and %q [%d,%d)",
					slabIdx, prev.name, prev.start, prev.end, cur.name, cur.start, cur.end)
			}
		}
	}
	return nil
}

// ParseIPCHandleBase64 decodes a base64-encoded 64-byte CUipcMemHandle.
func ParseIPCHandleBase64(s string) (IPCHandle, error) {
	trimmed := strings.TrimSpace(s)
	if trimmed == "" {
		return IPCHandle{}, errors.New("empty ipc_handle_b64")
	}
	raw, err := base64.StdEncoding.DecodeString(trimmed)
	if err != nil {
		return IPCHandle{}, fmt.Errorf("decode ipc_handle_b64: %w", err)
	}
	if len(raw) != len(IPCHandle{}) {
		return IPCHandle{}, fmt.Errorf("ipc_handle_b64 decoded to %d bytes, want %d", len(raw), len(IPCHandle{}))
	}
	var h IPCHandle
	copy(h[:], raw)
	return h, nil
}

// Base64 returns the standard base64 encoding of h.
func (h IPCHandle) Base64() string {
	return base64.StdEncoding.EncodeToString(h[:])
}

// RoundUp rounds n up to the next multiple of align.
func RoundUp(n, align int64) (int64, error) {
	if align <= 0 {
		return 0, fmt.Errorf("weightipc: align must be > 0, got %d", align)
	}
	if n < 0 {
		return 0, fmt.Errorf("weightipc: size must be >= 0, got %d", n)
	}
	if n == 0 {
		return 0, nil
	}
	rem := n % align
	if rem == 0 {
		return n, nil
	}
	pad := align - rem
	if n > math.MaxInt64-pad {
		return 0, fmt.Errorf("weightipc: rounding %d to %d overflows int64", n, align)
	}
	return n + pad, nil
}

// WriteManifest atomically writes m as JSON to path with mode 0600.
func WriteManifest(path string, m *StateManifest) error {
	if err := m.Validate(); err != nil {
		return err
	}
	data, err := json.MarshalIndent(m, "", "  ")
	if err != nil {
		return fmt.Errorf("weightipc: encode manifest: %w", err)
	}
	data = append(data, '\n')
	dir := filepath.Dir(path)
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return fmt.Errorf("weightipc: mkdir %s: %w", dir, err)
	}
	tmp, err := os.CreateTemp(dir, ".weightipc-manifest-*.tmp")
	if err != nil {
		return fmt.Errorf("weightipc: create temp manifest: %w", err)
	}
	tmpPath := tmp.Name()
	cleanup := true
	defer func() {
		if cleanup {
			_ = os.Remove(tmpPath)
		}
	}()
	if err := tmp.Chmod(0o600); err != nil {
		_ = tmp.Close()
		return fmt.Errorf("weightipc: chmod temp manifest: %w", err)
	}
	if _, err := tmp.Write(data); err != nil {
		_ = tmp.Close()
		return fmt.Errorf("weightipc: write temp manifest: %w", err)
	}
	if err := tmp.Close(); err != nil {
		return fmt.Errorf("weightipc: close temp manifest: %w", err)
	}
	if err := os.Rename(tmpPath, path); err != nil {
		return fmt.Errorf("weightipc: rename manifest: %w", err)
	}
	cleanup = false
	return nil
}

// ReadManifest reads and validates a StateManifest JSON file from path.
func ReadManifest(path string) (*StateManifest, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("weightipc: read manifest %s: %w", path, err)
	}
	var m StateManifest
	if err := json.Unmarshal(data, &m); err != nil {
		return nil, fmt.Errorf("weightipc: decode manifest %s: %w", path, err)
	}
	if err := m.Validate(); err != nil {
		return nil, err
	}
	return &m, nil
}
