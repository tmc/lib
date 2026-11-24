package handoff

import (
	"encoding/json"
	"errors"
	"fmt"
	"sync"

	"golang.org/x/sys/unix"
)

const (
	// ManifestVersion is the wire format version of [Manifest].
	ManifestVersion = 1

	// EnvControlFD is the environment variable carrying the inherited control
	// socket file descriptor number from parent to child.
	EnvControlFD = "CUDA_HANDOFF_FD"

	// EnvParentPID is the environment variable carrying the parent process ID
	// expected by the child during handoff adoption.
	EnvParentPID = "CUDA_HANDOFF_PPID"
)

var (
	// ErrVACollision reports that a [RequireSameVA] slab could not be reserved
	// at its original virtual address.
	ErrVACollision = errors.New("handoff: virtual address collision")

	// ErrDeviceMismatch reports that the target device ordinal or UUID does not
	// match the handoff manifest.
	ErrDeviceMismatch = errors.New("handoff: device mismatch")

	// ErrGranularityMismatch reports that a slab's size or granularity does not
	// match the target device's VMM granularity.
	ErrGranularityMismatch = errors.New("handoff: granularity mismatch")

	// ErrFDCountMismatch reports that the number of file descriptors received
	// via SCM_RIGHTS does not match the manifest.
	ErrFDCountMismatch = errors.New("handoff: fd count mismatch")

	// ErrInvalidManifest reports a corrupt, unsupported, or invalid manifest.
	ErrInvalidManifest = errors.New("handoff: invalid manifest")

	// ErrUpgradeInProgress reports that [Upgrader.Upgrade] is already running.
	ErrUpgradeInProgress = errors.New("handoff: upgrade already in progress")

	// ErrClosed reports an operation on a closed [Upgrader].
	ErrClosed = errors.New("handoff: upgrader closed")

	// ErrAlreadyReady reports that [Upgrader.Ready] was called more than once.
	ErrAlreadyReady = errors.New("handoff: already ready")

	// ErrChildExited reports that the child process exited before signaling ready.
	ErrChildExited = errors.New("handoff: child exited before ready")
)

// SlabMode controls whether a VMM slab must map at its original virtual address.
type SlabMode int

const (
	// RequireSameVA requires the child to reserve the exact BaseVA from the
	// parent. If the driver cannot satisfy the reservation, adoption fails closed.
	RequireSameVA SlabMode = iota

	// AllowRelocate treats BaseVA as a hint and accepts a different virtual
	// address if the original range is occupied.
	AllowRelocate
)

// String returns the canonical name of m.
func (m SlabMode) String() string {
	switch m {
	case RequireSameVA:
		return "require_same_va"
	case AllowRelocate:
		return "allow_relocate"
	default:
		return fmt.Sprintf("SlabMode(%d)", int(m))
	}
}

// MarshalJSON encodes m as its canonical string name.
func (m SlabMode) MarshalJSON() ([]byte, error) {
	switch m {
	case RequireSameVA, AllowRelocate:
		return json.Marshal(m.String())
	default:
		return nil, fmt.Errorf("handoff: unknown slab mode %d", int(m))
	}
}

// UnmarshalJSON decodes m from its canonical string name.
func (m *SlabMode) UnmarshalJSON(b []byte) error {
	var s string
	if err := json.Unmarshal(b, &s); err != nil {
		return err
	}
	switch s {
	case "", "require_same_va":
		*m = RequireSameVA
	case "allow_relocate":
		*m = AllowRelocate
	default:
		return fmt.Errorf("handoff: unknown slab mode %q", s)
	}
	return nil
}

// SlabAccess controls the GPU page protection applied to a mapped VMM slab.
type SlabAccess int

const (
	// AccessReadOnly maps the slab with PROT_READ only (default for weight slabs).
	AccessReadOnly SlabAccess = iota

	// AccessReadWrite maps the slab with PROT_READ|PROT_WRITE (for KV-cache pools).
	AccessReadWrite
)

// String returns the canonical name of a.
func (a SlabAccess) String() string {
	switch a {
	case AccessReadOnly:
		return "read_only"
	case AccessReadWrite:
		return "read_write"
	default:
		return fmt.Sprintf("SlabAccess(%d)", int(a))
	}
}

// MarshalJSON encodes a as its canonical string name.
func (a SlabAccess) MarshalJSON() ([]byte, error) {
	switch a {
	case AccessReadOnly, AccessReadWrite:
		return json.Marshal(a.String())
	default:
		return nil, fmt.Errorf("handoff: unknown slab access %d", int(a))
	}
}

// UnmarshalJSON decodes a from its canonical string name.
func (a *SlabAccess) UnmarshalJSON(b []byte) error {
	var s string
	if err := json.Unmarshal(b, &s); err != nil {
		return err
	}
	switch s {
	case "", "read_only":
		*a = AccessReadOnly
	case "read_write":
		*a = AccessReadWrite
	default:
		return fmt.Errorf("handoff: unknown slab access %q", s)
	}
	return nil
}

// SlabSpec describes a resident CUDA VMM memory slab to hand off to a child.
type SlabSpec struct {
	Name          string     `json:"name"`
	DeviceOrdinal int        `json:"device_ordinal"`
	DeviceUUID    string     `json:"device_uuid"`
	BaseVA        uint64     `json:"base_va"`
	Size          uint64     `json:"size"`
	Granularity   uint64     `json:"granularity"`
	Mode          SlabMode   `json:"mode"`
	Access        SlabAccess `json:"access"`
	SHA256        string     `json:"sha256,omitempty"`
	FD            int        `json:"-"`
}

// MappedSlab represents a VMM slab adopted and mapped by a child process.
// Call [MappedSlab.Close] when finished to unmap the VA range, free the VA
// reservation, and close the duplicated POSIX FD.
type MappedSlab struct {
	Name          string
	DeviceOrdinal int
	DeviceUUID    string
	BaseVA        uint64
	RequestedVA   uint64
	Size          uint64
	Granularity   uint64
	Mode          SlabMode
	Access        SlabAccess
	SHA256        string
	FD            int

	mu     sync.Mutex
	closed bool
	vmm    VMM
}

// Close unmaps the slab, frees its VA reservation, and closes its duplicated
// POSIX FD. Close is safe to call multiple times.
func (s *MappedSlab) Close() error {
	s.mu.Lock()
	if s.closed {
		s.mu.Unlock()
		return nil
	}
	s.closed = true
	vmm := s.vmm
	va := s.BaseVA
	size := s.Size
	fd := s.FD
	s.FD = -1
	s.mu.Unlock()

	var errs []error
	if vmm != nil && va != 0 && size > 0 {
		if err := vmm.Unmap(va, size); err != nil {
			errs = append(errs, fmt.Errorf("handoff: unmap slab %q: %w", s.Name, err))
		}
		if err := vmm.AddressFree(va, size); err != nil {
			errs = append(errs, fmt.Errorf("handoff: free va for slab %q: %w", s.Name, err))
		}
	}
	if fd >= 0 {
		if err := unix.Close(fd); err != nil {
			errs = append(errs, fmt.Errorf("handoff: close fd for slab %q: %w", s.Name, err))
		}
	}
	return errors.Join(errs...)
}

// ListenerSpec describes a network listener handed off to a child process.
type ListenerSpec struct {
	Name    string `json:"name"`
	Network string `json:"network"`
	Addr    string `json:"addr"`
	FD      int    `json:"-"`
}

// Manifest is the JSON wire payload transferred alongside SCM_RIGHTS FDs.
type Manifest struct {
	Version      int            `json:"version"`
	RunID        string         `json:"run_id"`
	GenerationID uint64         `json:"generation_id"`
	ParentPID    int            `json:"parent_pid"`
	Listeners    []ListenerSpec `json:"listeners,omitempty"`
	Slabs        []SlabSpec     `json:"slabs,omitempty"`
}

// VMM abstracts the CUDA Virtual Memory Management driver operations required
// to import, reserve, map, protect, and release GPU memory slabs.
type VMM interface {
	DeviceUUID(deviceOrdinal int) (string, error)
	Granularity(deviceOrdinal int) (uint64, error)
	ImportPOSIXFD(fd int) (uint64, error)
	AddressReserve(size, alignment, requestedBaseVA uint64) (uint64, error)
	Map(va, size, handle uint64) error
	SetAccess(va, size uint64, deviceOrdinal int, access SlabAccess) error
	Unmap(va, size uint64) error
	AddressFree(va, size uint64) error
	ReleaseHandle(handle uint64) error
}
