package weightipc

import "errors"

// ErrUnsupported is returned when a CUDA operation is attempted on a platform
// without a CUDA driver implementation.
var ErrUnsupported = errors.New("weightipc: CUDA driver unsupported on this platform")

// DevicePtr is a CUDA device virtual address.
type DevicePtr uint64

// IPCHandle is a 64-byte CUDA interprocess memory handle (CUipcMemHandle).
type IPCHandle [64]byte

// Driver abstracts CUDA device, VMM, IPC, and memory copy operations so that
// weightipc can be tested without a physical GPU.
type Driver interface {
	// DeviceUUID returns the canonical UUID string for the CUDA device ordinal.
	DeviceUUID(device int) (string, error)

	// VMMGranularity returns the minimum VMM allocation granularity in bytes.
	VMMGranularity(device int) (int64, error)

	// CreateVMM allocates a physical VMM slab of size bytes on device, exports
	// a shareable POSIX file descriptor, and maps it read-write in the current
	// process for loading weights.
	CreateVMM(device int, size int64) (handle uint64, fd int, ptr DevicePtr, err error)

	// ImportVMM imports a shareable POSIX file descriptor and maps it on device
	// with the requested access mode (AccessReadOnly or AccessReadWrite).
	ImportVMM(device int, fd int, size int64, access Access) (DevicePtr, error)

	// UnmapVMM unmaps and frees the virtual address range at ptr.
	UnmapVMM(ptr DevicePtr, size int64) error

	// ReleaseVMM releases a physical VMM allocation handle.
	ReleaseVMM(handle uint64) error

	// AllocIPC allocates a page-aligned linear device buffer on device and
	// exports its 64-byte CUipcMemHandle.
	AllocIPC(device int, size int64) (ptr DevicePtr, alignedSize int64, handle IPCHandle, err error)

	// FreeIPC frees a buffer allocated by AllocIPC.
	FreeIPC(ptr DevicePtr) error

	// OpenIPC opens an exported CUipcMemHandle on device.
	OpenIPC(device int, handle IPCHandle) (DevicePtr, error)

	// CloseIPC closes a device pointer opened by OpenIPC.
	CloseIPC(ptr DevicePtr) error

	// CopyHtoD copies src from host memory to device pointer dst.
	CopyHtoD(dst DevicePtr, src []byte) error

	// CopyDtoH copies len(dst) bytes from device pointer src to host memory.
	CopyDtoH(dst []byte, src DevicePtr) error
}

// DefaultDriver returns the platform's default CUDA driver implementation.
func DefaultDriver() Driver {
	return defaultDriver()
}
