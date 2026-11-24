//go:build !linux

package handoff

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/cuda"
)

// DefaultVMM returns a [VMM] that reports [cuda.ErrUnsupported] on non-Linux
// platforms.
func DefaultVMM() VMM { return unsupportedVMM{} }

type unsupportedVMM struct{}

func errUnsupportedVMM(op string) error {
	return fmt.Errorf("handoff: %s requires linux cuda vmm: %w", op, cuda.ErrUnsupported)
}

func (unsupportedVMM) DeviceUUID(int) (string, error) {
	return "", errUnsupportedVMM("DeviceUUID")
}

func (unsupportedVMM) Granularity(int) (uint64, error) {
	return 0, errUnsupportedVMM("Granularity")
}

func (unsupportedVMM) ImportPOSIXFD(int) (uint64, error) {
	return 0, errUnsupportedVMM("ImportPOSIXFD")
}

func (unsupportedVMM) AddressReserve(uint64, uint64, uint64) (uint64, error) {
	return 0, errUnsupportedVMM("AddressReserve")
}

func (unsupportedVMM) Map(uint64, uint64, uint64) error {
	return errUnsupportedVMM("Map")
}

func (unsupportedVMM) SetAccess(uint64, uint64, int, SlabAccess) error {
	return errUnsupportedVMM("SetAccess")
}

func (unsupportedVMM) Unmap(uint64, uint64) error {
	return errUnsupportedVMM("Unmap")
}

func (unsupportedVMM) AddressFree(uint64, uint64) error {
	return errUnsupportedVMM("AddressFree")
}

func (unsupportedVMM) ReleaseHandle(uint64) error {
	return errUnsupportedVMM("ReleaseHandle")
}
