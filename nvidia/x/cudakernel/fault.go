package cudakernel

import (
	"fmt"
	"strings"
)

// A Fault is the value of a device fault word: a bitmask of the faults that
// kernels found. Zero means no fault.
//
// A kernel generated with its fault option takes an int* fault word as its
// last parameter. When it finds a fault it sets the fault's bit with
// atomicOr, through the helper in [FaultSource], and otherwise leaves the
// word alone. It never reads or clears the word, so the word accumulates
// across launches until the host clears it, and several kernels may share
// one. A null word disables the check. The kernel's other outputs are the
// same as without the option.
//
// The library sets only the bits named below. The others are free for the
// caller's own kernels.
type Fault uint32

const (
	// FaultNonFinite means an input or a result was NaN or ±Inf.
	FaultNonFinite Fault = 1 << iota
	// FaultInvalidArgument means a size or a scalar argument was invalid.
	FaultInvalidArgument
	// FaultOutOfRange means an index read from device memory was out of range.
	FaultOutOfRange
)

var faultNames = []struct {
	bit  Fault
	name string
}{
	{FaultNonFinite, "non-finite value"},
	{FaultInvalidArgument, "invalid argument"},
	{FaultOutOfRange, "index out of range"},
}

// String returns the names of f's bits, separated by "|", with any bits the
// library does not define given in hex.
func (f Fault) String() string {
	if f == 0 {
		return "no fault"
	}
	var names []string
	for _, n := range faultNames {
		if f&n.bit != 0 {
			names = append(names, n.name)
			f &^= n.bit
		}
	}
	if f != 0 {
		names = append(names, fmt.Sprintf("%#x", uint32(f)))
	}
	return strings.Join(names, "|")
}

// Err returns nil if f is zero and an error naming its bits otherwise.
func (f Fault) Err() error {
	if f == 0 {
		return nil
	}
	return fmt.Errorf("device fault: %v", f)
}

// FaultSource is CUDA C++ source that a generator prepends to a kernel
// built with its fault option. It defines the bit values of [Fault] and
// cudakernel_fault, which ORs bits into a fault word and does nothing if
// the word is null.
const FaultSource = `
#define CUDAKERNEL_FAULT_NON_FINITE 1
#define CUDAKERNEL_FAULT_INVALID_ARGUMENT 2
#define CUDAKERNEL_FAULT_OUT_OF_RANGE 4

__device__ __forceinline__ void cudakernel_fault(int* fault, int bits) {
    if (fault != nullptr) atomicOr(fault, bits);
}
`
