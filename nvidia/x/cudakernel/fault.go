package cudakernel

import (
	"fmt"
	"strings"
)

// A Fault is the value of a device fault word: a bitmask of the faults that
// kernels found. Zero means no fault.
//
// A generator offers up to three options, each off by default; with all
// off the kernel's source is the same as before the options existed. With
// any on, the kernel takes the word as its last parameter, and a null word
// turns them all off. Each follows an existing convention:
//
//	option   effect                                precedent
//	fault    OR a bit into word[0], never clear    AMP found_inf, apex noop_flag
//	skip     return on entry if word[0] != 0       apex multi_tensor_apply noop_flag
//	site     first-wins CAS of site<<8|bit to      cuSOLVER devInfo (first fault),
//	         word[1]                               TORCH_USE_CUDA_DSA (caller id)
//
// All three are compiled in only when asked for and add one trailing
// argument, as TORCH_USE_CUDA_DSA's arguments are.
//
// With the fault option the kernel takes an int* word. When it finds a
// fault it sets the fault's bit with atomicOr, through cudakernel_fault in
// [FaultSource], and otherwise leaves the word alone. It never clears the
// word, so the word accumulates across launches until the host clears it,
// and several kernels may share one. Its other outputs are the same as
// without the option.
//
// With the skip option the kernel reads the word once on entry, through
// cudakernel_faulted, and if it is nonzero returns at once, writing nothing:
// a step stops at the first faulted kernel and later kernels leave their
// outputs and any state as it was. A kernel with only this option takes a
// const int* word. Every block must read the same value, so nothing may
// write the word while a launch that skips on it runs: another stream, or
// the same kernel's fault option, may not set it during the launch of a
// kernel whose blocks count each other (a split-K or tail counter).
//
// The site option refines the fault option: the generator bakes in a
// nonzero site id, the word is two ints, and when the kernel sets a bit in
// word[0] it also sets word[1] to site<<8|bit if word[1] is still zero.
// word[1] thus names the first fault after the host last cleared the
// words, and which kernel found it; [FirstFault] decodes it. word[0] stays
// the OR of every fault, so a host that tests only word[0] works either
// way.
//
// NaN and both infinities are non-finite. A caller that masks logits or
// scores with -Inf therefore sees FaultNonFinite; there is no NaN-only
// check until a kernel that needs one has a consumer.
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

// FirstFault decodes word[1] of a kernel built with the site option: the
// site id of the first fault, and its bit. It returns zeros for a zero word.
func FirstFault(word1 int32) (site uint16, f Fault) {
	return uint16(uint32(word1) >> 8), Fault(uint32(word1) & 0xff)
}

// FaultSource is CUDA C++ source that a generator prepends to a kernel
// built with either fault option. It defines the bit values of [Fault];
// cudakernel_fault, which ORs bits into a fault word; cudakernel_fault_at,
// which also records the first fault's site and bit in the next word; and
// cudakernel_faulted, which reports whether a word is nonzero. Both do nothing with a null
// word. An include guard lets several kernels in one source each prepend it.
const FaultSource = `
#ifndef CUDAKERNEL_FAULT_H
#define CUDAKERNEL_FAULT_H
#define CUDAKERNEL_FAULT_NON_FINITE 1
#define CUDAKERNEL_FAULT_INVALID_ARGUMENT 2
#define CUDAKERNEL_FAULT_OUT_OF_RANGE 4

__device__ __forceinline__ void cudakernel_fault(int* fault, int bits) {
    if (fault != nullptr) atomicOr(fault, bits);
}

__device__ __forceinline__ void cudakernel_fault_at(int* fault, int bits, int site) {
    if (fault != nullptr) {
        atomicOr(fault, bits);
        atomicCAS(fault + 1, 0, (site << 8) | bits);
    }
}

__device__ __forceinline__ bool cudakernel_faulted(const int* fault) {
    return fault != nullptr && *(const volatile int*)fault != 0;
}
#endif
`
