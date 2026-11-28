// Package tmemaddr checks that the tensor memory address of every
// tcgen05.ld and tcgen05.st in CUDA C++ or PTX source is the same in every
// lane of the warp.
//
// PTX ISA 9.5 says of both instructions: "All the threads in the warp must
// specify the same value of taddr, which must be the base address of the
// collective load operation. Otherwise, the behavior is undefined." The
// lane a thread accesses is implied by its lane id, so an address built
// from the lane id, such as (32*warp + lane) << 16, is undefined behavior
// that an emulator reading one cell per thread does not see.
//
// [CheckCUDA] and [CheckPTX] trace, within the source, which values derive
// from the lane id (threadIdx, %laneid, %tid) and report each tcgen05.ld
// or tcgen05.st whose address operand may be one of them. Shifting right
// by 5 or more bits, dividing by a multiple of 32 and masking with a
// constant whose low 5 bits are zero remove the lane id from a value. The
// analysis follows assignments, function parameters and return values but
// not control flow, so it reports a superset of the addresses that can
// differ between lanes for a reason it can see.
package tmemaddr
