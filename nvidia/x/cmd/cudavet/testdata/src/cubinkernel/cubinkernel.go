// Package cubinkernel names a cubin whose kernels cubinkernel checks. Two of
// them read shared memory an asynchronous copy is still writing.
package cubinkernel

//cuda:cubin ../../../../../isa/sass/testdata/asyncbuf.sm121a.cubin.hex // want `asyncwait: asyncbuf.sm121a.cubin.hex:triple_buffer_late\+0x2b0: .*before the asynchronous copy at 0x290` `asyncwait: asyncbuf.sm121a.cubin.hex:double_buffer_same\+0x270: `
type asyncKernels struct{}

//cuda:cubin ../../../../testdata/thirdparty/triton_add_vec4.cubin.hex
type clean struct{}

//cuda:cubin missing.cubin.hex // want `cubinkernel: open .*missing.cubin.hex: no such file`
type missing struct{}

// bar_count waits for more threads than its launch bounds allow.
//
//cuda:cubin ../../kernels/plant.sm_121a.cubin.hex // want `barrier: plant.sm_121a.cubin.hex:bar_count\+0xb0: BAR.SYNC.DEFER_BLOCKING waits for 512 threads`
type plant struct{}
