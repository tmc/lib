// Package ginprobe holds the GIN execution probe of the nccldev native
// tests: a kernel that moves words between two ranks with ncclGinPut and a
// signal, and the host code that builds it, launches it on each rank and
// judges what it reported.
//
// [Source] is compiled with nccldev's toolchain ([Build]). Each rank of a
// device communicator launches it once ([Launch]); rank [Args].Src puts
// [Args].Words words of the pattern [Word] into rank [Args].Dst's window
// with a signal, sends a second, data-free signal, and flushes, between two
// GIN barriers. Rank Dst waits for each signal with a deadline measured on
// %globaltimer, so a signal that never arrives ends the kernel instead of
// hanging it. [Ops] selects which operations are issued; clearing [OpPut]
// is the control.
//
// [Evaluate] decodes the per-rank metadata and the destination's readback
// into a [Result]. [Result.Err] accepts only a delivered put; [Result.ControlErr]
// accepts only a control in which the put signal timed out and no word of
// the pattern landed. The two failure kinds are reported distinctly
// ([Outcome]).
//
// The probe says nothing about which transport carried the put. Callers
// must first establish that the destination is outside the source's LSA
// team ([PeerInTeam], [Result.PeerInLsa]); otherwise NCCL would serve the
// window over NVLink or PCIe load/store and GIN would not be exercised.
//
// [Collect] records the host state a run was made under (GPUs, topology,
// RDMA devices, kernel modules, NCCL_* environment) for a qualification
// record.
package ginprobe
