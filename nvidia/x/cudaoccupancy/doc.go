// Package cudaoccupancy models GPU hardware resource limits and calculates
// theoretical warp occupancy directly from compiled CUDA binary (CUBIN) images.
//
// It inspects CUBIN ELF sections (.nv.info, .nv.shared, and .nv.constant0)
// using pure Go without requiring the CUDA driver, runtime, or external tools.
//
// # Section Structure & Attribute Locations
//
// In CUBIN ELF files, kernel attributes are partitioned across sections:
//   - .nv.info (global): carries EIATTR_REGCOUNT (0x2f, 32-bit registers allocated
//     per thread) and EIATTR_FRAME_SIZE (0x11, local stack frame size), keyed by
//     function symbol index in .symtab.
//   - .nv.info.<kernel> (per-function): carries EIATTR_MAXREG_COUNT (0x1b, compiler
//     register limit), EIATTR_PARAM_CBANK (0x0a), and EIATTR_REQ_NTID (0x10).
//   - .nv.shared.<kernel>: section size records physical static shared memory
//     charged per CTA (including hardware/driver reservation), corresponding to
//     EIATTR_SHARED_SIZE_SYSMEM (0x30).
//
// # Basic Usage
//
// Inspect a CUBIN reader and calculate analytical occupancy:
//
//	infos, err := cudaoccupancy.ReadKernelInfo(cubinReader)
//	if err != nil {
//		log.Fatal(err)
//	}
//	for _, k := range infos {
//		res, err := k.Calculate("sm_90", 256)
//		if err != nil {
//			log.Fatal(err)
//		}
//		fmt.Printf("%s: %d/%d warps (%.1f%%) limited by %s\n",
//			k.Name, res.TheoreticalWarps, res.MaxWarps, res.Occupancy*100, res.LimitingFactor)
//	}
//
// Parsed rows preserve absent register metadata as RegisterAllocationAbsent.
// An explicit present zero differs from absent metadata. Struct literals retain
// caller-supplied analytical-input semantics; neither presence nor a numeric
// model proves CUDA entry callability or actual runtime residency.
// CalculateDevice returns Available=false for parsed missing metadata; its
// numeric fields must not be consumed in that case.
//
// On architectures with Tensor Memory (sm_100, sm_103, sm_110) a CTA's
// tcgen05.alloc columns are a residency limit of their own, and a kernel
// launched in a thread block cluster or issuing cta_group::2 MMAs must fit
// the device's cluster limit; set [KernelResource.TMEMColumns],
// [KernelResource.ClusterSize] and [KernelResource.CTAPair] from the PTX,
// which is where those facts are recorded.
//
// [BuildHierarchy] joins a kernel's CUBIN, SASS, shared and Tensor Memory
// plans and hardware counters into a [Hierarchy]: for registers, shared
// memory, Tensor Memory, L2 and device memory, how much there is, how much
// one CTA declares and how many bytes the kernel moved, each value with
// the [Basis] it came from.
//
// This package is outside the compatibility promise of
// github.com/tmc/lib/nvidia. Its API may change or be removed in patch releases.
package cudaoccupancy
