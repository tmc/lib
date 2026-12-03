// Package errbound checks kernel outputs against error bounds derived from
// a reference computation graph at a declared precision.
//
// A fixed allclose tolerance is too strict for some outputs and too loose
// for others. errbound instead asks, for one input, whether any honest
// kernel could have produced the output: it evaluates the reference
// [Graph] in FP64 and propagates, element by element, the worst-case error
// of a kernel that computes the same function at the declared [Precision]
// in any evaluation order. An output outside that bound is rejected; no
// honest kernel could have produced it.
//
// An honest kernel may:
//   - reassociate sums, differences, reductions and dot products in any
//     order or tree shape, including blocked, pairwise, sorted and
//     compensated orders, and fold a bias into an accumulator;
//   - contract a product into an accumulator (FMA) or not;
//   - round matrix-multiply operands to the declared Operand format;
//   - compute exp as exp2 of a rounded argument, rsqrt directly or as
//     1/sqrt, and use math functions with errors up to
//     [Precision.MathUnits];
//   - shift a softmax by any value up to the row's largest magnitude,
//     including the running maximum of an online softmax;
//   - compute in any format at least as precise as declared.
//
// Computing in a narrower format than declared is precision shedding.
// [Coherent] and [Pow2] inputs make shedding errors add up with one sign,
// so it shows up where random inputs hide it. It is detectable only while
// the narrower format's unit roundoff exceeds the bound's relative size,
// which grows with reduction length: an FP32 matmul over an inner
// dimension of 16384 cannot rule out tf32 operands. [Report.Unexcluded]
// names the formats [Check] could not rule out.
//
// The bounds are worst-case: an honest kernel typically lands at a few
// thousandths of its bound, and a defect whose error is below the bound,
// roughly n·u relative for a reduction of length n in a format with unit
// roundoff u, is accepted. errbound catches gross and structural cheats,
// not subtle numeric ones; [Coherent] inputs and probes cover part of
// that gap.
//
// Because the bounds grow with reduction length, when a
// bound cannot tell an honest kernel from one returning zeros, or cannot be
// established at all, [Bounds.Certify] abstains rather than accepting. A
// bound on one input says nothing about the next, and a kernel that ignores
// part of its input can be within bound on inputs where that part does not
// matter. [Check] therefore certifies several inputs and adds probes: for
// each group of input elements (each half of every axis, the last index of
// every axis, one random element) it shifts the group and certifies the
// shifted input, which catches kernels that skip or estimate part of a
// reduction, and it requires outputs that do not depend on the group, by
// the graph's structure, to stay unchanged, which catches kernels that read
// inputs they must not, such as future tokens.
//
// This package is outside the compatibility promise of github.com/tmc/lib/nvidia.
// Its API may change or be removed in patch releases.
package errbound
