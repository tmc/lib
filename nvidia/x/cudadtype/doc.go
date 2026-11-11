// Package cudadtype defines DType, the element types that lib/nvidia
// kernel generators store in device memory.
//
// Values in registers are always FP32; a DType says how they are stored.
// Each DType has a name ([DType.String], [Parse]), a storage width
// ([DType.Bits]), the C type an emitted kernel addresses it with
// ([DType.CType]), and a host rounding that matches the device conversion
// ([DType.Round]). A DType marshals as its name, so specs round-trip
// through JSON.
//
// [BF16bits], [F16bits], [E4M3bits] and [E2M1bits] encode a float32 as
// the device does, and [BF16frombits], [F16frombits], [E4M3frombits] and
// [E2M1frombits] decode, in the style of [math.Float32bits] and
// [math.Float32frombits].
//
// A [Plan] names the rounding points of a computation. Each [Site] states
// the format a result is stored in, the format it accumulates in, and the
// [Rounding] that narrows to either. A host reference and a kernel
// generator that resolve their sites from one Plan, with [Plan.Site],
// round at the same points to the same formats; [Site.Round] and
// [Site.Add] are the host side.
//
// The numeric values are stable: F32 is 1 and the zero DType means no type.
//
// This package is outside the compatibility promise of
// github.com/tmc/lib/nvidia. Its API may change or be removed in patch releases.
package cudadtype
