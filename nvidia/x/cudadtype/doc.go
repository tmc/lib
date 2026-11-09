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
// The numeric values are stable: F32 is 1 and the zero DType means no type.
//
// This package is outside the compatibility promise of
// github.com/tmc/lib/nvidia. Its API may change or be removed in patch releases.
package cudadtype
