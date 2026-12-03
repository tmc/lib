// Package ptxcubin compiles PTX to a CUBIN for one physical target.
//
// [Compile] uses nvJitLink in process when its library loads, and runs
// ptxas otherwise:
//
//	res, err := ptxcubin.Compile(ctx, src, ptxcubin.Options{})
//	if err != nil {
//		return err
//	}
//	mod, err := cuda.LoadModule(dev, res.CUBIN)
//
// The fallback covers only an nvJitLink library that is missing or will not
// load. When nvJitLink loads and rejects the PTX, Compile returns that error
// and does not try ptxas, so a diagnostic is never replaced by a second
// toolchain's opinion. Set [Options.Tool] to use one tool and no other.
//
// The target is [Options.Arch] or, when that is empty, the module's .target.
// A virtual target such as compute_90 has no CUBIN, and Compile refuses it.
//
// This package is outside the compatibility promise of github.com/tmc/lib/nvidia.
// Its API may change or be removed in patch releases.
package ptxcubin
