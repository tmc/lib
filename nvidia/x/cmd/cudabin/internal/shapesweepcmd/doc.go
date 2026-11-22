// Shapesweep sweeps one kernel's launch shape on a device and reports the
// shape that beats the default, if one does.
//
// A spec file names the kernel's source and entry function, the knobs that
// set its threads per block, block count and any other launch or source
// constant, the captured input buffers, and a reference output. Shapesweep
// compiles every combination of knob values with nvcc, runs each on the
// captured inputs, and times it against the default shape.
//
// The whole sweep runs in one process under one gpu-lock hold, because the
// default and each shape are timed interleaved: A-B-B-A blocks of default
// against shape, and A-A-A-A blocks of the default against itself. A timed
// sample is the fastest of -min-of launches, each bracketed by its own
// pair of CUDA events.
//
// Correctness is bit-exact. The default shape must reproduce the reference
// file byte for byte or nothing is swept, and a shape whose output differs
// from the default's in any bit is refused before it is timed. Every timed
// sample is followed by an untimed launch that must reproduce the same
// bytes; a shape that is right once and wrong later stops the sweep.
//
// The winner is the shape [timing.Run] judges Faster than the default.
// That requires the median paired difference to exceed the A/A floor, the
// largest difference seen between two runs of the default in the same run,
// and the sign test over the A/B blocks to reject at -alpha. Shapes are
// confirmed best screen first and the first to be judged Faster wins, so
// the winner is a shape shown to beat the default, not one shown to beat
// every other shape. A report with no winner is a result, not a failure.
//
// Usage:
//
//	cudabin shapesweep [flags] spec.json
//
// The flags are:
//
//	-device n        CUDA device ordinal (default 0)
//	-nvcc path       nvcc to use (default: $NVCC, then PATH)
//	-pairs n         A/B confirmation blocks per shape (default 16)
//	-aa n            A/A blocks (default: -pairs)
//	-alpha x         sign-test level (default 0.05)
//	-min-of n        launches per timed sample; the sample is their minimum (default 5)
//	-max-confirm n   shapes to confirm, best screen first (default: all)
//	-limit n         refuse a space with more configurations (default 256)
//	-json            print the report as JSON
//	-check           read and verify the spec and its files, then exit; touches no GPU
//
// The exit status is 0 if a winner was found, 1 if the sweep ran and no
// shape beat the default, and 2 for a usage, spec, reference or device
// error, including a default shape that fails to build.
//
// # Spec
//
// Paths are relative to the spec file's directory.
//
//	{
//	  "source": "attn.cu",
//	  "entry": "attn_decode",
//	  "arch": "sm_90a",
//	  "knobs": [
//	    {"name": "block",  "define": "BLOCK",  "default": "128", "values": ["64", "128", "256"]},
//	    {"name": "blocks", "default": "48", "values": ["24", "48", "96"]}
//	  ],
//	  "launch": {"block": "block", "grid": "blocks"},
//	  "args": [
//	    {"buffer": "q"},
//	    {"output": "out"},
//	    {"int32": 133},
//	    {"knob": "blocks", "type": "int32"}
//	  ],
//	  "buffers": {"q": {"file": "q.bin", "sha256": "<hex>"}},
//	  "outputs": {"out": {"bytes": 8192, "reference": "out.ref.bin", "sha256": "<hex>"}}
//	}
//
// The entry is the kernel's extern "C" name. The arch is optional and
// defaults to the device's. A knob with a define replaces the source line
// "#define <define> <default>", which must occur exactly once; a knob
// without one changes only the launch. launch.block names the knob holding
// threads per block. launch.grid names the knob holding the block count,
// or is {"elements": n, "per_block": [knobs]} for n divided by the product
// of those knobs' values, rounded up. Each element of args is one kernel
// parameter, in order: a buffer, an output, an int32, uint32 or int64
// constant, or a knob's value passed as an int32 or uint32. Buffers and
// references are raw bytes, and each must hash to its sha256. A kernel
// that writes one of its input buffers is refused.
package shapesweepcmd
