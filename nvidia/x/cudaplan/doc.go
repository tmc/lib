// Package cudaplan provides executable plans, resource ownership, and completion tracking
// for CUDA execution graphs and compiled kernels.
//
// cudaplan compiles validated IR graphs (from [cudair]) into executable plans with explicit
// inputs, outputs, memory bindings, workspace management, and completion ownership. It supports
// both ordinary kernel dispatch via [cudalaunch] and CUDA Graph replay via [cudagraph], as well
// as per-bucket graph capture and replay lifecycles via [BucketGraphPool].
//
// # Basic Usage
//
// To compile and execute a computation graph:
//
//	plan, err := cudaplan.Compile(snap, cudaplan.WithDevice(dev))
//	if err != nil {
//	    return err
//	}
//	defer plan.Close()
//
//	comp, err := plan.Execute(stream, bindings)
//	if err != nil {
//	    return err
//	}
//	if err := comp.Wait(ctx); err != nil {
//	    return err
//	}
//
// # Pipelines
//
// [ExecutablePlan.ExecutePipeline] runs a plan for several microbatches at
// once, its steps cut into [Stage]s, each submitted to a stream the caller
// supplies, typically a green context's stream from
// [github.com/tmc/lib/nvidia/x/cudagreen]. Stage s of microbatch b starts
// after stage s-1 of b, by a CUDA event between the streams, and after
// stage s of b-1, by stream order. With graph replay each stage of each
// microbatch is one graph, captured on its stage's stream; the events stay
// on the streams. Choosing
// the cuts and the pools is the caller's concern.
//
// This package is outside the compatibility promise of
// github.com/tmc/lib/nvidia. Its API may change or be removed in patch releases.
package cudaplan
