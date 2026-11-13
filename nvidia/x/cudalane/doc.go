// Package cudalane holds the resources of one execution lane on a CUDA
// device: a stream, a tracked device memory arena, and the per-lane
// resources, such as modules and matrix plans, built for that stream.
//
// A lane lets a second step run beside the first, for example on another
// green context's stream, while sharing state such as weights that the lane
// does not own. [New] takes ownership of the stream and runs an init
// function that builds the lane's resources, registering each one's release
// with [Lane.Defer]. If init fails, New releases everything init made and
// closes the stream, so a caller never cleans up a half-built lane.
// [Lane.Close] closes the stream, then runs the deferred releases in
// reverse order, then frees the arena.
//
// This package is outside the compatibility promise of
// github.com/tmc/lib/nvidia. Its API may change or be removed in patch releases.
package cudalane
