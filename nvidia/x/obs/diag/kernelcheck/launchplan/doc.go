// Package launchplan captures a GPU program's launches as a declarative plan
// and replays the plan without the program.
//
// A plan is the receipt contract's execution form (receipt contract v2 §6.2):
// named buffers, and ordered fill, copy, write and launch steps on one stream,
// each launch naming its module by digest, its entry, its geometry and the
// full byte image of its parameters with every device pointer replaced by a
// buffer and an offset. [Build] makes a plan from a capture of the program
// under the cudainject agent with CUDAPROF_PLAN=1. [Compare] checks two
// captures made at different allocation layouts against each other, which is
// what separates a pointer from a scalar that happens to equal an address.
// [Replay] runs a plan on the local device from the module images alone.
//
// [Check] replays a plan at two or more seeds, and a plan passes only if
// every seed's outputs equal the recorded ones. Each seed poisons the
// buffers and pads the layout differently. One seed is not enough: a plan
// that reads memory nothing wrote can match the recording by chance at one
// poison, as the calibration's uninitialized-read subject did at seed 1.
// Nor is Compare enough without a replay: a scalar derived from an address
// can give the same plan at both capture layouts, and only the replay's
// outputs show it.
//
// A plan that the capture cannot show to be replayable says so: Replayable is
// false and Unreplayable names every reason. Such a plan can still be
// compared, but it is never replayed as a strong subject.
//
// This package is outside the compatibility promise of github.com/tmc/lib/nvidia.
// Its API may change or be removed in patch releases.
package launchplan
