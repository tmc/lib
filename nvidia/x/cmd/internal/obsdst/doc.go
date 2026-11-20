// Package obsdst holds deterministic simulation tests for nvidia/x/obs and
// nvtelemetry, built on github.com/tmc/fuzztape.
//
// The tests live in the nvidia/x/cmd module because the root nvidia module
// admits no test-only dependencies. They drive the observability packages
// through their exported API:
//
//   - FuzzFlightRingMachine decodes iket flight rings that a simulated
//     writer appends to, wraps, tears and scribbles over.
//   - FuzzDurableDeliveryMachine enqueues to a telemetry DurableDelivery
//     through endpoint faults, restarts and crashes, and requires every
//     acknowledged batch to reach the endpoint, in order, or be refused.
//
// The nvtelemetry agent's machine, FuzzAgentMachine, lives in its own
// package, since it drives unexported state.
//
// Each machine also runs as an ordinary test with a bounded number of
// pseudo-random inputs, so go test exercises it without -fuzz.
package obsdst
