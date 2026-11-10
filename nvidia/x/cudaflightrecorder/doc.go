// Package cudaflightrecorder coordinates continuous in-memory flight recording
// across host Go execution traces and GPU device observations, and escalates
// anomalous incidents within declared resource budgets.
//
// Snapshots preserve recent observations and configured artifacts in tar bundles
// for performance analysis, workload comparison, and debugging. Applications choose
// when to snapshot, such as at a workload boundary, on a latency regression,
// periodically, or while investigating a failure. The snapshot reason is a
// caller-supplied label.
//
// # Budgeted Incident Escalation
//
// An [EscalationCoordinator] manages continuous in-memory observation with bounded
// incident captures. Budgets separate enforceable hard limits (ring records,
// retained bytes, capture duration, global concurrency, and per-tenant allocations)
// from measured targets (periodic sampled CPU and RSS checks).
//
// The coordinator implements a cancellation-safe state machine (idle, armed, capturing,
// cooldown, refused, stopped) with trigger hysteresis, post-incident cooldowns,
// pre-trigger evidence retention, and non-stealing CUPTI compatibility negotiation.
//
// # Always-On Rolling Device Ring
//
// A [DeviceRing] attaches to a [Recorder] to maintain a bounded rolling lookback
// window across CUPTI activity records ([cuptiactivity.Record]), hardware
// performance monitor counter snapshots ([cuptipmsampling.Sample]), and
// in-kernel warp event streams ([iket.LiveConsumer]). When [DeviceRing.ObserveStep]
// observes a step exceeding [DeviceRingConfig.StepLatencyThreshold], it evicts
// records older than the lookback window and writes a snapshot bundle containing
// device_ring.json.
//
// # Step Reproducers
//
// A bundle that keeps a slow serving step may carry a [Reproducer] in its
// manifest: the step's batch, a hash of the KV state its rows read (with
// the pages in a bundle entry, or prefix tokens to rebuild them), its graph
// key and kernel module hashes, the weights hash, dtype and settings, and
// the captured device step time. Its InputHash covers the inputs alone.
// [Bundle.Reproducer] validates the entry and refuses it with
// [ErrReproducerMismatch] if the inputs or KV pages no longer match their
// recorded hashes, so a replay never times a step it did not reproduce.
//
// # Basic Usage
//
// Configure and start a flight recorder with a 10-second circular buffer and Go tracing:
//
//	rec, err := cudaflightrecorder.New(cudaflightrecorder.Config{
//		Window:         10 * time.Second,
//		Capacity:       65536,
//		GoTraceEnabled: true,
//	})
//	if err != nil {
//		log.Fatal(err)
//	}
//	if err := rec.Start(); err != nil {
//		log.Fatal(err)
//	}
//	defer rec.Stop()
//
// # Snapshot Generation
//
// Capture an in-memory snapshot to a diagnostic bundle:
//
//	manifest, err := rec.Snapshot(ctx, f, "workload_boundary")
//	if err != nil {
//		log.Fatal(err)
//	}
//	fmt.Printf("Recorded %d GPU records across %v (overlap: %v, reliable: %t)\n",
//		manifest.GPURecords, manifest.GPUSpan(), manifest.OverlapSpan(), manifest.OverlapReliable)
//
// This package is outside the compatibility promise of
// github.com/tmc/lib/nvidia. Its API may change or be removed in patch releases.
package cudaflightrecorder
