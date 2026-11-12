// Package cuptipcsampling provides bounded modern CUPTI PC sampling.
// StallReasons queries native reason IDs and names for an owned CUDA context on
// which sampling is already enabled; Enable turns it on and returns its own off.
// IdentifyCubin obtains a native code identifier and an exact artifact digest.
// Start owns an explicit sampling range with caller-supplied memory and read
// limits. Callers coordinate workload completion, preserve every Read batch,
// and call Close before destroying the context. Start may return both a session
// and an error when native cleanup ownership must be retained. Enable likewise
// returns a cleanup function with an error if native enable succeeded but its
// returned parameters were invalid. Both cleanup paths retry failed disable.
// PC sampling excludes cooperating Range, PM and SASS collectors on its device;
// callers still coordinate external profilers.
//
// RingBuffer (also aliased as MultiBuffer) provides zero-copy circular
// multi-buffering for PC sampling and CUPTI activity streams, enabling
// asynchronous non-blocking handoffs and concurrent background draining during
// high-rate profiling without stopping sampling.
//
// CapturePhase composes the PC sampling lifecycle into a bounded phase operation
// with explicit limits, workload completion and device synchronization, final
// draining, and cleanup, reporting loss, remaining PC records, consumer failure,
// and cancellation separately.
// ProfileBridge exposes named-PC, dropped, and unattributed sample counts.
// Its stall coverage uses all three counts in the denominator, so CUPTI loss
// and empty kernel names lower coverage rather than disappearing from it.
//
// Collection is restricted to Linux amd64/arm64. Sampling admits the recorded
// CUPTI runtimes 130001, 130101, 130202, 130301, 130400 and 130500. Runtime
// 130401 retains its historical source admission with layout 130400; this alias
// is not fresh physical qualification. Unlisted and future runtimes are refused.
// Layout admission is not native hardware qualification. Native reason counts
// are not legacy stall enums or inferred instruction metrics.
//
// libcupti opens libnvperf_host.so by bare name when PC sampling is first
// enabled, so the dynamic linker's search order chooses the file. On a GB10
// an LD_LIBRARY_PATH that led with a directory holding another toolkit's
// copy made the stall-reason inventory come back empty, with success, under
// CUPTI 13.4 and 13.5. Enable and Start therefore open the copy installed
// beside the loaded libcupti first, and fail with [ErrNVPerfMismatch] when a
// different one is already loaded. StallReasons fails with
// [ErrNoStallReasons] on an empty inventory.
//
// A capture that counts samples and attributes none is not a profile.
// [Session.Close], and so CapturePhase, fails with [ErrNoUserPCs] when the
// session's batches hold samples and no PC record. Sampling a context while
// the work runs in another context or process is quieter still: on the
// GB10 it counts no samples at all.
//
// Do not load a module a context will sample while a CUPTI callback
// subscription has [cupti.CbidResourceModuleProfiled] enabled, which
// enabling the whole of [cupti.CbDomainResource] does. On the GB10 on
// 2026-11-12, under CUPTI 13.4 and 13.5 alike, a kernel whose module was
// loaded that way came back as 25728 samples, every one counted non-user,
// and no PC record. Unsubscribing before sampling did not change that. The
// same kernel gave 25728 user samples when the domain was enabled only
// after the module had loaded, with every other resource callback enabled
// one at a time and all together, and with no subscription. A subscriber
// that wants the modules the driver loads can enable
// [cupti.CbidResourceModuleLoaded] alone.
//
// Loading under the callback is one of two measured causes. CUPTI delivers
// the callback once for each kernel launch while it is enabled, not as a
// module loads, and delivers it for a module that loaded before it was
// enabled. A module loaded with no subscription and launched once under the
// callback before PC sampling was first enabled on the context came back
// unattributed too. Launched under it for the first time with sampling
// enabled, the module was attributed, in that session and in a second one
// after a further unsampled launch. So the callback being delivered does
// not mark a module, and a module loaded under the callback is unattributed
// even if the callback is never delivered for it.
//
// Start refuses, with [ErrModuleProfiled], a context a module of which
// [github.com/tmc/lib/nvidia/x/cupticallback] saw load while one of its
// subscriptions had the module-profiled callback enabled, and Close reports
// one that loaded during the session. That is the check at the point of
// use, and it is partial. Start does not refuse for a launch under the
// callback, which it cannot tell from a harmless one. cupticallback sees a
// module load only through [cupti.CbidResourceModuleLoaded], so a
// subscription with the module-profiled callback enabled alone is told of
// no load, and Start cannot refuse its context. A subscriber that calls
// CUPTI directly, or a profiler injected into the process, is not seen at
// all. Each of these shows only as [ErrNoUserPCs] at Close, and then only
// if no module of the context was attributed. The native tests in
// hotloop_linux_test.go pin the behaviour, so a CUPTI release that changes
// it fails them.
//
// Load every module a context will sample before PC sampling is first
// configured on that context. This is observed behaviour on CUPTI 13.4 on a
// GB10 (sm_121a), not a documented rule. Each session there enabled for its
// reason inventory, disabled, then ran a Start session. When a new module
// was loaded into the context between sessions, a later
// cuptiPCSamplingEnable intermittently returned
// CUPTI_ERROR_INVALID_OPERATION. On 2026-10-27, in runs of four such
// sessions on one context, each run its own process:
//   - one module per session, loaded and unloaded around it: 1/5 runs
//     passed, and 2/5 for the egraph/autotune collector;
//   - the same with GOGC=off: 0/5;
//   - the same with a context synchronize after each disable: 1/5;
//   - the same with a synchronize and a 50ms sleep after each load: 3/5;
//   - no module at all: 5/5;
//   - one module loaded before the first session: 5/5 and 4/5 in two
//     batches; the one failure was the separate final-buffer loss error
//     at Close, not an enable;
//   - every session's module loaded before the first session: 5/5, and
//     5/5 again in a later batch.
//
// In that later batch the autotune collector, preloading every candidate
// module, passed 5/5, and its native qualification test 5/5; the collector
// loading a module per session failed 5/5, every time at an enable.
//
// The CUPTI guide's PC sampling example configures and enables a context
// once, samples ranges with Start and Stop, and disables it at the end. It
// does not show disabling and re-enabling a context.
//
// This package is outside the compatibility promise of
// github.com/tmc/lib/nvidia. Its API may change or be removed in patch releases.
package cuptipcsampling
