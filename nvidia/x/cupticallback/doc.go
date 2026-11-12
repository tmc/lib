// Package cupticallback provides managed lifecycle ownership, thread safety,
// reentrancy control, and typed event dispatch for NVIDIA CUPTI callbacks.
//
// Callbacks observe runtime/driver API invocations, resource lifecycles,
// stream synchronizations, and NVTX markers synchronously on the calling thread.
//
// Collection is qualified across CUPTI versions (24, 26, 28, 130001, 130101,
// 130202, 130301, 130400).
// A later release of the same CUDA major uses the newest of those layouts at
// or below it; a new major or an older release is refused. That is a
// decision, and it differs from the sampling and metric packages, which
// refuse any version they have not measured: the callback structs here have
// kept one size across every measured toolkit, and CUPTI passes them in, so
// a wrong guess misreads a field where theirs would write past a buffer.
//
// Enabling [cupti.CbDomainResource] enables
// [cupti.CbidResourceModuleProfiled], and a module that loads while that
// callback is enabled cannot be PC sampled afterwards: on a GB10 under
// CUPTI 13.4 and 13.5, CUPTI counted every sample of such a kernel as
// non-user and returned no PC record, and unsubscribing before sampling did
// not change that. A process that also PC samples should load its modules
// before enabling the domain, or enable only the callbacks it needs with
// [Subscription.EnableCallback]; [cupti.CbidResourceModuleLoaded] alone
// still delivers each module and leaves sampling attributed.
//
// CUPTI delivers the module-profiled callback once for each kernel launch
// while it is enabled, not as a module loads, and delivers it for a module
// that loaded before it was enabled. Such a module still samples normally
// if PC sampling was enabled on its context before its first launch under
// the callback, and came back unattributed if it was not. The delivery
// alone therefore says nothing, and the package records instead the
// modules it is told have loaded while one of its subscriptions has that
// callback enabled, until it is told they unload. [ProfiledModules] reports
// the count for a context, and
// [github.com/tmc/lib/nvidia/x/cuptipcsampling] refuses to sample a context
// that has one.
//
// This package is outside the compatibility promise of
// github.com/tmc/lib/nvidia. Its API may change or be removed in patch releases.
package cupticallback
