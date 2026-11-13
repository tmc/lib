// Package servecert records what has been checked about a serving image
// and checks the record against what is loaded.
//
// A serving image is the model, the kernels, the settings and the step
// plan. A [Manifest] holds one entry per kernel the image launches, read
// from the cubin that runs it: the effect contract cudasass derives from
// its SASS and the census of its device-side wait loops. It also binds the
// model configuration, the settings and any receipts, such as a parity
// receipt or a peak-memory bound, each by the SHA-256 of what it covers
// and of the evidence that established it. The manifest is identified by
// the SHA-256 of its encoding. That binds content; it is not a signature.
//
// [Manifest.Check] recomputes every covered hash from what is being loaded
// and refuses an image whose kernels, model or settings differ from the
// record, a kernel whose contract is not fully derived, and a kernel with
// a wait loop that is unbounded or unclassified. [Manifest.Clause] is the
// same check as a [cudaadmit.Clause], for the load and swap admission
// points: a module image is admitted only if its cubin is in the manifest,
// with an entry for each of its functions or, if it holds no code, as a
// data module.
//
// Every property carries a label saying how it was established: PROVED
// for a kernel-checked theorem with an audited trust base, MODELED for a
// theorem about a model whose tie to the code is tested, TESTED for a
// property checked only by tests, and NOT_RUN for one not established.
// Check never upgrades a label.
//
// This package is outside the compatibility promise of
// github.com/tmc/lib/nvidia.
package servecert
