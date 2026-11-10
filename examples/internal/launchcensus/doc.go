// Package launchcensus classifies the kernel launches of a serving run by
// the origin of the module each kernel was loaded from: generated (emitted
// by egraph), hand-written (serve.cu and other hand-written sources), or
// library (cuBLASLt).
//
// The classifier keys on a module's identity, the SHA-256 of the image
// that was loaded, never on a kernel's name: a generated kernel may carry a
// hand-written kernel's name and still be generated. A launch from a module
// no one registered is counted as unknown, not folded into any origin, so
// the origins plus unknown always sum to the total launch count.
package launchcensus
