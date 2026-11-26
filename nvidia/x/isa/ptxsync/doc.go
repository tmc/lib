// Package ptxsync checks conservative subsets of PTX synchronization.
//
// It uses PTX source control flow to certify uniform participation in
// full-CTA barrier phases along a finite, thread-independent path. It
// checks selected finite synchronization idioms and reports where a kernel requires analysis outside that subset, including
// memory barriers, async proxies, and release/acquire protocols.
package ptxsync
