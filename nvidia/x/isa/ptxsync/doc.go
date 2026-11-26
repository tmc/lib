// Package ptxsync checks a conservative subset of PTX CTA barrier participation.
//
// It uses PTX source control flow to certify uniform participation in
// full-CTA barrier phases along a finite, thread-independent path. It
// reports where a kernel requires analysis outside that subset, including
// memory barriers, async proxies, and release/acquire protocols.
package ptxsync
