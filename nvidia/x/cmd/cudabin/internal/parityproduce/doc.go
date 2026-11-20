// Package parityproduce implements "cudabin receipt -parity": it reads a
// producer spec, runs every subject and oracle on every case through
// parityrun, and writes the evidence and the receipt bundle.
//
// Paths in a spec are relative to the spec file. Programs and case bytes
// are read from those paths and recorded by digest only; no path reaches
// the receipt.
package parityproduce
