// Package paritydriver holds the verifier-owned parity driver, a small
// Python program that runs a KernelBench-style subject or oracle on one
// case directory.
//
// The driver is embedded in cudabin. A receipt records the digest of the
// driver its producer used, and verify requires that digest to equal
// [Digest] of its own embedded copy. See driver.py for the protocol.
package paritydriver
