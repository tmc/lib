// Command gpustraggler detects slow and intermittent GPU stragglers across
// single-node and multi-node clusters without PyTorch or cgo.
//
// It runs four independent workloads per GPU (step, matmul, copy, stream) in
// 2-second measurement windows, gathers results across nodes over HTTP when
// configured, and prints an RMA-ready report identifying stragglers by UUID,
// board serial, and PCI bus ID.
//
// Pass -analyze with one or more saved JSON files to re-analyze recorded runs
// offline on any platform.
package main
