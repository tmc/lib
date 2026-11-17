// Devlayout generates the Go and CUDA declarations of host/device shared
// structs from a layout spec.
//
// Usage:
//
//	devlayout [-pkg name] [-header const] [-cuh file] spec.devlayout
//
// For spec.devlayout it writes spec.gen.go, holding the Go structs, a
// compile-time assertion of their layout and, with -header, a string
// constant holding the CUDA header; and spec.gen_test.go, which checks that
// spec.gen.go is current and, on a CUDA device, that the device compiler
// lays the header out as the spec does. With -cuh it also writes the header
// to a file. The package name defaults to $GOPACKAGE, so the usual
// invocation is a go:generate directive in the package directory:
//
//	//go:generate go run github.com/tmc/lib/nvidia/x/cmd/devlayout -header layoutHeader layout.devlayout
//
// See package github.com/tmc/lib/nvidia/x/devlayout for the spec syntax.
package devlayoutcmd
