// Command libfuzzer implements Route C of kernelfuzz: a Go c-archive harness
// (-tags=libfuzzer -gcflags=all=-d=libfuzzer) linked with an LLVM clang++
// ASan+UBSan+libFuzzer C++ target that registers detsched L2 conflict-pair
// counters as a third libFuzzer coverage module.
//
// The cgo harness is guarded by //go:build libfuzzer && cgo so ordinary Go
// builds, CGO_ENABLED=0 builds, cross-GOOS vet, and all.bash succeed without
// LLVM libFuzzer. Use build.sh to build binaries into a scratch OUT_DIR outside
// the repository.
package main
