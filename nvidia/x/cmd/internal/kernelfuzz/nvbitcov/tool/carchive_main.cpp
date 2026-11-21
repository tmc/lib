// SPDX-License-Identifier: Apache-2.0
//
// Thin C++ host entry point for NVBit instrumentation of Go CUDA harnesses.
//
// Pure Go binaries using purego/dlopen bypass NVBit's startup hooks and report
// zero instrumented launches. Building the Go harness with -buildmode=c-archive
// exporting GoNVBitMain and linking it behind this C++ main restores full NVBit
// instrumentation under both LD_PRELOAD and CUDA_INJECTION64_PATH.

extern "C" int GoNVBitMain(int argc, char** argv);

int main(int argc, char** argv) {
    return GoNVBitMain(argc, argv);
}
