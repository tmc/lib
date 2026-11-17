//go:build !tpu

package main

import (
	"fmt"
	"os"
	"regexp"
	"strconv"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
)

// serveSourceName is the file name NVRTC compiles serve.cu under, and so the
// name line information reports for its program counters.
const serveSourceName = "llama_serve.cu"

// servePhysicalLinesEnabled reports whether serve.cu is compiled with the
// line numbers it has on disk (LLAMA_INFER_SERVE_PHYSICAL_LINES=1), which PC
// sampling stall attribution needs: see servePhysicalLines.
func servePhysicalLinesEnabled() bool { return os.Getenv("LLAMA_INFER_SERVE_PHYSICAL_LINES") == "1" }

// serveCompileSource returns the serve.cu text NVRTC compiles.
func serveCompileSource() string {
	if servePhysicalLinesEnabled() {
		return servePhysicalLines(serveKernelsCUDA)
	}
	return serveKernelsCUDA
}

var serveLineDirective = regexp.MustCompile(`(?m)^[ \t]*#[ \t]*line\b.*$`)

// servePhysicalLines returns src with its #line directives blanked, so the
// compiler numbers every line as it sits in the file. serve.cu's #line 19
// keeps the kernels' line numbers the same with and without IKET, and so
// gives the IKET helpers above it and the kernels below it the same numbers
// from 19 to 341 in an IKET build: a PC sample on one of those lines could be
// in either. Directives change line information only, not code.
func servePhysicalLines(src string) string {
	return serveLineDirective.ReplaceAllString(src, "")
}

var serveIKETDefine = regexp.MustCompile(`(?m)^#define[ \t]+(SERVE_IKET_[A-Z0-9_]+)[ \t]+(\d+)u?[ \t]*$`)

// serveIKETSymbols returns the stage ID each SERVE_IKET_* define in src names.
func serveIKETSymbols(src string) map[string]uint32 {
	out := make(map[string]uint32)
	for _, m := range serveIKETDefine.FindAllStringSubmatch(src, -1) {
		v, err := strconv.ParseUint(m[2], 10, 32)
		if err != nil {
			continue
		}
		out[m[1]] = uint32(v)
	}
	return out
}

// serveIKETSourceMap returns the line range of every IKET stage in src, the
// serve.cu text a module was compiled from, keyed to the stage names the
// stage spans carry.
func serveIKETSourceMap(src string) (cudaprof.IKETSourceMap, error) {
	ranges, err := cudaprof.ParseIKETSourceStageLineRanges([]byte(src), serveIKETSymbols(src))
	if err != nil {
		return cudaprof.IKETSourceMap{}, fmt.Errorf("serve.cu stage lines: %w", err)
	}
	names := make(map[uint32]string)
	for id, name := range serveIKETStageNames() {
		names[uint32(id)] = name
	}
	return cudaprof.IKETSourceMap{File: serveSourceName, Ranges: ranges, StageNames: names}, nil
}

// attachServePCSamples adds PC sampling stall shares to the kernel and IKET
// stage spans of a serving trace. The samples must have been taken in a
// module compiled from src.
func attachServePCSamples(spans []cudaprof.Span, src string, samples []cudaprof.PCSampleLine) (cudaprof.PCSampleReport, error) {
	m, err := serveIKETSourceMap(src)
	if err != nil {
		return cudaprof.PCSampleReport{}, err
	}
	return cudaprof.AttachIKETPCSamples(spans, m, samples)
}
