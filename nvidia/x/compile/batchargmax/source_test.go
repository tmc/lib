package batchargmax

import (
	"bytes"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
)

func TestRewritePairedLoad(t *testing.T) {
	const input = declaration + `const float* logits, int* tokens, int vocab, int batch) {
    const float* row = logits + b * vocab;
` + stockScan + `    values[tid] = best; indices[tid] = index;
}
`
	for _, source := range []string{"", input + input, strings.Replace(input, "row[i] > best", "row[i] >= best", 1)} {
		if _, err := RewritePairedLoad([]byte(source)); err == nil {
			t.Fatal("unexpected source accepted")
		}
	}
	got, err := RewritePairedLoad([]byte(input))
	if err != nil || !bytes.Equal(got, bytes.Replace([]byte(input), []byte(stockScan), []byte(pairedScan), 1)) {
		t.Fatalf("rewrite = %q, %v", got, err)
	}
}

func TestPairedLoadScanParity(t *testing.T) {
	cxx, err := exec.LookPath("c++")
	if err != nil {
		t.Skip("C++ compiler unavailable")
	}
	const prelude = `
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <random>
#include <vector>
struct Pick { float value; int index; };
struct Block { int x; };
`
	// Both CUDA scan bodies run verbatim, including the candidate tail guard.
	scan := func(name, body string) string {
		return "static Pick " + name + "(const float* row, int vocab, int tid) {\n" +
			"    const Block blockDim{256};\n" + body + "    return {best, index};\n}\n"
	}
	const harness = `
using Scan = Pick (*)(const float*, int, int);
static int block(Scan scan, const std::vector<float>& row) {
    Pick best{-std::numeric_limits<float>::max(), -1};
    for (int tid = 0; tid < 256; ++tid) {
        const Pick p = scan(row.data(), row.size(), tid);
        if (p.index >= 0 && (p.value > best.value ||
            (p.value == best.value && (best.index < 0 || p.index < best.index)))) best = p;
    }
    return std::max(best.index, 0);
}
static void check(const std::vector<float>& row) {
    auto first = row.end();
    for (auto it = row.begin(); it != row.end(); ++it) {
        if (std::isnan(*it) || *it < -std::numeric_limits<float>::max()) continue;
        if (first == row.end() || *it > *first) first = it;
    }
    const int expected = first == row.end() ? 0 : first - row.begin();
    if (block(stock, row) != expected || block(paired, row) != expected) std::abort();
}
int main() {
    const float inf = std::numeric_limits<float>::infinity();
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float min = -std::numeric_limits<float>::max();
    std::mt19937 gen(42);
    for (const int n : {2, 255, 256, 257, 511, 512, 513, 1023, 1024, 1025, 128256}) {
        std::vector<float> row(n, nan);
        check(row);
        row.back() = min; check(row);
        row[0] = -inf; check(row);
        row[0] = -0.0f; row.back() = +0.0f; check(row);
        row[n/2] = inf; row.back() = inf; check(row);
        std::fill(row.begin(), row.end(), -inf); check(row);
        std::fill(row.begin(), row.end(), min); check(row);
        const float values[] = {nan, -inf, min, -0.0f, +0.0f, 1.0f, 2.0f, inf};
        for (int k = 0; k < 16; ++k) {
            for (auto& v : row) v = values[gen() % 8];
            check(row);
        }
        for (auto& v : row) v = (float)(gen() % 1000000);
        check(row);
    }
}
`
	dir := t.TempDir()
	src, exe := filepath.Join(dir, "scan.cc"), filepath.Join(dir, "scan")
	if err := os.WriteFile(src, []byte(prelude+scan("stock", stockScan)+scan("paired", pairedScan)+harness), 0600); err != nil {
		t.Fatal(err)
	}
	if out, err := exec.Command(cxx, "-std=c++17", "-O2", "-o", exe, src).CombinedOutput(); err != nil {
		t.Fatalf("compile host scan: %v\n%s", err, out)
	}
	if out, err := exec.Command(exe).CombinedOutput(); err != nil {
		t.Fatalf("host scan parity: %v\n%s", err, out)
	}
}
