package cudaprof

import (
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"

	assets "github.com/tmc/lib/nvidia/internal/cudainject"
	"github.com/tmc/lib/nvidia/internal/testdeadline"
)

func TestInjectedCounterInputDigests(t *testing.T) {
	cc, err := exec.LookPath("cc")
	if err != nil {
		t.Skip("C compiler unavailable")
	}
	agent, err := assets.Sources.ReadFile("native/cupti_agent.c")
	if err != nil {
		t.Fatal(err)
	}
	metrics, err := assets.Sources.ReadFile("native/cupti_metrics.h")
	if err != nil {
		t.Fatal(err)
	}
	function := func(source []byte, signature string) string {
		t.Helper()
		s := string(source)
		i := strings.Index(s, signature)
		if i < 0 {
			t.Fatalf("native function %q not found", signature)
		}
		j := strings.Index(s[i:], "\n}")
		if j < 0 {
			t.Fatalf("native function %q terminator not found", signature)
		}
		return s[i:i+j+2] + "\n"
	}
	code := `#define _POSIX_C_SOURCE 200809L
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <regex.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>
#define METRICS_NAMES_MAX 64
#define METRICS_PASSES_MAX 16
typedef int CUptiResult;
#define CUPTI_SUCCESS 0
struct metrics_chip_params {size_t structSize; void *pPriv; size_t deviceIndex; const char *pChipName;};
static CUptiResult stub_chip_name(struct metrics_chip_params *p) {p->pChipName = "STUB"; return CUPTI_SUCCESS;}
static CUptiResult (*fn_chip_name)(struct metrics_chip_params *) = stub_chip_name;
static void metrics_refuse(const char *s) {(void)s;}
static void metrics_refuse_result(const char *s, CUptiResult r) {(void)s;(void)r;}
static char metrics_out[PATH_MAX], metrics_chip[32];
static uint8_t *metrics_config;
static char *metrics_names_buf;
static const char *metrics_names[METRICS_NAMES_MAX];
static size_t metrics_config_size, metrics_names_count;
static uint32_t metrics_passes, metrics_sets_wanted, metrics_skip, metrics_gap;
static uint64_t metrics_budget_ppm;
static regex_t metrics_exclude;
static int metrics_exclude_set;
static struct {char request[65], chip_request[65], names[65], config[65]; int ready;} metrics_inputs;
`
	code += function(agent, "static void sha256_hex(")
	for _, signature := range []string{"static void *metrics_read_file(", "static int metrics_request(", "static int metrics_chip_load(", "static void metrics_write_inputs("} {
		code += function(metrics, signature)
	}
	code += `
int main(int argc, char **argv) {
 if (argc != 2) return 1;
 snprintf(metrics_out, sizeof(metrics_out), "%s", argv[1]);
 if (metrics_request("request.txt", metrics_inputs.request))
  (void)metrics_chip_load(0);
 fputs("{\"result\":true", stdout);
 metrics_write_inputs(stdout);
 fputs("}\n", stdout);
 return 0;
}
`
	dir := t.TempDir()
	path, program := filepath.Join(dir, "input.c"), filepath.Join(dir, "input")
	if err := os.WriteFile(path, []byte(code), 0600); err != nil {
		t.Fatal(err)
	}
	ctx := testdeadline.Context(t)
	if out, err := testdeadline.Command(ctx, cc, "-std=c11", "-Wall", "-Wextra", "-Werror", path, "-o", program).CombinedOutput(); err != nil {
		t.Fatalf("compile input controls: %v %s", testdeadline.Err(ctx, err), out)
	}
	for _, test := range []struct {
		name, request, chipRequest string
		want                       bool
	}{
		{"one pass", "sets 1\nskip 0\n\n", "passes 1\n", true},
		{"multiple passes", "sets 1\n", "passes 2\n", false},
		{"bad request", "unknown 1\n", "passes 1\n", false},
		{"bad chip request", "sets 1\n", "unknown 1\n", false},
	} {
		t.Run(test.name, func(t *testing.T) {
			dir := t.TempDir()
			if err := os.Mkdir(filepath.Join(dir, "STUB"), 0700); err != nil {
				t.Fatal(err)
			}
			names, config := []byte("a__b.sum\n\nc__d.sum\n"), []byte{0, 1, 0, 255, 0}
			for name, data := range map[string][]byte{
				"request.txt": []byte(test.request), "STUB/request.txt": []byte(test.chipRequest),
				"STUB/names.txt": names, "STUB/config.bin": config,
			} {
				if err := os.WriteFile(filepath.Join(dir, name), data, 0600); err != nil {
					t.Fatal(err)
				}
			}
			out, err := exec.CommandContext(ctx, program, dir).CombinedOutput()
			if err != nil {
				t.Fatalf("run native input controls: %v %s", err, out)
			}
			var receipt struct {
				Inputs *NativeCounterInputs `json:"inputs_sha256"`
			}
			if err := json.Unmarshal(out, &receipt); err != nil {
				t.Fatal(err)
			}
			if !test.want {
				if receipt.Inputs != nil {
					t.Fatalf("unexpected native input identity: %+v", receipt.Inputs)
				}
				return
			}
			digest := func(data []byte) string { return fmt.Sprintf("%x", sha256.Sum256(data)) }
			want := NativeCounterInputs{
				Request: digest([]byte(test.request)), ChipRequest: digest([]byte(test.chipRequest)),
				Names: digest(names), Config: digest(config),
			}
			if receipt.Inputs == nil || *receipt.Inputs != want {
				t.Fatalf("native inputs = %+v, want %+v", receipt.Inputs, want)
			}
		})
	}
}

func TestParseNativeCounterInputs(t *testing.T) {
	const body = `{"version":1,"passes":1,"pid":2,"generation":3,"chip":"STUB","cupti_version":130202,"reason":"","profiler_poisoned":"","starts":0,"sampled_ids_truncated":false,"sampled_correlation_ids":[],"kernels":[],"sets":[]`
	digest := strings.Repeat("a", 64)
	values := fmt.Sprintf(`{"request":%q,"chip_request":%q,"names":%q,"config":%q}`, digest, digest, digest, digest)
	for _, test := range []struct {
		name, suffix   string
		valid, present bool
	}{
		{"legacy", "", true, false},
		{"exact input digests", `,"inputs_sha256":` + values, true, true},
		{"duplicate object", `,"inputs_sha256":` + values + `,"inputs_sha256":` + values, false, false},
		{"alias", `,"Inputs_SHA256":` + values, false, false},
		{"absent config", `,"inputs_sha256":{"request":"ignored"}`, false, false},
		{"duplicate config", `,"inputs_sha256":` + strings.Replace(values, `"config":`, `"config":"ignored","config":`, 1), false, false},
		{"placeholder digest", `,"inputs_sha256":` + strings.Replace(values, digest, strings.Repeat("0", 64), 1), false, false},
	} {
		t.Run(test.name, func(t *testing.T) {
			report, err := ParseNativeCounterReport([]byte(body + test.suffix + "}"))
			if (err == nil) != test.valid || (report.InputsSHA256 != nil) != test.present {
				t.Fatalf("input identity = %+v, %v", report.InputsSHA256, err)
			}
			if test.present && report.InputsSHA256.Config != digest {
				t.Fatalf("input identity = %+v", report.InputsSHA256)
			}
		})
	}
}
