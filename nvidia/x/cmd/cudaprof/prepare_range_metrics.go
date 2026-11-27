package main

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"slices"
	"strings"
)

const prepareRangeMetricsUsage = `Usage: cudaprof prepare-range-metrics -session HEX -chip CHIP -cupti-version N -metrics NAMES -out-dir NEW_DIR

Configure one native counter pass for ServeEmbed on the intended CUPTI host
library, without creating a CUDA context or launching a workload. Use the
same session with llama-infer prepare-tp-gpuvis-publisher -counter-only.
Set CUDAPROF_METRICS to the retained directory and CUDAPROF_SESSION to the
pinned session for that one authorized serving process. The request skips
other kernel names and permits one set on the first ServeEmbed launch.
The finalized publisher must still prove that the sampled launch belongs
to the marked serving request.
`

const tpServingMetricEntry = "ServeEmbed"

type preparedRangeMetrics struct {
	Schema       string            `json:"schema"`
	Session      string            `json:"session"`
	Entry        string            `json:"entry"`
	Chip         string            `json:"chip"`
	CUPTIVersion uint32            `json:"cupti_version"`
	Passes       uint              `json:"passes"`
	Names        []string          `json:"names"`
	Files        map[string]string `json:"files"`
	Environment  map[string]string `json:"environment"`
}

func runPrepareRangeMetrics(args []string, out io.Writer, backend metricsBackend) error {
	fs := flag.NewFlagSet("prepare-range-metrics", flag.ContinueOnError)
	fs.Usage = func() { fmt.Fprint(fs.Output(), prepareRangeMetricsUsage) }
	session := fs.String("session", "", "planned injector session")
	chip := fs.String("chip", "", "target CUPTI chip name")
	version := fs.Uint64("cupti-version", 0, "expected native CUPTI version")
	spec := fs.String("metrics", "", "explicit counter names or sets")
	dir := fs.String("out-dir", "", "new native counter request directory")
	if err := fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return nil
		}
		return err
	}
	if fs.NArg() != 0 || !validRangeMetricSession(*session) || !chipDirName(*chip) || *version == 0 || *version > uint64(^uint32(0)) || *spec == "" || *dir == "" {
		return errors.New("prepare-range-metrics requires a nonzero lowercase hex session, chip, native CUPTI version, metrics and new output directory")
	}
	output, err := filepath.Abs(*dir)
	if err != nil {
		return err
	}
	if _, err := os.Lstat(output); !errors.Is(err, os.ErrNotExist) {
		return errors.New("prepare-range-metrics requires an unused output directory")
	}
	names, err := parseMetricsSpec(*spec)
	if err != nil {
		return err
	}
	if len(names) > 64 || len(strings.Join(names, "\n"))+1 > 64<<10 {
		return errors.New("metric inventory exceeds the native request limits")
	}
	actual, err := backend.Version()
	if err != nil || actual != uint32(*version) {
		return errors.Join(fmt.Errorf("host CUPTI version %d does not match target %d", actual, *version), err)
	}
	chips, err := backend.Chips()
	if err != nil {
		return err
	}
	if !slices.Contains(chips, *chip) {
		return fmt.Errorf("chip %q is not supported by the pinned CUPTI", *chip)
	}
	plan, err := backend.Plan(*chip, names)
	if err != nil {
		if plan != nil {
			err = errors.Join(err, plan.Close())
		}
		return err
	}
	config, passes := plan.Configuration()
	if err := plan.Close(); err != nil {
		return err
	}
	if passes != 1 || len(config) == 0 || len(config) > 16<<20 {
		return fmt.Errorf("ServeEmbed request requires one nonempty counter pass, got %d passes", passes)
	}
	req := metricsRequest{Sets: 1, Skip: 0, BudgetPPM: 1000000, Gap: 1, Exclude: excludeOtherServeEmbedSymbols()}
	if err := os.Mkdir(output, 0o700); err != nil {
		return err
	}
	if err := os.WriteFile(filepath.Join(output, "request.txt"), []byte(req.text()), 0o600); err != nil {
		return err
	}
	if err := writeMetricsChipPlan(output, *chip, names, config, passes); err != nil {
		return err
	}
	receipt := preparedRangeMetrics{
		Schema: "cudaprof-serve-range-plan/v1", Session: *session, Entry: tpServingMetricEntry, Chip: *chip,
		CUPTIVersion: actual, Passes: passes, Names: names, Files: make(map[string]string),
		Environment: map[string]string{"CUDAPROF_METRICS": output, "CUDAPROF_SESSION": *session},
	}
	for path, data := range map[string][]byte{
		"request.txt":                       []byte(req.text()),
		filepath.Join(*chip, "request.txt"): []byte("passes 1\n"),
		filepath.Join(*chip, "names.txt"):   []byte(strings.Join(names, "\n") + "\n"),
		filepath.Join(*chip, "config.bin"):  config,
	} {
		receipt.Files[path] = fmt.Sprintf("%x", sha256.Sum256(data))
	}
	data, err := json.Marshal(receipt)
	if err != nil {
		return err
	}
	if err := os.WriteFile(filepath.Join(output, "plan.json"), data, 0600); err != nil {
		return err
	}
	return json.NewEncoder(out).Encode(receipt)
}

func validRangeMetricSession(value string) bool {
	decoded, err := hex.DecodeString(value)
	if err != nil || len(decoded) != 16 || strings.ToLower(value) != value {
		return false
	}
	return !slices.Equal(decoded, make([]byte, 16))
}

// The injector's legacy exclude field is POSIX ERE. Use alternatives
// for a short prefix, a mismatching byte, or a longer exact prefix.
func excludeOtherServeEmbedSymbols() string {
	entry := tpServingMetricEntry
	parts := []string{"^$", "^" + entry + ".+$"}
	for i := range len(entry) {
		if i != 0 {
			parts = append(parts, "^"+entry[:i]+"$")
		}
		parts = append(parts, "^"+entry[:i]+"[^"+entry[i:i+1]+"].*$")
	}
	return strings.Join(parts, "|")
}
