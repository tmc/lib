package main

import (
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"strings"

	"github.com/tmc/lib/nvidia/x/cmd/internal/kernelfuzz"
)

const reductionOracleUsage = "usage: cudavet oracle [-format=text|json] [-json] [-mode=exact|set-invariant] [-max-ulp=N] [-self-check] [-list] [-profile=NAME] [-ref=NAME|FILE -cand=NAME|FILE]"

// OracleSelfCheckReport is the JSON output of "cudavet oracle -self-check".
type OracleSelfCheckReport struct {
	OK                 bool                   `json:"ok"`
	Exact4Fingerprints map[string]string      `json:"exact4_fingerprints"`
	DistinctCount      int                    `json:"distinct_count"`
	ExpectedCount      int                    `json:"expected_count"`
	SelfMatches        []kernelfuzz.OrderDiff `json:"self_matches"`
	NegativeControls   []kernelfuzz.OrderDiff `json:"negative_controls"`
	Failures           []string               `json:"failures,omitempty"`
}

func runReductionOracle(args []string, stdout, stderr io.Writer) int {
	fs := flag.NewFlagSet("oracle", flag.ContinueOnError)
	fs.SetOutput(stderr)
	formatFlag := fs.String("format", "text", "output format: text or json")
	jsonFlag := fs.Bool("json", false, "shorthand for -format=json")
	modeFlag := fs.String("mode", string(kernelfuzz.VerifyExact), "tie verification mode: exact or set-invariant")
	maxULP := fs.Uint("max-ulp", 0, "maximum allowed float32 ULP distance (0 = bit-for-bit)")
	selfCheck := fs.Bool("self-check", false, "run built-in exact4 self-check and negative controls")
	listFlag := fs.Bool("list", false, "list built-in order profiles and probes")
	profileFlag := fs.String("profile", "", "emit OrderFingerprint for a built-in profile name")
	refFlag := fs.String("ref", "", "reference profile name or JSON fingerprint file")
	candFlag := fs.String("cand", "", "candidate profile name or JSON fingerprint file")
	fs.Usage = func() {
		fmt.Fprintln(stderr, reductionOracleUsage)
		fs.PrintDefaults()
	}
	if err := fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return 0
		}
		return 2
	}

	asJSON := *jsonFlag || strings.EqualFold(*formatFlag, "json")
	if !asJSON && !strings.EqualFold(*formatFlag, "text") {
		fmt.Fprintf(stderr, "cudavet oracle: unsupported -format %q (want text or json)\n", *formatFlag)
		return 2
	}

	mode := kernelfuzz.VerifyMode(strings.TrimSpace(*modeFlag))
	if mode != kernelfuzz.VerifyExact && mode != kernelfuzz.VerifySetInvariant {
		fmt.Fprintf(stderr, "cudavet oracle: unsupported -mode %q (want exact or set-invariant)\n", *modeFlag)
		return 2
	}

	suite := kernelfuzz.DefaultOrderProbeSuite()

	if *listFlag {
		return writeOracleList(stdout, asJSON, suite)
	}
	if *selfCheck {
		return runOracleSelfCheck(stdout, asJSON, suite)
	}
	if *profileFlag != "" {
		fp, err := loadOrBuildFingerprint(*profileFlag, suite)
		if err != nil {
			fmt.Fprintf(stderr, "cudavet oracle: %v\n", err)
			return 2
		}
		return writeFingerprint(stdout, asJSON, fp)
	}
	if *refFlag != "" || *candFlag != "" {
		if *refFlag == "" || *candFlag == "" {
			fmt.Fprintln(stderr, "cudavet oracle: both -ref and -cand are required for comparison")
			return 2
		}
		refFP, err := loadOrBuildFingerprint(*refFlag, suite)
		if err != nil {
			fmt.Fprintf(stderr, "cudavet oracle: -ref: %v\n", err)
			return 2
		}
		candFP, err := loadOrBuildFingerprint(*candFlag, suite)
		if err != nil {
			fmt.Fprintf(stderr, "cudavet oracle: -cand: %v\n", err)
			return 2
		}
		diff := kernelfuzz.VerifyOrderMatch(refFP, candFP, kernelfuzz.VerifyOptions{
			Mode:   mode,
			MaxULP: uint32(*maxULP),
		})
		return writeOrderDiff(stdout, asJSON, diff)
	}

	// Default action when invoked with no selector flags: run self-check.
	return runOracleSelfCheck(stdout, asJSON, suite)
}

func loadOrBuildFingerprint(spec string, suite kernelfuzz.ProbeSuite) (kernelfuzz.OrderFingerprint, error) {
	if prof, ok := kernelfuzz.BuiltinOrderProfile(spec); ok {
		return kernelfuzz.FingerprintOrder(prof.Name, prof.OrderClass, suite, prof.Reduce, prof.Tie), nil
	}
	raw, err := os.ReadFile(spec)
	if err != nil {
		return kernelfuzz.OrderFingerprint{}, fmt.Errorf("unknown profile %q and cannot read file: %w", spec, err)
	}
	var fp kernelfuzz.OrderFingerprint
	if err := json.Unmarshal(raw, &fp); err != nil {
		return kernelfuzz.OrderFingerprint{}, fmt.Errorf("parse fingerprint %s: %w", spec, err)
	}
	return fp, nil
}

func runOracleSelfCheck(stdout io.Writer, asJSON bool, suite kernelfuzz.ProbeSuite) int {
	exact4 := []string{
		"flashinfer_rmsnorm",
		"torch_topk_sum",
		"bitonic_tie",
		"fa4_block128_softmax",
	}
	report := OracleSelfCheckReport{
		OK:                 true,
		Exact4Fingerprints: make(map[string]string, len(exact4)),
		ExpectedCount:      len(exact4),
	}

	fps := make(map[string]kernelfuzz.OrderFingerprint, len(exact4))
	seenDigests := make(map[string]string, len(exact4))
	for _, name := range exact4 {
		prof, ok := kernelfuzz.BuiltinOrderProfile(name)
		if !ok {
			report.OK = false
			report.Failures = append(report.Failures, fmt.Sprintf("missing builtin profile %q", name))
			continue
		}
		fp := kernelfuzz.FingerprintOrder(prof.Name, prof.OrderClass, suite, prof.Reduce, prof.Tie)
		fps[name] = fp
		report.Exact4Fingerprints[name] = fp.Digest
		if prev, dup := seenDigests[fp.Digest]; dup {
			report.OK = false
			report.Failures = append(report.Failures, fmt.Sprintf("digest collision between %s and %s", prev, name))
		} else {
			seenDigests[fp.Digest] = name
		}
		sm := kernelfuzz.VerifyOrderMatch(fp, fp, kernelfuzz.VerifyOptions{Mode: kernelfuzz.VerifyExact, MaxULP: 0})
		report.SelfMatches = append(report.SelfMatches, sm)
		if !sm.Match {
			report.OK = false
			report.Failures = append(report.Failures, fmt.Sprintf("self-match failed for %s", name))
		}
	}
	report.DistinctCount = len(seenDigests)

	// Negative controls: verify each exact4 class rejects a mismatched baseline.
	negPairs := [][2]string{
		{"flashinfer_rmsnorm", "left_to_right"},
		{"torch_topk_sum", "left_to_right"},
		{"bitonic_tie", "left_to_right"},
		{"fa4_block128_softmax", "left_to_right"},
	}
	for _, pair := range negPairs {
		refFP, err := loadOrBuildFingerprint(pair[0], suite)
		if err != nil {
			report.OK = false
			report.Failures = append(report.Failures, err.Error())
			continue
		}
		candFP, err := loadOrBuildFingerprint(pair[1], suite)
		if err != nil {
			report.OK = false
			report.Failures = append(report.Failures, err.Error())
			continue
		}
		diff := kernelfuzz.VerifyOrderMatch(refFP, candFP, kernelfuzz.VerifyOptions{Mode: kernelfuzz.VerifyExact, MaxULP: 0})
		report.NegativeControls = append(report.NegativeControls, diff)
		if diff.Match {
			report.OK = false
			report.Failures = append(report.Failures, fmt.Sprintf("negative control %s vs %s unexpectedly matched", pair[0], pair[1]))
		}
	}

	if asJSON {
		enc := json.NewEncoder(stdout)
		enc.SetIndent("", "  ")
		_ = enc.Encode(report)
	} else {
		status := "PASS"
		if !report.OK {
			status = "FAIL"
		}
		fmt.Fprintf(stdout, "cudavet oracle self-check: %s (%d/%d distinct exact4 fingerprints)\n",
			status, report.DistinctCount, report.ExpectedCount)
		for _, name := range exact4 {
			fmt.Fprintf(stdout, "  %-22s %s\n", name, report.Exact4Fingerprints[name])
		}
		for _, f := range report.Failures {
			fmt.Fprintf(stdout, "  FAIL: %s\n", f)
		}
	}
	if !report.OK {
		return 1
	}
	return 0
}

func writeOracleList(stdout io.Writer, asJSON bool, suite kernelfuzz.ProbeSuite) int {
	profiles := kernelfuzz.BuiltinOrderProfiles()
	if asJSON {
		type profileInfo struct {
			Name        string `json:"name"`
			OrderClass  string `json:"order_class"`
			Description string `json:"description"`
		}
		payload := struct {
			Profiles        []profileInfo               `json:"profiles"`
			ReductionProbes []kernelfuzz.ReductionProbe `json:"reduction_probes"`
			TieProbes       []kernelfuzz.TieProbe       `json:"tie_probes"`
		}{
			ReductionProbes: suite.ReductionProbes,
			TieProbes:       suite.TieProbes,
		}
		for _, p := range profiles {
			payload.Profiles = append(payload.Profiles, profileInfo{
				Name:        p.Name,
				OrderClass:  p.OrderClass,
				Description: p.Description,
			})
		}
		enc := json.NewEncoder(stdout)
		enc.SetIndent("", "  ")
		_ = enc.Encode(payload)
		return 0
	}
	fmt.Fprintln(stdout, "Profiles:")
	for _, p := range profiles {
		fmt.Fprintf(stdout, "  %-22s %s\n", p.Name, p.Description)
	}
	fmt.Fprintf(stdout, "Reduction probes (%d):\n", len(suite.ReductionProbes))
	for _, rp := range suite.ReductionProbes {
		fmt.Fprintf(stdout, "  %-24s [%s/%s] %s\n", rp.Name, rp.DType, rp.Kind, rp.Description)
	}
	fmt.Fprintf(stdout, "Tie probes (%d):\n", len(suite.TieProbes))
	for _, tp := range suite.TieProbes {
		fmt.Fprintf(stdout, "  %-24s [k=%d] %s\n", tp.Name, tp.K, tp.Description)
	}
	return 0
}

func writeFingerprint(stdout io.Writer, asJSON bool, fp kernelfuzz.OrderFingerprint) int {
	if asJSON {
		enc := json.NewEncoder(stdout)
		enc.SetIndent("", "  ")
		_ = enc.Encode(fp)
		return 0
	}
	fmt.Fprintf(stdout, "op=%s class=%s digest=%s (%d reduction probes, %d tie probes)\n",
		fp.OpName, fp.OrderClass, fp.Digest, len(fp.Reductions), len(fp.Ties))
	return 0
}

func writeOrderDiff(stdout io.Writer, asJSON bool, diff kernelfuzz.OrderDiff) int {
	if asJSON {
		enc := json.NewEncoder(stdout)
		enc.SetIndent("", "  ")
		_ = enc.Encode(diff)
	} else {
		fmt.Fprintln(stdout, diff.Summary)
		for _, rd := range diff.ReductionDiffs {
			fmt.Fprintf(stdout, "  reduction %s[%d]: ref=%g (%s) cand=%g (%s) ulp=%d: %s\n",
				rd.Probe, rd.Index, rd.RefValue, rd.RefBits, rd.CandValue, rd.CandBits, rd.ULP, rd.Reason)
		}
		for _, td := range diff.TieDiffs {
			fmt.Fprintf(stdout, "  tie %s[%d]: ref=%d cand=%d cluster=%v: %s\n",
				td.Probe, td.Position, td.RefIndex, td.CandIndex, td.Cluster, td.Reason)
		}
	}
	if !diff.Match {
		return 1
	}
	return 0
}
