package calibrationcmd

import (
	"crypto/sha256"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"strings"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof/advise"
	"github.com/tmc/lib/nvidia/x/obs/cuptix/benchfmt"
)

// Options attributes a verdict to explicitly selected advice.
type Options struct {
	Path, Rule, Rules, Kernel, Advice string
}

func (o *Options) Flags(fs *flag.FlagSet, ledgerFlag string) {
	fs.StringVar(&o.Path, ledgerFlag, "", "append the verdict once to this calibration ledger (or CUDAPROF_CALIBRATION_LEDGER)")
	fs.StringVar(&o.Rule, "rule", "", "single advice rule credited by the verdict")
	fs.StringVar(&o.Rules, "rules", "", "comma-separated rules credited jointly")
	fs.StringVar(&o.Kernel, "kernel", "", "kernel to attribute the verdict to")
	fs.StringVar(&o.Advice, "advise", "", "JSON report with predicted gains")
}

func (o Options) Ledger() string {
	if o.Path != "" {
		return o.Path
	}
	return os.Getenv("CUDAPROF_CALIBRATION_LEDGER")
}

func (o Options) Enabled() bool {
	return o.Ledger() != "" && (o.Path != "" || o.Rule != "" || o.Rules != "" || o.Advice != "")
}

// Append adds a measured result expressed as latency reduction percent.
func (o Options) Append(verdictID, arch, source string, gain float64) (advise.CalibrationEntry, bool, error) {
	rule := strings.TrimSpace(o.Rule)
	var rules []string
	seen := make(map[string]bool)
	for _, s := range strings.Split(o.Rules, ",") {
		if s = strings.TrimSpace(s); s != "" && !seen[s] {
			rules = append(rules, s)
			seen[s] = true
		}
	}
	if (rule == "") == (len(rules) == 0) {
		return advise.CalibrationEntry{}, false, errors.New("specify one of -rule or -rules")
	}
	selected := rules
	if rule != "" {
		selected = []string{rule}
	}
	var rep advise.Report
	if o.Advice != "" {
		f, err := os.Open(o.Advice)
		if err != nil {
			return advise.CalibrationEntry{}, false, err
		}
		err = json.NewDecoder(io.LimitReader(f, 64<<20)).Decode(&rep)
		f.Close()
		if err != nil {
			return advise.CalibrationEntry{}, false, fmt.Errorf("read advice: %w", err)
		}
	}
	var predicted float64
	for _, id := range selected {
		var gain float64
		for _, item := range rep.Items {
			if o.Kernel != "" && item.Location.Kernel != o.Kernel {
				continue
			}
			if item.Rule == id {
				gain = max(gain, item.PredictedGainPct)
			}
			for _, pattern := range item.Patterns {
				if pattern.Rule == id {
					gain = max(gain, pattern.PredictedGainPct)
				}
			}
		}
		if gain == 0 {
			gain, _ = advise.RuleExpectedGainPct(id)
		}
		if gain <= 0 {
			return advise.CalibrationEntry{}, false, fmt.Errorf("rule %q has no predicted gain", id)
		}
		// Joint verdicts receive no per-rule credit. Taking the maximum
		// avoids adding predictions for potentially overlapping effects.
		predicted = max(predicted, gain)
	}
	return advise.AppendCalibrationVerdictUnique(o.Ledger(), advise.VerdictCalibrationInput{
		VerdictID: verdictID, RuleID: rule, RuleIDs: rules, Kernel: o.Kernel,
		TargetArch: arch, Source: source, PredictedGainPct: predicted, MeasuredGainPct: gain,
	})
}

// AppendScoreABBA appends a measured ScoreABBA verdict.
func (o Options) AppendScoreABBA(v *benchfmt.ScoreABBAVerdictResult) (advise.CalibrationEntry, bool, error) {
	if v == nil {
		return advise.CalibrationEntry{}, false, errors.New("calibration requires a ScoreABBA verdict")
	}
	gain := v.MedianSpeedupPct
	if gain == nil {
		gain = v.MeanSpeedupPct
	}
	if gain == nil {
		return advise.CalibrationEntry{}, false, errors.New("ScoreABBA verdict has no measured gain")
	}
	if v.ParityPassed != nil && !*v.ParityPassed || v.HeldOutPassed != nil && !*v.HeldOutPassed {
		return advise.CalibrationEntry{}, false, errors.New("ScoreABBA verdict failed parity or held-out qualification")
	}
	id, err := VerdictID("scoreabba", v)
	if err != nil {
		return advise.CalibrationEntry{}, false, err
	}
	return o.Append(id, v.DeviceArch, "scoreabba-auto", *gain)
}

// VerdictID identifies canonical verdict contents across input filenames.
func VerdictID(source string, verdict any) (string, error) {
	b, err := json.Marshal(verdict)
	if err != nil {
		return "", err
	}
	return fmt.Sprintf("%s:%x", source, sha256.Sum256(b)), nil
}
