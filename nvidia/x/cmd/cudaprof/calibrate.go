package main

import (
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"math"
	"os"
	"strings"
	"text/tabwriter"
	"time"

	"github.com/tmc/lib/nvidia/x/cmd/cudaprof/internal/calibrationcmd"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/advise"
	"github.com/tmc/lib/nvidia/x/obs/cuptix/benchfmt"
)

const calibrateUsage = `usage: cudaprof calibrate record -ledger FILE (-rule ID | -rules ID1,ID2,...) -predicted PCT (-before US -after US | -speedup X | -measured PCT) [-arch SM] [-kernel NAME] [-verdict ID] [-note TEXT]
       cudaprof calibrate ingest -ledger FILE -verdict FILE (-rule ID | -rules ID1,ID2,...) [-advise FILE] [-kernel NAME]
       cudaprof calibrate report [-ledger FILE] [-arch SM] [-json]`

func runCalibrateCommand(args []string, out io.Writer) error {
	if len(args) == 0 || isHelpFlag(args[0]) {
		fmt.Fprintln(out, calibrateUsage)
		return nil
	}
	switch args[0] {
	case "record":
		return runCalibrateRecord(args[1:], out)
	case "ingest":
		return runCalibrateIngest(args[1:], out)
	case "report":
		return runCalibrateReport(args[1:], out)
	default:
		return fmt.Errorf("unknown calibrate subcommand %q\n%s", args[0], calibrateUsage)
	}
}

func runCalibrateIngest(args []string, out io.Writer) error {
	fs := flag.NewFlagSet("calibrate ingest", flag.ContinueOnError)
	fs.SetOutput(out)
	var o calibrationcmd.Options
	o.Flags(fs, "ledger")
	var path string
	fs.StringVar(&path, "verdict", "", "ScoreABBA verdict JSON")
	if err := fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return nil
		}
		return err
	}
	if fs.NArg() != 0 || path == "" || o.Ledger() == "" {
		return errors.New("calibrate ingest requires -verdict and a ledger path")
	}
	f, err := os.Open(path)
	if err != nil {
		return err
	}
	defer f.Close()
	v, err := benchfmt.DecodeScoreABBAVerdict(f)
	if err != nil {
		return err
	}
	entry, appended, err := o.AppendScoreABBA(v.Result)
	if err != nil {
		return fmt.Errorf("calibrate ingest: %w", err)
	}
	action := "recorded"
	if !appended {
		action = "already recorded"
	}
	_, err = fmt.Fprintf(out, "%s calibration verdict %s\n", action, entry.VerdictID)
	return err
}

func runCalibrateRecord(args []string, out io.Writer) error {
	fs := flag.NewFlagSet("calibrate record", flag.ContinueOnError)
	fs.SetOutput(io.Discard)

	var (
		ledgerPath   string
		ruleID       string
		rulesCSV     string
		verdictID    string
		kernel       string
		arch         string
		predicted    float64
		predictedPct float64
		measured     float64
		measuredPct  float64
		before       float64
		after        float64
		speedup      float64
		source       string
		note         string
	)
	fs.StringVar(&ledgerPath, "ledger", "", "path to JSONL calibration ledger")
	fs.StringVar(&ruleID, "rule", "", "single-cause rule_id")
	fs.StringVar(&rulesCSV, "rules", "", "comma-separated rule_ids for a joint multi-cause verdict")
	fs.StringVar(&verdictID, "verdict", "", "verdict identifier")
	fs.StringVar(&kernel, "kernel", "", "kernel name")
	fs.StringVar(&arch, "arch", "", "target SM architecture (e.g. sm_103a)")
	fs.Float64Var(&predicted, "predicted", 0, "predicted latency reduction percentage")
	fs.Float64Var(&predictedPct, "predicted-pct", 0, "alias for -predicted")
	fs.Float64Var(&measured, "measured", math.NaN(), "measured latency reduction percentage")
	fs.Float64Var(&measuredPct, "measured-pct", math.NaN(), "alias for -measured")
	fs.Float64Var(&before, "before", 0, "before latency (any positive unit matching -after)")
	fs.Float64Var(&after, "after", 0, "after latency (any positive unit matching -before)")
	fs.Float64Var(&speedup, "speedup", 0, "measured speedup (before/after)")
	fs.StringVar(&source, "source", "", "verdict source label")
	fs.StringVar(&note, "note", "", "free-text note")

	if err := fs.Parse(args); err != nil {
		return fmt.Errorf("calibrate record: %w\n%s", err, calibrateUsage)
	}
	if strings.TrimSpace(ledgerPath) == "" {
		return errors.New("calibrate record: -ledger is required")
	}

	pred := predicted
	if pred == 0 {
		pred = predictedPct
	}
	if pred <= 0 || math.IsNaN(pred) || math.IsInf(pred, 0) {
		return errors.New("calibrate record: -predicted must be > 0")
	}

	var ruleIDs []string
	if strings.TrimSpace(rulesCSV) != "" {
		for _, part := range strings.Split(rulesCSV, ",") {
			if s := strings.TrimSpace(part); s != "" {
				ruleIDs = append(ruleIDs, s)
			}
		}
	}
	if strings.TrimSpace(ruleID) == "" && len(ruleIDs) == 0 {
		return errors.New("calibrate record: -rule or -rules is required")
	}

	hasBeforeAfter := before > 0 || after > 0
	hasSpeedup := speedup > 0
	hasMeasured := !math.IsNaN(measured) || !math.IsNaN(measuredPct)

	var measGain, measSpeedup float64
	switch {
	case hasBeforeAfter:
		if before <= 0 || after <= 0 {
			return errors.New("calibrate record: both -before and -after must be > 0")
		}
		measGain = (before - after) / before * 100.0
		measSpeedup = before / after
	case hasSpeedup:
		if speedup <= 0 || math.IsNaN(speedup) || math.IsInf(speedup, 0) {
			return errors.New("calibrate record: -speedup must be > 0")
		}
		measSpeedup = speedup
		measGain = (1.0 - 1.0/speedup) * 100.0
	case hasMeasured:
		if !math.IsNaN(measured) {
			measGain = measured
		} else {
			measGain = measuredPct
		}
		if measGain < 100 {
			measSpeedup = 100.0 / (100.0 - measGain)
		}
	default:
		return errors.New("calibrate record: specify -before/-after, -speedup, or -measured")
	}

	entry := advise.CalibrationEntry{
		RuleID:           strings.TrimSpace(ruleID),
		RuleIDs:          ruleIDs,
		VerdictID:        strings.TrimSpace(verdictID),
		Kernel:           strings.TrimSpace(kernel),
		TargetArch:       strings.TrimSpace(arch),
		PredictedGainPct: pred,
		MeasuredGainPct:  measGain,
		MeasuredSpeedup:  measSpeedup,
		Ratio:            measGain / pred,
		Timestamp:        time.Now().UTC(),
		Source:           strings.TrimSpace(source),
		Note:             strings.TrimSpace(note),
	}
	if err := advise.AppendCalibrationEntry(ledgerPath, entry); err != nil {
		return fmt.Errorf("calibrate record: %w", err)
	}
	kind := "single"
	label := entry.RuleID
	if len(ruleIDs) > 1 || (entry.RuleID != "" && len(ruleIDs) > 0) {
		kind = "joint"
		label = strings.Join(ruleIDs, ",")
	} else if label == "" && len(ruleIDs) == 1 {
		label = ruleIDs[0]
	}
	fmt.Fprintf(out, "recorded %s calibration verdict %s for %s (predicted=%.1f%% measured=%.1f%% speedup=%.2fx ratio=%.2f)\n",
		kind, entry.VerdictID, label, entry.PredictedGainPct, entry.MeasuredGainPct, entry.MeasuredSpeedup, entry.Ratio)
	return nil
}

func runCalibrateReport(args []string, out io.Writer) error {
	fs := flag.NewFlagSet("calibrate report", flag.ContinueOnError)
	fs.SetOutput(io.Discard)

	var (
		ledgerPath string
		arch       string
		asJSON     bool
	)
	fs.StringVar(&ledgerPath, "ledger", "", "optional user JSONL ledger overlaid on embedded seed")
	fs.StringVar(&arch, "arch", "", "target SM architecture for arch-first aggregation")
	fs.BoolVar(&asJSON, "json", false, "output JSON")

	if err := fs.Parse(args); err != nil {
		return fmt.Errorf("calibrate report: %w\n%s", err, calibrateUsage)
	}

	ledger, err := advise.LoadCalibrationLedger(ledgerPath)
	if err != nil {
		return fmt.Errorf("calibrate report: %w", err)
	}
	summaries := ledger.AllSummaries(arch)

	if asJSON {
		data, err := json.MarshalIndent(summaries, "", "  ")
		if err != nil {
			return fmt.Errorf("calibrate report: %w", err)
		}
		fmt.Fprintln(out, string(data))
		return nil
	}

	tw := tabwriter.NewWriter(out, 0, 4, 2, ' ', 0)
	fmt.Fprintln(tw, "RULE\tSAMPLES\tDISTINCT_KERNELS\tHIT_RATE\tMEDIAN_RATIO\tDAMPING\tARCH\tJOINT_SAMPLES")
	for _, s := range summaries {
		hitRate := "-"
		medRatio := "-"
		archCol := "-"
		if s.Samples > 0 {
			hitRate = fmt.Sprintf("%.2f", s.HitRate)
			medRatio = fmt.Sprintf("%.2f", s.MedianRatio)
			if s.ArchUsed != "" {
				archCol = s.ArchUsed
			}
		}
		fmt.Fprintf(tw, "%s\t%d\t%d\t%s\t%s\t%.2f\t%s\t%d\n",
			s.RuleID, s.Samples, s.DistinctKernels, hitRate, medRatio, s.DampingFactor, archCol, s.JointSamples)
	}
	return tw.Flush()
}
