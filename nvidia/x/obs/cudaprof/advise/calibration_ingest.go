package advise

import (
	"errors"
	"fmt"
	"strings"
	"time"
)

// VerdictCalibrationInput is the rule attribution and result of a measured verdict.
type VerdictCalibrationInput struct {
	VerdictID        string
	RuleID           string
	RuleIDs          []string
	Kernel           string
	TargetArch       string
	PredictedGainPct float64
	MeasuredGainPct  float64
	Source           string
}

// AppendCalibrationVerdictUnique records in once per nonempty verdict ID.
// It returns the previously recorded entry when the ID is already present.
func AppendCalibrationVerdictUnique(path string, in VerdictCalibrationInput) (CalibrationEntry, bool, error) {
	e, err := normalizeCalibrationEntry(CalibrationEntry{
		VerdictID: in.VerdictID, RuleID: in.RuleID, RuleIDs: in.RuleIDs,
		Kernel: in.Kernel, TargetArch: in.TargetArch, Source: in.Source,
		PredictedGainPct: in.PredictedGainPct, MeasuredGainPct: in.MeasuredGainPct,
		Timestamp: time.Now().UTC(),
	})
	if err != nil {
		return CalibrationEntry{}, false, err
	}
	if e.VerdictID == "" || strings.TrimSpace(path) == "" {
		return CalibrationEntry{}, false, errors.New("calibration verdict requires a ledger path and verdict ID")
	}
	f, err := openCalibrationLedgerForAppend(path)
	if err != nil {
		return CalibrationEntry{}, false, err
	}
	defer f.Close()
	if err := lockCalibrationLedger(f); err != nil {
		return CalibrationEntry{}, false, fmt.Errorf("lock calibration ledger: %w", err)
	}
	ledger := NewCalibrationLedger()
	if err := ledger.readJSONL(f); err != nil {
		return CalibrationEntry{}, false, fmt.Errorf("read calibration ledger: %w", err)
	}
	for _, existing := range ledger.entries {
		if existing.VerdictID == e.VerdictID {
			return existing, false, nil
		}
	}
	if err := writeCalibrationEntry(f, e); err != nil {
		return CalibrationEntry{}, false, err
	}
	return e, true, nil
}
