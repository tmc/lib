package parity

import (
	"encoding/json"
	"math"
)

// A nonzero error against a zero reference has infinite relative error.
// Keep it for comparisons. JSON has no infinity, so report it as null.
func relativeJSON(v float64) *float64 {
	if math.IsInf(v, 1) {
		return nil
	}
	return &v
}

// MarshalJSON encodes undefined relative errors as null.
func (r TensorReport) MarshalJSON() ([]byte, error) {
	type report TensorReport
	return json.Marshal(struct {
		report
		Aggregate *float64 `json:"aggregate_rel_rmse"`
	}{report(r), relativeJSON(r.AggregateRelRMSE)})
}

// MarshalJSON encodes undefined relative errors as null.
func (s RowSummary) MarshalJSON() ([]byte, error) {
	type summary RowSummary
	return json.Marshal(struct {
		summary
		Aggregate *float64 `json:"aggregate_rel_rmse"`
		Median    *float64 `json:"median_rel_rmse"`
		P99       *float64 `json:"p99_rel_rmse"`
		Max       *float64 `json:"max_rel_rmse"`
	}{summary(s), relativeJSON(s.AggregateRelRMSE), relativeJSON(s.MedianRelRMSE),
		relativeJSON(s.P99RelRMSE), relativeJSON(s.MaxRelRMSE)})
}

// MarshalJSON encodes undefined relative errors as null.
func (e TapBisectEntry) MarshalJSON() ([]byte, error) {
	type entry TapBisectEntry
	return json.Marshal(struct {
		entry
		Aggregate *float64 `json:"aggregate_rel_rmse"`
		Median    *float64 `json:"median_rel_rmse"`
		Max       *float64 `json:"max_rel_rmse"`
	}{entry(e), relativeJSON(e.AggregateRelRMSE), relativeJSON(e.MedianRelRMSE),
		relativeJSON(e.MaxRelRMSE)})
}
