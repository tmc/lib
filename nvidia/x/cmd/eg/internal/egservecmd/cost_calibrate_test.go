package egservecmd

import (
	"bytes"
	"encoding/json"
	"errors"
	"math"
	"net/http"
	"net/http/httptest"
	"testing"
)

// syntheticSamples returns samples whose latencies are exactly
// truth . features, so a correct fit recovers truth.
func syntheticSamples(truth [6]float64) []CalibrationSample {
	var samples []CalibrationSample
	for i := range 12 {
		var x [6]float64
		for k := range 6 {
			x[k] = float64((i*7+k*3)%11 + 1)
		}
		samples = append(samples, CalibrationSample{
			Iteration:         i,
			Features:          x,
			MeasuredLatencyUs: dotWeightsFeatures(truth, x),
		})
	}
	return samples
}

func TestCalibrateEGraphCostModelRecoversWeights(t *testing.T) {
	truth := [6]float64{1.5, 0.5, 2, 3, 1, 0.25}
	rep, err := CalibrateEGraphCostModel("sm_121a", syntheticSamples(truth))
	if err != nil {
		t.Fatalf("CalibrateEGraphCostModel: %v", err)
	}
	got := rep.PosteriorWeights.toArray()
	for k := range 6 {
		if math.Abs(got[k]-truth[k]) > 0.01 {
			t.Fatalf("posterior weights = %v, want %v", got, truth)
		}
	}
	if rep.Measurement != "measured" || rep.SampleCount != 12 {
		t.Fatalf("Measurement=%q SampleCount=%d, want measured/12", rep.Measurement, rep.SampleCount)
	}
	if rep.PosteriorMAPEPct > 0.01 || rep.PosteriorMAPEPct >= rep.PriorMAPEPct {
		t.Fatalf("MAPE prior=%v posterior=%v, want posterior ~0 and below prior", rep.PriorMAPEPct, rep.PosteriorMAPEPct)
	}
}

func TestCalibrateEGraphCostModelRefusesUnmeasured(t *testing.T) {
	if _, err := CalibrateEGraphCostModel("sm_121a", nil); !errors.Is(err, errNoCalibrationRecord) {
		t.Fatalf("CalibrateEGraphCostModel(nil) err = %v, want %v", err, errNoCalibrationRecord)
	}
	samples := syntheticSamples([6]float64{1, 1, 1, 1, 1, 1})
	samples[3].MeasuredLatencyUs = 0
	if _, err := CalibrateEGraphCostModel("sm_121a", samples); !errors.Is(err, errNoCalibrationRecord) {
		t.Fatalf("CalibrateEGraphCostModel(unmeasured sample) err = %v, want %v", err, errNoCalibrationRecord)
	}
}

func TestCostCalibrateHTTPEndpoint(t *testing.T) {
	srv, err := NewEGServer(ServerConfig{Arch: "sm_121a", HiddenDim: 256, IntermDim: 512, Layers: 4})
	if err != nil {
		t.Fatalf("NewEGServer: %v", err)
	}

	// GET: the recorded trajectory has no measurements, so the report declines.
	rec := httptest.NewRecorder()
	srv.handleEGraphCalibrate(rec, httptest.NewRequest(http.MethodGet, "/v1/egraph/calibrate", nil))
	if rec.Code != http.StatusOK {
		t.Fatalf("GET status = %d, want 200; body=%s", rec.Code, rec.Body.String())
	}
	var got CostCalibrationReport
	if err := json.Unmarshal(rec.Body.Bytes(), &got); err != nil {
		t.Fatalf("decode GET: %v", err)
	}
	if got.Measurement != MeasurementUnknown || got.PosteriorWeights != nil || len(got.Residuals) != 0 {
		t.Fatalf("GET report = %+v, want a decline with %q and no fit", got, MeasurementUnknown)
	}

	// POST with measured samples fits them.
	body, _ := json.Marshal(map[string]any{"samples": syntheticSamples([6]float64{2, 1, 1, 1, 1, 1})})
	rec = httptest.NewRecorder()
	srv.handleEGraphCalibrate(rec, httptest.NewRequest(http.MethodPost, "/v1/egraph/calibrate", bytes.NewReader(body)))
	if rec.Code != http.StatusOK {
		t.Fatalf("POST status = %d, want 200; body=%s", rec.Code, rec.Body.String())
	}
	got = CostCalibrationReport{}
	if err := json.Unmarshal(rec.Body.Bytes(), &got); err != nil {
		t.Fatalf("decode POST: %v", err)
	}
	if got.Measurement != "measured" || got.PosteriorWeights == nil || math.Abs(got.PosteriorWeights.HBMBandwidthWeight-2) > 0.01 {
		t.Fatalf("POST report = %+v, want a fit with HBM weight 2", got)
	}

	// POST with an unmeasured sample is refused.
	body = []byte(`{"samples":[{"iteration":0,"features":[1,1,1,1,1,1],"measured_latency_us":0}]}`)
	rec = httptest.NewRecorder()
	srv.handleEGraphCalibrate(rec, httptest.NewRequest(http.MethodPost, "/v1/egraph/calibrate", bytes.NewReader(body)))
	if rec.Code != http.StatusBadRequest {
		t.Fatalf("POST unmeasured status = %d, want 400", rec.Code)
	}

	rec = httptest.NewRecorder()
	srv.handleEGraphCalibrate(rec, httptest.NewRequest(http.MethodDelete, "/v1/egraph/calibrate", nil))
	if rec.Code != http.StatusMethodNotAllowed {
		t.Fatalf("DELETE status = %d, want 405", rec.Code)
	}
}
