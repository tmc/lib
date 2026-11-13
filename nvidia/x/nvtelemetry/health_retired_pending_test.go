package nvtelemetry

import (
	"context"
	"testing"

	"github.com/tmc/lib/nvidia/nvml"
)

// fitDevice is a healthNVMLDevice whose readings and per-query errors a
// test sets.
type fitDevice struct {
	uuid                        string
	ecc                         uint64
	pages                       uint32
	pending                     nvml.EnableState
	remapPending, remapFailure  uint32
	eccErr, pagesErr, pendErr   error
	remapErr, otherErr, lostErr error
}

func (d *fitDevice) UUID() (string, error) { return d.uuid, nil }
func (d *fitDevice) TotalEccErrors(t nvml.MemoryErrorType, _ nvml.EccCounterType) (uint64, error) {
	if t == nvml.MemoryErrorTypeCorrected {
		return 0, d.lostErr
	}
	return d.ecc, firstErr(d.lostErr, d.eccErr)
}
func (d *fitDevice) RetiredPagesV1(_ nvml.PageRetirementCause, count *uint32, _ *uint64) error {
	*count = d.pages
	return firstErr(d.lostErr, d.pagesErr)
}
func (d *fitDevice) RetiredPagesPendingStatus(p *nvml.EnableState) error {
	*p = d.pending
	return firstErr(d.lostErr, d.pendErr)
}
func (d *fitDevice) RemappedRows() (uint32, uint32, uint32, uint32, error) {
	return 0, 0, d.remapPending, d.remapFailure, firstErr(d.lostErr, d.remapErr)
}
func (d *fitDevice) Temperature(nvml.TemperatureSensors) (uint32, error) { return 40, d.lostErr }
func (d *fitDevice) PowerUsage() (uint32, error)                         { return 50000, d.lostErr }
func (d *fitDevice) CurrentClocksEventReasons() (uint64, error)          { return 0, d.lostErr }
func (d *fitDevice) CurrPcieLinkGeneration() (uint32, error)             { return 4, d.lostErr }
func (d *fitDevice) CurrPcieLinkWidth() (uint32, error)                  { return 16, d.lostErr }
func (d *fitDevice) NvLinkState(uint32) (nvml.EnableState, error) {
	return nvml.FeatureEnabled, d.lostErr
}

func firstErr(errs ...error) error {
	for _, err := range errs {
		if err != nil {
			return err
		}
	}
	return nil
}

func fitHealth(t *testing.T, d *fitDevice) HealthSnapshot {
	t.Helper()
	r, err := newNVMLHealthReader(d, NewFakeClock(1, 1), "node", "epoch", MIGScopeDisabled, nil, "fixture-v1")
	if err != nil {
		t.Fatal(err)
	}
	s, err := r.Read(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	return *s
}

func TestRetiredPagesPending(t *testing.T) {
	for _, tt := range []struct {
		state nvml.EnableState
		err   error
		want  uint64
		ok    bool
	}{
		{nvml.FeatureDisabled, nil, 0, true},
		{nvml.FeatureEnabled, nil, 1, true},
		{nvml.EnableState(7), nil, 0, false},
		{nvml.FeatureEnabled, nvml.ErrNotSupported, 0, false},
	} {
		got, err := retiredPagesPending(&fitDevice{pending: tt.state, pendErr: tt.err})
		if got != tt.want || (err == nil) != tt.ok {
			t.Errorf("retiredPagesPending(%d, %v) = %d, %v", tt.state, tt.err, got, err)
		}
	}
	s := fitHealth(t, &fitDevice{uuid: "G", pending: nvml.FeatureEnabled})
	for _, o := range s.Observations {
		if o.Reading.Name == "retired_pages_pending" {
			if o.Reading.Unit != "boolean" || o.Reading.IntValue != 1 || o.Reading.Evidence != EvidenceMeasured {
				t.Errorf("retired_pages_pending reading = %+v", o.Reading)
			}
			return
		}
	}
	t.Error("no retired_pages_pending observation")
}
