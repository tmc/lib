package ncclx_test

import (
	"errors"
	"fmt"
	"github.com/tmc/lib/nvidia/x/fabric/ncclx"
	"reflect"
	"testing"
)

// This uses the existing independently identified, constructed rank streams.
// The calibration is a supplied host model, not measured synchronization.
func affineRankSpec(rank int) ncclx.ClockTransformSpec {
	return ncclx.ClockTransformSpec{
		Source:     ncclx.ClockIdentity{Host: fmt.Sprintf("constructed-node-r%d", rank), PID: 2100 + rank, Domain: ncclx.ClockDomainHostRealtime, BootEpoch: fmt.Sprintf("constructed-boot-r%d", rank), ProcessEpoch: fmt.Sprintf("constructed-process-r%d", rank)},
		Reference:  ncclx.ClockIdentity{Host: "constructed-reference-node", Domain: ncclx.ClockDomainHostMonotonic, BootEpoch: "constructed-reference-boot", ProcessEpoch: "constructed-reference-epoch-17"},
		SourceUnit: "nanoseconds", ReferenceUnit: "nanoseconds", Anchors: []ncclx.ClockAnchor{{SourceNS: 1_000_000, ReferenceMinNS: 999_950, ReferenceMaxNS: 1_000_050}}, RateMinPPB: 1_000_000_000, RateMaxPPB: 1_000_000_000, DriftKnown: true, UncertaintyKnown: true, ValidFromNS: 0, ValidUntilNS: 1_000_000_000, WallStepKnown: true, Method: "constructed exchange interval", VerificationRef: fmt.Sprintf("constructed-calibration-r%d.json", rank),
	}
}

func attributeAffine(t *testing.T, scenario string, change func(int, *ncclx.ClockTransformSpec), mutate func(int, *ncclx.ClockMapping), complete bool, compositionUncertainty ...int64) (ncclx.TwoRankDelayReport, error) {
	t.Helper()
	m := loadManifest(t)
	captures := capturesFor(t, scenario) // calls the public strict Inspector reader
	originals := make([][]byte, len(captures))
	for i, c := range captures {
		originals[i] = append([]byte(nil), c.Records[0].Raw...)
	}
	joined := joinCaptures(t, m, captures, m.Scope.Epoch) // public bounded cross-rank Join
	if len(joined.Collectives) != 1 {
		t.Fatal("joined collective absent")
	}
	group := joined.Collectives[0]
	attr := ncclx.NewTwoRankAttributor()
	for _, r := range group.Observations {
		rank := r.Header.Rank
		spec := affineRankSpec(rank)
		if change != nil {
			change(rank, &spec)
		}
		transform, err := ncclx.NewClockTransform(spec)
		if err != nil {
			return ncclx.TwoRankDelayReport{}, err
		}
		if len(compositionUncertainty) != 0 {
			next := spec
			next.Source = spec.Reference
			next.Reference = ncclx.ClockIdentity{Host: "constructed-final-reference", Domain: ncclx.ClockDomainHostMonotonic, BootEpoch: "final-boot", ProcessEpoch: "final-generation"}
			next.Anchors = []ncclx.ClockAnchor{{SourceNS: 1_000_000, ReferenceMinNS: 3_000_000, ReferenceMaxNS: 3_000_000}}
			next.RateMinPPB, next.RateMaxPPB = 2_000_000_000, 2_000_000_000
			next.DriftPPB = 0
			next.UncertaintyNS = compositionUncertainty[0]
			next.VerificationRef = "constructed-second-calibration.json"
			second, err := ncclx.NewClockTransform(next)
			if err != nil {
				return ncclx.TwoRankDelayReport{}, err
			}
			transform, err = ncclx.ComposeClockTransforms(transform, second, "constructed-composition.json")
			if err != nil {
				return ncclx.TwoRankDelayReport{}, err
			}
		}
		mapping := transform.Mapping()
		if mutate != nil {
			mutate(rank, &mapping)
		}
		record := ncclx.Record{Header: r.Header, Metadata: r.Metadata, Collective: &r.Collective, Raw: r.Raw}
		obs, err := ncclx.ObservationFromRecord(record, mapping)
		if err != nil {
			return ncclx.TwoRankDelayReport{}, err
		}
		if complete {
			completion, ok := completionFor(m, scenario, rank, m.Scope.Epoch)
			if !ok {
				t.Fatal("independent constructed completion absent")
			}
			// The manifest uses unit-rate, zero-offset source/reference completion
			// controls. Bind the raw source generation explicitly before alignment.
			completion.Domain = spec.Source.Domain
			completion.Epoch = spec.Source.ProcessEpoch
			completion.BootEpoch = spec.Source.BootEpoch
			completion.UncertaintyNS = 0
			obs, err = obs.WithCompletion(completion)
			if err != nil {
				return ncclx.TwoRankDelayReport{}, err
			}
		}
		if err := attr.AddObservation(obs); err != nil {
			return ncclx.TwoRankDelayReport{}, err
		}
	}
	for i, c := range captures {
		if !reflect.DeepEqual(c.Records[0].Raw, originals[i]) {
			t.Fatal("normalization changed raw Inspector integers")
		}
	}
	return attr.Attribute(group.Communicator, group.Sequence)
}

func TestClockTransformPublicOrdering(t *testing.T) {
	for _, tc := range []struct {
		name      string
		change    func(int, *ncclx.ClockTransformSpec)
		diagnosis ncclx.DelayDiagnosis
		admitted  bool
		delay     int64
	}{
		{name: "separated", diagnosis: ncclx.DiagnosisHostEnqueueSkew, admitted: true, delay: 1000},
		{name: "overlap", change: func(_ int, s *ncclx.ClockTransformSpec) {
			s.Anchors[0].ReferenceMinNS = 999_000
			s.Anchors[0].ReferenceMaxNS = 1_001_000
		}, diagnosis: ncclx.DiagnosisOrderIndeterminate},
		{name: "asymmetric exchange", change: func(rank int, s *ncclx.ClockTransformSpec) {
			if rank == 1 {
				s.Anchors[0].ReferenceMinNS = 998_000
				s.Anchors[0].ReferenceMaxNS = 1_001_000
			}
		}, diagnosis: ncclx.DiagnosisOrderIndeterminate},
		{name: "drift", change: func(rank int, s *ncclx.ClockTransformSpec) {
			if rank == 1 {
				s.DriftPPB = 2_000_000_000
			}
		}, diagnosis: ncclx.DiagnosisOrderIndeterminate},
		{name: "rate uncertainty", change: func(rank int, s *ncclx.ClockTransformSpec) {
			if rank == 1 {
				s.RateMinPPB = 100_000_000
				s.RateMaxPPB = 1_900_000_000
			}
		}, diagnosis: ncclx.DiagnosisOrderIndeterminate},
		{name: "nonunit rate", change: func(rank int, s *ncclx.ClockTransformSpec) {
			if rank == 1 {
				s.RateMinPPB = 2_000_000_000
				s.RateMaxPPB = 2_000_000_000
			}
		}, diagnosis: ncclx.DiagnosisHostEnqueueSkew, admitted: true, delay: 2000},
		{name: "reference boot", change: func(rank int, s *ncclx.ClockTransformSpec) {
			if rank == 1 {
				s.Reference.BootEpoch = "reference-reboot"
			}
		}, diagnosis: ncclx.DiagnosisIncompatibleClocks},
		{name: "reference process", change: func(rank int, s *ncclx.ClockTransformSpec) {
			if rank == 1 {
				s.Reference.ProcessEpoch = "reference-restarted"
			}
		}, diagnosis: ncclx.DiagnosisIncompatibleClocks},
		{name: "reference host", change: func(rank int, s *ncclx.ClockTransformSpec) {
			if rank == 1 {
				s.Reference.Host = "another-reference"
			}
		}, diagnosis: ncclx.DiagnosisIncompatibleClocks},
	} {
		t.Run(tc.name, func(t *testing.T) {
			r, err := attributeAffine(t, "delayed", tc.change, nil, false)
			if err != nil || r.Admitted != tc.admitted || r.Diagnosis != tc.diagnosis || tc.admitted && r.DelayNS != tc.delay {
				t.Fatalf("report %+v err=%v", r, err)
			}
		})
	}
	normal, err := attributeAffine(t, "normal", nil, nil, true)
	if err != nil || !normal.Admitted || normal.Diagnosis != ncclx.DiagnosisNormal {
		t.Fatalf("explicit completion normal control: %+v %v", normal, err)
	}
	partial, err := attributeAffine(t, "normal", nil, nil, false)
	if err != nil || partial.Admitted || partial.Diagnosis != ncclx.DiagnosisPartialRank {
		t.Fatalf("record publication became completion: %+v %v", partial, err)
	}
}

func TestClockTransformPublicRefusals(t *testing.T) {
	for _, tc := range []struct {
		name   string
		change func(int, *ncclx.ClockTransformSpec)
		mutate func(int, *ncclx.ClockMapping)
	}{
		{name: "units", change: func(_ int, s *ncclx.ClockTransformSpec) { s.SourceUnit = "microseconds" }},
		{name: "wall step", change: func(_ int, s *ncclx.ClockTransformSpec) { s.WallStepObserved = true }},
		{name: "wall step unknown", change: func(_ int, s *ncclx.ClockTransformSpec) { s.WallStepKnown = false }},
		{name: "anchors", change: func(_ int, s *ncclx.ClockTransformSpec) { s.Anchors = nil }},
		{name: "expired", change: func(rank int, s *ncclx.ClockTransformSpec) {
			if rank == 1 {
				s.ValidUntilNS = 1_300_999
			}
		}},
		{name: "source boot", mutate: func(_ int, m *ncclx.ClockMapping) { m.SourceBootEpoch = "rebooted" }},
		{name: "source process", mutate: func(_ int, m *ncclx.ClockMapping) { m.SourceProcessEpoch = "restarted" }},
		{name: "source domain", mutate: func(_ int, m *ncclx.ClockMapping) { m.Domain = ncclx.ClockDomainGPUDevice }},
		{name: "offset with affine", mutate: func(_ int, m *ncclx.ClockMapping) { m.OffsetNS = 1 }},
	} {
		t.Run(tc.name, func(t *testing.T) {
			r, err := attributeAffine(t, "delayed", tc.change, tc.mutate, false)
			if !errors.Is(err, ncclx.ErrIncompatibleClocks) || r.Admitted {
				t.Fatalf("invalid mapping reached admitted consumer: %+v %v", r, err)
			}
		})
	}
}

func TestClockTransformPublicComposition(t *testing.T) {
	for _, tc := range []struct {
		name      string
		unc       int64
		admitted  bool
		diagnosis ncclx.DelayDiagnosis
	}{
		{"separated", 25, true, ncclx.DiagnosisHostEnqueueSkew},
		{"composed overlap", 1000, false, ncclx.DiagnosisOrderIndeterminate},
	} {
		t.Run(tc.name, func(t *testing.T) {
			r, err := attributeAffine(t, "delayed", nil, nil, false, tc.unc)
			if err != nil || r.Admitted != tc.admitted || r.Diagnosis != tc.diagnosis || r.DelayNS != 2000 {
				t.Fatalf("composition did not reach attribution: %+v %v", r, err)
			}
		})
	}
}

func TestClockTransformPublicRetainedLineage(t *testing.T) {
	for _, name := range []string{"PID mutation", "timestamp mutation", "unmapped completion", "wrong completion epoch"} {
		t.Run(name, func(t *testing.T) {
			m := loadManifest(t)
			joined := joinCaptures(t, m, capturesFor(t, "delayed"), m.Scope.Epoch)
			group := joined.Collectives[0]
			attr := ncclx.NewTwoRankAttributor()
			for _, r := range group.Observations {
				spec := affineRankSpec(r.Header.Rank)
				transform, err := ncclx.NewClockTransform(spec)
				if err != nil {
					t.Fatal(err)
				}
				record := ncclx.Record{Header: r.Header, Metadata: r.Metadata, Collective: &r.Collective, Raw: r.Raw}
				obs, err := ncclx.ObservationFromRecord(record, transform.Mapping())
				if err != nil {
					t.Fatal(err)
				}
				if r.Header.Rank == 1 {
					switch name {
					case "PID mutation":
						obs.HostPID++
					case "timestamp mutation":
						obs.DeviceStart.UncertaintyNS = 0
					case "unmapped completion":
						obs.HasCompletion = true
						obs.Completion = obs.DeviceEnd
					case "wrong completion epoch":
						_, err := obs.WithCompletion(ncclx.BoundedTimestamp{Nanoseconds: 1_400_000, Domain: spec.Source.Domain, Epoch: "restarted", BootEpoch: spec.Source.BootEpoch})
						if !errors.Is(err, ncclx.ErrIncompatibleClocks) {
							t.Fatal("completion epoch mismatch admitted")
						}
						return
					}
				}
				if err := attr.AddObservation(obs); err != nil {
					t.Fatal(err)
				}
			}
			report, err := attr.Attribute(group.Communicator, group.Sequence)
			if err != nil || report.Admitted || report.Diagnosis != ncclx.DiagnosisIncompatibleClocks {
				t.Fatalf("changed mapped lineage admitted: %+v %v", report, err)
			}
		})
	}
}

func TestClockTransformInspectorPIDBinding(t *testing.T) {
	m := loadManifest(t)
	captures := capturesFor(t, "delayed")
	joined := joinCaptures(t, m, captures, m.Scope.Epoch)
	if len(joined.Collectives) != 1 {
		t.Fatal("joined collective absent")
	}
	for _, r := range joined.Collectives[0].Observations {
		for _, tc := range []struct {
			name      string
			pid       int
			recordPID int
			wantError bool
		}{
			{"matched", r.Metadata.PID, r.Metadata.PID, false},
			{"unknown calibration PID", 0, r.Metadata.PID, true},
			{"different calibration PID", r.Metadata.PID + 1, r.Metadata.PID, true},
			{"raw PID restart", r.Metadata.PID, r.Metadata.PID + 1, true},
		} {
			t.Run(fmt.Sprintf("rank%d/%s", r.Header.Rank, tc.name), func(t *testing.T) {
				spec := affineRankSpec(r.Header.Rank)
				spec.Source.PID = tc.pid
				// Reference PID zero is an explicit generic provider, not a process.
				if spec.Reference.PID != 0 {
					t.Fatal("reference unexpectedly process-bound")
				}
				transform, err := ncclx.NewClockTransform(spec)
				if err != nil {
					t.Fatal(err)
				}
				record := ncclx.Record{Header: r.Header, Metadata: r.Metadata, Collective: &r.Collective, Raw: r.Raw}
				record.Metadata.PID = tc.recordPID
				obs, err := ncclx.ObservationFromRecord(record, transform.Mapping())
				if tc.wantError {
					if !errors.Is(err, ncclx.ErrIncompatibleClocks) {
						t.Fatalf("mismatched source PID accepted: observation=%+v error=%v", obs, err)
					}
					return
				}
				if err != nil || obs.HostPID != tc.recordPID {
					t.Fatalf("matching source PID rejected: observation=%+v error=%v", obs, err)
				}
				if got := transform.Steps()[0].Source; got.BootEpoch != spec.Source.BootEpoch || got.ProcessEpoch != spec.Source.ProcessEpoch {
					t.Fatal("PID binding changed independently supplied epochs")
				}
			})
		}
	}
}
