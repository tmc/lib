package ncclx_test

import (
	"fmt"
	"github.com/tmc/lib/nvidia/x/fabric/ncclx"
)

func exampleClockSpec() ncclx.ClockTransformSpec {
	return ncclx.ClockTransformSpec{
		Source:     ncclx.ClockIdentity{Host: "worker", PID: 1, Domain: ncclx.ClockDomainHostMonotonic, BootEpoch: "boot", ProcessEpoch: "process"},
		Reference:  ncclx.ClockIdentity{Host: "reference", Domain: ncclx.ClockDomainHostMonotonic, BootEpoch: "reference-boot", ProcessEpoch: "reference-process"},
		SourceUnit: "nanoseconds", ReferenceUnit: "nanoseconds", Anchors: []ncclx.ClockAnchor{{SourceNS: 0, ReferenceMinNS: 100, ReferenceMaxNS: 104}},
		RateMinPPB: 1_000_000_000, RateMaxPPB: 1_000_000_000, DriftKnown: true, UncertaintyKnown: true, ValidFromNS: 0, ValidUntilNS: 1000,
		Method: "supplied calibration bounds", VerificationRef: "constructed-verification.json",
	}
}

func ExampleNewClockTransform() {
	spec := exampleClockSpec()
	transform, err := ncclx.NewClockTransform(spec)
	fmt.Println(err == nil, len(transform.Steps()))
	// Output: true 1
}

func ExampleClockTransform_Mapping() {
	transform, _ := ncclx.NewClockTransform(exampleClockSpec())
	raw := ncclx.BoundedTimestamp{Nanoseconds: 20, Domain: ncclx.ClockDomainHostMonotonic, Epoch: "process", BootEpoch: "boot"}
	mapped, err := raw.Aligned(transform.Mapping())
	fmt.Println(mapped.Nanoseconds, mapped.UncertaintyNS, err)
	// Output: 122 2 <nil>
}

func ExampleClockTransform_Steps() {
	transform, _ := ncclx.NewClockTransform(exampleClockSpec())
	step := transform.Steps()[0]
	fmt.Println(step.Method, step.VerificationRef)
	// Output: supplied calibration bounds constructed-verification.json
}

func ExampleComposeClockTransforms() {
	spec := exampleClockSpec()
	first, _ := ncclx.NewClockTransform(spec)
	spec.Source = spec.Reference
	spec.Reference.ProcessEpoch = "second-reference"
	spec.Anchors = []ncclx.ClockAnchor{{SourceNS: 100, ReferenceMinNS: 200, ReferenceMaxNS: 200}}
	second, _ := ncclx.NewClockTransform(spec)
	combined, err := ncclx.ComposeClockTransforms(first, second, "constructed-composition.json")
	fmt.Println(len(combined.Steps()), err)
	// Output: 2 <nil>
}

func ExampleCollectiveObservation_WithCompletion() {
	transform, _ := ncclx.NewClockTransform(exampleClockSpec())
	record := ncclx.Record{Header: ncclx.Header{ID: "0x1234567890abcdef", Ranks: 2}, Metadata: ncclx.Metadata{Hostname: "worker", PID: 1}, Collective: &ncclx.Collective{Name: "AllReduce"}}
	obs, _ := ncclx.ObservationFromRecord(record, transform.Mapping())
	completion := ncclx.BoundedTimestamp{Nanoseconds: 20, Domain: ncclx.ClockDomainHostMonotonic, Epoch: "process", BootEpoch: "boot"}
	obs, err := obs.WithCompletion(completion) // supplied fact, not record publication
	fmt.Println(obs.HasCompletion, obs.Completion.Nanoseconds, err)
	// Output: true 122 <nil>
}

func ExampleClockIdentity() {
	id := exampleClockSpec().Source
	fmt.Println(id.Host, id.BootEpoch, id.ProcessEpoch)
	// Output: worker boot process
}

func ExampleClockAnchor() {
	anchor := exampleClockSpec().Anchors[0]
	fmt.Println(anchor.SourceNS, anchor.ReferenceMinNS, anchor.ReferenceMaxNS)
	// Output: 0 100 104
}

func ExampleClockTransformSpec() {
	spec := exampleClockSpec()
	fmt.Println(spec.SourceUnit, spec.RateMinPPB, spec.RateMaxPPB)
	// Output: nanoseconds 1000000000 1000000000
}

func ExampleClockTransform() {
	transform, _ := ncclx.NewClockTransform(exampleClockSpec())
	fmt.Println(transform.Mapping().EvidenceRef)
	// Output: constructed-verification.json
}
