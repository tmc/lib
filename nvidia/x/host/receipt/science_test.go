package receipt

import (
	"bytes"
	"fmt"
	"reflect"
	"strings"
	"testing"
)

func scienceFixture() ScienceReceipt {
	var salt uint64
	return ScienceReceipt{
		Format:                ScienceFormatVersion,
		Plugin:                "bitflip",
		Model:                 "fixture-model",
		LineageID:             "bf16-outputs",
		AttemptID:             "attempt-1",
		SplitSalt:             &salt,
		SplitCommitment:       DigestBytes([]byte("split")),
		InputDigest:           DigestBytes([]byte("inputs")),
		ModelDigest:           DigestBytes([]byte("weights")),
		CalibrationEdgeDigest: DigestBytes([]byte("edge")),
		Baseline: ScienceEndpoint{
			Arch:                   "apple-m4max",
			Backend:                "apple-mlx",
			ExecutionProfileDigest: DigestBytes([]byte("metal profile")),
			ObservationDigest:      DigestBytes([]byte("metal trace")),
		},
		Candidate: ScienceEndpoint{
			Arch:                   "sm_121a",
			Backend:                "cuda-nccl",
			ExecutionProfileDigest: DigestBytes([]byte("cuda profile")),
			ObservationDigest:      DigestBytes([]byte("cuda trace")),
		},
	}
}

func ExampleParseScience() {
	data, err := scienceFixture().MarshalIndent()
	if err != nil {
		fmt.Println(err)
		return
	}
	r, err := ParseScience(data)
	if err != nil {
		fmt.Println(err)
		return
	}
	fmt.Println(r.Baseline.Arch, r.Candidate.Arch, *r.SplitSalt)
	// Output: apple-m4max sm_121a 0
}

func TestScienceRoundTrip(t *testing.T) {
	want := scienceFixture()
	b, err := want.MarshalIndent()
	if err != nil {
		t.Fatal(err)
	}
	got, err := ParseScience(b)
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(*got, want) {
		t.Fatalf("round trip = %+v, want %+v", *got, want)
	}
	if _, err := Parse(b); err == nil {
		t.Fatal("kernel parser accepted science receipt")
	}
}

func TestScienceParsing(t *testing.T) {
	b, err := scienceFixture().MarshalIndent()
	if err != nil {
		t.Fatal(err)
	}
	for _, tt := range []struct {
		name, old, new, want string
	}{
		{"omitted salt", `"split_salt": 0,`, "", "split_salt"},
		{"null salt", `"split_salt": 0`, `"split_salt": null`, "split_salt"},
		{"bad commitment", scienceFixture().SplitCommitment, "unknown", "split_commitment"},
		{"missing edge", scienceFixture().CalibrationEdgeDigest, "", "calibration_edge_digest"},
		{"unknown nested field", `"arch":`, `"unknown": 1, "arch":`, "unknown field"},
		{"same silicon", "sm_121a", "apple-m4max", "architectures"},
		{"host path", "bitflip", "/Users/experiment/bitflip", "host path"},
		{"wrong format", ScienceFormatVersion, FormatVersion, "format"},
		{"trailing token", "\n}\n", "\n}\n{}\n", "trailing"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			mutated := bytes.Replace(b, []byte(tt.old), []byte(tt.new), 1)
			if bytes.Equal(mutated, b) {
				t.Fatal("mutation did not change fixture")
			}
			_, err := ParseScience(mutated)
			if err == nil || !strings.Contains(err.Error(), tt.want) {
				t.Fatalf("error = %v, want %q", err, tt.want)
			}
		})
	}
}
