package sass_test

import (
	"errors"
	"fmt"
	"testing"

	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/isa/sass"
)

func TestControlDecodeContract(t *testing.T) {
	known := sass.Encoding{Lo: 0x0000000607007c35, Hi: 0x041fe2000f8e0000}
	for _, tt := range []struct {
		name    string
		e       sass.Encoding
		arch    sass.Arch
		want    sass.ControlCode
		refused bool
		missing bool
	}{
		{"captured", known, sass.SM121a, sass.ControlCode{Stall: 1, Yield: true, WriteBarrier: 7, ReadBarrier: 7, WaitMask: 1, Reuse: 1}, false, false},
		{"known zero", sass.Encoding{Lo: 1}, sass.SM121a, sass.ControlCode{}, false, false},
		{"missing", sass.Encoding{}, sass.SM121a, sass.ControlCode{}, true, true},
		{"unsupported", known, "sm_90", sass.ControlCode{}, true, false},
		{"architecture first", sass.Encoding{}, "sm_90", sass.ControlCode{}, true, false},
	} {
		t.Run(tt.name, func(t *testing.T) {
			got, err := sass.DecodeControl(tt.e, tt.arch)
			if got != tt.want || (err != nil) != tt.refused {
				t.Fatalf("DecodeControl = %v, %v; want %v, refused %v", got, err, tt.want, tt.refused)
			}
			if err == nil {
				back, err := sass.EncodeControl(tt.e, got, tt.arch)
				if err != nil || back != tt.e {
					t.Fatalf("round trip = %v, %v; want %v", back, err, tt.e)
				}
				return
			}
			checkControlDecodeError(t, fmt.Errorf("consumer: %w", err), tt.arch, tt.missing)
		})
	}
	for _, arch := range []sass.Arch{"", "sm_121", "sm_120a", "SM_121A", "sm_121a ", "sm_121a\x00", "unknown"} {
		t.Run(string(arch), func(t *testing.T) {
			for _, e := range []sass.Encoding{{}, known} {
				got, err := sass.DecodeControl(e, arch)
				if got != (sass.ControlCode{}) {
					t.Fatalf("refused decode returned %v", got)
				}
				checkControlDecodeError(t, err, arch, false)
			}
		})
	}
}

func checkControlDecodeError(t *testing.T, err error, arch sass.Arch, missing bool) {
	t.Helper()
	var refusal *sass.ControlDecodeError
	if !errors.As(err, &refusal) || refusal.Arch != arch || refusal.MissingEncoding != missing {
		t.Fatalf("error = %v; want ControlDecodeError{Arch:%q, MissingEncoding:%v}", err, arch, missing)
	}
	if errors.Is(err, cuda.ErrUnsupported) || errors.Is(err, cuda.ErrHardwarePending) {
		t.Fatalf("static decode refusal classified as hardware measurement: %v", err)
	}
}

func TestControlDecodeConsumerCauses(t *testing.T) {
	for _, tt := range []struct {
		name string
		arch sass.Arch
	}{
		{"missing", sass.SM121a},
		{"architecture first", "sm_90"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			missing := tt.arch == sass.SM121a
			a := sass.Instruction{Opcode: "NOP", Address: 0x20}
			_, err := sass.ReEncode(a, tt.arch)
			checkControlDecodeError(t, err, tt.arch, missing)
			_, _, err = sass.RecomputeControl(a, a, tt.arch)
			checkControlDecodeError(t, err, tt.arch, missing)
			_, err = sass.CheckMutation(&sass.Function{Instructions: []sass.Instruction{a}}, tt.arch, sass.Mutation{Index: 0}, nil)
			checkControlDecodeError(t, err, tt.arch, missing)
			if !missing {
				_, err = sass.Dependencies(sass.BasicBlock{}, tt.arch)
				checkControlDecodeError(t, err, tt.arch, false)
			}
		})
	}
}

func TestControlDecodeMissingBarrierStillSkipped(t *testing.T) {
	b := sass.BasicBlock{Instructions: []sass.Instruction{
		{Opcode: "IADD", Operands: "R4, R2, UR6"},
		{Opcode: "IADD", Operands: "R5, R4, UR7"},
	}}
	edges, err := sass.Dependencies(b, sass.SM121a)
	if err != nil {
		t.Fatal(err)
	}
	if len(edges) != 1 || edges[0].Kind != sass.RAW || edges[0].From != 0 || edges[0].To != 1 {
		t.Fatalf("missing encodings changed ordinary dependency decisions: %v", edges)
	}
}
