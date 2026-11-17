package sass_test

import (
	"math"
	"testing"

	"github.com/tmc/lib/nvidia/x/isa/sass"
)

func TestStallProfileValidation(t *testing.T) {
	for _, tt := range []struct {
		name    string
		profile sass.StallProfile
		wantErr bool
	}{
		{"measured NaN", sass.StallProfile{Measured: true, Source: "ncu", Percent: math.NaN()}, true},
		{"measured positive infinity", sass.StallProfile{Measured: true, Source: "ncu", Percent: math.Inf(1)}, true},
		{"measured negative infinity", sass.StallProfile{Measured: true, Source: "ncu", Percent: math.Inf(-1)}, true},
		{"measured below zero", sass.StallProfile{Measured: true, Source: "ncu", Percent: -0.01}, true},
		{"measured above hundred", sass.StallProfile{Measured: true, Source: "ncu", Percent: 100.01}, true},
		{"measured zero", sass.StallProfile{Measured: true, Source: "ncu", Percent: 0}, false},
		{"measured hundred", sass.StallProfile{Measured: true, Source: "ncu", Percent: 100}, false},
		{"measured interior", sass.StallProfile{Measured: true, Source: "ncu", Percent: 31.5}, false},
		{"measured without source", sass.StallProfile{Measured: true, Percent: 31.5}, true},
		{"measured sentinel", sass.StallProfile{Measured: true, Source: "ncu", Percent: sass.StallSampleUnavailable}, true},
		{"absent sentinel", sass.StallProfile{Percent: sass.StallSampleUnavailable}, false},
		{"absent zero", sass.StallProfile{}, true},
		{"absent with source", sass.StallProfile{Source: "ncu", Percent: sass.StallSampleUnavailable}, true},
		{"absent NaN", sass.StallProfile{Percent: math.NaN()}, true},
		{"absent positive infinity", sass.StallProfile{Percent: math.Inf(1)}, true},
		{"absent negative infinity", sass.StallProfile{Percent: math.Inf(-1)}, true},
	} {
		t.Run(tt.name, func(t *testing.T) {
			err := tt.profile.Valid()
			if (err != nil) != tt.wantErr {
				t.Fatalf("Valid() = %v, want error %t", err, tt.wantErr)
			}
		})
	}
}
