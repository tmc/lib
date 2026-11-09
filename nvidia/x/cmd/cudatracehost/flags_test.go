package main

import (
	"errors"
	"reflect"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cudatracehost"
)

func TestParseSymbols(t *testing.T) {
	for _, tt := range []struct {
		layer, value string
		want         []string
	}{
		{"driver", "serving", cudatracehost.DefaultSymbols("driver")},
		{"driver", "graph-sync", []string{"cuGraphLaunch", "cuStreamSynchronize", "cuCtxSynchronize"}},
		{"runtime", "graph-sync", []string{"cudaGraphLaunch", "cudaStreamSynchronize", "cudaDeviceSynchronize"}},
		{"driver", "cuGraphLaunch,cuStreamSynchronize", []string{"cuGraphLaunch", "cuStreamSynchronize"}},
	} {
		got, err := parseSymbols(tt.layer, tt.value)
		if err != nil || !reflect.DeepEqual(got, tt.want) {
			t.Errorf("parseSymbols(%q, %q) = %v, %v; want %v", tt.layer, tt.value, got, err, tt.want)
		}
	}
	for _, v := range []string{"", "bogus", "cudaGraphLaunch", "cuGraphLaunch,"} {
		if _, err := parseSymbols("driver", v); err == nil {
			t.Errorf("parseSymbols(driver, %q) accepted", v)
		}
	}
}

func TestParseTIDs(t *testing.T) {
	if got, err := parseTIDs("12, 7"); err != nil || !reflect.DeepEqual(got, []int{12, 7}) {
		t.Fatalf("parseTIDs = %v, %v", got, err)
	}
	if got, err := parseTIDs(""); err != nil || got != nil {
		t.Fatalf("empty -tids = %v, %v", got, err)
	}
	for _, v := range []string{"x", "0", "-3", "1,,2"} {
		if _, err := parseTIDs(v); err == nil {
			t.Errorf("parseTIDs(%q) accepted", v)
		}
	}
}

func TestBudgetHint(t *testing.T) {
	err := budgetHint(cudatracehost.CheckBudget(40, 8))
	var be *cudatracehost.BudgetError
	if !errors.As(err, &be) || !strings.Contains(err.Error(), "-select-threads") || !strings.Contains(err.Error(), "640 attachments") {
		t.Fatalf("hint %v", err)
	}
	other := errors.New("other")
	if budgetHint(other) != other {
		t.Fatal("hint added to an unrelated error")
	}
}
