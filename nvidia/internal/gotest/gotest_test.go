package gotest

import (
	"errors"
	"strings"
	"testing"
)

var errExit = errors.New("exit status 1")

func TestCount(t *testing.T) {
	tests := []struct {
		name                    string
		in                      string
		runErr                  error
		passed, failed, skipped int
		err                     string // substring of Report.Err; "" means nil
	}{
		{name: "pass and skip", in: `{"Action":"run","Package":"p","Test":"TestA"}
{"Action":"pass","Package":"p","Test":"TestA"}
{"Action":"run","Package":"p","Test":"TestB"}
{"Action":"skip","Package":"p","Test":"TestB"}
{"Action":"pass","Package":"p"}
{"Action":"skip","Package":"q"}`, passed: 1, skipped: 1},
		{name: "all skipped is not a pass", in: `{"Action":"run","Package":"p","Test":"TestB"}
{"Action":"skip","Package":"p","Test":"TestB"}
{"Action":"pass","Package":"p"}`, skipped: 1, err: "no test passed (1 skipped)"},
		{name: "all skipped subtests is not a pass", in: `{"Action":"run","Package":"p","Test":"TestParent"}
{"Action":"run","Package":"p","Test":"TestParent/sub1"}
{"Action":"skip","Package":"p","Test":"TestParent/sub1"}
{"Action":"run","Package":"p","Test":"TestParent/sub2"}
{"Action":"skip","Package":"p","Test":"TestParent/sub2"}
{"Action":"pass","Package":"p","Test":"TestParent"}
{"Action":"pass","Package":"p"}`, skipped: 3, err: "no test passed (3 skipped)"},
		{name: "nested all skipped subtests is not a pass", in: `{"Action":"run","Package":"p","Test":"TestParent"}
{"Action":"run","Package":"p","Test":"TestParent/mid"}
{"Action":"run","Package":"p","Test":"TestParent/mid/leaf"}
{"Action":"skip","Package":"p","Test":"TestParent/mid/leaf"}
{"Action":"pass","Package":"p","Test":"TestParent/mid"}
{"Action":"pass","Package":"p","Test":"TestParent"}
{"Action":"pass","Package":"p"}`, skipped: 3, err: "no test passed (3 skipped)"},
		{name: "mixed pass and skip subtests passes", in: `{"Action":"run","Package":"p","Test":"TestParent"}
{"Action":"run","Package":"p","Test":"TestParent/pass"}
{"Action":"pass","Package":"p","Test":"TestParent/pass"}
{"Action":"run","Package":"p","Test":"TestParent/skip"}
{"Action":"skip","Package":"p","Test":"TestParent/skip"}
{"Action":"pass","Package":"p","Test":"TestParent"}
{"Action":"pass","Package":"p"}`, passed: 2, skipped: 1},
		{name: "no tests is not a pass", in: `{"Action":"skip","Package":"p"}`, err: "no test passed (0 skipped)"},
		{name: "failing test counts once", in: `{"Action":"run","Package":"p","Test":"TestA"}
{"Action":"fail","Package":"p","Test":"TestA"}
{"Action":"fail","Package":"p"}`, runErr: errExit, failed: 1, err: "1 failed: p.TestA"},
		{name: "package fails without failing test", in: `{"Action":"run","Package":"p","Test":"TestA"}
{"Action":"pass","Package":"p","Test":"TestA"}
{"Action":"fail","Package":"p"}`, runErr: errExit, passed: 1, failed: 1, err: "package p failed with no failing test"},
		{name: "test never finishes", in: `{"Action":"run","Package":"p","Test":"TestA"}
{"Action":"run","Package":"p","Test":"TestSlow"}
{"Action":"pass","Package":"p","Test":"TestA"}
{"Action":"output","Package":"p","Test":"TestSlow","Output":"panic: test timed out after 1s\n"}`, runErr: errExit, passed: 1, failed: 1, err: "p.TestSlow"},
		{name: "unparsed output", in: "# p\n./p.go:3:1: syntax error\n", runErr: errExit, failed: 1, err: "2 lines are not test2json"},
		{name: "exit with no failure event", in: `{"Action":"run","Package":"p","Test":"TestA"}
{"Action":"pass","Package":"p","Test":"TestA"}
{"Action":"pass","Package":"p"}`, runErr: errExit, passed: 1, failed: 1, err: "exited with exit status 1 and reported no failure"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			r, err := Count(strings.NewReader(tt.in), tt.runErr)
			if err != nil {
				t.Fatal(err)
			}
			if r.Passed != tt.passed || r.Failed != tt.failed || r.Skipped != tt.skipped {
				t.Errorf("passed/failed/skipped = %d/%d/%d, want %d/%d/%d", r.Passed, r.Failed, r.Skipped, tt.passed, tt.failed, tt.skipped)
			}
			switch err := r.Err(); {
			case tt.err == "" && err != nil:
				t.Errorf("Err = %v, want nil", err)
			case tt.err != "" && (err == nil || !strings.Contains(err.Error(), tt.err)):
				t.Errorf("Err = %v, want it to contain %q", err, tt.err)
			}
		})
	}
}

func TestSkipKeepsNameAndReason(t *testing.T) {
	const in = `{"Action":"run","Package":"p","Test":"TestGPU"}
{"Action":"output","Package":"p","Test":"TestGPU","Output":"    gpu_test.go:9: no CUDA device\n"}
{"Action":"skip","Package":"p","Test":"TestGPU"}`
	r, err := Count(strings.NewReader(in), nil)
	if err != nil {
		t.Fatal(err)
	}
	skips := r.With(Skip)
	if len(skips) != 1 || skips[0].Name != "TestGPU" || !strings.Contains(skips[0].Output, "no CUDA device") {
		t.Fatalf("skips = %+v, want TestGPU with its reason", skips)
	}
	if len(r.With(Pass)) != 0 {
		t.Fatalf("a skip reads as a pass: %+v", r.With(Pass))
	}
}
