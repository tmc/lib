package main

import (
	"strings"
	"testing"
)

func TestParseGoTestJSONCountsSkipsSeparatelyFromPasses(t *testing.T) {
	const stream = `{"Action":"run","Package":"example/pkg","Test":"TestPass"}
{"Action":"output","Package":"example/pkg","Test":"TestPass","Output":"=== RUN   TestPass\n"}
{"Action":"pass","Package":"example/pkg","Test":"TestPass","Elapsed":0.01}
{"Action":"run","Package":"example/pkg","Test":"TestNativeGate"}
{"Action":"output","Package":"example/pkg","Test":"TestNativeGate","Output":"    native_test.go:12: skipping without GPU\n"}
{"Action":"skip","Package":"example/pkg","Test":"TestNativeGate","Elapsed":0.00}
{"Action":"pass","Package":"example/pkg","Elapsed":0.02}
{"Action":"skip","Package":"example/notests","Elapsed":0.00}
`
	counts, failLog, err := parseGoTestJSON(strings.NewReader(stream))
	if err != nil {
		t.Fatalf("parseGoTestJSON: %v", err)
	}
	if failLog != "" {
		t.Fatalf("failLog = %q, want empty", failLog)
	}
	if counts.Passed != 1 || counts.Skipped != 1 || counts.Failed != 0 {
		t.Fatalf("counts = %+v, want Passed=1 Skipped=1 Failed=0", counts)
	}
	if counts.PkgPassed != 1 || counts.PkgSkipped != 1 || counts.PkgFailed != 0 {
		t.Fatalf("pkg counts = %+v, want PkgPassed=1 PkgSkipped=1 PkgFailed=0", counts)
	}
}

func TestParseGoTestJSONCapturesFailureOutput(t *testing.T) {
	const stream = `{"Action":"run","Package":"example/pkg","Test":"TestBroken"}
{"Action":"output","Package":"example/pkg","Test":"TestBroken","Output":"    broken_test.go:9: boom\n"}
{"Action":"fail","Package":"example/pkg","Test":"TestBroken","Elapsed":0.01}
{"Action":"fail","Package":"example/pkg","Elapsed":0.02}
`
	counts, failLog, err := parseGoTestJSON(strings.NewReader(stream))
	if err != nil {
		t.Fatalf("parseGoTestJSON: %v", err)
	}
	if counts.Failed != 1 || len(counts.FailedTests) != 1 || counts.FailedTests[0] != "example/pkg.TestBroken" {
		t.Fatalf("counts = %+v, want 1 failed test example/pkg.TestBroken", counts)
	}
	if !strings.Contains(failLog, "broken_test.go:9: boom") {
		t.Fatalf("failLog = %q, want broken_test.go:9: boom", failLog)
	}
}
