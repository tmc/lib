package obsprofcore

import (
	"bytes"
	"fmt"
	"strings"
	"testing"
)

func TestJournal(t *testing.T) {
	r := StackRecord{Version: StackVersion, Process: "1:boot:start", PID: 1, Language: "go", Attribution: "scope_entry", ExternalKind: 5, ExternalID: 7, Status: "attached", Frames: []StackFrame{{Function: "leaf"}, {Function: "root"}}}
	var b bytes.Buffer
	j := NewJournal(&b, StackLimits{Records: 1})
	if err := j.Record(r); err != nil {
		t.Fatal(err)
	}
	if err := j.Record(r); err == nil {
		t.Fatal("record limit accepted")
	}
	got, err := ReadStackJournal(&b, StackLimits{})
	if err != nil {
		t.Fatal(err)
	}
	if len(got) != 1 || got[0].Frames[0].Function != "leaf" {
		t.Fatalf("got %v", got)
	}
}

func TestJournalWithoutWriter(t *testing.T) {
	var journal Journal
	if err := journal.Record(StackRecord{}); err == nil {
		t.Fatal("accepted missing writer")
	}
}
func TestReadRejects(t *testing.T) {
	r := StackRecord{Version: 1, Process: "p", PID: 1, Language: "python", Attribution: "submission", ExternalID: 1, Status: "attached", Frames: []StackFrame{{Function: "f"}}}
	var b bytes.Buffer
	NewJournal(&b, StackLimits{}).Record(r)
	valid := b.String()
	for _, tc := range []struct {
		name, input string
		limits      StackLimits
	}{
		{"duplicate field", strings.Replace(valid, `"version":1`, `"version":1,"version":1`, 1), StackLimits{}},
		{"unfinished", strings.TrimSuffix(valid, "\n"), StackLimits{}},
		{"unknown", strings.Replace(valid, `"version":1`, `"unknown":1,"version":1`, 1), StackLimits{}},
		{"duplicate", valid + valid, StackLimits{}},
		{"byte", valid, StackLimits{Bytes: 10}},
		{"version", strings.Replace(valid, `"version":1`, `"version":2`, 1), StackLimits{}},
		{"attribution", strings.Replace(valid, "submission", "guessed", 1), StackLimits{}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if _, err := ReadStackJournal(strings.NewReader(tc.input), tc.limits); err == nil {
				t.Fatal("accepted invalid input")
			}
		})
	}
}
func ExampleJournal_Record() {
	var b bytes.Buffer
	j := NewJournal(&b, StackLimits{})
	j.Record(StackRecord{Version: StackVersion, Process: "generation", PID: 1, Language: "go", Attribution: "scope_entry", ExternalID: 1, Status: "attached", Frames: []StackFrame{{Function: "main.work"}}})
	records, _ := ReadStackJournal(&b, StackLimits{})
	fmt.Println(records[0].Frames[0].Function)
	// Output: main.work
}

func TestCoverage(t *testing.T) {
	r := StackRecord{Version: StackVersion, Process: "p", PID: 1, Session: "s", Generation: 2, Language: "go", Attribution: "submission", ExternalID: 1, Status: "attached", Frames: []StackFrame{{Function: "f"}}}
	var b bytes.Buffer
	NewJournal(&b, StackLimits{}).Record(r)
	c := r
	c.Attempted = 1
	c.Recorded = 1
	if err := WriteCoverage(&b, c); err != nil {
		t.Fatal(err)
	}
	got, err := ReadStackJournal(bytes.NewReader(b.Bytes()), StackLimits{})
	if err != nil || len(got) != 2 {
		t.Fatalf("%v %v", got, err)
	}
	malformed := strings.Replace(b.String(), `"final":true`, `"final":false`, 1)
	if _, err := ReadStackJournal(strings.NewReader(malformed), StackLimits{}); err == nil {
		t.Fatal("accepted nonfinal coverage")
	}
	c.Generation = 3
	var wrong bytes.Buffer
	NewJournal(&wrong, StackLimits{}).Record(r)
	WriteCoverage(&wrong, c)
	if _, err := ReadStackJournal(&wrong, StackLimits{}); err == nil {
		t.Fatal("accepted mismatched generation")
	}
}
