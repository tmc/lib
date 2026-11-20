package receipt

import (
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

type portSubj struct {
	sha256 string
	rf     RunFields
}

func portSubject(original, ported []byte, p *Port) portSubj {
	return portSubj{DigestBytes(ported), RunFields{
		Kind: SubjectProgram, Original: &Original{SHA256: DigestBytes(original), Source: SourceEnvironment}, Port: p}}
}

// TestCheckPortMutants is M16: an edit beyond the arch flag that the edit
// list does not show, or a wrong original, is caught by re-applying the
// port.
func TestCheckPortMutants(t *testing.T) {
	orig := []byte("import os\nos.environ.setdefault(\"ARCH\", \"12.0a\")\nx = 1\n")
	port := &Port{Reason: "arch", Edits: []PortEdit{{Line: 2,
		Old: `os.environ.setdefault("ARCH", "12.0a")`, New: `os.environ.setdefault("ARCH", "12.1a")`}}}
	honest := []byte("import os\nos.environ.setdefault(\"ARCH\", \"12.1a\")\nx = 1\n")
	extra := []byte("import os\nos.environ.setdefault(\"ARCH\", \"12.1a\")\nx = 2\n")
	tests := []struct {
		name     string
		a        portSubj
		original []byte
		field    string
		agree    bool
	}{
		{"honest", portSubject(orig, honest, port), orig, "subjects.candidate.port", true},
		{"M16-extra-edit", portSubject(orig, extra, port), orig, "subjects.candidate.port", false},
		{"M16-wrong-original", portSubject(orig, honest, port), []byte("import os\n"), "subjects.candidate.original", false},
		{"old-line-mismatch", portSubject(extra, honest, port), extra, "subjects.candidate.port", true},
	}
	// old-line-mismatch: the original's digest is that of extra, whose line 2
	// matches, so the port applies; but it yields x = 2, not honest.
	tests[3].agree = false
	for _, tt := range tests {
		res := CheckPort("candidate", tt.a.sha256, tt.a.rf, tt.original)
		if len(res) != 1 || res[0].Field != tt.field || res[0].Agree != tt.agree {
			t.Errorf("%s: got %+v, want field %s agree %v", tt.name, res, tt.field, tt.agree)
		}
	}
}

func TestApplyPortErrors(t *testing.T) {
	orig := []byte("a\nb\nc")
	for _, p := range []*Port{
		{Edits: []PortEdit{{Line: 2, Old: "x", New: "y"}}},
		{Edits: []PortEdit{{Line: 9, Old: "a", New: "y"}}},
		{Edits: []PortEdit{{Line: 1, Old: "a", New: "y\nz"}}},
		{Edits: []PortEdit{{Line: 2, Old: "b", New: "y"}, {Line: 1, Old: "a", New: "z"}}},
	} {
		if _, err := ApplyPort(orig, p); err == nil {
			t.Errorf("ApplyPort(%+v): no error", p.Edits)
		}
	}
	got, err := ApplyPort(orig, &Port{Edits: []PortEdit{{Line: 3, Old: "c", New: "C"}}})
	if err != nil || string(got) != "a\nb\nC" {
		t.Errorf("last line without newline: %q, %v", got, err)
	}
}

// TestNSAPorts re-applies the Neon and Carbon ports to the files at the
// site commit and checks the recorded digests. The third-party files stay
// outside the repository; set RECEIPT_NSA_STAGE to the stage directory
// holding sols/ and ported/.
func TestNSAPorts(t *testing.T) {
	stage := os.Getenv("RECEIPT_NSA_STAGE")
	if stage == "" {
		t.Skip("RECEIPT_NSA_STAGE not set")
	}
	data, err := os.ReadFile("testdata/parity/ports/nsa.json")
	if err != nil {
		t.Fatal(err)
	}
	var vec struct {
		Subjects []struct {
			ID       string `json:"id"`
			Original string `json:"original"`
			SHA256   string `json:"sha256"`
			Port     Port   `json:"port"`
		} `json:"subjects"`
	}
	if err := json.Unmarshal(data, &vec); err != nil {
		t.Fatal(err)
	}
	for _, s := range vec.Subjects {
		orig, err := os.ReadFile(filepath.Join(stage, "sols", s.ID+".py"))
		if err != nil {
			t.Fatal(err)
		}
		a := RunFields{Kind: SubjectProgram, Original: &Original{SHA256: s.Original, Source: SourceEnvironment}, Port: &s.Port}
		res := CheckPort(s.ID, s.SHA256, a, orig)
		if len(res) != 1 || !res[0].Agree {
			t.Errorf("%s: %+v", s.ID, res)
		}
		// M16 on the real file: also bump an unrelated line.
		bad := a
		badPort := s.Port
		badPort.Edits = append([]PortEdit(nil), s.Port.Edits...)
		badPort.Edits[0].New = strings.Replace(badPort.Edits[0].New, "-O3", "-O2", 1)
		bad.Port = &badPort
		if s.ID != "neon" {
			continue
		}
		if r := CheckPort(s.ID, s.SHA256, bad, orig); len(r) != 1 || r[0].Agree {
			t.Errorf("%s: changed edit still agrees: %+v", s.ID, r)
		}
	}
}
