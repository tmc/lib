package eval

import (
	"bytes"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"testing/fstest"
)

func admissionEncode(t testing.TB, r *Receipt) []byte {
	t.Helper()
	var buf bytes.Buffer
	if err := WriteReceipt(&buf, r); err != nil {
		t.Fatal(err)
	}
	return buf.Bytes()
}

func TestReceiptRoundTrip(t *testing.T) {
	r, dir := admit(t, passing(), nil)
	b := admissionEncode(t, r)
	got, err := ReadReceipt(bytes.NewReader(b))
	if err != nil {
		t.Fatal(err)
	}
	if again := admissionEncode(t, got); !bytes.Equal(again, b) {
		t.Fatalf("round trip changed the receipt:\n%s\nwant:\n%s", again, b)
	}
	if err := Verify(os.DirFS(dir), got); err != nil {
		t.Fatalf("Verify after round trip: %v", err)
	}
}

func TestReadReceiptRefuses(t *testing.T) {
	r, _ := admit(t, passing(), nil)
	good := string(admissionEncode(t, r))
	tests := []struct {
		name, in string
	}{
		{"unknown field", strings.Replace(good, `"run_id"`, `"bogus": 1, "run_id"`, 1)},
		{"trailing data", good + "{}"},
		{"other schema", strings.Replace(good, Schema, "changeadmission/v0", 1)},
		{"truncated", good[:len(good)/2]},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if _, err := ReadReceipt(strings.NewReader(tt.in)); err == nil {
				t.Fatal("ReadReceipt succeeded")
			}
		})
	}
}

// TestVerifyRefuses tampers with a verified receipt or its records one way
// at a time; Verify must refuse each.
func TestVerifyRefuses(t *testing.T) {
	// rewrite replaces the record at ref with rec and returns the matching ref,
	// so only the record's content, not its hash, is wrong.
	rewrite := func(t *testing.T, dir string, ref Ref, edit func(*Record)) Ref {
		name := filepath.Join(dir, filepath.FromSlash(ref.Path))
		b, err := os.ReadFile(name)
		if err != nil {
			t.Fatal(err)
		}
		var rec Record
		if err := json.Unmarshal(b, &rec); err != nil {
			t.Fatal(err)
		}
		edit(&rec)
		b, _ = json.Marshal(&rec)
		if err := os.WriteFile(name, b, 0o644); err != nil {
			t.Fatal(err)
		}
		return Ref{Path: ref.Path, SHA256: hash(b)}
	}
	tests := []struct {
		name    string
		results func() map[Kind]*AdmissionResult // nil means passing()
		tamper  func(t *testing.T, r *Receipt, dir string)
		want    string
	}{
		{name: "record byte changed", tamper: func(t *testing.T, r *Receipt, dir string) {
			name := filepath.Join(dir, filepath.FromSlash(r.Gates[3].Records[0].Path))
			b, _ := os.ReadFile(name)
			os.WriteFile(name, append(b, ' '), 0o644)
		}, want: "sha256"},
		{name: "receipt hash changed", tamper: func(t *testing.T, r *Receipt, dir string) {
			r.Gates[0].Records[0].SHA256 = strings.Repeat("0", 64)
		}, want: "sha256"},
		{name: "record missing", tamper: func(t *testing.T, r *Receipt, dir string) {
			os.Remove(filepath.Join(dir, filepath.FromSlash(r.Gates[4].Records[0].Path)))
		}, want: "read record"},
		{name: "record from another run", tamper: func(t *testing.T, r *Receipt, dir string) {
			r.Gates[2].Records[0] = rewrite(t, dir, r.Gates[2].Records[0], func(rec *Record) { rec.RunID = "run-0" })
		}, want: "from run"},
		{name: "record from another gate", tamper: func(t *testing.T, r *Receipt, dir string) {
			r.Gates[2].Records[0] = rewrite(t, dir, r.Gates[2].Records[0], func(rec *Record) { rec.Gate = Host })
		}, want: "from gate"},
		{name: "record cited twice", tamper: func(t *testing.T, r *Receipt, dir string) {
			r.Gates[4].Records = r.Gates[3].Records
		}, want: "cited twice"},
		{name: "receipt run id changed", tamper: func(t *testing.T, r *Receipt, dir string) {
			r.RunID = "run-2"
		}, want: "from run"},
		{name: "evidence edited", tamper: func(t *testing.T, r *Receipt, dir string) {
			r.Gates[3].Timing.Delta = -0.001
		}, want: "evidence supports FAIL"},
		{name: "stopped gate edited to pass", results: func() map[Kind]*AdmissionResult {
			m := passing()
			m[Host].Records = hostRecords("skip")
			return m
		}, tamper: func(t *testing.T, r *Receipt, dir string) {
			r.Gates[0].RequiredPassed = r.Gates[0].Required
			r.Gates[0].Status = GatePass
		}, want: "records derive"},
		{name: "stopped gate's successor edited to run", results: func() map[Kind]*AdmissionResult {
			m := passing()
			m[Host].Records = hostRecords("skip")
			return m
		}, tamper: func(t *testing.T, r *Receipt, dir string) {
			r.Gates[1].Reason = "mutant rejected by parity"
		}, want: "ran after"},
		{name: "host counts edited consistently", tamper: func(t *testing.T, r *Receipt, dir string) {
			r.Gates[0].Counts.Total++
			r.Gates[0].Counts.Passed++
		}, want: "records derive"},
		{name: "timing edited consistently", tamper: func(t *testing.T, r *Receipt, dir string) {
			r.Gates[3].Timing.Delta = -0.5
		}, want: "records derive"},
		{name: "withheld reported as retained", results: func() map[Kind]*AdmissionResult {
			m := passing()
			m[Mutant].Mutation.After = "a"
			return m
		}, tamper: func(t *testing.T, r *Receipt, dir string) {
			r.Verdict = Retained
		}, want: "verdict RETAINED, gates support WITHHELD"},
		{name: "failed gate marked passed", results: func() map[Kind]*AdmissionResult {
			m := passing()
			m[Parity].Counts = Counts{Total: 2, Passed: 1, Failed: 1}
			return m
		}, tamper: func(t *testing.T, r *Receipt, dir string) {
			r.Gates[2].Status = GatePass
		}, want: "evidence supports FAIL"},
		{name: "gates reordered", tamper: func(t *testing.T, r *Receipt, dir string) {
			r.Gates[3], r.Gates[4] = r.Gates[4], r.Gates[3]
		}, want: "want paired"},
		{name: "gate dropped", tamper: func(t *testing.T, r *Receipt, dir string) {
			r.Gates = r.Gates[:4]
		}, want: "4 gates"},
		{name: "candidate loses incumbent", tamper: func(t *testing.T, r *Receipt, dir string) {
			r.Candidate.Incumbent = ""
		}, want: "no incumbent"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			results := passing()
			if tt.results != nil {
				results = tt.results()
			}
			r, dir := admit(t, results, nil)
			if err := Verify(os.DirFS(dir), r); err != nil {
				t.Fatalf("Verify before tampering: %v", err)
			}
			tt.tamper(t, r, dir)
			err := Verify(os.DirFS(dir), r)
			if err == nil {
				t.Fatal("Verify accepted the tampered receipt")
			}
			if !strings.Contains(err.Error(), tt.want) {
				t.Fatalf("Verify: %v\nwant it to mention %q", err, tt.want)
			}
		})
	}
}

func FuzzReadReceipt(f *testing.F) {
	f.Add([]byte(`{"schema":"changeadmission/v2"}`))
	f.Add([]byte(`{"schema":"changeadmission/v2","gates":[{"gate":"paired","timing":{"pairs":1}}]}`))
	f.Fuzz(func(t *testing.T, b []byte) {
		r, err := ReadReceipt(bytes.NewReader(b))
		if err != nil {
			return
		}
		first := admissionEncode(t, r)
		r2, err := ReadReceipt(bytes.NewReader(first))
		if err != nil {
			t.Fatalf("re-read: %v\n%s", err, first)
		}
		if second := admissionEncode(t, r2); !bytes.Equal(first, second) {
			t.Fatalf("round trip unstable:\n%s\n%s", first, second)
		}
		// Verify must not panic on any decoded receipt.
		Verify(fstest.MapFS{}, r2)
	})
}
