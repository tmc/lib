package txtar

import (
	"encoding/json"
	"errors"
	"fmt"
	"strings"
	"sync"
	"testing"
)

func seedTestArchive() *Archive {
	return Parse([]byte(`# seed workspace
-- host/launch.go --
package host

func Launch() {}
-- kernel/add.cu --
__global__ void add(const float* a, float* out, int n) {
    int i = threadIdx.x;
    if (i < n) {
        out[i] = a[i] + 1.0f;
    }
}
-- compiled/add.ptx --
.version 8.5
.target sm_90
`))
}

func defaultTestPolicies() map[string]Policy {
	return map[string]Policy{
		"kernel/add.cu":  {Mode: ModeWritable, SyntaxGate: GateStrict},
		"host/launch.go": {Mode: ModeReadOnly},
		"compiled/":      {Mode: ModeDerived},
	}
}

func TestVFSListAndRead(t *testing.T) {
	vfs, err := NewVFS(seedTestArchive(), defaultTestPolicies())
	if err != nil {
		t.Fatalf("NewVFS: %v", err)
	}
	if vfs.Rev() != 0 {
		t.Fatalf("initial Rev = %d, want 0", vfs.Rev())
	}

	list := vfs.List()
	if len(list) != 3 {
		t.Fatalf("len(List) = %d, want 3", len(list))
	}
	wantPaths := []struct {
		path string
		mode Mode
		lang string
	}{
		{"compiled/add.ptx", ModeDerived, "ptx"},
		{"host/launch.go", ModeReadOnly, "go"},
		{"kernel/add.cu", ModeWritable, "cuda"},
	}
	for i, w := range wantPaths {
		got := list[i]
		if got.Path != w.path || got.Mode != w.mode || got.Lang != w.lang || got.Rev != 0 || got.Bytes == 0 || len(got.SHA256) != 64 {
			t.Errorf("List[%d] = %+v, want path=%s mode=%s lang=%s rev=0", i, got, w.path, w.mode, w.lang)
		}
	}

	readTests := []struct {
		name      string
		path      string
		start     int
		end       int
		wantText  string
		wantStart int
		wantEnd   int
		wantTotal int
		wantErr   error
	}{
		{
			name:      "full_file",
			path:      "host/launch.go",
			start:     0,
			end:       0,
			wantText:  "package host\n\nfunc Launch() {}\n",
			wantStart: 1,
			wantEnd:   3,
			wantTotal: 3,
		},
		{
			name:      "middle_slice",
			path:      "kernel/add.cu",
			start:     2,
			end:       4,
			wantText:  "    int i = threadIdx.x;\n    if (i < n) {\n        out[i] = a[i] + 1.0f;\n",
			wantStart: 2,
			wantEnd:   4,
			wantTotal: 6,
		},
		{
			name:      "open_end_clamps_to_eof",
			path:      "host/launch.go",
			start:     2,
			end:       0,
			wantText:  "\nfunc Launch() {}\n",
			wantStart: 2,
			wantEnd:   3,
			wantTotal: 3,
		},
		{
			name:      "end_past_eof_clamps",
			path:      "host/launch.go",
			start:     3,
			end:       99,
			wantText:  "func Launch() {}\n",
			wantStart: 3,
			wantEnd:   3,
			wantTotal: 3,
		},
		{
			name:    "not_found",
			path:    "missing.cu",
			wantErr: ErrNotFound,
		},
		{
			name:    "invalid_path_traversal",
			path:    "../secret.txt",
			wantErr: ErrInvalidPath,
		},
		{
			name:    "invalid_range_reversed",
			path:    "kernel/add.cu",
			start:   4,
			end:     2,
			wantErr: ErrInvalidRange,
		},
		{
			name:    "invalid_range_past_eof",
			path:    "kernel/add.cu",
			start:   7,
			end:     8,
			wantErr: ErrInvalidRange,
		},
		{
			name:    "invalid_range_negative",
			path:    "kernel/add.cu",
			start:   -1,
			end:     2,
			wantErr: ErrInvalidRange,
		},
	}

	for _, tc := range readTests {
		t.Run(tc.name, func(t *testing.T) {
			got, err := vfs.Read(tc.path, tc.start, tc.end)
			if tc.wantErr != nil {
				if !errors.Is(err, tc.wantErr) {
					t.Fatalf("Read err = %v, want %v", err, tc.wantErr)
				}
				return
			}
			if err != nil {
				t.Fatalf("Read unexpected err: %v", err)
			}
			if got.Text != tc.wantText || got.StartLine != tc.wantStart || got.EndLine != tc.wantEnd || got.TotalLines != tc.wantTotal {
				t.Errorf("Read = %+v, want text=%q [%d..%d]/%d", got, tc.wantText, tc.wantStart, tc.wantEnd, tc.wantTotal)
			}
		})
	}
}

func TestVFSReadOnlyAndDerivedRefusal(t *testing.T) {
	// Include a seed file without an explicit policy to prove default is ModeReadOnly.
	seed := seedTestArchive()
	seed.Files = append(seed.Files, File{Name: "oracle/contract.json", Data: []byte("{}\n")})

	vfs, err := NewVFS(seed, defaultTestPolicies())
	if err != nil {
		t.Fatalf("NewVFS: %v", err)
	}

	tests := []struct {
		name    string
		op      func() error
		wantErr error
	}{
		{
			name: "edit_readonly_explicit",
			op: func() error {
				_, err := vfs.EditLines("host/launch.go", 0, []LineEdit{{StartLine: 1, EndLine: 1, NewText: "package x"}}, EditOptions{})
				return err
			},
			wantErr: ErrReadOnly,
		},
		{
			name: "apply_readonly_default",
			op: func() error {
				_, err := vfs.ApplyBytes("oracle/contract.json", 0, []byte(`{"hack":true}`), EditOptions{})
				return err
			},
			wantErr: ErrReadOnly,
		},
		{
			name: "edit_derived_refused",
			op: func() error {
				_, err := vfs.EditLines("compiled/add.ptx", 0, []LineEdit{{StartLine: 1, EndLine: 1, NewText: ".version 9.0"}}, EditOptions{})
				return err
			},
			wantErr: ErrDerived,
		},
		{
			name: "apply_derived_refused",
			op: func() error {
				_, err := vfs.ApplyBytes("compiled/add.ptx", 0, []byte("bad"), EditOptions{})
				return err
			},
			wantErr: ErrDerived,
		},
		{
			name: "set_derived_on_readonly_refused",
			op: func() error {
				return vfs.SetDerived("host/launch.go", []byte("mutated"))
			},
			wantErr: ErrReadOnly,
		},
		{
			name: "set_derived_on_writable_refused",
			op: func() error {
				return vfs.SetDerived("kernel/add.cu", []byte("mutated"))
			},
			wantErr: ErrNotDerived,
		},
		{
			name: "set_derived_on_unconfigured_path_refused",
			op: func() error {
				return vfs.SetDerived("unconfigured/out.txt", []byte("mutated"))
			},
			wantErr: ErrNotDerived,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			err := tc.op()
			if !errors.Is(err, tc.wantErr) {
				t.Errorf("err = %v, want errors.Is(_, %v)", err, tc.wantErr)
			}
		})
	}
	if vfs.Rev() != 0 {
		t.Errorf("Rev changed after refused writes: got %d, want 0", vfs.Rev())
	}
}

func TestVFSEditLinesCASAnchorsAndAtomicity(t *testing.T) {
	vfs, err := NewVFS(seedTestArchive(), defaultTestPolicies())
	if err != nil {
		t.Fatalf("NewVFS: %v", err)
	}

	// 1. Atomic multi-hunk edit (given out of order to verify sorting + non-overlapping).
	res, err := vfs.EditLines("kernel/add.cu", 0, []LineEdit{
		{
			StartLine:   4,
			EndLine:     4,
			ExpectedOld: "        out[i] = a[i] + 1.0f;",
			NewText:     "        out[i] = a[i] + 2.0f;",
		},
		{
			StartLine:   2,
			EndLine:     2,
			ExpectedOld: "    int i = threadIdx.x;\n",
			NewText:     "    int i = blockIdx.x * blockDim.x + threadIdx.x;",
		},
	}, EditOptions{})
	if err != nil {
		t.Fatalf("EditLines: %v", err)
	}
	if res.OldRev != 0 || res.NewRev != 1 {
		t.Errorf("revs = %d->%d, want 0->1", res.OldRev, res.NewRev)
	}
	if !strings.Contains(res.UnifiedDiff, "-    int i = threadIdx.x;\n+    int i = blockIdx.x * blockDim.x + threadIdx.x;\n") {
		t.Errorf("unexpected diff:\n%s", res.UnifiedDiff)
	}
	if !strings.Contains(res.UnifiedDiff, "-        out[i] = a[i] + 1.0f;\n+        out[i] = a[i] + 2.0f;\n") {
		t.Errorf("missing second hunk in diff:\n%s", res.UnifiedDiff)
	}

	// 2. CAS mismatch with stale rev 0 must fail and preserve rev 1.
	if _, err := vfs.EditLines("kernel/add.cu", 0, []LineEdit{{StartLine: 1, EndLine: 1, NewText: "x"}}, EditOptions{}); !errors.Is(err, ErrRevMismatch) {
		t.Errorf("stale CAS err = %v, want ErrRevMismatch", err)
	}

	// 3. Anchor mismatch must reject atomically (even if another edit in the batch matches).
	if _, err := vfs.EditLines("kernel/add.cu", 1, []LineEdit{
		{StartLine: 2, EndLine: 2, NewText: "should not apply"},
		{StartLine: 4, EndLine: 4, ExpectedOld: "WRONG ANCHOR", NewText: "nope"},
	}, EditOptions{}); !errors.Is(err, ErrAnchorMismatch) {
		t.Errorf("anchor mismatch err = %v, want ErrAnchorMismatch", err)
	}

	// 4. Overlapping edits must reject atomically.
	if _, err := vfs.EditLines("kernel/add.cu", 1, []LineEdit{
		{StartLine: 2, EndLine: 4, NewText: "a"},
		{StartLine: 4, EndLine: 5, NewText: "b"},
	}, EditOptions{}); !errors.Is(err, ErrOverlappingEdits) {
		t.Errorf("overlap err = %v, want ErrOverlappingEdits", err)
	}

	if vfs.Rev() != 1 {
		t.Errorf("Rev = %d after failed edits, want 1", vfs.Rev())
	}

	// 5. Pure insertion at top (StartLine=1, EndLine=0) and append at bottom.
	res2, err := vfs.EditLines("kernel/add.cu", 1, []LineEdit{
		{StartLine: 1, EndLine: 0, NewText: "// header comment"},
		{StartLine: 7, EndLine: 6, NewText: "// footer comment"},
	}, EditOptions{})
	if err != nil {
		t.Fatalf("insert EditLines: %v", err)
	}
	if res2.NewRev != 2 {
		t.Errorf("NewRev = %d, want 2", res2.NewRev)
	}
	got, err := vfs.Read("kernel/add.cu", 0, 0)
	if err != nil {
		t.Fatalf("Read: %v", err)
	}
	if !strings.HasPrefix(got.Text, "// header comment\n__global__") || !strings.HasSuffix(got.Text, "}\n// footer comment\n") {
		t.Errorf("unexpected text after insert/append:\n%s", got.Text)
	}
}

func TestVFSApplyBytesSyntaxGateAndGuards(t *testing.T) {
	badSyntax := func(path string, oldSrc, newSrc []byte) (CheckReport, error) {
		if strings.Contains(string(newSrc), "SYNTAX_ERROR") {
			return CheckReport{
				Errors: []CheckFinding{{Line: 2, Column: 1, Code: "parse", Message: "unexpected token"}},
			}, nil
		}
		return CheckReport{
			Warnings: []CheckFinding{{Line: 1, Message: "style hint"}},
		}, nil
	}
	sigGuard := func(path string, oldSrc, newSrc []byte) (CheckReport, error) {
		if !strings.Contains(string(newSrc), "__global__ void add(const float* a, float* out, int n)") {
			return CheckReport{
				Errors: []CheckFinding{{Line: 1, Code: "abi-lock", Message: "entry signature is immutable"}},
			}, nil
		}
		return CheckReport{}, nil
	}

	seed := Parse([]byte(`-- strict.cu --
__global__ void add(const float* a, float* out, int n) {}
-- warn.cu --
__global__ void add(const float* a, float* out, int n) {}
-- off.cu --
__global__ void add(const float* a, float* out, int n) {}
`))
	policies := map[string]Policy{
		"strict.cu": {Mode: ModeWritable, SyntaxGate: GateStrict},
		"warn.cu":   {Mode: ModeWritable, SyntaxGate: GateWarn},
		"off.cu":    {Mode: ModeWritable, SyntaxGate: GateOff},
	}

	vfs, err := NewVFS(seed, policies, WithSyntaxChecker(badSyntax), WithGuard(sigGuard))
	if err != nil {
		t.Fatalf("NewVFS: %v", err)
	}

	// GateStrict rejects syntax error and returns structured diagnostics without advancing rev.
	broken := []byte("__global__ void add(const float* a, float* out, int n) {\nSYNTAX_ERROR\n}\n")
	res, err := vfs.ApplyBytes("strict.cu", 0, broken, EditOptions{})
	if !errors.Is(err, ErrSyntaxGate) {
		t.Fatalf("GateStrict err = %v, want ErrSyntaxGate", err)
	}
	if len(res.SyntaxErrors) != 1 || res.SyntaxErrors[0].Severity != SeverityError || res.NewRev != 0 {
		t.Errorf("GateStrict result = %+v", res)
	}
	if vfs.Rev() != 0 {
		t.Fatalf("Rev advanced on GateStrict refusal: %d", vfs.Rev())
	}

	// AllowSyntaxError bypasses GateStrict, surfacing syntax errors on the committed result.
	res, err = vfs.ApplyBytes("strict.cu", 0, broken, EditOptions{AllowSyntaxError: true})
	if err != nil {
		t.Fatalf("AllowSyntaxError err = %v", err)
	}
	if res.NewRev != 1 || len(res.SyntaxErrors) != 1 {
		t.Errorf("AllowSyntaxError result = %+v", res)
	}

	// GateWarn admits syntax error and surfaces it in SyntaxErrors.
	res, err = vfs.ApplyBytes("warn.cu", 1, broken, EditOptions{})
	if err != nil {
		t.Fatalf("GateWarn err = %v", err)
	}
	if res.NewRev != 2 || len(res.SyntaxErrors) != 1 {
		t.Errorf("GateWarn result = %+v", res)
	}

	// GateOff skips syntax checker completely (no SyntaxErrors).
	res, err = vfs.ApplyBytes("off.cu", 2, broken, EditOptions{})
	if err != nil {
		t.Fatalf("GateOff err = %v", err)
	}
	if res.NewRev != 3 || len(res.SyntaxErrors) != 0 {
		t.Errorf("GateOff result = %+v", res)
	}

	// Guard MUST still reject signature mutation even under GateOff + AllowSyntaxError.
	mutatedSig := []byte("__global__ void add(float* a) {}\n")
	res, err = vfs.ApplyBytes("off.cu", 3, mutatedSig, EditOptions{AllowSyntaxError: true})
	if !errors.Is(err, ErrGuardRejected) {
		t.Fatalf("Guard err = %v, want ErrGuardRejected", err)
	}
	if len(res.GuardErrors) != 1 || res.GuardErrors[0].Code != "abi-lock" || vfs.Rev() != 3 {
		t.Errorf("Guard result = %+v, rev=%d", res, vfs.Rev())
	}

	// Clean edit succeeds and surfaces warnings.
	clean := []byte("__global__ void add(const float* a, float* out, int n) {\n    // ok\n}\n")
	res, err = vfs.ApplyBytes("strict.cu", 3, clean, EditOptions{})
	if err != nil {
		t.Fatalf("clean ApplyBytes: %v", err)
	}
	if res.NewRev != 4 || len(res.Warnings) != 1 || res.Warnings[0].Severity != SeverityWarning {
		t.Errorf("clean result = %+v", res)
	}
}

func TestVFSDiffRevertSetDerivedAndSnapshot(t *testing.T) {
	vfs, err := NewVFS(seedTestArchive(), defaultTestPolicies())
	if err != nil {
		t.Fatalf("NewVFS: %v", err)
	}

	// Update existing derived file and create a brand-new derived file under compiled/.
	if err := vfs.SetDerived("compiled/add.ptx", []byte(".version 8.5\n.target sm_121a\n")); err != nil {
		t.Fatalf("SetDerived existing: %v", err)
	}
	if err := vfs.SetDerived("compiled/add.sass", []byte("/*0000*/ EXIT ;\n")); err != nil {
		t.Fatalf("SetDerived new: %v", err)
	}
	// SetDerived must not bump rev (still 0, so CAS expectedRev=0 succeeds).
	if vfs.Rev() != 0 {
		t.Fatalf("Rev after SetDerived = %d, want 0", vfs.Rev())
	}

	// Rev 1: edit kernel/add.cu.
	if _, err := vfs.EditLines("kernel/add.cu", 0, []LineEdit{
		{StartLine: 4, EndLine: 4, NewText: "        out[i] = a[i] * 2.0f;"},
	}, EditOptions{}); err != nil {
		t.Fatalf("EditLines rev1: %v", err)
	}

	// Rev 2: edit kernel/add.cu again.
	if _, err := vfs.EditLines("kernel/add.cu", 1, []LineEdit{
		{StartLine: 4, EndLine: 4, NewText: "        out[i] = a[i] * 3.0f;"},
	}, EditOptions{}); err != nil {
		t.Fatalf("EditLines rev2: %v", err)
	}

	diff02, err := vfs.Diff(0, 2)
	if err != nil {
		t.Fatalf("Diff(0,2): %v", err)
	}
	if !strings.Contains(diff02, "--- a/kernel/add.cu\n+++ b/kernel/add.cu\n") ||
		!strings.Contains(diff02, "-        out[i] = a[i] + 1.0f;\n+        out[i] = a[i] * 3.0f;\n") {
		t.Errorf("unexpected Diff(0,2):\n%s", diff02)
	}

	// Out-of-range diff/revert fail with ErrInvalidRev.
	if _, err := vfs.Diff(0, 99); !errors.Is(err, ErrInvalidRev) {
		t.Errorf("Diff(0,99) err = %v, want ErrInvalidRev", err)
	}
	if _, err := vfs.Revert(99); !errors.Is(err, ErrInvalidRev) {
		t.Errorf("Revert(99) err = %v, want ErrInvalidRev", err)
	}

	// Revert to rev 0 appends rev 3 matching rev 0 without erasing rev 1/2.
	newRev, err := vfs.Revert(0)
	if err != nil {
		t.Fatalf("Revert(0): %v", err)
	}
	if newRev != 3 || vfs.Rev() != 3 {
		t.Fatalf("Revert(0) = %d (vfs.Rev=%d), want 3", newRev, vfs.Rev())
	}
	diff03, err := vfs.Diff(0, 3)
	if err != nil {
		t.Fatalf("Diff(0,3): %v", err)
	}
	if diff03 != "" {
		t.Errorf("Diff(0,3) should be empty after revert to rev 0, got:\n%s", diff03)
	}
	diff12, err := vfs.Diff(1, 2)
	if err != nil {
		t.Fatalf("Diff(1,2): %v", err)
	}
	if !strings.Contains(diff12, "-        out[i] = a[i] * 2.0f;\n+        out[i] = a[i] * 3.0f;\n") {
		t.Errorf("historical Diff(1,2) lost after Revert:\n%s", diff12)
	}

	// Snapshot emits deterministic archive containing writable + readonly + derived + manifest.json.
	snap1 := vfs.Snapshot("# iter 003\n")
	snap2 := vfs.Snapshot("# iter 003\n")
	if string(Format(snap1)) != string(Format(snap2)) {
		t.Fatalf("Snapshot is not deterministic")
	}

	filesByName := make(map[string][]byte, len(snap1.Files))
	for _, f := range snap1.Files {
		filesByName[f.Name] = f.Data
	}
	for _, required := range []string{"compiled/add.ptx", "compiled/add.sass", "host/launch.go", "kernel/add.cu", "manifest.json"} {
		if _, ok := filesByName[required]; !ok {
			t.Errorf("Snapshot missing %q", required)
		}
	}
	var m Manifest
	if err := json.Unmarshal(filesByName["manifest.json"], &m); err != nil {
		t.Fatalf("unmarshal snapshot manifest.json: %v", err)
	}
	if m.Schema != ManifestSchema || len(m.Files) != 4 {
		t.Errorf("unexpected snapshot manifest: %+v", m)
	}
}

func TestVFSConcurrentReadsAndWrites(t *testing.T) {
	vfs, err := NewVFS(seedTestArchive(), defaultTestPolicies())
	if err != nil {
		t.Fatalf("NewVFS: %v", err)
	}

	var wg sync.WaitGroup
	errCh := make(chan error, 32)

	// Readers hammering List, Read, Diff, Snapshot concurrently.
	for r := range 8 {
		wg.Add(1)
		go func(id int) {
			defer wg.Done()
			for i := range 50 {
				_ = vfs.List()
				res, err := vfs.Read("kernel/add.cu", 1, 6)
				if err != nil {
					errCh <- fmt.Errorf("reader %d iter %d: %w", id, i, err)
					return
				}
				if res.TotalLines != 6 {
					errCh <- fmt.Errorf("reader %d iter %d: TotalLines=%d", id, i, res.TotalLines)
					return
				}
				cur := vfs.Rev()
				if _, err := vfs.Diff(0, cur); err != nil {
					errCh <- fmt.Errorf("reader %d diff: %w", id, err)
					return
				}
				_ = vfs.Snapshot("# concurrent\n")
			}
		}(r)
	}

	// Derived writer updating compiled/add.ptx concurrently.
	wg.Add(1)
	go func() {
		defer wg.Done()
		for i := range 30 {
			if err := vfs.SetDerived("compiled/add.ptx", fmt.Appendf(nil, ".version 8.5 // %d\n", i)); err != nil {
				errCh <- fmt.Errorf("derived writer %d: %w", i, err)
				return
			}
		}
	}()

	// Writable editors racing on CAS expectedRev; each retries on ErrRevMismatch.
	for w := range 4 {
		wg.Add(1)
		go func(id int) {
			defer wg.Done()
			for i := range 10 {
				for {
					cur := vfs.Rev()
					_, err := vfs.EditLines("kernel/add.cu", cur, []LineEdit{
						{StartLine: 4, EndLine: 4, NewText: fmt.Sprintf("        out[i] = a[i] + %d.0f;", id*100+i)},
					}, EditOptions{})
					if err == nil {
						break
					}
					if !errors.Is(err, ErrRevMismatch) {
						errCh <- fmt.Errorf("writer %d iter %d: %w", id, i, err)
						return
					}
				}
			}
		}(w)
	}

	wg.Wait()
	close(errCh)
	for err := range errCh {
		t.Error(err)
	}
	if vfs.Rev() != 40 {
		t.Errorf("final Rev = %d, want 40", vfs.Rev())
	}
}

func TestNewVFSValidationAndPatternPrecedence(t *testing.T) {
	tests := []struct {
		name     string
		seed     *Archive
		policies map[string]Policy
		wantErr  bool
	}{
		{
			name:     "nil_seed_ok",
			seed:     nil,
			policies: map[string]Policy{"compiled/*.ptx": {Mode: ModeDerived}},
			wantErr:  false,
		},
		{
			name: "duplicate_seed_path",
			seed: &Archive{Files: []File{
				{Name: "a.cu", Data: []byte("1\n")},
				{Name: "a.cu", Data: []byte("2\n")},
			}},
			wantErr: true,
		},
		{
			name:    "invalid_seed_path",
			seed:    &Archive{Files: []File{{Name: "../escape.cu", Data: []byte("x\n")}}},
			wantErr: true,
		},
		{
			name:     "unknown_mode",
			seed:     nil,
			policies: map[string]Policy{"a.cu": {Mode: Mode("bogus")}},
			wantErr:  true,
		},
		{
			name:     "unknown_syntax_gate",
			seed:     nil,
			policies: map[string]Policy{"a.cu": {Mode: ModeWritable, SyntaxGate: SyntaxGate("bogus")}},
			wantErr:  true,
		},
		{
			name:     "malformed_glob_pattern",
			seed:     nil,
			policies: map[string]Policy{"compiled/[bad": {Mode: ModeDerived}},
			wantErr:  true,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			vfs, err := NewVFS(tc.seed, tc.policies)
			if tc.wantErr {
				if err == nil {
					t.Fatalf("NewVFS succeeded, want error")
				}
				return
			}
			if err != nil {
				t.Fatalf("NewVFS unexpected err: %v", err)
			}
			if vfs == nil {
				t.Fatalf("NewVFS returned nil VFS")
			}
		})
	}

	// Verify exact policy beats glob pattern, and glob pattern works for SetDerived.
	seed := Parse([]byte("-- compiled/pinned.ptx --\n.version 8.5\n-- compiled/auto.ptx --\n.version 8.5\n"))
	vfs, err := NewVFS(seed, map[string]Policy{
		"compiled/*.ptx":      {Mode: ModeDerived},
		"compiled/pinned.ptx": {Mode: ModeReadOnly},
	})
	if err != nil {
		t.Fatalf("NewVFS precedence: %v", err)
	}
	if err := vfs.SetDerived("compiled/pinned.ptx", []byte("nope")); !errors.Is(err, ErrReadOnly) {
		t.Errorf("exact readonly override failed: err = %v, want ErrReadOnly", err)
	}
	if err := vfs.SetDerived("compiled/auto.ptx", []byte(".version 8.6\n")); err != nil {
		t.Errorf("glob derived failed: %v", err)
	}
	if err := vfs.SetDerived("compiled/new.ptx", []byte(".version 8.7\n")); err != nil {
		t.Errorf("glob derived creation failed: %v", err)
	}
}

func TestVFSEditEdgeCasesAndDiffHunks(t *testing.T) {
	// Include empty file, no-trailing-newline file, multi-hunk file, and pre-existing manifest.json.
	seed := &Archive{
		Files: []File{
			{Name: "empty.cu", Data: nil},
			{Name: "nonl.cu", Data: []byte("line1\nline2")},
			{Name: "long.cu", Data: []byte("L1\nL2\nL3\nL4\nL5\nL6\nL7\nL8\nL9\nL10\nL11\nL12\n")},
			{Name: "manifest.json", Data: []byte(`{"stale":true}`)},
		},
	}
	vfs, err := NewVFS(seed, map[string]Policy{
		"empty.cu": {Mode: ModeWritable},
		"nonl.cu":  {Mode: ModeWritable},
		"long.cu":  {Mode: ModeWritable},
	})
	if err != nil {
		t.Fatalf("NewVFS: %v", err)
	}

	// Read empty file full vs invalid line slice.
	er, err := vfs.Read("empty.cu", 0, 0)
	if err != nil || er.TotalLines != 0 || er.Text != "" {
		t.Fatalf("Read empty full = %+v, err=%v", er, err)
	}
	if _, err := vfs.Read("empty.cu", 1, 1); !errors.Is(err, ErrInvalidRange) {
		t.Errorf("Read empty [1..1] err = %v, want ErrInvalidRange", err)
	}

	// Insert into empty file.
	res, err := vfs.EditLines("empty.cu", 0, []LineEdit{{StartLine: 1, EndLine: 0, NewText: "first\n"}}, EditOptions{})
	if err != nil {
		t.Fatalf("insert into empty: %v", err)
	}
	if !strings.Contains(res.UnifiedDiff, "@@ -0,0 +1,1 @@\n+first\n") {
		t.Errorf("empty->nonempty diff:\n%s", res.UnifiedDiff)
	}

	// Append line to file without trailing newline.
	res, err = vfs.EditLines("nonl.cu", 1, []LineEdit{{StartLine: 3, EndLine: 2, NewText: "line3"}}, EditOptions{})
	if err != nil {
		t.Fatalf("append nonl: %v", err)
	}
	gotNoNL, err := vfs.Read("nonl.cu", 0, 0)
	if err != nil {
		t.Fatalf("Read nonl: %v", err)
	}
	if gotNoNL.Text != "line1\nline2\nline3" {
		t.Errorf("nonl text = %q, want %q", gotNoNL.Text, "line1\nline2\nline3")
	}
	if !strings.Contains(res.UnifiedDiff, "\\ No newline at end of file") {
		t.Errorf("expected no-newline marker in diff:\n%s", res.UnifiedDiff)
	}

	// Multi-hunk diff + pure line deletion on long.cu.
	res, err = vfs.EditLines("long.cu", 2, []LineEdit{
		{StartLine: 1, EndLine: 1, NewText: "L1_MOD"},
		{StartLine: 11, EndLine: 12, NewText: ""}, // pure delete
	}, EditOptions{})
	if err != nil {
		t.Fatalf("multi-hunk edit: %v", err)
	}
	if strings.Count(res.UnifiedDiff, "@@ ") != 2 {
		t.Errorf("expected 2 separate diff hunks, got:\n%s", res.UnifiedDiff)
	}

	// Empty edit list rejected.
	if _, err := vfs.EditLines("long.cu", 3, nil, EditOptions{}); !errors.Is(err, ErrInvalidRange) {
		t.Errorf("empty edits err = %v, want ErrInvalidRange", err)
	}

	// Per-call SyntaxChecker / Guard returning internal error rejects without advancing rev.
	boom := errors.New("checker crashed")
	if _, err := vfs.ApplyBytes("long.cu", 3, []byte("x\n"), EditOptions{
		SyntaxChecker: func(string, []byte, []byte) (CheckReport, error) { return CheckReport{}, boom },
	}); !errors.Is(err, boom) {
		t.Errorf("checker error = %v, want %v", err, boom)
	}
	if _, err := vfs.ApplyBytes("long.cu", 3, []byte("x\n"), EditOptions{
		Guard: func(string, []byte, []byte) (CheckReport, error) { return CheckReport{}, boom },
	}); !errors.Is(err, boom) {
		t.Errorf("guard error = %v, want %v", err, boom)
	}
	if vfs.Rev() != 3 {
		t.Errorf("Rev = %d after hook errors, want 3", vfs.Rev())
	}

	// Snapshot replaces stale manifest.json without duplicating it, and SnapshotAt checks bounds.
	snap := vfs.Snapshot("# test\n")
	manifestCount := 0
	for _, f := range snap.Files {
		if f.Name == "manifest.json" {
			manifestCount++
			if strings.Contains(string(f.Data), "stale") {
				t.Errorf("Snapshot kept stale manifest.json: %s", f.Data)
			}
		}
	}
	if manifestCount != 1 {
		t.Errorf("manifest.json count = %d, want 1", manifestCount)
	}
	if _, err := vfs.SnapshotAt(99, ""); !errors.Is(err, ErrInvalidRev) {
		t.Errorf("SnapshotAt(99) err = %v, want ErrInvalidRev", err)
	}
	snap0, err := vfs.SnapshotAt(0, "# rev0\n")
	if err != nil {
		t.Fatalf("SnapshotAt(0): %v", err)
	}
	for _, f := range snap0.Files {
		if f.Name == "empty.cu" && len(f.Data) != 0 {
			t.Errorf("SnapshotAt(0) empty.cu = %q, want empty", f.Data)
		}
	}
}
