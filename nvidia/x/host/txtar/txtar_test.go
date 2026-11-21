package txtar

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"slices"
	"testing"
)

func TestParseAndFormatRoundTrip(t *testing.T) {
	tests := []struct {
		name        string
		in          string
		wantComment string
		wantFiles   []File
		wantFormat  string
	}{
		{
			name:        "empty",
			in:          "",
			wantComment: "",
			wantFiles:   nil,
			wantFormat:  "",
		},
		{
			name:        "comment_only_no_nl",
			in:          "header line",
			wantComment: "header line\n",
			wantFiles:   nil,
			wantFormat:  "header line\n",
		},
		{
			name:        "single_file_no_comment",
			in:          "-- hello.txt --\nhello world\n",
			wantComment: "",
			wantFiles: []File{
				{Name: "hello.txt", Data: []byte("hello world\n")},
			},
			wantFormat: "-- hello.txt --\nhello world\n",
		},
		{
			name:        "multiple_files_trailing_nl_normalized",
			in:          "# header\n-- a.cu --\nint a = 1;\n-- b.go --\npackage p",
			wantComment: "# header\n",
			wantFiles: []File{
				{Name: "a.cu", Data: []byte("int a = 1;\n")},
				{Name: "b.go", Data: []byte("package p\n")},
			},
			wantFormat: "# header\n-- a.cu --\nint a = 1;\n-- b.go --\npackage p\n",
		},
		{
			name:        "empty_file_between_files",
			in:          "-- empty.txt --\n-- next.txt --\ndata\n-- tail.txt --\n",
			wantComment: "",
			wantFiles: []File{
				{Name: "empty.txt", Data: nil},
				{Name: "next.txt", Data: []byte("data\n")},
				{Name: "tail.txt", Data: nil},
			},
			wantFormat: "-- empty.txt --\n-- next.txt --\ndata\n-- tail.txt --\n",
		},
		{
			name:        "marker_without_trailing_nl",
			in:          "-- solo.txt --",
			wantComment: "",
			wantFiles: []File{
				{Name: "solo.txt", Data: nil},
			},
			wantFormat: "-- solo.txt --\n",
		},
		{
			name:        "crlf_marker_and_trimmed_name",
			in:          "--   dir/file.cu   --\r\nline1\r\n",
			wantComment: "",
			wantFiles: []File{
				{Name: "dir/file.cu", Data: []byte("line1\r\n")},
			},
			wantFormat: "-- dir/file.cu --\nline1\r\n",
		},
		{
			name:        "false_markers_ignored",
			in:          "comment\n-- not a marker\n-- --\n--   --\n-- real.txt --\n-- still not a marker\nbody\n",
			wantComment: "comment\n-- not a marker\n-- --\n--   --\n",
			wantFiles: []File{
				{Name: "real.txt", Data: []byte("-- still not a marker\nbody\n")},
			},
			wantFormat: "comment\n-- not a marker\n-- --\n--   --\n-- real.txt --\n-- still not a marker\nbody\n",
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			raw := []byte(tc.in)
			orig := bytes.Clone(raw)

			a := Parse(raw)
			if !bytes.Equal(raw, orig) {
				t.Fatalf("Parse mutated caller input buffer")
			}
			if string(a.Comment) != tc.wantComment {
				t.Errorf("Comment = %q, want %q", a.Comment, tc.wantComment)
			}
			if len(a.Files) != len(tc.wantFiles) {
				t.Fatalf("len(Files) = %d, want %d", len(a.Files), len(tc.wantFiles))
			}
			for i, want := range tc.wantFiles {
				got := a.Files[i]
				if got.Name != want.Name {
					t.Errorf("Files[%d].Name = %q, want %q", i, got.Name, want.Name)
				}
				if !bytes.Equal(got.Data, want.Data) {
					t.Errorf("Files[%d].Data = %q, want %q", i, got.Data, want.Data)
				}
			}

			formatted := Format(a)
			if string(formatted) != tc.wantFormat {
				t.Errorf("Format = %q, want %q", formatted, tc.wantFormat)
			}

			// Second parse must match first archive exactly (idempotent round-trip).
			a2 := Parse(formatted)
			if string(a2.Comment) != string(a.Comment) {
				t.Errorf("round-trip Comment = %q, want %q", a2.Comment, a.Comment)
			}
			if len(a2.Files) != len(a.Files) {
				t.Fatalf("round-trip len(Files) = %d, want %d", len(a2.Files), len(a.Files))
			}
			for i := range a.Files {
				if a2.Files[i].Name != a.Files[i].Name || !bytes.Equal(a2.Files[i].Data, a.Files[i].Data) {
					t.Errorf("round-trip Files[%d] = %+v, want %+v", i, a2.Files[i], a.Files[i])
				}
			}
		})
	}
}

func TestParseDoesNotAliasInput(t *testing.T) {
	raw := []byte("comment\n-- a.txt --\nhello\n")
	a := Parse(raw)
	for i := range raw {
		raw[i] = 'X'
	}
	if string(a.Comment) != "comment\n" {
		t.Errorf("Comment aliased input: got %q", a.Comment)
	}
	if string(a.Files[0].Data) != "hello\n" {
		t.Errorf("File.Data aliased input: got %q", a.Files[0].Data)
	}
}

func TestFormatNormalizesMissingNewlines(t *testing.T) {
	a := &Archive{
		Comment: []byte("no trailing newline"),
		Files: []File{
			{Name: "a.txt", Data: []byte("alpha")},
			{Name: "b.txt", Data: []byte("beta\n")},
		},
	}
	got := string(Format(a))
	want := "no trailing newline\n-- a.txt --\nalpha\n-- b.txt --\nbeta\n"
	if got != want {
		t.Errorf("Format =\n%q\nwant:\n%q", got, want)
	}
}

func TestArchiveNilSafety(t *testing.T) {
	var a *Archive
	a.Sort()
	if got := Format(a); got != nil {
		t.Errorf("Format(nil) = %q, want nil", got)
	}
	if got := a.Clone(); got != nil {
		t.Errorf("nil.Clone() = %v, want nil", got)
	}
	emptyHash := sha256.Sum256(nil)
	if got := a.Digest(); got != hex.EncodeToString(emptyHash[:]) {
		t.Errorf("nil.Digest() = %q, want empty sha256", got)
	}
	b, err := a.BuildManifest()
	if err != nil {
		t.Fatalf("nil.BuildManifest() error = %v", err)
	}
	var m Manifest
	if err := json.Unmarshal(b, &m); err != nil {
		t.Fatalf("unmarshal manifest: %v", err)
	}
	if m.Schema != ManifestSchema || len(m.Files) != 0 {
		t.Errorf("unexpected nil manifest: %+v", m)
	}
}

func TestArchiveSortDigestAndManifest(t *testing.T) {
	a := &Archive{
		Comment: []byte("# test bundle\n"),
		Files: []File{
			{Name: "z.ptx", Data: []byte(".version 8.5\n")},
			{Name: "a.cu", Data: []byte("__global__ void k() {}\n")},
			{Name: "m.go", Data: []byte("package main\n")},
		},
	}

	// BuildManifest must sort entries without mutating a.Files.
	rawManifest, err := a.BuildManifest()
	if err != nil {
		t.Fatalf("BuildManifest: %v", err)
	}
	if a.Files[0].Name != "z.ptx" {
		t.Fatalf("BuildManifest mutated Archive.Files order: first = %q", a.Files[0].Name)
	}

	var m Manifest
	if err := json.Unmarshal(rawManifest, &m); err != nil {
		t.Fatalf("json.Unmarshal: %v", err)
	}
	if m.Schema != ManifestSchema {
		t.Errorf("Schema = %q, want %q", m.Schema, ManifestSchema)
	}
	if m.ArchiveSHA256 != a.Digest() {
		t.Errorf("ArchiveSHA256 = %q, want %q", m.ArchiveSHA256, a.Digest())
	}

	wantOrder := []string{"a.cu", "m.go", "z.ptx"}
	gotOrder := make([]string, len(m.Files))
	for i, f := range m.Files {
		gotOrder[i] = f.Path
	}
	if !slices.Equal(gotOrder, wantOrder) {
		t.Errorf("manifest order = %v, want %v", gotOrder, wantOrder)
	}

	// Verify per-file digest & length against independent crypto/sha256.
	byName := map[string][]byte{
		"a.cu":  []byte("__global__ void k() {}\n"),
		"m.go":  []byte("package main\n"),
		"z.ptx": []byte(".version 8.5\n"),
	}
	for _, mf := range m.Files {
		data := byName[mf.Path]
		if mf.Bytes != len(data) {
			t.Errorf("%s Bytes = %d, want %d", mf.Path, mf.Bytes, len(data))
		}
		sum := sha256.Sum256(data)
		wantHex := hex.EncodeToString(sum[:])
		if mf.SHA256 != wantHex {
			t.Errorf("%s SHA256 = %q, want %q", mf.Path, mf.SHA256, wantHex)
		}
	}

	// Sort and check Digest matches sha256(Format(a)).
	a.Sort()
	for i, name := range wantOrder {
		if a.Files[i].Name != name {
			t.Errorf("after Sort Files[%d].Name = %q, want %q", i, a.Files[i].Name, name)
		}
	}
	sum := sha256.Sum256(Format(a))
	if got, want := a.Digest(), hex.EncodeToString(sum[:]); got != want {
		t.Errorf("Digest = %q, want %q", got, want)
	}
}
