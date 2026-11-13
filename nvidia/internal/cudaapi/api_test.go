package cudaapi

import (
	"bytes"
	"encoding/json"
	"strings"
	"testing"
)

const fixture = `# api-gen: {"schema":1,"package":"nvrtc","scheme":"cuda","product":"CUDA","floor":"12.2","ceiling":"12.9","coverage":"complete","required_releases":["12.2","12.9"]}
# release: {"release":"12.2","profile":"profiles/12.2","component_version":"12.2.140","archive_sha256":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","inputs":[{"path":"nvrtc.h","sha256":"bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"}]}
# release: {"release":"12.9","profile":"profiles/12.9","component_version":"12.9.86","archive_sha256":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","inputs":[{"path":"nvrtc.h","sha256":"bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"}]}
pkg nvrtc, const FlagNoCache = "--no-cache" # c=option:--no-cache since=12.9
pkg nvrtc, func Version() (int, int, error) # c=nvrtcVersion
`

func TestRead(t *testing.T) {
	for _, tt := range []struct {
		name, old, new string
		bad            bool
	}{
		{"valid", "", "", false},
		{"emptycomplete", "pkg nvrtc, const FlagNoCache = \"--no-cache\" # c=option:--no-cache since=12.9\npkg nvrtc, func Version() (int, int, error) # c=nvrtcVersion\n", "", true},
		{"missingrelease", "\"12.2\",\"12.9\"", "\"12.2\",\"12.8\",\"12.9\"", true},
		{"unknownfield", "since=12.9", "since=12.9 mystery=yes", true},
		{"missingpredicate", "const FlagNoCache = \"--no-cache\"", "func NoCache() error", true},
		{"missingreason", "\"complete\"", "\"unavailable\"", true},
		{"unknownsince", "since=12.9", "since=unknown", false},
	} {
		t.Run(tt.name, func(t *testing.T) {
			in := fixture
			if tt.old != "" {
				in = strings.ReplaceAll(in, tt.old, tt.new)
			}
			_, e := Read(strings.NewReader(in))
			if (e != nil) != tt.bad {
				t.Fatalf("Read error=%v, want bad=%v", e, tt.bad)
			}
		})
	}
}
func TestOptionSince(t *testing.T) {
	f, e := Read(strings.NewReader(fixture))
	if e != nil {
		t.Fatal(e)
	}
	if got, e := f.OptionSince("--no-cache"); e != nil || got != "12.9" {
		t.Fatalf("got %q, %v", got, e)
	}
	if _, e := f.OptionSince("--absent"); e == nil {
		t.Fatal("absent option accepted")
	}
	f.Metadata.Coverage = "incomplete"
	if _, e := f.OptionSince("--no-cache"); e == nil {
		t.Fatal("incomplete option accepted")
	}
}
func TestNarrowing(t *testing.T) {
	for _, tt := range []struct {
		name, since, coverage, floor string
		bad                          bool
	}{
		{"same", "12.9", "complete", "12.2", false}, {"earlier", "12.2", "complete", "12.2", false}, {"unknown", "unknown", "complete", "12.2", true}, {"coverage", "12.9", "incomplete", "12.2", true}, {"floor", "12.9", "complete", "12.9", true},
	} {
		t.Run(tt.name, func(t *testing.T) {
			a, _ := Read(strings.NewReader(fixture))
			b, _ := Read(strings.NewReader(fixture))
			b.Records[0].Fields["since"] = tt.since
			b.Metadata.Coverage = tt.coverage
			b.Metadata.Floor = tt.floor
			e := CheckNarrowing(a, b)
			if (e != nil) != tt.bad {
				t.Fatalf("error %v, want bad %v", e, tt.bad)
			}
		})
	}
}
func TestCompareVersion(t *testing.T) {
	for _, tt := range []struct {
		a, b string
		want int
	}{{"12.9", "12.10", -1}, {"13.0", "12.9", 1}, {"2.31.2", "2.31.2.0", 0}} {
		got, e := CompareVersion(tt.a, tt.b)
		if e != nil || got != tt.want {
			t.Fatalf("%s/%s: %d %v", tt.a, tt.b, got, e)
		}
	}
	if _, e := CompareVersion("unknown", "12.2"); e == nil {
		t.Fatal("unknown accepted")
	}
}

func TestSourceIdentity(t *testing.T) {
	for _, tt := range []struct{ name, old, new string }{
		{"shortarchive", strings.Repeat("a", 64), "abc"},
		{"nonhex", strings.Repeat("b", 64), strings.Repeat("z", 64)},
		{"absoluteprofile", "profiles/12.2", "/profiles/12.2"},
		{"escapeinput", "nvrtc.h", "../nvrtc.h"},
		{"duplicatehistory", `["12.2","12.9"]`, `["12.2","12.2","12.9"]`},
	} {
		t.Run(tt.name, func(t *testing.T) {
			if _, e := Read(strings.NewReader(strings.ReplaceAll(fixture, tt.old, tt.new))); e == nil {
				t.Fatal("invalid identity accepted")
			}
		})
	}
}
func TestOlderDeprecation(t *testing.T) {
	in := strings.Replace(fixture, "c=nvrtcVersion", "c=nvrtcVersion deprecated=12.0", 1)
	if _, e := Read(strings.NewReader(in)); e != nil {
		t.Fatal(e)
	}
}
func TestIntervals(t *testing.T) {
	for _, tt := range []struct {
		name, gaps string
		bad        bool
	}{
		{"valid", "12.2..12.9", false}, {"terminal", "12.9..*", false}, {"inverted", "12.9..12.2", true}, {"unknown", "12.8..12.9", true}, {"overlap", "12.2..12.9,12.2..*", true},
	} {
		t.Run(tt.name, func(t *testing.T) {
			in := strings.Replace(fixture, "since=12.9", "since=12.9 unavailable="+tt.gaps, 1)
			f, e := Read(strings.NewReader(in))
			if (e != nil) != tt.bad {
				t.Fatalf("error=%v", e)
			}
			if !tt.bad {
				if _, e := f.OptionSince("--no-cache"); e == nil {
					t.Fatal("interval option accepted by minima-only API")
				}
			}
		})
	}
}
func TestIntervalNarrowing(t *testing.T) {
	a, _ := Read(strings.NewReader(fixture))
	b, _ := Read(strings.NewReader(fixture))
	b.Records[1].Fields["unavailable"] = "12.2..12.9"
	if e := CheckNarrowing(a, b); e == nil {
		t.Fatal("availability gap accepted")
	}
}

func TestValueOption(t *testing.T) {
	in := strings.ReplaceAll(fixture, "c=option:--no-cache", "c=value:--std=c++23 option=--std alias=-std,--std")
	f, e := Read(strings.NewReader(in))
	if e != nil {
		t.Fatal(e)
	}
	if v, e := f.OptionSince("--std=c++23"); e != nil || v != "12.9" {
		t.Fatalf("value since=%q %v", v, e)
	}
}
func TestLostHistory(t *testing.T) {
	a, _ := Read(strings.NewReader(fixture))
	b, _ := Read(strings.NewReader(fixture))
	b.Metadata.RequiredReleases = []string{"12.2"}
	if e := CheckNarrowing(a, b); e == nil {
		t.Fatal("lost history accepted")
	}
}
func TestUnknownMetadata(t *testing.T) {
	in := strings.Replace(fixture, `"schema":1`, `"schema":1,"typo":true`, 1)
	if _, e := Read(strings.NewReader(in)); e == nil {
		t.Fatal("unknown metadata accepted")
	}
}

func TestGitSource(t *testing.T) {
	f, e := Read(strings.NewReader(fixture))
	if e != nil {
		t.Fatal(e)
	}
	for i := range f.Releases {
		f.Releases[i].ArchiveSHA256 = ""
		f.Releases[i].Source = &Source{Kind: "git_files", Repository: "https://github.com/NVIDIA/nccl", Revision: strings.Repeat("a", 40), Files: []GitFile{{Path: "nccl.h.in", UpstreamPath: "src/nccl.h.in", BlobSHA1: strings.Repeat("b", 40), SHA256: strings.Repeat("c", 64)}}}
	}
	if e := f.Validate(); e != nil {
		t.Fatal(e)
	}
	f.Releases[0].Source.Files[0].BlobSHA1 = "bad"
	if e := f.Validate(); e == nil {
		t.Fatal("unverified Git source accepted")
	}
}
func TestInformationalHistory(t *testing.T) {
	f, e := Read(strings.NewReader(fixture))
	if e != nil {
		t.Fatal(e)
	}
	f.Metadata.Floor = "12.9"
	f.Records[1].Fields["since"] = "12.2"
	if e := f.Validate(); e != nil {
		t.Fatal(e)
	}
	if got, e := f.OptionSince("--no-cache"); e != nil || got != "12.9" {
		t.Fatalf("option %q %v", got, e)
	}
}

func TestOptionShape(t *testing.T) {
	for _, tt := range []struct {
		attrs string
		bad   bool
	}{{"arity=value alias=-std,--std values=c++17|c++20 default=c++17", false}, {"arity=maybe", true}, {"alias=--foo,", true}, {"values=foo||bar", true}, {"alias=--foo,--foo", true}} {
		in := strings.Replace(fixture, "since=12.9", "since=12.9 "+tt.attrs, 1)
		_, e := Read(strings.NewReader(in))
		if (e != nil) != tt.bad {
			t.Fatalf("%s: %v", tt.attrs, e)
		}
	}
}
func TestChangedValueKeepsAvailabilityIdentity(t *testing.T) {
	a, _ := Read(strings.NewReader(fixture))
	b, _ := Read(strings.NewReader(fixture))
	b.Records[0].Declaration = strings.Replace(b.Records[0].Declaration, `"--no-cache"`, `"new-value"`, 1)
	if e := CheckNarrowing(a, b); e != nil {
		t.Fatal(e)
	}
}

func TestProvisionalSeparation(t *testing.T) {
	f, e := Read(strings.NewReader(fixture))
	if e != nil {
		t.Fatal(e)
	}
	p := map[string]any{"schema": 1, "kind": "availability-provisional", "metadata": f.Metadata, "releases": f.Releases, "records": f.Records}
	b, e := json.Marshal(p)
	if e != nil {
		t.Fatal(e)
	}
	if _, e := ReadProvisional(bytes.NewReader(b)); e != nil {
		t.Fatal(e)
	}
	if _, e := Read(bytes.NewReader(b)); e == nil {
		t.Fatal("provisional input accepted as canonical")
	}
	p["kind"] = "final"
	b, _ = json.Marshal(p)
	if _, e := ReadProvisional(bytes.NewReader(b)); e == nil {
		t.Fatal("wrong phase accepted")
	}
}

func TestOptionSeparator(t *testing.T) {
	for _, tt := range []struct {
		sep string
		bad bool
	}{{",", false}, {";", true}} {
		in := strings.Replace(fixture, "since=12.9", "since=12.9 separator="+tt.sep, 1)
		_, e := Read(strings.NewReader(in))
		if (e != nil) != tt.bad {
			t.Fatalf("separator %q: %v", tt.sep, e)
		}
	}
}
func TestIntrinsicHelperHasNoNVIDIASince(t *testing.T) {
	in := strings.Replace(fixture, "c=option:--no-cache", "c=go:OptionDef.ListSeparator", 1)
	if _, e := Read(strings.NewReader(in)); e == nil {
		t.Fatal("invented intrinsic NVIDIA since accepted")
	}
}

func TestPayloadFields(t *testing.T) {
	for _, tc := range []struct {
		name, fields string
		bad          bool
	}{
		{"valid", "payload_record=nvmlGpuFabricInfo_v3_t payload_since=12.9", false},
		{"unknown", "payload_record=nvmlGpuFabricInfo_v3_t payload_since=12.9 mystery=yes", true},
		{"unpaired", "payload_record=nvmlGpuFabricInfo_v3_t", true},
		{"unknownrelease", "payload_record=nvmlGpuFabricInfo_v3_t payload_since=12.8", true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			s := strings.Replace(fixture, "c=nvrtcVersion", "c=nvrtcVersion "+tc.fields, 1)
			_, err := Read(strings.NewReader(s))
			if (err != nil) != tc.bad {
				t.Fatalf("Read error = %v", err)
			}
		})
	}
}

func TestPayloadAvailability(t *testing.T) {
	r := Record{Fields: map[string]string{"since": "12.2", "payload_since": "12.9"}}
	if availableAt(r, "12.2", "12.2", CompareVersion) {
		t.Fatal("new payload available at older function release")
	}
	if !availableAt(r, "12.2", "12.9", CompareVersion) {
		t.Fatal("known new payload not available")
	}
	r.Fields["payload_since"] = "unknown"
	if availableAt(r, "12.2", "12.9", CompareVersion) {
		t.Fatal("unknown payload chronology accepted")
	}
}
