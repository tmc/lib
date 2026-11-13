package main

import (
	"github.com/tmc/lib/nvidia/internal/cudaapi"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

const sample = `# api-gen: {"schema":1,"package":"driver","scheme":"cuda","product":"CUDA","floor":"12.2","ceiling":"12.9","coverage":"complete","required_releases":["12.2","12.9"]}
# release: {"release":"12.2","profile":"profiles/12.2","component_version":"12.2","archive_sha256":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","inputs":[{"path":"cuda.h","sha256":"bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"}]}
# release: {"release":"12.9","profile":"profiles/12.9","component_version":"12.9","archive_sha256":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","inputs":[{"path":"cuda.h","sha256":"bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"}],"driver_branch":"r570","driver_source":"profiles/12.9/versions.lock#sha256"}
pkg driver, func Added() error # c=cuAdded since=12.9 has=HasAdded
pkg driver, func Old() error # c=cuOld deprecated=12.9 use=Added dropped-docs=12.9
`

func module(t *testing.T) string {
	t.Helper()
	d := t.TempDir()
	if e := os.Mkdir(filepath.Join(d, "driver"), 0755); e != nil {
		t.Fatal(e)
	}
	for p, s := range map[string]string{"upstream.json": `{"packages":{"driver":{}}}`, "driver/api.gen.txt": sample} {
		if e := os.WriteFile(filepath.Join(d, p), []byte(s), 0644); e != nil {
			t.Fatal(e)
		}
	}
	return d
}
func TestCheck(t *testing.T) {
	d := module(t)
	if e := run(d, "CUDA-API.md", true, ""); e == nil {
		t.Fatal("missing output accepted")
	}
	if e := run(d, "CUDA-API.md", false, ""); e != nil {
		t.Fatal(e)
	}
	if e := run(d, "CUDA-API.md", true, ""); e != nil {
		t.Fatal(e)
	}
	p := filepath.Join(d, "CUDA-API.md")
	data, _ := os.ReadFile(p)
	for _, s := range []string{"CUDA 12.9 (driver r570)", "driver unknown", "Added:", "Deprecated:", "Dropped from documentation:", "Baseline: 2"} {
		if !strings.Contains(string(data), s) {
			t.Errorf("missing %q", s)
		}
	}
	os.WriteFile(p, append(data, 'x'), 0644)
	if e := run(d, "CUDA-API.md", true, ""); e == nil {
		t.Fatal("stale output accepted")
	}
}
func TestCoverage(t *testing.T) {
	for _, tt := range []struct {
		name   string
		mutate func(string)
	}{
		{"missingfile", func(d string) { os.Remove(filepath.Join(d, "driver/api.gen.txt")) }},
		{"emptypackages", func(d string) { os.WriteFile(filepath.Join(d, "upstream.json"), []byte(`{"packages":{}}`), 0644) }},
		{"unavailable", func(d string) {
			s := strings.Replace(sample, `"coverage":"complete"`, `"coverage":"unavailable","reason":"missing historical headers"`, 1)
			os.WriteFile(filepath.Join(d, "driver/api.gen.txt"), []byte(s), 0644)
		}},
	} {
		t.Run(tt.name, func(t *testing.T) {
			d := module(t)
			tt.mutate(d)
			if e := run(d, "CUDA-API.md", true, ""); e == nil {
				t.Fatal("invalid coverage accepted")
			}
		})
	}
}
func TestBaseline(t *testing.T) {
	a, b := module(t), module(t)
	s := strings.Replace(sample, "since=12.9", "since=unknown", 1)
	os.WriteFile(filepath.Join(b, "driver/api.gen.txt"), []byte(s), 0644)
	if e := run(b, "CUDA-API.md", false, a); e == nil {
		t.Fatal("narrowing accepted")
	}
}

func TestSeparateVersionsAndIntervals(t *testing.T) {
	d := module(t)
	files, e := load(d)
	if e != nil {
		t.Fatal(e)
	}
	component := strings.ReplaceAll(sample, `"package":"driver"`, `"package":"nccl"`)
	component = strings.ReplaceAll(component, "pkg driver,", "pkg nccl,")
	component = strings.ReplaceAll(component, `"scheme":"cuda","product":"CUDA"`, `"scheme":"component","product":"NCCL"`)
	component = strings.ReplaceAll(component, "12.2", "2.20")
	component = strings.ReplaceAll(component, "12.9", "2.31")
	f, e := cudaapi.Read(strings.NewReader(component))
	if e != nil {
		t.Fatal(e)
	}
	files["nccl"] = f
	files["driver"].Records[0].Fields["unavailable"] = "12.2..12.9"
	a := string(render(files))
	b := string(render(files))
	if a != b {
		t.Fatal("nondeterministic render")
	}
	for _, want := range []string{"## NCCL 2.31", "## CUDA 12.9", "Reintroduced:", "Component version:"} {
		if !strings.Contains(a, want) {
			t.Errorf("missing %q", want)
		}
	}
	if strings.Index(a, "## NCCL") < strings.Index(a, "## CUDA 12.9") {
		t.Fatal("component schemes mixed with toolkit releases")
	}
}

func TestHeaderRemovalQualification(t *testing.T) {
	input := strings.Replace(sample, "deprecated=12.9", "deprecated=12.9 removed=12.9", 1)
	file, err := cudaapi.Read(strings.NewReader(input))
	if err != nil {
		t.Fatal(err)
	}
	output := string(render(map[string]*cudaapi.File{"driver": file}))
	if !strings.Contains(output, "Removed from NVIDIA headers:") {
		t.Fatal("header removal qualification missing")
	}
	if strings.Contains(output, "Dropped by NVIDIA") {
		t.Fatal("binary removal inferred from headers")
	}
}

func TestConstantPresentation(t *testing.T) {
	fields := func(platform, since string) map[string]string {
		return map[string]string{"c": "option:--no-cache", "platform": platform, "since": since}
	}
	records := []cudaapi.Record{
		{Declaration: "pkg nvrtc, const FlagNoCache = \"--no-cache\"", Fields: fields("darwin-arm64", "12.9")},
		{Declaration: "pkg nvrtc, const FlagNoCache ideal-string", Fields: fields("darwin-arm64", "12.9")},
		{Declaration: "pkg nvrtc, const FlagNoCache ideal-string", Fields: fields("linux-arm64", "12.9")},
		{Declaration: "pkg nvrtc, const FlagNoCache ideal-string", Fields: fields("darwin-arm64", "13.0")},
	}
	got := presentationRecords(records)
	if len(got) != 3 {
		t.Fatalf("presentation has %d records, want 3", len(got))
	}
	for _, record := range got {
		if record.Declaration != "pkg nvrtc, const FlagNoCache" {
			t.Fatalf("unexpected constant label %q", record.Declaration)
		}
	}
	if records[0].Declaration != "pkg nvrtc, const FlagNoCache = \"--no-cache\"" {
		t.Fatal("canonical record was modified")
	}
}

func TestBufferIntroduction(t *testing.T) {
	for _, tc := range []struct {
		name, since      string
		wantIntroduction bool
	}{
		{"known", "12.4", true},
		{"unknown", "unknown", false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			text := strings.ReplaceAll(strings.ReplaceAll(sample, "12.2", "12.4"), "12.9", "13.0")
			text = strings.Replace(text, "c=cuAdded since=13.0", "c=nvmlDeviceGetGpuFabricInfoV since="+tc.since+" payload_record=nvmlGpuFabricInfo_v3_t payload_since=13.0", 1)
			f, err := cudaapi.Read(strings.NewReader(text))
			if err != nil {
				t.Fatal(err)
			}
			rendered := string(render(map[string]*cudaapi.File{"driver": f}))
			before, after, ok := strings.Cut(rendered, "## CUDA 13.0")
			if !ok {
				t.Fatal("missing new release section")
			}
			if strings.Contains(before, "Buffer wrapper available") {
				t.Fatal("new buffer wrapper introduced at physical entry release")
			}
			if strings.Contains(after, "Buffer wrapper available") != tc.wantIntroduction {
				t.Fatal("incorrect buffer introduction event")
			}
			if tc.wantIntroduction {
				for _, want := range []string{"physical entry introduced in CUDA 12.4", "buffer `nvmlGpuFabricInfo_v3_t` introduced in CUDA 13.0"} {
					if !strings.Contains(after, want) {
						t.Errorf("missing %q", want)
					}
				}
			}
		})
	}
}
