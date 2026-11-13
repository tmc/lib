package main

import (
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func deferredModule(t *testing.T) string {
	t.Helper()
	d := module(t)
	os.Mkdir(filepath.Join(d, "cublas"), 0755)
	s := strings.ReplaceAll(strings.ReplaceAll(sample, `"package":"driver"`, `"package":"cublas"`), "pkg driver,", "pkg cublas,")
	s = strings.Replace(s, `"coverage":"complete"`, `"coverage":"incomplete","reason":"approved chronology deferral"`, 1)
	os.WriteFile(filepath.Join(d, "cublas/api.gen.txt"), []byte(s), 0644)
	os.WriteFile(filepath.Join(d, "cublas/frozennames.txt"), []byte("cublasThing=Thing\n"), 0644)
	os.WriteFile(filepath.Join(d, "cublas/provenance.json"), []byte(`{"schema_version":1}`), 0644)
	os.WriteFile(filepath.Join(d, "upstream.json"), []byte(`{"packages":{"cublas":{"header":{"path":"cublas.h","sha256":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"}}}}`), 0644)
	notes := `{"cublas":{"baseline":"cuBLAS component 1.2.3","note":"Note: Chronology is deferred; this is a source baseline, not a runtime floor.","inputs":[{"path":"cublas.h","sha256":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"}]}}`
	os.WriteFile(filepath.Join(d, "CUDA-API-coverage.json"), []byte(notes), 0644)
	return d
}

func TestDeclaredCoverage(t *testing.T) {
	d := deferredModule(t)
	if err := run(d, "CUDA-API.md", false, ""); err != nil {
		t.Fatal(err)
	}
	if err := run(d, "CUDA-API.md", true, ""); err != nil {
		t.Fatal(err)
	}
	data, _ := os.ReadFile(filepath.Join(d, "CUDA-API.md"))
	if !strings.Contains(string(data), "History coverage Notes") || !strings.Contains(string(data), "cuBLAS component 1.2.3") {
		t.Fatal("qualified baseline missing")
	}
}

func TestCoverageDeferralGuards(t *testing.T) {
	for _, file := range []string{"CUDA-API-coverage.json", "cublas/api.gen.txt", "cublas/frozennames.txt", "cublas/provenance.json"} {
		t.Run(file, func(t *testing.T) {
			d := deferredModule(t)
			os.Remove(filepath.Join(d, file))
			if err := run(d, "CUDA-API.md", true, ""); err == nil {
				t.Fatal("missing requirement accepted")
			}
		})
	}
	for _, mutation := range []string{"baseline", "note", "inputs", "unapproved", "digest"} {
		t.Run(mutation, func(t *testing.T) {
			d := deferredModule(t)
			path := filepath.Join(d, "CUDA-API-coverage.json")
			data, _ := os.ReadFile(path)
			var notes map[string]coverageNote
			json.Unmarshal(data, &notes)
			note := notes["cublas"]
			switch mutation {
			case "baseline":
				note.Baseline = ""
			case "note":
				note.Note = ""
			case "inputs":
				note.Inputs = nil
			case "digest":
				note.Inputs[0].SHA256 = strings.Repeat("b", 64)
			case "unapproved":
				notes["driver"] = note
			}
			notes["cublas"] = note
			data, _ = json.Marshal(notes)
			os.WriteFile(path, data, 0644)
			if err := run(d, "CUDA-API.md", true, ""); err == nil {
				t.Fatal("invalid deferral accepted")
			}
		})
	}
}

func TestRawDeferredInventory(t *testing.T) {
	d := deferredModule(t)
	os.WriteFile(filepath.Join(d, "cublas/api.gen.txt"), []byte("pkg cublas, func Thing() error\n"), 0644)
	if err := run(d, "CUDA-API.md", false, ""); err != nil {
		t.Fatal(err)
	}
	if err := run(d, "CUDA-API.md", true, ""); err != nil {
		t.Fatal(err)
	}
	files, err := load(d)
	if err != nil {
		t.Fatal(err)
	}
	if len(files["cublas"].Releases) != 0 || len(files["cublas"].Records[0].Fields) != 0 {
		t.Fatal("source chronology fabricated")
	}
	data, _ := os.ReadFile(filepath.Join(d, "CUDA-API.md"))
	if strings.Contains(string(data), "## CUDA 13.4") {
		t.Fatal("toolkit floor fabricated")
	}
}

func TestRawInventoryFailures(t *testing.T) {
	for _, raw := range []string{"", "pkg wrong, func Thing() error\n", "pkg cublas, func Thing() error # since=13.4\n", "pkg cublas, func Thing() error\npkg cublas, func Thing() error\n"} {
		if _, err := readDeferredAPI("cublas", []byte(raw)); err == nil {
			t.Fatalf("invalid raw inventory accepted: %q", raw)
		}
	}
	d := module(t)
	os.WriteFile(filepath.Join(d, "driver/api.gen.txt"), []byte("pkg driver, func Thing() error\n"), 0644)
	if _, err := load(d); err == nil {
		t.Fatal("mandatory history replaced by raw inventory")
	}
}

func TestQualifiedFloorHistory(t *testing.T) {
	for _, name := range []string{"cupti", "sanitizer", "nvjitlink"} {
		t.Run(name, func(t *testing.T) {
			d := module(t)
			os.Mkdir(filepath.Join(d, name), 0755)
			s := strings.ReplaceAll(strings.ReplaceAll(sample, `"package":"driver"`, `"package":"`+name+`"`), "pkg driver,", "pkg "+name+",")
			s = strings.Replace(s, `"coverage":"complete"`, `"coverage":"incomplete","reason":"existing floor/history binding inputs; chronology unqualified"`, 1)
			s = strings.ReplaceAll(s, "since=12.9", "since=unknown")
			s = strings.ReplaceAll(s, `"path":"cuda.h"`, `"path":"pinned/`+name+`/cuda-12.2/api.h"`)
			os.WriteFile(filepath.Join(d, name, "api.gen.txt"), []byte(s), 0644)
			os.WriteFile(filepath.Join(d, "upstream.json"), []byte(`{"packages":{"`+name+`":{}}}`), 0644)
			os.WriteFile(filepath.Join(d, name, "frozennames.txt"), []byte("Thing=thing\n"), 0644)
			proof := `{"argv":["-floor-header","-history-header"],"inputs":[{"path":"pinned/` + name + `/cuda-12.2/api.h","sha256":"bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"}]}`
			os.WriteFile(filepath.Join(d, name, "provenance.json"), []byte(proof), 0644)
			if err := run(d, "CUDA-API.md", false, ""); err != nil {
				t.Fatal(err)
			}
			if err := run(d, "CUDA-API.md", true, ""); err != nil {
				t.Fatal(err)
			}
			for _, broken := range []string{strings.Replace(proof, "-floor-header", "missing", 1), strings.Replace(proof, "-history-header", "missing", 1), strings.Replace(proof, strings.Repeat("b", 64), strings.Repeat("c", 64), 1), strings.Replace(proof, "/api.h", "/different.h", 1)} {
				os.WriteFile(filepath.Join(d, name, "provenance.json"), []byte(broken), 0644)
				if err := run(d, "CUDA-API.md", true, ""); err == nil {
					t.Fatal("missing floor proof accepted")
				}
			}
			os.WriteFile(filepath.Join(d, name, "provenance.json"), []byte(proof), 0644)
			os.WriteFile(filepath.Join(d, name, "api.gen.txt"), []byte(strings.Replace(s, "since=unknown", "since=12.9", 1)), 0644)
			if err := run(d, "CUDA-API.md", true, ""); err == nil {
				t.Fatal("unproved chronology accepted")
			}
		})
	}
}
