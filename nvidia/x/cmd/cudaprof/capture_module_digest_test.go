package main

import (
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/internal/cudainject/wire"
	"github.com/tmc/lib/nvidia/x/cudacapture"
)

// TestModuleDigests reads journals whose kernels name modules and checks that
// each kernel carries the sha256 of its own module's image, that the profile
// labels it so, and that the join reports its denominator and every reason a
// kernel has no digest.
//
// The two-variant case is the one digests exist for: two modules each hold a
// kernel named "k", as two autotune variants of one kernel do. Their records
// differ only in module id, and the digests must follow the id, not the name.
func TestModuleDigests(t *testing.T) {
	images := map[string][]byte{
		"module-0000-id22.cubin": []byte("\x7fELF variant a"),
		"module-0001-id23.cubin": []byte("\x7fELF variant b"),
		"module-0002-id25.cubin": []byte("\x7fELF one image"),
		"module-0003-id25.cubin": []byte("\x7fELF another image"),
	}
	sum := func(name string) string {
		s := sha256.Sum256(images[name])
		return hex.EncodeToString(s[:])
	}
	module := func(id uint32, file string, stored bool) string {
		return fmt.Sprintf(`{"kind":"module","module_id":%d,"module_size":16,"module_file":%q,"module_stored":%v}`, id, file, stored)
	}
	kernel := func(correlation, module uint32) string {
		return fmt.Sprintf(`{"kind":"activity","subtype":"kernel","name":"k","valid":true,"start":%d,"end":%d,"correlation":%d,"module_id":%d}`,
			100*correlation, 100*correlation+50, correlation, module)
	}
	const resolution = `"module_resolution":{"attempts":3,"resolved":2,"no_driver":0,"no_runtime":0,"runtime_error":0,"driver_error":0,"unknown_module":1,"table_full":0,"seeded":1,"seed_failed":0}`

	tests := []struct {
		name     string
		modules  []string
		kernels  []string // module records, then kernel records
		final    string
		want     map[uint32]string // correlation -> module_sha256
		wantJoin captureModuleJoin
		headline string // "" means the headline names no gap
	}{
		{
			name:    "two variants of one kernel name",
			modules: []string{module(22, "module-0000-id22.cubin", true), module(23, "module-0001-id23.cubin", true)},
			kernels: []string{kernel(1, 22), kernel(2, 23), kernel(3, 22), kernel(4, 23)},
			final:   `{"state":"collected","activity":4,` + resolution + `}`,
			want: map[uint32]string{
				1: sum("module-0000-id22.cubin"), 2: sum("module-0001-id23.cubin"),
				3: sum("module-0000-id22.cubin"), 4: sum("module-0001-id23.cubin"),
			},
			wantJoin: captureModuleJoin{Kernels: 4, WithModule: 4, WithDigest: 4,
				Resolution: &captureModuleResolution{Attempts: 3, Resolved: 2, UnknownModule: 1, Seeded: 1}},
		},
		{
			name: "every reason a kernel has no digest",
			modules: []string{
				module(22, "module-0000-id22.cubin", true),
				module(24, "", false),
				module(25, "module-0002-id25.cubin", true),
				module(25, "module-0003-id25.cubin", true),
				module(26, "module-0009-id26.cubin", true),
			},
			kernels:  []string{kernel(1, 22), kernel(2, 0), kernel(3, 24), kernel(4, 25), kernel(5, 26), kernel(6, 27)},
			final:    `{"state":"collected","activity":6}`,
			want:     map[uint32]string{1: sum("module-0000-id22.cubin")},
			wantJoin: captureModuleJoin{Kernels: 6, WithModule: 5, WithDigest: 1, Unstored: 2, Ambiguous: 1, Unreadable: 1},
			headline: "1 of 6 kernel record(s) carry the digest of the module image they ran from (5 name a module; 1 with no module, 2 whose image was not stored, 1 whose module id names two images, 1 whose image could not be read)",
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			dir := t.TempDir()
			if err := os.MkdirAll(filepath.Join(dir, "modules"), 0o755); err != nil {
				t.Fatal(err)
			}
			for name, data := range images {
				if err := os.WriteFile(filepath.Join(dir, "modules", name), data, 0o644); err != nil {
					t.Fatal(err)
				}
			}
			records := []wire.Record{
				{Kind: wire.KindBootstrap, Payload: []byte(`{"kind":"bootstrap"}`)},
				{Kind: wire.KindCapability, Payload: []byte(`{"kind":"capability"}`)},
			}
			for _, m := range tt.modules {
				records = append(records, wire.Record{Kind: wire.KindModule, Payload: []byte(m)})
			}
			for _, k := range tt.kernels {
				records = append(records, wire.Record{Kind: wire.KindActivity, Payload: []byte(k)})
			}
			records = append(records, wire.Record{Kind: wire.KindFinalized, Payload: []byte(tt.final)})
			journalPath := filepath.Join(dir, "capture.journal")
			appendRecords(t, journalPath, moduleSessionID(t), 1234, 1, records)

			_, _, metrics, activities, _, _, err := observeJournal(journalPath, moduleSession, 1234, 0)
			if err != nil {
				t.Fatal(err)
			}
			for _, a := range activities {
				if got := a.ModuleSHA256; got != tt.want[a.Correlation] {
					t.Errorf("correlation %d (module %d): module_sha256 = %q, want %q", a.Correlation, a.ModuleID, got, tt.want[a.Correlation])
				}
			}
			if metrics.moduleJoin == nil {
				t.Fatal("no module join for a capture with modules")
			}
			if got := *metrics.moduleJoin; fmt.Sprint(got.Resolution) != fmt.Sprint(tt.wantJoin.Resolution) || got.Resolution != nil && *got.Resolution != *tt.wantJoin.Resolution {
				t.Errorf("join resolution = %+v, want %+v", got.Resolution, tt.wantJoin.Resolution)
			}
			got := *metrics.moduleJoin
			got.Resolution, tt.wantJoin.Resolution = nil, nil
			if got != tt.wantJoin {
				t.Errorf("join = %+v, want %+v", got, tt.wantJoin)
			}
			for _, m := range metrics.modules {
				if m.Stored && m.SHA256 == "" && m.File != "module-0009-id26.cubin" {
					t.Errorf("stored module %d (%s) has no digest", m.ID, m.File)
				}
			}

			// The digest reaches the profile as a label on the kernel's sample.
			p := cudacapture.BuildActivityProfile(moduleSession, 1234, activities, nil)
			byModule := map[string]string{}
			for _, a := range activities {
				byModule[fmt.Sprint(a.ModuleID)] = a.ModuleSHA256
			}
			labelled := 0
			for _, s := range p.Sample {
				want := ""
				if id := s.Label["module_id"]; len(id) == 1 {
					want = byModule[id[0]]
				}
				got := ""
				if v := s.Label["module_sha256"]; len(v) == 1 {
					got = v[0]
					labelled++
				}
				if got != want {
					t.Errorf("sample of module %v: module_sha256 label %q, want %q", s.Label["module_id"], got, want)
				}
			}
			if labelled != int(tt.wantJoin.WithDigest) {
				t.Errorf("%d samples carry module_sha256, want %d", labelled, tt.wantJoin.WithDigest)
			}

			head := captureHeadline(captureResult{RunCompleteness: runComplete, ChildrenFollowed: true, ModuleJoin: metrics.moduleJoin})
			if tt.headline == "" {
				if strings.Contains(head, "carry the digest") {
					t.Errorf("headline reports a gap in a complete join:\n%s", head)
				}
			} else if !strings.Contains(head, tt.headline) {
				t.Errorf("headline does not report the join:\n%s\nwant it to contain:\n%s", head, tt.headline)
			}
		})
	}
}

// TestModuleDigestsNeedModules checks that a capture that collected no
// modules reports no join: without module capture a kernel with no digest
// says nothing about the join.
func TestModuleDigestsNeedModules(t *testing.T) {
	dir := t.TempDir()
	journalPath := filepath.Join(dir, "capture.journal")
	appendRecords(t, journalPath, moduleSessionID(t), 1234, 1, []wire.Record{
		{Kind: wire.KindBootstrap, Payload: []byte(`{"kind":"bootstrap"}`)},
		{Kind: wire.KindCapability, Payload: []byte(`{"kind":"capability"}`)},
		{Kind: wire.KindActivity, Payload: []byte(`{"kind":"activity","subtype":"kernel","name":"k","valid":true,"start":100,"end":200}`)},
		{Kind: wire.KindFinalized, Payload: []byte(`{"state":"collected","activity":1}`)},
	})
	_, _, metrics, _, _, _, err := observeJournal(journalPath, moduleSession, 1234, 0)
	if err != nil {
		t.Fatal(err)
	}
	if metrics.moduleJoin != nil {
		t.Errorf("module join = %+v for a capture with no module capture, want none", *metrics.moduleJoin)
	}
}
