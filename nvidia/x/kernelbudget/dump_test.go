package kernelbudget

import (
	"encoding/json"
	"flag"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"testing"
)

var (
	dumpDir   = flag.String("dump-dir", "", "write the source of each unit -dump-units matches to `dir`, for x/cmd/stagetext")
	dumpUnits = flag.String("dump-units", "", "with -dump-dir, the units to write, as a `regexp` of their names")
)

// TestDumpUnitSources writes, with -dump-dir, the source of each unit
// whose name -dump-units matches: <unit>.cu, and <unit>.json with its
// flags by target and the digest the census records for the source,
// with / in the unit's name written as _. x/cmd/stagetext reads them.
func TestDumpUnitSources(t *testing.T) {
	if *dumpDir == "" {
		t.Skip("NOT COMPUTED: no unit sources dumped; pass -dump-dir=DIR to write them")
	}
	re, err := regexp.Compile(*dumpUnits)
	if err != nil {
		t.Fatal(err)
	}
	n := 0
	for _, u := range units() {
		if !re.MatchString(u.name) {
			continue
		}
		if u.nvrtc != nil {
			t.Errorf("%s: an NVRTC unit, which x/cmd/stagetext does not compile", u.name)
			continue
		}
		src, err := u.source()
		if err != nil {
			t.Fatalf("%s: %v", u.name, err)
		}
		digest, err := u.digest(src)
		if err != nil {
			t.Fatalf("%s: %v", u.name, err)
		}
		meta := struct {
			Flags  map[string][]string `json:"flags"`
			Digest string              `json:"digest"`
		}{make(map[string][]string), digest}
		for _, arch := range u.archs {
			if meta.Flags[arch], err = u.flagsOn(arch, src); err != nil {
				t.Fatalf("%s: %v", u.name, err)
			}
		}
		data, err := json.MarshalIndent(meta, "", "\t")
		if err != nil {
			t.Fatal(err)
		}
		base := filepath.Join(*dumpDir, strings.ReplaceAll(u.name, "/", "_"))
		if err := os.WriteFile(base+".cu", []byte(src), 0o644); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(base+".json", append(data, '\n'), 0o644); err != nil {
			t.Fatal(err)
		}
		n++
	}
	if n == 0 {
		t.Fatalf("no unit matches %q", *dumpUnits)
	}
}
