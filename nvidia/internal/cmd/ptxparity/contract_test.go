package main

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/tmc/lib/nvidia/internal/cudahazard/ptxhazard"
)

func TestContracts(t *testing.T) {
	dir := t.TempDir()
	file := filepath.Join(dir, "k.json")
	const src = `{"repo": "r", "commit": "c", "rules": [
 {"match": "6Fwd_paramsE", "params": {"p0@8": [1, 256]}, "grid": {"y": [1, 1024], "w": [1, 2]},
  "products": [{"terms": ["p0@8", "p0@12"], "max": 1000}], "provenance": {"p0@8": "ignored"}},
 {"match": "Bwd", "params": {}},
 {"match": "Both", "params": {}},
 {"match": "BothAgain", "params": {}},
 {"match": "4Kern 6Fwd_paramsE", "params": {"p0@8": [1, 16]}}
]}`
	if err := os.WriteFile(file, []byte(src), 0o666); err != nil {
		t.Fatal(err)
	}
	k, err := readContracts([]string{file})
	if err != nil {
		t.Fatal(err)
	}
	def := ptxhazard.DefaultContract()
	for _, tt := range []struct {
		entry   string
		want    bool // a contract applies
		p8      ptxhazard.Interval
		gridY   ptxhazard.Interval
		product int
	}{
		{entry: "_Z4KernI6Bwd_paramsE", want: true, gridY: def.Grid[1]}, // only the Bwd rule: 4Kern lacks 6Fwd_paramsE
		{entry: "_Z4KernI6Fwd_paramsE"},                                 // two rules match
		{entry: "_Z3fooI6Fwd_paramsE", want: true, p8: ptxhazard.Interval{Lo: 1, Hi: 256}, gridY: ptxhazard.Interval{Lo: 1, Hi: 1024}, product: 1},
		{entry: "_Z3barBwd", want: true, gridY: def.Grid[1]},
		{entry: "_Z3bazBothAgain"}, // two rules match: no single host caller
		{entry: "_Z3qux"},
	} {
		t.Run(tt.entry, func(t *testing.T) {
			c := k.forEntry(tt.entry)
			if (c != nil) != tt.want {
				t.Fatalf("forEntry(%q) = %+v, want contract %v", tt.entry, c, tt.want)
			}
			if c == nil {
				return
			}
			if c.Params["p0@8"] != tt.p8 || c.Grid[1] != tt.gridY || len(c.Products) != tt.product {
				t.Errorf("forEntry(%q) = %+v", tt.entry, c)
			}
			if c.Grid[0] != def.Grid[0] || c.Grid[2] != def.Grid[2] || *c.Default != *def.Default {
				t.Errorf("forEntry(%q) changed bounds it does not name: %+v", tt.entry, c)
			}
		})
	}
	if len(k.used) != 3 {
		t.Errorf("used = %v, want the 3 matched entries", k.used)
	}

	var nilK *contracts
	if c := nilK.forEntry("x"); c != nil {
		t.Errorf("nil contracts gave %+v", c)
	}
	bad := filepath.Join(dir, "bad.json")
	if err := os.WriteFile(bad, []byte(`{"rules": [{"match": "x", "params": {"p1": [5, 1]}}]}`), 0o666); err != nil {
		t.Fatal(err)
	}
	if _, err := readContracts([]string{bad}); err == nil {
		t.Error("readContracts accepted an empty interval")
	}
}
