package ptxhazard

import (
	"os"
	"path/filepath"
	"testing"
)

func TestContractFiles(t *testing.T) {
	dir := t.TempDir()
	file := filepath.Join(dir, "k.json")
	const src = `{"repo": "r", "commit": "c", "rules": [
 {"match": "6Fwd_paramsE", "params": {"p0@8": [1, 256]}, "grid": {"y": [1, 1024], "w": [1, 2]}, "block": {"x": [128, 128]},
  "products": [{"terms": ["p0@8", "p0@12"], "max": 1000}], "provenance": {"p0@8": "ignored"}},
 {"match": "Bwd", "params": {}},
 {"match": "Both", "params": {}},
 {"match": "BothAgain", "params": {}},
 {"match": "4Kern 6Fwd_paramsE", "params": {"p0@8": [1, 16]}}
]}`
	if err := os.WriteFile(file, []byte(src), 0o666); err != nil {
		t.Fatal(err)
	}
	k, err := ReadContractFiles([]string{file})
	if err != nil {
		t.Fatal(err)
	}
	def := DefaultContract()
	for _, tt := range []struct {
		entry   string
		want    bool // a contract applies
		p8      Interval
		gridY   Interval
		product int
	}{
		{entry: "_Z4KernI6Bwd_paramsE", want: true, gridY: def.Grid[1]}, // only the Bwd rule: 4Kern lacks 6Fwd_paramsE
		{entry: "_Z4KernI6Fwd_paramsE"},                                 // two rules match
		{entry: "_Z3fooI6Fwd_paramsE", want: true, p8: Interval{Lo: 1, Hi: 256}, gridY: Interval{Lo: 1, Hi: 1024}, product: 1},
		{entry: "_Z3barBwd", want: true, gridY: def.Grid[1]},
		{entry: "_Z3bazBothAgain"}, // two rules match: no single host caller
		{entry: "_Z3qux"},
	} {
		t.Run(tt.entry, func(t *testing.T) {
			c := k.ForEntry(tt.entry)
			if (c != nil) != tt.want {
				t.Fatalf("forEntry(%q) = %+v, want contract %v", tt.entry, c, tt.want)
			}
			if c == nil {
				return
			}
			if c.Params["p0@8"] != tt.p8 || c.Grid[1] != tt.gridY || len(c.Products) != tt.product {
				t.Errorf("forEntry(%q) = %+v", tt.entry, c)
			}
			blockX := def.Block[0]
			if tt.product == 1 {
				blockX = Interval{Lo: 128, Hi: 128}
			}
			if c.Block[0] != blockX {
				t.Errorf("forEntry(%q) block x = %v, want %v", tt.entry, c.Block[0], blockX)
			}
			if c.Grid[0] != def.Grid[0] || c.Grid[2] != def.Grid[2] || *c.Default != *def.Default {
				t.Errorf("forEntry(%q) changed bounds it does not name: %+v", tt.entry, c)
			}
		})
	}
	if len(k.used) != 3 {
		t.Errorf("used = %v, want the 3 matched entries", k.used)
	}

	var nilK *ContractSet
	if c := nilK.ForEntry("x"); c != nil {
		t.Errorf("nil contracts gave %+v", c)
	}
	bad := filepath.Join(dir, "bad.json")
	if err := os.WriteFile(bad, []byte(`{"rules": [{"match": "x", "params": {"p1": [5, 1]}}]}`), 0o666); err != nil {
		t.Fatal(err)
	}
	if _, err := ReadContractFiles([]string{bad}); err == nil {
		t.Error("readContracts accepted an empty interval")
	}
}
