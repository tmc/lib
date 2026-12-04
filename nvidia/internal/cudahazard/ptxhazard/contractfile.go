package ptxhazard

import (
	"encoding/json"
	"fmt"
	"os"
	"strings"
)

// A contractFile holds launch bounds harvested from one upstream
// project's host code at a pinned commit. Fields other than these, such
// as each bound's provenance, are for people and are ignored here.
type contractFile struct {
	Repo   string         `json:"repo"`
	Commit string         `json:"commit"`
	Rules  []contractRule `json:"rules"`
}

// A contractRule bounds the inputs of every entry whose mangled name
// contains each space-separated word of Match, such as a length-prefixed
// kernel name and parameter type: "16flash_fwd_kernel 16Flash_fwd_paramsE".
type contractRule struct {
	Match string `json:"match"`
	// Params bounds parameters by contract symbol, such as "p0@180"
	// for the 32-bit field at byte 180 of parameter 0.
	Params map[string][2]int64 `json:"params"`
	// Grid bounds %nctaid and Block bounds %ntid, by dimension: "x",
	// "y" or "z". They narrow the default launch limits.
	Grid  map[string][2]int64 `json:"grid"`
	Block map[string][2]int64 `json:"block"`
	// Products bounds products of symbols.
	Products []struct {
		Terms []string `json:"terms"`
		Max   int64    `json:"max"`
	} `json:"products"`
}

// A ContractSet maps kernel entries to the contracts their host code
// establishes, as read from contract files by ReadContractFiles.
//
// A contract file is JSON:
//
//	{"repo": "...", "commit": "...", "rules": [
//	  {"match": "16flash_fwd_kernel 16Flash_fwd_paramsE",
//	   "params": {"p0@180": [1, 65536]},
//	   "grid": {"y": [1, 1024]}, "block": {"x": [128, 128]},
//	   "products": [{"terms": ["p0@176", "p0@180"], "max": 2147483647}]}]}
//
// A rule applies to every entry whose mangled name contains each
// space-separated word of its match. Other fields, such as provenance
// notes, are ignored.
type ContractSet struct {
	rules []contractRule
	used  map[string]bool // entries given a contract
}

// ReadContractFiles reads contract files. It returns nil for no files.
func ReadContractFiles(paths []string) (*ContractSet, error) {
	if len(paths) == 0 {
		return nil, nil
	}
	k := &ContractSet{used: make(map[string]bool)}
	for _, p := range paths {
		data, err := os.ReadFile(p)
		if err != nil {
			return nil, err
		}
		var f contractFile
		if err := json.Unmarshal(data, &f); err != nil {
			return nil, fmt.Errorf("%s: %w", p, err)
		}
		for _, r := range f.Rules {
			if strings.TrimSpace(r.Match) == "" {
				return nil, fmt.Errorf("%s: rule with empty match", p)
			}
			for sym, iv := range r.Params {
				if iv[0] > iv[1] {
					return nil, fmt.Errorf("%s: %s: empty interval %v", p, sym, iv)
				}
			}
		}
		k.rules = append(k.rules, f.Rules...)
	}
	return k, nil
}

// ForEntry returns the contract for entry, or nil for the default
// contract. An entry that two rules match gets the default contract, as
// no single host caller is known for it. A nil set gives nil.
func (k *ContractSet) ForEntry(entry string) *Contract {
	if k == nil {
		return nil
	}
	var r *contractRule
	for i := range k.rules {
		if matches(entry, k.rules[i].Match) {
			if r != nil {
				return nil
			}
			r = &k.rules[i]
		}
	}
	if r == nil {
		return nil
	}
	c := DefaultContract()
	c.Params = make(map[string]Interval)
	for sym, iv := range r.Params {
		c.Params[sym] = Interval{Lo: iv[0], Hi: iv[1]}
	}
	narrow(&c.Grid, r.Grid)
	narrow(&c.Block, r.Block)
	for _, p := range r.Products {
		c.Products = append(c.Products, Product{Terms: p.Terms, Max: p.Max})
	}
	k.used[entry] = true
	return c
}

// narrow intersects dims with the intervals in by, by dimension name.
func narrow(dims *[3]Interval, by map[string][2]int64) {
	for d, iv := range by {
		i := strings.Index("xyz", d)
		if len(d) != 1 || i < 0 {
			continue
		}
		dims[i] = Interval{Lo: max(iv[0], dims[i].Lo), Hi: min(iv[1], dims[i].Hi)}
	}
}

// Used returns the number of entries ForEntry has given a contract.
func (k *ContractSet) Used() int {
	if k == nil {
		return 0
	}
	return len(k.used)
}

// matches reports whether entry contains every word of match.
func matches(entry, match string) bool {
	for _, w := range strings.Fields(match) {
		if !strings.Contains(entry, w) {
			return false
		}
	}
	return true
}
