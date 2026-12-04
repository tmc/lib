package main

import (
	"encoding/json"
	"fmt"
	"os"
	"strings"

	"github.com/tmc/lib/nvidia/internal/cudahazard/ptxhazard"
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
	// Params bounds parameters by ptxhazard contract symbol, such as
	// "p0@180" for the 32-bit field at byte 180 of parameter 0.
	Params map[string][2]int64 `json:"params"`
	// Grid bounds %nctaid by dimension: "x", "y" or "z".
	Grid map[string][2]int64 `json:"grid"`
	// Products bounds products of symbols.
	Products []struct {
		Terms []string `json:"terms"`
		Max   int64    `json:"max"`
	} `json:"products"`
}

// contracts maps kernel entries to the contracts their host code
// establishes.
type contracts struct {
	rules []contractRule
	used  map[string]bool // entries given a contract
}

// readContracts reads contract files. It returns nil for no files.
func readContracts(paths []string) (*contracts, error) {
	if len(paths) == 0 {
		return nil, nil
	}
	k := &contracts{used: make(map[string]bool)}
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

// forEntry returns the contract for entry, or nil for the default
// contract. An entry that two rules match gets the default contract, as
// no single host caller is known for it.
func (k *contracts) forEntry(entry string) *ptxhazard.Contract {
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
	c := ptxhazard.DefaultContract()
	c.Params = make(map[string]ptxhazard.Interval)
	for sym, iv := range r.Params {
		c.Params[sym] = ptxhazard.Interval{Lo: iv[0], Hi: iv[1]}
	}
	for d, iv := range r.Grid {
		i := strings.Index("xyz", d)
		if len(d) != 1 || i < 0 {
			continue
		}
		c.Grid[i] = ptxhazard.Interval{Lo: max(iv[0], c.Grid[i].Lo), Hi: min(iv[1], c.Grid[i].Hi)}
	}
	for _, p := range r.Products {
		c.Products = append(c.Products, ptxhazard.Product{Terms: p.Terms, Max: p.Max})
	}
	k.used[entry] = true
	return c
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
