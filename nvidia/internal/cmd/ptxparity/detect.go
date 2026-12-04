package main

import (
	"fmt"

	"github.com/tmc/lib/nvidia/internal/cudahazard/ptxhazard"
	"github.com/tmc/lib/nvidia/x/isa/ptx/ptxaddr"
	"github.com/tmc/lib/nvidia/x/isa/ptxsync"
)

// A Finding is one detector report at a PTX source line.
type Finding struct {
	Instance string `json:"instance"`
	Detector string `json:"detector"`
	Rule     string `json:"rule"`
	Class    string `json:"class"`
	Line     int    `json:"line"`
	Function string `json:"function"`
	Message  string `json:"message"`
}

// ptxsyncBulk is the one ptxsync reason that names a hazard. The other
// reasons say only that the certifier could not establish a schedule.
const ptxsyncBulk = "shared bulk store requires a following full-CTA barrier"

// classes maps detector/rule to the bug class it reports.
var classes = map[string]string{
	"ptxhazard/mbarrier-init":         "mbarrier-init",
	"ptxhazard/dangling-expect-tx":    "expect-tx",
	"ptxhazard/mbarrier-parity-order": "mbarrier-parity-order",
	"ptxhazard/async-proxy-fence":     "proxy-fence",
	"ptxhazard/cluster-barrier":       "cluster-barrier",
	"ptxhazard/tmem-wait":             "tmem-ld-wait",
	"ptxhazard/tcgen05-commit":        "tcgen05-commit",
	"ptxhazard/index-overflow":        "int-overflow",
	"ptxhazard/smem-race":             "smem-race",
	"ptxhazard/uniform-rmw":           "global-rmw-race",
	"ptxhazard/cross-cta":             "cross-cta-race",
	"ptxhazard/ctaid-scale":           "int-overflow",
	"ptxhazard/product-bound":         "int-overflow",
	"ptxhazard/ceil-div-wrap":         "int-overflow-add",
	"ptxhazard/loop-counter-wrap":     "loop-wrap",
	"ptxhazard/div-zero":              "div-zero",
	"ptxhazard/zero-extent-index":     "oob-read",
	"ptxhazard/tma-range":             "tma-range",
	"ptxhazard/shl-wrap":              "int-overflow",
	"ptxhazard/add-wrap":              "int-overflow-add",
	"ptxaddr/trunc32":                 "int-overflow",
	"ptxaddr/align16":                 "align16",
	"ptxsync/bulk-store-barrier":      "bulk-store-order",
}

// syncStats counts what ptxsync evaluated.
type syncStats struct {
	Entries int // entries reported
	Checked int // entries whose schedule was established
}

// detect runs every static detector over src, holding each entry to its
// contract in k. Findings have no Instance.
func detect(src []byte, k *ptxhazard.ContractSet) ([]Finding, syncStats, error) {
	var out []Finding
	add := func(det, rule string, line int, fn, msg string) {
		out = append(out, Finding{
			Detector: det, Rule: rule, Class: classes[det+"/"+rule],
			Line: line, Function: fn, Message: msg,
		})
	}

	hz, err := ptxhazard.CheckPTXContract(src, k.ForEntry)
	if err != nil {
		return nil, syncStats{}, fmt.Errorf("ptxhazard: %w", err)
	}
	for _, f := range hz {
		add("ptxhazard", f.Rule, f.Line, f.Function, f.Message)
	}

	addr, err := ptxaddr.Check(src)
	if err != nil {
		return nil, syncStats{}, fmt.Errorf("ptxaddr: %w", err)
	}
	for _, f := range addr {
		rule := "trunc32"
		if f.Reason == "16-byte alignment is unproved" {
			rule = "align16"
		}
		add("ptxaddr", rule, f.Line, f.Entry, f.Reason)
	}

	reports, err := ptxsync.Check(src)
	if err != nil {
		return nil, syncStats{}, fmt.Errorf("ptxsync: %w", err)
	}
	var st syncStats
	for _, r := range reports {
		st.Entries++
		if r.Status == ptxsync.Checked {
			st.Checked++
		}
		for _, f := range r.Findings {
			if f.Reason == ptxsyncBulk {
				add("ptxsync", "bulk-store-barrier", f.Line, r.Entry, f.Reason)
			}
		}
	}
	return out, st, nil
}
