package main

import (
	"fmt"
	"io"
	"maps"
	"slices"
	"strings"
)

// summarize writes the Markdown summary.
func summarize(w io.Writer, insts []*instance, bugs []*bug, files map[string]*file) error {
	p := func(format string, args ...any) { fmt.Fprintf(w, format, args...) }

	var labelled, negatives, scanned, noPTX, noScope int
	for _, in := range insts {
		switch {
		case in.Path == "":
			noPTX++
		case in.Labelled:
			scanned++
		default:
			negatives++
		}
		if in.Labelled {
			labelled++
		}
		if in.NoScope {
			noScope++
		}
	}
	p("## Population\n\n")
	p("- instances with kernel.ptx: %d (%d distinct files)\n", scanned+negatives, len(files))
	p("- labelled instances: %d (%d with kernel.ptx, %d without)\n", labelled, scanned, noPTX)
	p("- negative instances: %d\n", negatives)
	p("- labelled bugs: %d\n", len(bugs))
	p("- instances whose entry is not in their kernel.ptx: %d\n\n", noScope)

	// Unscoped totals, one count per instance, for comparison with a plain
	// scan of every kernel.ptx.
	p("## Unscoped totals (every finding in each instance's file)\n\n")
	p("| detector/rule | findings |\n|---|---:|\n")
	unscoped := make(map[string]int)
	for _, in := range insts {
		for _, x := range in.All {
			unscoped[x.Detector+"/"+x.Rule]++
		}
	}
	for _, k := range slices.Sorted(maps.Keys(unscoped)) {
		p("| %s | %d |\n", k, unscoped[k])
	}
	p("\n")

	// Per rule, scoped.
	type tally struct{ lab, labInst, neg, negInst, onTarget int }
	rules := make(map[string]*tally)
	for k := range classes {
		rules[k] = &tally{}
	}
	hit := make(map[string]bool) // instance\x00line\x00rule of on-target findings
	for _, b := range bugs {
		for _, x := range b.Hits {
			hit[key(x)] = true
		}
	}
	for _, in := range insts {
		seen := make(map[string]bool)
		for _, x := range in.Scoped {
			k := x.Detector + "/" + x.Rule
			t := rules[k]
			if t == nil {
				t = &tally{}
				rules[k] = t
			}
			if in.Labelled {
				t.lab++
				if hit[key(x)] {
					t.onTarget++
				}
			} else {
				t.neg++
			}
			if !seen[k] {
				seen[k] = true
				if in.Labelled {
					t.labInst++
				} else {
					t.negInst++
				}
			}
		}
	}
	p("## Per rule (findings in each instance's entry scope)\n\n")
	p("| detector/rule | class | disproof findings | disproof instances | on a labelled site | negative findings | negative instances |\n")
	p("|---|---|---:|---:|---:|---:|---:|\n")
	for _, k := range slices.Sorted(maps.Keys(rules)) {
		t := rules[k]
		p("| %s | %s | %d | %d | %d | %d | %d |\n", k, classes[k], t.lab, t.labInst, t.onTarget, t.neg, t.negInst)
	}
	p("\n")

	p("## Bugs\n\n")
	p("Sites: instructions the locator matched. Region: lines on the sites' forward data flow. ")
	p("Off: distinct findings of the bug's class in the instance's scope but outside the region.\n\n")
	p("| instance | bug | class | status | sites | region | off | hits / note |\n|---|---|---|---|---:|---:|---:|---|\n")
	count := make(map[string]int)
	for _, b := range bugs {
		count[b.Status]++
		p("| %s | %s | %s | %s | %d | %d | %d | %s |\n", b.Instance, b.ID, b.Class, b.Status, len(b.Sites), b.Region, b.Off, detail(b))
	}
	p("\n")

	p("## Labelled instances\n\n")
	p("| instance | bugs | detected | finding |\n|---|---|---|---|\n")
	icount := make(map[string]int)
	for _, in := range insts {
		if !in.Labelled {
			continue
		}
		st := instStatus(in)
		icount[st]++
		var ids, finds []string
		for _, b := range in.Bugs {
			ids = append(ids, b.ID+" ("+b.Status+")")
			for _, x := range b.Hits {
				finds = append(finds, fmt.Sprintf("%s/%s@%d", x.Detector, x.Rule, x.Line))
			}
		}
		p("| %s | %s | %s | %s |\n", in.Name, strings.Join(ids, ", "), st, strings.Join(finds, ", "))
	}
	p("\n")

	p("## Recall\n\n")
	p("- bugs: %s\n", recall(count, len(bugs)))
	p("- instances: %s\n\n", recall(icount, labelled))

	// A rule detects a bug at the site if one of its findings is on a
	// located site, and downstream only if all of them are on the flow.
	at, down := make(map[string]int), make(map[string]int)
	for _, b := range bugs {
		site := make(map[string]bool)
		for _, x := range b.Hits {
			k := x.Detector + "/" + x.Rule
			site[k] = site[k] || b.Sites[x.Line]
		}
		for k, s := range site {
			if s {
				at[k]++
			} else {
				down[k]++
			}
		}
	}
	p("## Bugs detected by each rule\n\n| detector/rule | at a site | downstream only |\n|---|---:|---:|\n")
	ruleSet := make(map[string]bool)
	for k := range at {
		ruleSet[k] = true
	}
	for k := range down {
		ruleSet[k] = true
	}
	for _, k := range slices.Sorted(maps.Keys(ruleSet)) {
		p("| %s | %d | %d |\n", k, at[k], down[k])
	}
	p("\n")

	var syncEntries, syncChecked int
	for _, f := range files {
		syncEntries += f.Sync.Entries
		syncChecked += f.Sync.Checked
	}
	p("## ptxsync coverage\n\n")
	p("ptxsync reported on %d entries in %d distinct files and established a schedule for %d.\n", syncEntries, len(files), syncChecked)
	return nil
}

func key(x Finding) string {
	return fmt.Sprintf("%s\x00%d\x00%s/%s", x.Instance, x.Line, x.Detector, x.Rule)
}

func detail(b *bug) string {
	if len(b.Hits) == 0 {
		return b.Note
	}
	var s []string
	for _, x := range b.Hits {
		flow := ""
		if !b.Sites[x.Line] {
			flow = "(flow)"
		}
		s = append(s, fmt.Sprintf("%s/%s@%d%s", x.Detector, x.Rule, x.Line, flow))
	}
	return strings.Join(s, ", ")
}

// instStatus is yes if any bug was detected, no if any bug was located and
// none detected, and otherwise the status shared by its bugs.
func instStatus(in *instance) string {
	st := make(map[string]bool)
	for _, b := range in.Bugs {
		st[b.Status] = true
	}
	for _, s := range []string{"yes", "no", "unlocated", "no-scope", "no-ptx"} {
		if st[s] {
			return s
		}
	}
	return "unlabelled"
}

func recall(c map[string]int, total int) string {
	located := c["yes"] + c["no"]
	r := func(n, d int) string {
		if d == 0 {
			return "n/a"
		}
		return fmt.Sprintf("%.1f%%", 100*float64(n)/float64(d))
	}
	return fmt.Sprintf("%d yes, %d no, %d unlocated, %d no-scope, %d no-ptx; yes/(yes+no) = %d/%d = %s; yes/all = %d/%d = %s",
		c["yes"], c["no"], c["unlocated"], c["no-scope"], c["no-ptx"],
		c["yes"], located, r(c["yes"], located), c["yes"], total, r(c["yes"], total))
}
