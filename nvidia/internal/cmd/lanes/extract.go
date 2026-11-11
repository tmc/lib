package main

import (
	"bufio"
	"cmp"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strconv"
	"strings"
)

var (
	indexRow    = regexp.MustCompile("^\\| `(\\d+)` \\| \\[([^]]+)\\]\\([^)]+\\) \\| ([^|]+) \\|")
	laneRange   = regexp.MustCompile("`(\\d+)`(?:-`(\\d+)`)?")
	betLine     = regexp.MustCompile(`^\s+- ([IVX]+)\. `)
	validation  = regexp.MustCompile("Validation lane `(\\d+)`")
	statusDate  = regexp.MustCompile(`\d{4}-\d{2}-\d{2}`)
	statusTheme = regexp.MustCompile(`\(theme ([A-Z])\)`)
	boldLanes   = regexp.MustCompile(`\*\*[Ll]anes? ([^*]+)\*\*`)
	number      = regexp.MustCompile(`\b\d+\b`)

	gateWords = regexp.MustCompile(`(?i)decision gate|does not start unless|not handed to the user unless|must have run`)
	// A consumer named in the provider's prompt records the edge from the
	// wrong end; the consumer's own prompt lists it.
	consumerWords = regexp.MustCompile(`(?i)^consumed by|^feeds |^\*\*lanes? [0-9, and]+\*\* uses this`)
	softWords     = regexp.MustCompile(`(?i)if both are adopted|should land first|coordinate|if it has run|define them once|has not landed, bind|read their reports|verdict decides`)
)

// extract builds a graph from the prompts in dir.
func extract(dir string) (*Graph, error) {
	common, err := os.ReadFile(filepath.Join(dir, "00-common.md"))
	if err != nil {
		return nil, err
	}
	g := &Graph{}
	byID := make(map[string]*Lane)
	files := make(map[string]string)
	for line := range strings.Lines(string(common)) {
		m := indexRow.FindStringSubmatch(line)
		if m == nil || m[1] == "00" {
			continue
		}
		l := &Lane{ID: m[1], Title: strings.ReplaceAll(strings.TrimSpace(m[3]), "`", ""), Tier: "supporting", Status: "unknown"}
		g.Lanes = append(g.Lanes, l)
		byID[l.ID] = l
		files[l.ID] = m[2]
	}
	if len(g.Lanes) == 0 {
		return nil, fmt.Errorf("00-common.md: no lane index rows")
	}
	setTiers(section(string(common), "### Tiers"), byID)
	for _, l := range g.Lanes {
		data, err := os.ReadFile(filepath.Join(dir, files[l.ID]))
		if err != nil {
			return nil, err
		}
		readPrompt(l, string(data), byID)
	}
	slices.SortFunc(g.Lanes, func(a, b *Lane) int {
		x, _ := strconv.Atoi(a.ID)
		y, _ := strconv.Atoi(b.ID)
		return cmp.Compare(x, y)
	})
	return g, nil
}

// section returns the lines after the first line that starts with
// heading, up to the next heading of the same or a higher level or a
// horizontal rule.
func section(text, heading string) string {
	level := strings.Index(heading, " ")
	var b strings.Builder
	in := false
	for line := range strings.Lines(text) {
		if !in {
			in = strings.HasPrefix(line, heading)
			continue
		}
		if n := strings.Index(line, " "); n > 0 && n <= level && strings.Trim(line[:n], "#") == "" || strings.HasPrefix(line, "---") {
			break
		}
		b.WriteString(line)
	}
	return b.String()
}

// setTiers reads the tier bullets of 00-common.md's Tiers section.
func setTiers(text string, byID map[string]*Lane) {
	set := func(line, tier, bet string) {
		for _, m := range laneRange.FindAllStringSubmatch(line, -1) {
			lo, _ := strconv.Atoi(m[1])
			hi := lo
			if m[2] != "" {
				hi, _ = strconv.Atoi(m[2])
			}
			for n := lo; n <= hi; n++ {
				if l := byID[fmt.Sprintf("%02d", n)]; l != nil {
					l.Tier, l.Bet = tier, bet
				}
			}
		}
	}
	for line := range strings.Lines(text) {
		switch {
		case strings.HasPrefix(line, "- **Table stakes**"):
			set(line, "table-stakes", "")
		case strings.HasPrefix(line, "- **Big bets**"):
			set(line, "big-bet", "")
		case betLine.MatchString(line):
			set(line, "bigger-bet", betLine.FindStringSubmatch(line)[1])
		case validation.MatchString(line):
			if l := byID[validation.FindStringSubmatch(line)[1]]; l != nil {
				l.Tier = "validation"
			}
		}
	}
}

// readPrompt sets l's status and dependencies from its prompt.
func readPrompt(l *Lane, text string, byID map[string]*Lane) {
	for line := range strings.Lines(text) {
		s, ok := strings.CutPrefix(line, "Status:")
		if !ok {
			continue
		}
		switch {
		case strings.Contains(s, "not started"):
			l.Status = "not-started"
		case strings.Contains(s, "in progress"):
			l.Status = "in-progress"
		}
		l.StatusDate = statusDate.FindString(s)
		if strings.Contains(s, "big bet") && l.Tier == "supporting" {
			l.Tier = "big-bet"
		}
		if m := statusTheme.FindStringSubmatch(s); m != nil && l.Bet == "" {
			l.Bet = m[1]
		}
		break
	}
	for _, item := range bullets(section(text, "## Dependencies")) {
		if consumerWords.MatchString(item) {
			continue
		}
		kind := "needs"
		switch {
		case gateWords.MatchString(item):
			kind = "gate"
		case softWords.MatchString(item):
			kind = "soft"
		}
		for _, m := range boldLanes.FindAllStringSubmatch(item, -1) {
			for _, n := range number.FindAllString(m[1], -1) {
				id := n
				if len(id) == 1 {
					id = "0" + id
				}
				if id == l.ID {
					continue
				}
				addDep(l, Dep{Lane: id, Kind: kind, Why: item})
			}
		}
	}
}

// addDep adds d to l, or, if l already depends on d.Lane, keeps the
// stronger of the two kinds.
func addDep(l *Lane, d Dep) {
	rank := map[string]int{"soft": 0, "needs": 1, "gate": 2}
	for i, e := range l.Deps {
		if e.Lane == d.Lane {
			if rank[d.Kind] > rank[e.Kind] {
				l.Deps[i] = d
			}
			return
		}
	}
	l.Deps = append(l.Deps, d)
}

// bullets returns the top-level "- " items of text, each joined onto one
// line.
func bullets(text string) []string {
	var items []string
	sc := bufio.NewScanner(strings.NewReader(text))
	for sc.Scan() {
		line := sc.Text()
		switch {
		case strings.HasPrefix(line, "- "):
			items = append(items, strings.TrimPrefix(line, "- "))
		case len(items) > 0 && strings.TrimSpace(line) != "" && strings.HasPrefix(line, " "):
			items[len(items)-1] += " " + strings.TrimSpace(line)
		}
	}
	return items
}
