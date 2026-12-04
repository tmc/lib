package main

import (
	"bufio"
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"io"
	"io/fs"
	"maps"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strings"

	"github.com/tmc/lib/nvidia/internal/cudahazard/ptxhazard"
	"github.com/tmc/lib/nvidia/x/isa/ptx/ptxast"
)

// A bug is one labelled bug of an instance.
type bug struct {
	Instance string
	ID       string
	Class    string
	Locators []string // re:... or unlocated:...

	// Results.
	Status string       // yes, no, unlocated, no-ptx, no-scope
	Sites  map[int]bool // lines of located sites
	Region int
	Hits   []Finding // findings of the bug's class in the region
	Off    int       // findings of the bug's class in scope but outside the region
	Note   string
}

// An instance is one corpus kernel instance.
type instance struct {
	Name     string
	Path     string // kernel.ptx, or "" if absent
	Entry    string
	Hash     string
	Labelled bool
	Bugs     []*bug
	All      []Finding // every finding in the file
	Scoped   []Finding // findings in the entry's scope
	NoScope  bool      // the entry was not found in the file
}

// A file is one distinct kernel.ptx, shared by the instances that name it.
type file struct {
	Findings []Finding
	Sync     syncStats
	Module   *ptxast.Module
	Text     []string
}

// run measures the corpus and writes JSON lines to jw and the summary to
// sw. The range checks hold each entry to its contract in k, if any.
func run(corpus, labels, entries string, k *ptxhazard.ContractSet, jw, sw io.Writer) error {
	ent, err := readTSV(entries, 2)
	if err != nil {
		return err
	}
	lab, err := readTSV(labels, 4)
	if err != nil {
		return err
	}
	insts, err := discover(corpus)
	if err != nil {
		return err
	}
	byName := make(map[string]*instance)
	for _, in := range insts {
		byName[in.Name] = in
	}
	for _, row := range ent {
		if in := byName[row[0]]; in != nil {
			in.Entry = row[1]
		}
	}
	var bugs []*bug
	bugByKey := make(map[string]*bug)
	for _, row := range lab {
		name, id := row[0], row[1]
		in := byName[name]
		if in == nil {
			in = &instance{Name: name}
			byName[name] = in
			insts = append(insts, in)
		}
		in.Labelled = true
		key := name + "\x00" + id
		b := bugByKey[key]
		if b == nil {
			b = &bug{Instance: name, ID: id, Class: row[2]}
			bugByKey[key] = b
			bugs = append(bugs, b)
			in.Bugs = append(in.Bugs, b)
		} else if b.Class != row[2] {
			return fmt.Errorf("%s: bug %s has classes %s and %s", labels, id, b.Class, row[2])
		}
		b.Locators = append(b.Locators, row[3])
	}
	slices.SortFunc(insts, func(a, b *instance) int { return strings.Compare(a.Name, b.Name) })

	files := make(map[string]*file)
	enc := json.NewEncoder(jw)
	for _, in := range insts {
		if in.Path == "" {
			for _, b := range in.Bugs {
				b.Status = "no-ptx"
			}
			continue
		}
		src, err := os.ReadFile(in.Path)
		if err != nil {
			return err
		}
		in.Hash = fmt.Sprintf("%x", sha256.Sum256(src))[:12]
		f := files[in.Hash]
		if f == nil {
			f, err = load(src, k)
			if err != nil {
				return fmt.Errorf("%s: %w", in.Path, err)
			}
			files[in.Hash] = f
		}
		in.All = f.Findings
		sc := scope(f.Module, in.Entry)
		if sc == nil {
			in.NoScope = true
		}
		for _, x := range f.Findings {
			if sc[x.Function] {
				x.Instance = in.Name
				in.Scoped = append(in.Scoped, x)
				if err := enc.Encode(x); err != nil {
					return err
				}
			}
		}
		for _, b := range in.Bugs {
			if err := score(b, f, sc, in.Scoped); err != nil {
				return fmt.Errorf("%s: %w", labels, err)
			}
		}
	}
	if k != nil {
		fmt.Fprintf(sw, "\nEntries held to a harvested contract: %d.\n", k.Used())
	}
	return summarize(sw, insts, bugs, files)
}

// load parses src and runs the detectors over it.
func load(src []byte, k *ptxhazard.ContractSet) (*file, error) {
	m, err := ptxast.Parse(src)
	if err != nil {
		return nil, err
	}
	findings, st, err := detect(src, k)
	if err != nil {
		return nil, err
	}
	return &file{
		Findings: findings,
		Sync:     st,
		Module:   m,
		Text:     strings.Split(string(src), "\n"),
	}, nil
}

// score decides whether b was detected by the scoped findings.
func score(b *bug, f *file, sc map[string]bool, scoped []Finding) error {
	if sc == nil {
		b.Status = "no-scope"
		b.Note = "entry not found in kernel.ptx"
		return nil
	}
	reg := make(map[int]bool)
	b.Sites = make(map[int]bool)
	var reasons []string
	for _, loc := range b.Locators {
		kind, arg, ok := strings.Cut(loc, ":")
		switch {
		case ok && kind == "unlocated":
			reasons = append(reasons, arg)
		case ok && kind == "re":
			re, err := regexp.Compile(arg)
			if err != nil {
				return fmt.Errorf("bug %s: %w", b.ID, err)
			}
			sites, lines := region(f.Module, f.Text, sc, re)
			maps.Copy(b.Sites, sites)
			for l := range lines {
				reg[l] = true
			}
		default:
			return fmt.Errorf("bug %s: bad locator %q", b.ID, loc)
		}
	}
	b.Region = len(reg)
	if len(b.Sites) == 0 {
		b.Status = "unlocated"
		if len(reasons) == 0 {
			reasons = append(reasons, "locator matched 0 sites")
		}
		b.Note = strings.Join(reasons, "; ")
		return nil
	}
	seen := make(map[string]bool)
	for _, x := range scoped {
		k := fmt.Sprintf("%s/%s@%d", x.Detector, x.Rule, x.Line)
		if x.Class != b.Class || seen[k] {
			continue
		}
		seen[k] = true
		if reg[x.Line] {
			b.Hits = append(b.Hits, x)
		} else {
			b.Off++
		}
	}
	b.Status = "no"
	if len(b.Hits) > 0 {
		b.Status = "yes"
	}
	return nil
}

// discover returns the instances under corpus: every directory three
// levels down that holds a kernel.ptx.
func discover(corpus string) ([]*instance, error) {
	var out []*instance
	err := filepath.WalkDir(corpus, func(path string, d fs.DirEntry, err error) error {
		if err != nil {
			return err
		}
		rel, _ := filepath.Rel(corpus, path)
		depth := strings.Count(rel, string(filepath.Separator))
		if d.IsDir() {
			if depth > 2 || strings.HasPrefix(d.Name(), ".") && path != corpus {
				return filepath.SkipDir
			}
			return nil
		}
		if depth == 3 && d.Name() == "kernel.ptx" {
			out = append(out, &instance{Name: filepath.ToSlash(filepath.Dir(rel)), Path: path})
		}
		return nil
	})
	return out, err
}

// readTSV reads tab-separated rows with at least n fields, skipping blank
// lines and lines starting with #.
func readTSV(path string, n int) ([][]string, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	var rows [][]string
	s := bufio.NewScanner(f)
	s.Buffer(nil, 1<<20)
	for ln := 1; s.Scan(); ln++ {
		t := s.Text()
		if strings.TrimSpace(t) == "" || strings.HasPrefix(t, "#") {
			continue
		}
		row := strings.SplitN(t, "\t", n)
		if len(row) < n {
			return nil, fmt.Errorf("%s:%d: want %d tab-separated fields", path, ln, n)
		}
		rows = append(rows, row)
	}
	return rows, s.Err()
}
