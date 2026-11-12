package main

import (
	"bufio"
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"

	"github.com/tmc/lib/nvidia/x/cudacompilecheck"
	"github.com/tmc/lib/nvidia/x/internal/cudatool"
)

// A spec says how to cut one kernel of one unit into stages.
type spec struct {
	Unit  string `json:"unit"`
	Arch  string `json:"arch"`
	Entry string `json:"entry"` // the function, as the census names it

	// Cuts are the stages of the kernel body in source order. A stage
	// starts at the first line at or after the previous stage's that
	// matches At, and runs to the line before the next stage's.
	Cuts []cut `json:"cuts,omitempty"`

	// Cases, if set, gives one row per case of a switch instead of
	// cuts.
	Cases *cases `json:"cases,omitempty"`
}

type cut struct {
	Stage string `json:"stage"`
	At    string `json:"at"`

	// Lines are single lines carved out of the stage into rows of
	// their own, each the first line in the stage matching At.
	Lines []cut `json:"lines,omitempty"`

	// First and Blocks are the stage's block range, if it owns one.
	First  int `json:"first,omitempty"`
	Blocks int `json:"blocks,omitempty"`
}

type cases struct {
	// Match matches one case; its first submatch names it.
	Match string `json:"match"`
	// Variant formats a case's name into its row's variant, as "m=%s".
	Variant string `json:"variant"`
	// Shared names the row of every line that holds no case.
	Shared string `json:"shared"`
}

// A row is one kernelbudget stage row.
type row struct {
	Unit    string `json:"unit"`
	Arch    string `json:"arch"`
	Entry   string `json:"entry"`
	Variant string `json:"variant,omitempty"`
	Stage   string `json:"stage"`
	First   int    `json:"first,omitempty"`
	Blocks  int    `json:"blocks,omitempty"`
	Text    int    `json:"text"`
	Source  string `json:"source"`
}

// A unit is a kernelbudget unit's source, as TestDumpUnitSources wrote it.
type unit struct {
	name   string
	src    []byte
	Flags  map[string][]string `json:"flags"`  // by target
	Digest string              `json:"digest"` // the census's source_sha256
}

// fileName returns the base name the dump uses for unit name.
func fileName(name string) string { return strings.ReplaceAll(name, "/", "_") }

func readUnit(dir, name string) (*unit, error) {
	base := filepath.Join(dir, fileName(name))
	u := &unit{name: name}
	data, err := os.ReadFile(base + ".json")
	if err != nil {
		return nil, err
	}
	if err := json.Unmarshal(data, u); err != nil {
		return nil, fmt.Errorf("%s.json: %w", base, err)
	}
	if u.src, err = os.ReadFile(base + ".cu"); err != nil {
		return nil, err
	}
	return u, nil
}

func readSpecs(path string) ([]spec, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	dec := json.NewDecoder(bytes.NewReader(data))
	dec.DisallowUnknownFields()
	var specs []spec
	if err := dec.Decode(&specs); err != nil {
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	return specs, nil
}

// A censusRow is the part of a kernelbudget census row stagetext reads.
type censusRow struct {
	Unit   string         `json:"unit"`
	Arch   string         `json:"arch"`
	Source string         `json:"source_sha256"`
	Text   map[string]int `json:"text_bytes"`
}

// readCensus reads the census at path, keyed by unit@arch.
func readCensus(path string) (map[string]censusRow, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	m := make(map[string]censusRow)
	sc := bufio.NewScanner(f)
	sc.Buffer(nil, 64<<20)
	for sc.Scan() {
		var r censusRow
		if err := json.Unmarshal(sc.Bytes(), &r); err != nil {
			return nil, fmt.Errorf("%s: %w", path, err)
		}
		if r.Unit != "" {
			m[r.Unit+"@"+r.Arch] = r
		}
	}
	return m, sc.Err()
}

// A compiler builds a unit with line info and disassembles it.
type compiler struct {
	nvcc       string
	listingDir string
}

// listing compiles src for arch with flags and -lineinfo and returns the
// cubin's text bytes and nvdisasm -gi -c listing.
func (c *compiler) listing(ctx context.Context, name string, src []byte, arch string, flags []string) (map[string]int, []byte, error) {
	nvcc, err := cudatool.LookTool("nvcc", c.nvcc)
	if err != nil {
		return nil, nil, err
	}
	dir, err := os.MkdirTemp("", "stagetext")
	if err != nil {
		return nil, nil, err
	}
	defer os.RemoveAll(dir)
	cu, cubin := filepath.Join(dir, fileName(name)+".cu"), filepath.Join(dir, "tu.cubin")
	if err := os.WriteFile(cu, src, 0o644); err != nil {
		return nil, nil, err
	}
	args := append([]string{"-cubin", "-arch=" + arch, "-lineinfo"}, flags...)
	args = append(args, "-o", cubin, cu)
	if out, err := exec.CommandContext(ctx, nvcc, args...).CombinedOutput(); err != nil {
		return nil, nil, fmt.Errorf("nvcc: %w\n%s", err, out)
	}
	data, err := os.ReadFile(cubin)
	if err != nil {
		return nil, nil, err
	}
	text, err := cudacompilecheck.TextBytes(data)
	if err != nil {
		return nil, nil, err
	}
	nvdisasm := filepath.Join(filepath.Dir(nvcc), "nvdisasm")
	lst, err := exec.CommandContext(ctx, nvdisasm, "-gi", "-c", cubin).Output()
	if err != nil {
		return nil, nil, fmt.Errorf("nvdisasm: %w", err)
	}
	// The listing names the source by its temporary path; keep only its
	// name, so listings of one source are alike.
	lst = bytes.ReplaceAll(lst, []byte(dir+string(filepath.Separator)), nil)
	if c.listingDir != "" {
		if err := os.WriteFile(filepath.Join(c.listingDir, fileName(name)+"."+arch+".lst"), lst, 0o644); err != nil {
			return nil, nil, err
		}
	}
	return text, lst, nil
}

var (
	sectionRE = regexp.MustCompile(`^\s*\.section\s+(\S+?)[,\s]`)
	fileRE    = regexp.MustCompile(`//## File "([^"]*)", line (\d+)`)
	inlinedRE = regexp.MustCompile(`inlined at "([^"]*)", line (\d+)`)
	instRE    = regexp.MustCompile(`^\s*/\*[0-9a-f]{4,}\*/\s+\S`)
)

// A line is a source line: a file's base name and a line number.
type line struct {
	file string
	n    int
}

// attribute reads an nvdisasm -gi -c listing and returns, for each .text
// section, the bytes of its instructions by the outermost source line
// they were inlined into: 16 per instruction. An instruction before any
// line directive counts at line 0 of no file.
func attribute(r io.Reader) (map[string]map[line]int, error) {
	m := make(map[string]map[line]int)
	var sec string
	var at line
	sc := bufio.NewScanner(r)
	sc.Buffer(nil, 1<<20)
	for sc.Scan() {
		l := sc.Text()
		if s := sectionRE.FindStringSubmatch(l); s != nil {
			sec, at = s[1], line{}
			continue
		}
		if f := fileRE.FindStringSubmatch(l); f != nil {
			at = line{filepath.Base(f[1]), atoi(f[2])}
			if in := inlinedRE.FindAllStringSubmatch(l, -1); in != nil {
				last := in[len(in)-1]
				at = line{filepath.Base(last[1]), atoi(last[2])}
			}
			continue
		}
		if strings.HasPrefix(sec, ".text.") && instRE.MatchString(l) {
			name := strings.TrimPrefix(sec, ".text.")
			if m[name] == nil {
				m[name] = make(map[line]int)
			}
			m[name][at] += 16
		}
	}
	return m, sc.Err()
}

func atoi(s string) int { n, _ := strconv.Atoi(s); return n }

// lineOf returns the 1-based number of the first line at or after from
// matching re in lines, or an error.
func lineOf(lines []string, from int, re string) (int, error) {
	x, err := regexp.Compile(re)
	if err != nil {
		return 0, err
	}
	for i := from - 1; i < len(lines); i++ {
		if i >= 0 && x.MatchString(lines[i]) {
			return i + 1, nil
		}
	}
	return 0, fmt.Errorf("no line at or after %d matches %q", from, re)
}

// splitCases returns src with every line that holds more than one match
// of re split so each match starts a line of its own, and for each line
// of the result the line of src it came from.
func splitCases(src []byte, re *regexp.Regexp) ([]byte, []int) {
	var out bytes.Buffer
	var orig []int
	for i, l := range strings.SplitAfter(string(src), "\n") {
		if l == "" {
			continue
		}
		locs := re.FindAllStringIndex(l, -1)
		start := 0
		for j, loc := range locs {
			if j == 0 {
				continue
			}
			out.WriteString(l[start:loc[0]])
			out.WriteString("\n")
			orig = append(orig, i+1)
			start = loc[0]
		}
		out.WriteString(l[start:])
		orig = append(orig, i+1)
	}
	return out.Bytes(), orig
}

// stageRows compiles u and returns the stage rows s describes.
func stageRows(ctx context.Context, c *compiler, s spec, u *unit, census map[string]censusRow) ([]row, error) {
	cr, ok := census[s.Unit+"@"+s.Arch]
	if !ok {
		return nil, fmt.Errorf("no census row for %s@%s", s.Unit, s.Arch)
	}
	sum := sha256.Sum256(u.src)
	if got := hex.EncodeToString(sum[:]); got != cr.Source || u.Digest != cr.Source {
		return nil, fmt.Errorf("source sha256 %s, census %s: record the census for this source first", got, cr.Source)
	}
	flags, ok := u.Flags[s.Arch]
	if !ok {
		return nil, fmt.Errorf("dump has no flags for %s", s.Arch)
	}
	src, orig := u.src, []int(nil)
	var caseRE *regexp.Regexp
	if s.Cases != nil {
		var err error
		if caseRE, err = regexp.Compile(s.Cases.Match); err != nil {
			return nil, err
		}
		src, orig = splitCases(u.src, caseRE)
	}
	text, lst, err := c.listing(ctx, s.Unit, src, s.Arch, flags)
	if err != nil {
		return nil, err
	}
	by, err := attribute(bytes.NewReader(lst))
	if err != nil {
		return nil, err
	}
	return cutRows(s, fileName(s.Unit)+".cu", src, orig, by[s.Entry], text[s.Entry], cr)
}

// cutRows cuts bytes, the entry's bytes by line of src, into s's rows,
// and checks they add up to the section's text and the census's.
// orig maps src's lines to the dumped source's, when cases split them.
func cutRows(s spec, file string, src []byte, orig []int, bytesAt map[line]int, section int, cr censusRow) ([]row, error) {
	lines := strings.Split(strings.TrimSuffix(string(src), "\n"), "\n")
	total := 0
	for l, n := range bytesAt {
		if l.file != file && n > 0 {
			return nil, fmt.Errorf("%d bytes attributed to %s:%d, outside %s", n, l.file, l.n, file)
		}
		total += n
	}
	if total != section || section != cr.Text[s.Entry] {
		return nil, fmt.Errorf("listing has %d bytes, the .text section %d, the census %d", total, section, cr.Text[s.Entry])
	}
	at := func(n int) int { return bytesAt[line{file, n}] }
	method := fmt.Sprintf("line-info, derived, upper bound; x/cmd/stagetext on census source sha256 %s", cr.Source)
	base := row{Unit: s.Unit, Arch: s.Arch, Entry: s.Entry}
	var rows []row
	got := 0
	if s.Cases != nil {
		re := regexp.MustCompile(s.Cases.Match)
		shared := 0
		for i, l := range lines {
			n := at(i + 1)
			m := re.FindStringSubmatch(l)
			if m == nil {
				shared += n
				continue
			}
			r := base
			r.Variant = fmt.Sprintf(s.Cases.Variant, m[1])
			r.Stage = "case " + r.Variant
			r.Text = n
			r.Source = fmt.Sprintf("%s; the case on line %d, compiled with each case on a line of its own", method, orig[i])
			rows = append(rows, r)
			got += n
		}
		r := base
		r.Stage, r.Text = s.Cases.Shared, shared
		r.Source = method + "; every line that holds no case"
		rows = append(rows, r)
		got += shared
	} else {
		starts := make([]int, len(s.Cuts))
		from := 1
		for i, c := range s.Cuts {
			n, err := lineOf(lines, from, c.At)
			if err != nil {
				return nil, fmt.Errorf("stage %s: %w", c.Stage, err)
			}
			starts[i], from = n, n+1
		}
		for n := 1; n < starts[0]; n++ {
			if at(n) != 0 {
				return nil, fmt.Errorf("%d bytes at line %d, before the first stage", at(n), n)
			}
		}
		for i, c := range s.Cuts {
			end := len(lines)
			if i+1 < len(starts) {
				end = starts[i+1] - 1
			}
			carved := make(map[int]bool)
			var carve []row
			for _, l := range c.Lines {
				n, err := lineOf(lines[:end], starts[i], l.At)
				if err != nil {
					return nil, fmt.Errorf("stage %s line %s: %w", c.Stage, l.Stage, err)
				}
				carved[n] = true
				r := base
				r.Stage, r.Text = l.Stage, at(n)
				r.Source = fmt.Sprintf("%s; line %d", method, n)
				carve = append(carve, r)
			}
			r := base
			r.Stage, r.First, r.Blocks = c.Stage, c.First, c.Blocks
			var spans []string
			lo := -1
			for n := starts[i]; n <= end+1; n++ {
				if n <= end && !carved[n] {
					r.Text += at(n)
					if lo < 0 {
						lo = n
					}
					continue
				}
				if lo >= 0 {
					spans = append(spans, span(lo, n-1))
					lo = -1
				}
			}
			r.Source = fmt.Sprintf("%s; lines %s", method, strings.Join(spans, ","))
			rows = append(rows, r)
			rows = append(rows, carve...)
		}
		for _, r := range rows {
			got += r.Text
		}
	}
	if got != total {
		return nil, fmt.Errorf("rows add up to %d bytes, the kernel has %d", got, total)
	}
	var out []row
	for _, r := range rows {
		if r.Text > 0 {
			out = append(out, r)
		}
	}
	return out, nil
}

func span(lo, hi int) string {
	if lo == hi {
		return strconv.Itoa(lo)
	}
	return fmt.Sprintf("%d-%d", lo, hi)
}

// encodeRows returns rows as a JSON list, one row per line.
func encodeRows(rows []row) []byte {
	var b bytes.Buffer
	b.WriteString("[\n")
	for i, r := range rows {
		data, _ := json.Marshal(r) // a row always encodes
		b.WriteString("\t")
		b.Write(data)
		if i < len(rows)-1 {
			b.WriteString(",")
		}
		b.WriteString("\n")
	}
	b.WriteString("]\n")
	return b.Bytes()
}
