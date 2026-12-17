// Package cudaevidence renders bounded, searchable capture evidence in offline reports.
package cudaevidence

import (
	"bytes"
	_ "embed"
	"encoding/json"
	"fmt"
	"html/template"
	"math"
	"sort"
	"strconv"
	"strings"

	"github.com/google/pprof/profile"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
	"github.com/tmc/lib/nvidia/x/obs/cuptix"
)

// Panels keeps the inputs of a comparison separate. The zero value is empty.
type Panels []panel

type panel struct {
	Label                    string
	Types, Coverage, Reasons []string
	Rows                     []row
	Total, PCs, Located      int
	bytes                    int
}

type row struct {
	Kind, Module, Name, PC, Values, Detail string
}

type key struct {
	module, name string
	offset       uint64
}

type rawPC struct {
	Module   uint32 `json:"module_id"`
	Function string
	Offset   *uint64
	Samples  *uint64
	Reasons  map[string]uint64
}

type status struct {
	Status struct {
		Sampling map[string]json.RawMessage `json:"pc_sampling"`
		PCs      []rawPC                    `json:"pc_samples"`
	}
}

// Add snapshots one capture. Keep PC samples ahead of activity records so
// long traces cannot crowd out a short PC collection.
func (ps *Panels) Add(label string, c *cudaprof.Capture) {
	if c == nil {
		return
	}
	p := panel{Label: label}
	var receipt status
	if b := c.Files["capture-status.json"]; len(b) > 0 {
		if err := json.Unmarshal(b, &receipt); err != nil {
			p.Coverage = append(p.Coverage, "Capture status unreadable. Raw PC coverage unknown.")
			receipt = status{}
		}
	}
	st := receipt.Status
	for _, name := range sorted(st.Sampling) {
		p.Coverage = append(p.Coverage, name+"="+string(st.Sampling[name]))
	}
	if len(st.Sampling) == 0 {
		p.Coverage = append(p.Coverage, "PC collection coverage unknown.")
	}
	raw := map[key]int{}
	totals := map[string]uint64{}
	overflow := map[string]bool{}
	for _, r := range st.PCs {
		if r.Module != 0 && r.Function != "" && r.Offset != nil {
			k := key{strconv.FormatUint(uint64(r.Module), 10), r.Function, *r.Offset}
			raw[k]++
		}
		for name, n := range r.Reasons {
			if math.MaxUint64-totals[name] < n {
				overflow[name] = true
			}
			totals[name] += n
		}
	}
	var inv cuptix.ReasonInventory
	for _, name := range sorted(totals) {
		inv.Reasons = append(inv.Reasons, cuptix.StallReason{Name: name})
	}
	routes := inv.Routing()
	for _, name := range sorted(totals) {
		if routes[name] == "unmapped" {
			routes[name] = "stall_other"
		}
		n := strconv.FormatUint(totals[name], 10)
		if overflow[name] {
			n = "unknown (overflow)"
		}
		p.Reasons = append(p.Reasons, name+" · "+n+" samples → "+routes[name])
	}
	code := instructions(c, &p)
	if prof := c.Profile; prof != nil {
		for i, t := range prof.SampleType {
			metric := t.Type + " (" + t.Unit + ")"
			// Only additive PC dimensions are totals. In particular, leave
			// durations and arbitrary user-defined sample types alone.
			if t.Type == "pc_samples" || strings.HasPrefix(t.Type, "stall_") || t.Type == "inst_executed" {
				var total int64
				for _, s := range prof.Sample {
					if i >= len(s.Value) || s.Value[i] < 0 || math.MaxInt64-total < s.Value[i] {
						total = -1
						break
					}
					total += s.Value[i]
				}
				if total > 0 {
					metric += " " + strconv.FormatInt(total, 10)
				}
			}
			p.Types = append(p.Types, metric)
		}
		for _, pc := range []bool{true, false} {
			for _, s := range prof.Sample {
				if isPC(prof, s) != pc {
					continue
				}
				if !pc && len(p.Rows) >= maxRows {
					p.Total++
					continue
				}
				r, k, ok := sampleRow(prof, s, pc)
				if pc {
					p.PCs++
					if ok {
						if line := code[k]; line != "" {
							r.Detail += "\n" + line
							p.Located++
						}
					}
				}
				p.add(r)
			}
		}
	}
	// Raw reasons belong to a PC, not to a particular pprof sample or
	// launch. Keep a separate record even if the profile lacks that PC.
	for _, r := range st.PCs {
		v := row{Kind: "CUPTI", Name: r.Function}
		if r.Module != 0 {
			v.Module = strconv.FormatUint(uint64(r.Module), 10)
		}
		if r.Offset != nil {
			k := key{v.Module, v.Name, *r.Offset}
			v.Values = fmt.Sprintf("+0x%x", k.offset)
			v.PC = v.Values
			if line := code[k]; line != "" {
				v.Detail = line + "\n"
			}
			if raw[k] > 1 {
				v.Detail += "Multiple records at this PC\n"
			}
		}
		if r.Samples != nil {
			v.Values += fmt.Sprintf(" · %d samples", *r.Samples)
		}
		for _, name := range sorted(r.Reasons) {
			v.Detail += fmt.Sprintf("%s · %d samples → %s\n", name, r.Reasons[name], routes[name])
		}
		p.add(v)
	}
	for _, name := range sorted(c.Files) {
		if name == cudaprof.StackJournalName || strings.HasPrefix(name, "stacks-") && strings.HasSuffix(name, ".jsonl") {
			p.journal(name, c.Files[name])
		}
	}
	for _, name := range []string{cudaprof.ExternalStacksName, "external-stacks-v1.json"} {
		data := c.Files[name]
		if len(data) == 0 {
			continue
		}
		var table cudaprof.ExternalStackTable
		if json.Unmarshal(data, &table) != nil {
			p.Coverage = append(p.Coverage, "External stacks unreadable.")
		} else {
			p.Coverage = append(p.Coverage, fmt.Sprintf("External stacks: %d retained, losses %d (lower bound %t), discarded records %d (lower bound %t)", len(table.Stacks), table.Losses, table.LossesLowerBound, table.DiscardedRecords, table.DiscardedRecordsLowerBound))
			for _, stack := range table.Stacks {
				v := row{Kind: "Host", Values: fmt.Sprintf("external_kind=%d external_id=%d", stack.ExternalKind, stack.ExternalID), Detail: strings.Join(stack.Frames, "\n")}
				if stack.Process != 0 {
					v.Values += fmt.Sprintf(" process=%d", stack.Process)
				}
				p.add(v)
			}
		}
	}
	*ps = append(*ps, p)
}

// Preserve the recorded fields, including language, process identity,
// truncation and coverage. Never infer a launch from wall-clock proximity.
func (p *panel) journal(name string, data []byte) {
	for len(data) > 0 {
		var line []byte
		line, data, _ = bytes.Cut(data, []byte("\n"))
		if len(bytes.TrimSpace(line)) == 0 {
			continue
		}
		var rec struct {
			Language string
			Type     string
			Frames   []cudaprof.StackFrame
		}
		if json.Unmarshal(line, &rec) != nil {
			p.Coverage = append(p.Coverage, name+": unreadable stack record")
			return
		}
		var text strings.Builder
		for _, f := range rec.Frames {
			text.WriteString(f.Function)
			if f.File != "" {
				fmt.Fprintf(&text, " %s", f.File)
				if f.Line > 0 {
					fmt.Fprintf(&text, ":%d", f.Line)
				}
			}
			text.WriteByte('\n')
		}
		text.Write(line)
		p.add(row{Kind: "Host", Values: name + " " + rec.Language + " " + rec.Type, Detail: text.String()})
	}
}

func sorted[T any](m map[string]T) []string {
	names := make([]string, 0, len(m))
	for name := range m {
		names = append(names, name)
	}
	sort.Strings(names)
	return names
}

const maxRows = 16384

func (p *panel) add(r row) {
	p.Total++
	n := len(r.Module) + len(r.Name) + len(r.Values) + len(r.Detail)
	if len(p.Rows) >= maxRows || n > 16<<20-p.bytes {
		return
	}
	p.bytes += n
	p.Rows = append(p.Rows, r)
}

func isPC(prof *profile.Profile, s *profile.Sample) bool {
	if len(s.NumLabel["pc_offset"]) > 0 || len(s.Label["sass.stall"]) > 0 {
		return true
	}
	for i, v := range s.Value {
		if i >= len(prof.SampleType) || v == 0 {
			continue
		}
		name := prof.SampleType[i].Type
		if name == "pc_samples" || name == "inst_executed" || strings.HasPrefix(name, "stall_") {
			return true
		}
	}
	return false
}

func sampleRow(prof *profile.Profile, s *profile.Sample, pc bool) (row, key, bool) {
	r := row{Kind: "Profile"}
	if pc {
		r.Kind = "PC"
	} else if len(s.Label["correlation"]) > 0 {
		r.Kind = "Activity"
	}
	if a := s.Label["module_id"]; len(a) == 1 {
		r.Module = a[0]
	}
	if a := s.Label["kernel"]; len(a) == 1 {
		r.Name = a[0]
	} else if a := s.Label["name"]; len(a) == 1 {
		r.Name = a[0]
	}
	var detail strings.Builder
	for _, name := range sorted(s.Label) {
		for _, v := range s.Label[name] {
			fmt.Fprintf(&detail, "%s=%s\n", name, v)
		}
	}
	for _, name := range sorted(s.NumLabel) {
		for i, v := range s.NumLabel[name] {
			fmt.Fprintf(&detail, "%s=%d", name, v)
			if u := s.NumUnit[name]; i < len(u) && u[i] != "" {
				fmt.Fprintf(&detail, " %s", u[i])
			}
			detail.WriteByte('\n')
		}
	}
	for _, loc := range s.Location {
		if loc.Address != 0 {
			fmt.Fprintf(&detail, "0x%x ", loc.Address)
			if len(loc.Line) == 0 {
				detail.WriteByte('\n')
			}
		}
		if loc.Mapping != nil && loc.Mapping.File != "" {
			fmt.Fprintln(&detail, loc.Mapping.File)
		}
		for i, line := range loc.Line {
			if line.Function == nil {
				continue
			}
			f := line.Function
			if r.Name == "" && (pc || r.Kind == "Activity") {
				r.Name = strings.TrimSuffix(f.Name, ".SASS")
			}
			if i < len(loc.Line)-1 {
				detail.WriteString("inline ")
			}
			detail.WriteString(f.Name)
			if f.SystemName != "" && f.SystemName != f.Name {
				fmt.Fprintf(&detail, " [%s]", f.SystemName)
			}
			if f.Filename != "" {
				fmt.Fprintf(&detail, " %s", f.Filename)
			}
			if line.Line > 0 && f.Filename != "" {
				fmt.Fprintf(&detail, ":%d", line.Line)
				if line.Column > 0 {
					fmt.Fprintf(&detail, ":%d", line.Column)
				}
			}
			detail.WriteByte('\n')
		}
	}
	r.Detail = strings.TrimSpace(detail.String())
	var values []string
	k := key{module: r.Module, name: r.Name}
	off := s.NumLabel["pc_offset"]
	ok := len(off) == 1 && off[0] >= 0
	if ok {
		k.offset = uint64(off[0])
		values = append(values, fmt.Sprintf("+0x%x", k.offset))
		r.PC = values[0]
	}
	for i, v := range s.Value {
		if i < len(prof.SampleType) && v != 0 {
			t := prof.SampleType[i]
			values = append(values, fmt.Sprintf("%s %d %s", t.Type, v, t.Unit))
		}
	}
	r.Values = strings.Join(values, " · ")
	return r, k, ok && k.name != "" && k.module != ""
}

// Only a unique driver module and a matching image digest can supply text.
func instructions(c *cudaprof.Capture, p *panel) map[key]string {
	ids := map[uint32]int{}
	for _, m := range c.Modules {
		ids[m.DriverID]++
	}
	code := map[key]string{}
	for _, m := range c.Modules {
		if m.Code.Instructions == "" {
			continue
		}
		table, err := cudaprof.ModuleInstructions(c, m)
		if err != nil || m.DriverID == 0 || ids[m.DriverID] != 1 {
			p.Coverage = append(p.Coverage, "Instruction binding unavailable for "+m.ID)
			continue
		}
		for _, fn := range table.Functions {
			for _, in := range fn.Instructions {
				k := key{strconv.FormatUint(uint64(m.DriverID), 10), fn.Name, in.Address}
				line := "SASS " + strings.TrimSpace(in.Predicate+" "+in.Opcode+" "+in.Operands)
				if in.File != "" && in.Line > 0 {
					line += fmt.Sprintf("\n%s:%d", in.File, in.Line)
				}
				if in.InlinedFile != "" && in.InlinedLine > 0 {
					line += fmt.Sprintf("\ninline %s:%d", in.InlinedFile, in.InlinedLine)
				}
				if _, dup := code[k]; dup {
					line = ""
				}
				code[k] = line
			}
		}
	}
	return code
}

//go:embed evidence.html
var source string

var view = template.Must(template.New("evidence").Parse(source))

// HTML escapes capture strings in their HTML and JavaScript contexts.
func (ps Panels) HTML() (template.HTML, error) {
	return ps.render(false)
}

// StaticHTML renders the same records for script-free reports.
func (ps Panels) StaticHTML() (template.HTML, error) {
	return ps.render(true)
}

func (ps Panels) render(static bool) (template.HTML, error) {
	var b bytes.Buffer
	if len(ps) > 0 {
		if err := view.Execute(&b, struct {
			Panels Panels
			Static bool
		}{ps, static}); err != nil {
			return "", err
		}
	}
	return template.HTML(b.String()), nil
}
