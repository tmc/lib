package main

import (
	"bytes"
	"fmt"
	"log"
	"maps"
	"slices"
	"sort"
	"strconv"
	"strings"

	"github.com/tmc/lib/nvidia/internal/cudaapi"
)

type optionMinimum struct {
	major, minor int
}

func nvrtcSourceSpecs(specs []nvrtcOptionSpec, availability *cudaapi.File) ([]nvrtcOptionSpec, error) {
	out := append([]nvrtcOptionSpec(nil), specs...)
	for i, spec := range out {
		found := false
		for _, row := range availability.Records {
			name, ok := strings.CutPrefix(row.Fields["c"], "option:")
			if !ok || strings.Contains(name, "=") {
				continue
			}
			names := append([]string{name}, strings.Split(row.Fields["alias"], ",")...)
			if !slices.Contains(names, spec.Name) {
				continue
			}
			if spec.Short != "" && !slices.Contains(names, spec.Short) {
				return nil, fmt.Errorf("option alias %q is not documented by NVRTC", spec.Short)
			}
			arity := row.Fields["arity"]
			if arity != "bare" && arity != "value" {
				return nil, fmt.Errorf("option %q has no documented arity", spec.Name)
			}
			out[i].Arity = arity
			out[i].Default = row.Fields["default"]
			out[i].Separator = row.Fields["separator"]
			if out[i].Separator != "" && out[i].Separator != "," {
				return nil, fmt.Errorf("option %q has unsupported list separator", spec.Name)
			}
			out[i].Values = nil
			if values := row.Fields["values"]; values != "" {
				out[i].Values = strings.Split(values, "|")
			}
			found = true
			break
		}
		if !found {
			return nil, fmt.Errorf("option %q has no NVRTC declaration metadata", spec.Name)
		}
	}
	// Include documented raw options that do not have a convenience constant.
	// Their metadata follows the same source and availability checks.
	for _, row := range availability.Records {
		name, ok := strings.CutPrefix(row.Fields["c"], "option:")
		if !ok || strings.Contains(name, "=") {
			continue
		}
		covered := false
		for _, spec := range out {
			if name == spec.Name || name == spec.Short {
				covered = true
				break
			}
		}
		if covered {
			continue
		}
		spec := nvrtcOptionSpec{Name: name, Arity: row.Fields["arity"], Default: row.Fields["default"], Separator: row.Fields["separator"]}
		if spec.Arity != "bare" && spec.Arity != "value" {
			return nil, fmt.Errorf("option %q has no documented arity", name)
		}
		if spec.Separator != "" && spec.Separator != "," {
			return nil, fmt.Errorf("option %q has unsupported list separator", name)
		}
		if aliases := row.Fields["alias"]; aliases != "" {
			parts := strings.Split(aliases, ",")
			if len(parts) != 1 {
				return nil, fmt.Errorf("option %q has multiple aliases", name)
			}
			spec.Short = parts[0]
		}
		if values := row.Fields["values"]; values != "" {
			spec.Values = strings.Split(values, "|")
		}
		out = append(out, spec)
	}
	// The syntax inventory includes source-observed historical values. The
	// runtime requirement for each value is emitted separately below.
	for i := range out {
		for _, row := range availability.Records {
			name, ok := strings.CutPrefix(row.Fields["c"], "value:")
			if !ok {
				continue
			}
			option, value, ok := strings.Cut(name, "=")
			if !ok || (option != out[i].Name && option != out[i].Short) {
				continue
			}
			if value != "" && !slices.Contains(out[i].Values, value) {
				out[i].Values = append(out[i].Values, value)
			}
		}
		slices.Sort(out[i].Values)
	}
	return out, nil
}

func writeOptionDoc(buf *bytes.Buffer, name, option string, minima map[string]optionMinimum, floor optionMinimum) {
	fmt.Fprintf(buf, "// %s selects %s.\n", name, option)
	if minima == nil {
		return
	}
	m, ok := minima[option]
	if !ok {
		log.Fatalf("genoptions: %s has no release history", name)
	}
	if m.major > floor.major || m.major == floor.major && m.minor > floor.minor {
		fmt.Fprintf(buf, "//\n// Requires CUDA %d.%d or later.\n", m.major, m.minor)
	}
}

func writeOptionConstant(buf *bytes.Buffer, name, option string, minima map[string]optionMinimum, floor optionMinimum) {
	writeOptionDoc(buf, name, option, minima, floor)
	fmt.Fprintf(buf, "%s = %q\n", name, option)
}

func optionRequirements(specs []nvrtcOptionSpec, availability *cudaapi.File) (map[string]optionMinimum, error) {
	minima := make(map[string]optionMinimum)
	for _, record := range availability.Records {
		name, ok := strings.CutPrefix(record.Fields["c"], "option:")
		if !ok {
			name, ok = strings.CutPrefix(record.Fields["c"], "value:")
		}
		if !ok {
			continue
		}
		if record.Fields["unavailable"] != "" || record.Fields["available"] != "" || record.Fields["removed"] != "" {
			return nil, fmt.Errorf("option %q needs interval availability", name)
		}
		since, err := availability.OptionSince(name)
		if err != nil {
			return nil, err
		}
		m, err := parseOptionRelease(since)
		if err != nil {
			return nil, err
		}
		minima[name] = m
	}
	for _, spec := range specs {
		m, ok := minima[spec.Name]
		if !ok && spec.Short != "" {
			m, ok = minima[spec.Short]
		}
		if !ok {
			return nil, fmt.Errorf("option %q has no release history", spec.Name)
		}
		if _, exists := minima[spec.Name]; !exists {
			minima[spec.Name] = m
		}
		if spec.Short != "" {
			if _, exists := minima[spec.Short]; !exists {
				minima[spec.Short] = m
			}
		}
		// A value-specific requirement applies to both option spellings.
		for name, valueMinimum := range maps.Clone(minima) {
			for _, pair := range [][2]string{{spec.Name, spec.Short}, {spec.Short, spec.Name}} {
				value, ok := strings.CutPrefix(name, pair[0]+"=")
				if !ok || pair[0] == "" || pair[1] == "" {
					continue
				}
				if _, exists := minima[pair[1]+"="+value]; !exists {
					minima[pair[1]+"="+value] = valueMinimum
				}
			}
		}
	}
	return minima, nil
}

func writeOptionRequirements(buf *bytes.Buffer, specs []nvrtcOptionSpec, availability *cudaapi.File) {
	minima, err := optionRequirements(specs, availability)
	if err != nil {
		log.Fatalf("genoptions: %v", err)
	}
	var values, names []string
	for name := range minima {
		if strings.Contains(name, "=") {
			values = append(values, name)
		} else {
			names = append(names, name)
		}
	}
	sort.Strings(values)
	sort.Strings(names)
	fmt.Fprintln(buf, "// OptionRequirement reports the first supported CUDA release for an option.")
	fmt.Fprintln(buf, "// The result comes from the pinned NVRTC header history. Unknown options return false.")
	fmt.Fprintln(buf, "func OptionRequirement(flag string) (major, minor int32, known bool) {")
	if len(values) > 0 {
		fmt.Fprintln(buf, "switch flag {")
		for _, name := range values {
			m := minima[name]
			fmt.Fprintf(buf, "case %q: return %d, %d, true\n", name, m.major, m.minor)
		}
		fmt.Fprintln(buf, "}")
	}
	fmt.Fprintln(buf, `name, value, hasValue := strings.Cut(flag, "=")`)
	fmt.Fprintln(buf, `if opt, ok := findOption(name); ok && hasValue && opt.Separator != "" && strings.Contains(value, opt.Separator) {`)
	fmt.Fprintln(buf, `for _, part := range strings.Split(value, opt.Separator) {`)
	fmt.Fprintln(buf, `m, n, ok := OptionRequirement(name+"="+part)`)
	fmt.Fprintln(buf, `if !ok { return 0, 0, false }`)
	fmt.Fprintln(buf, `if m > major || m == major && n > minor { major, minor = m, n }`)
	fmt.Fprintln(buf, `}`)
	fmt.Fprintln(buf, `return major, minor, true`)
	fmt.Fprintln(buf, `}`)
	fmt.Fprintln(buf, `for _, prefix := range []string{"-D", "-U", "-I"} {`)
	fmt.Fprintln(buf, `if strings.HasPrefix(flag, prefix) && len(flag) > len(prefix) { name = prefix; break }`)
	fmt.Fprintln(buf, "}")
	fmt.Fprintln(buf, "switch name {")
	for _, name := range names {
		m := minima[name]
		fmt.Fprintf(buf, "case %q: return %d, %d, true\n", name, m.major, m.minor)
	}
	fmt.Fprintln(buf, "}")
	fmt.Fprintln(buf, "return 0, 0, false")
	fmt.Fprintln(buf, "}")
	fmt.Fprintln(buf)
}

func parseOptionRelease(release string) (optionMinimum, error) {
	major, minor, ok := strings.Cut(release, ".")
	if !ok {
		return optionMinimum{}, fmt.Errorf("invalid option release %q", release)
	}
	m := optionMinimum{}
	var err error
	m.major, err = strconv.Atoi(major)
	if err != nil {
		return m, err
	}
	m.minor, err = strconv.Atoi(minor)
	if err != nil {
		return m, err
	}
	return m, nil
}
