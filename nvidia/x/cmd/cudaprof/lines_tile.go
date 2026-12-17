package main

import (
	"cmp"
	"fmt"
	"io"
	"maps"
	"slices"

	"github.com/google/pprof/profile"
)

// printTileLines reads only recorded frames. Several PCs can name the same
// operation. Keep their Go and PTX coordinates distinct when they differ.
func printTileLines(w io.Writer, p *profile.Profile, kernel, sample string) error {
	if sample == "" {
		sample = pcSampleType
	}
	measure, err := lineSample(p, sample)
	if err != nil {
		return err
	}
	idx := slices.IndexFunc(p.SampleType, func(t *profile.ValueType) bool { return t.Type == measure })
	rows := map[string]int64{}
	var total, missing int64
	for _, s := range p.Sample {
		if idx >= len(s.Value) || s.Value[idx] == 0 {
			continue
		}
		f := deviceFrames(s)
		if kernel != "" && f.kernel != kernel {
			continue
		}
		n := s.Value[idx]
		total += n
		_, present, valid := sampleOffset(s)
		if !f.sass || f.sassLine <= 0 || present && !valid || f.tile.File == "" || f.tile.Line <= 0 {
			missing += n
			continue
		}
		var text string
		if src := s.Label[tileSourceLabel]; len(src) == 1 {
			text = src[0]
		}
		key := fmt.Sprintf("module=%q kernel=%q tile=%q:%d", s.Label["module_id"], f.kernel, f.tile.File, f.tile.Line)
		if f.site.File != "" {
			key += fmt.Sprintf(" source=%q:%d", f.site.File, f.site.Line)
		}
		if f.ptxLine > 0 {
			key += fmt.Sprintf(" ptx=%d", f.ptxLine)
		}
		if text != "" {
			key += fmt.Sprintf(" %q", text)
		}
		rows[key] += n
	}
	if total == 0 {
		return fmt.Errorf("no %s samples for selected kernels", measure)
	}
	if _, err := fmt.Fprintf(w, "%s total=%d unresolved=%d\n", measure, total, missing); err != nil {
		return err
	}
	keys := slices.Sorted(maps.Keys(rows))
	slices.SortStableFunc(keys, func(a, b string) int { return cmp.Compare(rows[b], rows[a]) })
	for _, key := range keys {
		if _, err := fmt.Fprintf(w, "%d\t%s\n", rows[key], key); err != nil {
			return err
		}
	}
	return nil
}
