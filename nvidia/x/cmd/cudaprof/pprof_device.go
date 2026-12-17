package main

import (
	"html/template"
	"net/http"
	"regexp"
	"slices"
	"strings"

	"github.com/google/pprof/profile"
)

// CUPTI offsets are relative to a kernel, not PCs in a host executable.
// Send the selected device frame to the line-annotated listing. Leave
// ordinary executable disassembly to pprof.
func deviceDisasm(p *profile.Profile, selected string, next http.Handler) http.Handler {
	if selected == "" {
		selected = p.DefaultSampleType
	}
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		q := r.URL.Query()
		name := q.Get("si")
		if name == "" {
			name = selected
		}
		i, ok := resolveSampleIndex(p, name)
		filter, err := regexp.Compile(q.Get("f"))
		if !ok || err != nil {
			next.ServeHTTP(w, r)
			return
		}
		type row struct {
			Kernel                  string
			Source, Tile, PTX, SASS string
		}
		rows := make(map[string]*row)
		for _, s := range p.Sample {
			if s.Value[i] == 0 {
				continue
			}
			f := deviceFrames(s)
			if !f.sass || f.kernel == "" {
				continue
			}
			k := f.kernel
			if !filter.MatchString(k) && !filter.MatchString(k+".SASS") && !filter.MatchString(k+".PTX") && !filter.MatchString(k+".TileIR") {
				continue
			}
			if rows[k] == nil {
				rows[k] = &row{Kernel: k}
			}
			d := rows[k]
			for _, loc := range s.Location {
				for _, l := range loc.Line {
					fn := l.Function
					if fn == nil || fn.Filename == "" || l.Line <= 0 {
						continue
					}
					var link *string
					switch fn.Name {
					case k:
						link = &d.Source
					case k + ".TileIR", k + ".TILEIR":
						link = &d.Tile
					case k + ".PTX":
						link = &d.PTX
					case k + ".SASS":
						link = &d.SASS
					default:
						continue
					}
					if *link == "" {
						q.Set("f", "^"+regexp.QuoteMeta(fn.Name)+"$")
						*link = "source?" + q.Encode()
					}
				}
			}
		}
		var list []*row
		for _, d := range rows {
			if d.SASS != "" {
				list = append(list, d)
			}
		}
		if len(list) == 0 {
			next.ServeHTTP(w, r)
			return
		}
		slices.SortFunc(list, func(a, b *row) int { return strings.Compare(a.Kernel, b.Kernel) })
		q.Del("f")
		deviceListings.Execute(w, struct {
			Metric, Top string
			Rows        []*row
		}{name, "top?" + q.Encode(), list})
	})
}

var deviceListings = template.Must(template.New("device").Parse(`<!doctype html>
<meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Device disassembly · cudaprof</title>
<style>body{font:16px/1.5 system-ui;max-width:60em;margin:4vh auto;padding:1em;color:#16243a}
a{color:#0758af}article{border-top:1px solid #cbd5e1;padding:1em 0;display:flex;flex-wrap:wrap;gap:1em}
code{overflow-wrap:anywhere;flex:1 1 20em}small{color:#52647a}</style>
<a href="{{.Top}}">← Top</a>
<h1>Device disassembly</h1>
<p>Open a listing annotated with <b>{{.Metric}}</b>. SASS shows machine instructions and their offsets within each kernel.</p>
{{range .Rows}}<article><code>{{.Kernel}}</code>
{{if .Source}}<a href="{{.Source}}">Source</a>{{end}}
{{if .Tile}}<a href="{{.Tile}}">Tile IR</a>{{end}}
{{if .PTX}}<a href="{{.PTX}}">PTX</a>{{end}}
<a href="{{.SASS}}">SASS</a></article>{{end}}
<small>Only tiers with line coordinates for this metric are listed. Program source may require a matching checkout.</small>`))
