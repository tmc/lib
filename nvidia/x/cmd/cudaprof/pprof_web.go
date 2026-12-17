package main

import (
	"context"
	"errors"
	"fmt"
	"html/template"
	"net"
	"net/http"
	"os"
	"os/signal"
	"slices"
	"strings"

	"github.com/google/pprof/driver"
	"github.com/google/pprof/profile"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
)

func preparePProf(o *driver.Options, c *cudaprof.Capture, args []string) (func(), error) {
	selected, _ := sampleIndexRequested(args)
	web := false
	for _, a := range args {
		name, _, _ := strings.Cut(a, "=")
		switch strings.TrimLeft(name, "-") {
		case "base", "diff_base":
			return nil, nil
		case "http":
			web = true
		}
	}
	if c.Profile == nil || (!web && !strings.HasPrefix(selected, "raw_")) {
		return nil, nil
	}
	p := c.Profile.Copy()
	c.Profile = p
	if err := addRawReasons(c); err != nil {
		if strings.HasPrefix(selected, "raw_") {
			return nil, err
		}
		fmt.Fprintf(os.Stderr, "cudaprof: omitting raw reasons: %v\n", err)
	}
	if !web {
		return nil, nil
	}
	dir, err := os.MkdirTemp("", "cudaprof-listings-")
	if err != nil {
		return nil, err
	}
	if err := writeListings(c, dir); err != nil {
		os.RemoveAll(dir)
		return nil, err
	}
	original := slices.Clone(p.SampleType)
	webSamples(p, selected)
	o.HTTPServer = func(a *driver.HTTPServerArgs) error {
		a.Handlers["/disasm"] = deviceDisasm(p, selected, a.Handlers["/disasm"])
		for _, path := range []string{"/source", "/top", "/flamegraph", "/graph", "/peek", "/disasm"} {
			a.Handlers[path] = sampleGuide(p, original, selected, a.Handlers[path])
		}
		return servePProf(a)
	}
	return func() { os.RemoveAll(dir) }, nil
}

var noLines = template.Must(template.New("noLines").Parse(`<!doctype html>
<meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Source · cudaprof</title>
<style>body{font:18px/1.55 system-ui;margin:10vh auto;padding:1em;max-width:36em}a{color:#1763b6}</style>
<h1>{{.Metric}}</h1>
<p>{{if .Empty}}This capture has no recorded values for this metric.{{else}}This metric is measured per activity. It has no instruction or source line breakdown.{{end}}</p>
{{if .Source}}<p><a href="{{.Source}}">View sampled PCs in Source</a></p>{{else}}<p>Record with <code>--pcsampling</code> to collect instruction samples.</p>{{end}}
<a href="{{.Top}}">Return to Top</a>`))

func sampleGuide(p *profile.Profile, original []*profile.ValueType, selected string, next http.Handler) http.Handler {
	if selected == "" {
		selected = p.DefaultSampleType
	}
	pc, hasPC := resolveSampleIndex(p, pcSampleType)
	if hasPC {
		hasPC, _ = measured(p, pc)
	}
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		q := r.URL.Query()
		name := q.Get("si")
		if name == "" {
			name = selected
		}
		// Numeric bookmarks refer to the stored profile, before menu filtering.
		if i, ok := resolveSampleIndex(&profile.Profile{SampleType: original}, name); ok && name != original[i].Type {
			name = original[i].Type
			q.Set("si", name)
			r.URL.RawQuery = q.Encode()
		}
		i, ok := resolveSampleIndex(p, name)
		if ok {
			ok, _ = measured(p, i)
		}
		activity := name == "kernel_time" || name == "activity" || name == "copy_time" || name == "copy_bytes"
		_, known := resolveSampleIndex(&profile.Profile{SampleType: original}, name)
		if (!known && !activity) || ok && ((r.URL.Path != "/source" && r.URL.Path != "/disasm") || !activity || hasHostLines(p, i)) {
			next.ServeHTTP(w, r)
			return
		}
		if !ok {
			q.Del("si")
		}
		top := "top?" + q.Encode()
		source := ""
		if hasPC {
			q.Set("si", pcSampleType)
			source = "source?" + q.Encode()
		}
		noLines.Execute(w, struct {
			Metric, Top, Source string
			Empty               bool
		}{name, top, source, !ok})
	})
}

// Preserve host attribution when launch records include caller frames.
func hasHostLines(p *profile.Profile, i int) bool {
	for _, s := range p.Sample {
		if s.Value[i] == 0 {
			continue
		}
		for _, loc := range s.Location {
			for _, l := range loc.Line {
				if l.Line > 0 && l.Function != nil && l.Function.Filename != "" && !isTierFile(l.Function.Filename) {
					return true
				}
			}
		}
	}
	return false
}

// servePProf mounts the driver's handlers under the usual /ui/ prefix.
// A local listener only serves local clients, as in pprof.
func servePProf(a *driver.HTTPServerArgs) error {
	mux := http.NewServeMux()
	for path, h := range a.Handlers {
		if path == "/" {
			path = "/{$}"
		}
		mux.Handle("/ui"+path, http.StripPrefix("/ui", h))
	}
	mux.HandleFunc("/{$}", func(w http.ResponseWriter, r *http.Request) {
		http.Redirect(w, r, "/ui/?"+r.URL.RawQuery, http.StatusTemporaryRedirect)
	})
	s := &http.Server{Addr: a.Hostport, Handler: mux}
	if a.Host == "localhost" || net.ParseIP(a.Host).IsLoopback() {
		s.Handler = http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			host, _, err := net.SplitHostPort(r.RemoteAddr)
			if err != nil || !net.ParseIP(host).IsLoopback() {
				http.Error(w, "permission denied", http.StatusForbidden)
				return
			}
			mux.ServeHTTP(w, r)
		})
	}
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt)
	defer stop()
	go func() { <-ctx.Done(); s.Close() }()
	err := s.ListenAndServe()
	if errors.Is(err, http.ErrServerClosed) {
		return nil
	}
	return err
}
