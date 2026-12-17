package main

import (
	"html"
	"net/http"
	"net/http/httptest"
	"net/url"
	"regexp"
	"testing"

	"github.com/google/pprof/profile"
)

func TestDeviceDisasm(t *testing.T) {
	p := nativeGoProfile()
	p.DefaultSampleType = pcSampleType
	s := p.Sample[0]
	s.Location = nil
	for _, tier := range []string{".SASS", ".PTX", ".TileIR", ""} {
		fn := &profile.Function{Name: "add[1]" + tier, Filename: "kernel" + tier}
		s.Location = append(s.Location, &profile.Location{Line: []profile.Line{{Function: fn, Line: 2}}})
	}
	handler := deviceDisasm(p, "", http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { w.WriteHeader(418) }))
	for _, filter := range []string{"", "^add\\[1\\]$", "^add\\[1\\]\\.SASS$", "other", "["} {
		r := httptest.NewRequest("GET", "/disasm?si=stall_wait&f="+url.QueryEscape(filter), nil)
		w := httptest.NewRecorder()
		handler.ServeHTTP(w, r)
		if filter == "other" || filter == "[" {
			if w.Code != 418 {
				t.Errorf("%q: intercepted a non-device selection", filter)
			}
			continue
		}
		links := regexp.MustCompile(`href="(source\?[^"]+)"`).FindAllStringSubmatch(w.Body.String(), -1)
		if len(links) != 4 {
			t.Fatalf("%q: got %d links", filter, len(links))
		}
		for i, m := range links {
			u, err := url.Parse(html.UnescapeString(m[1]))
			if err != nil {
				t.Fatal(err)
			}
			want := "add[1]" + []string{"", ".TileIR", ".PTX", ".SASS"}[i]
			if u.Query().Get("si") != "stall_wait" || u.Query().Get("f") != "^"+regexp.QuoteMeta(want)+"$" {
				t.Error(u)
			}
		}
	}
}
