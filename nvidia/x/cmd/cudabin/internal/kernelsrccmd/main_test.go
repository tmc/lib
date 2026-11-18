package kernelsrccmd

import (
	"slices"
	"strings"
	"testing"
)

func TestLocalModules(t *testing.T) {
	mod := func(path string, replace ...string) *goMod {
		m := &goMod{}
		m.Module.Path = path
		for i := 0; i < len(replace); i += 2 {
			var r struct {
				Old struct{ Path string }
				New struct{ Path, Version string }
			}
			r.Old.Path = replace[i]
			r.New.Path, r.New.Version, _ = strings.Cut(replace[i+1], "@")
			m.Replace = append(m.Replace, r)
		}
		return m
	}
	modReq := func(path string, reqs ...string) *goMod {
		m := mod(path)
		for i := 0; i < len(reqs); i += 2 {
			m.Require = append(m.Require, struct {
				Path    string
				Version string
			}{Path: reqs[i], Version: reqs[i+1]})
		}
		return m
	}
	tests := []struct {
		name string
		mods map[string]*goMod
		want []string
		err  string
	}{
		{"no replace", map[string]*goMod{"a": mod("x/a")}, []string{"a"}, ""},
		{"transitive", map[string]*goMod{
			"a":   mod("x/a", "x/b", "../b"),
			"b":   mod("x/b", "x/c", "../c/d", "x/a", "../a"),
			"c/d": mod("x/c"),
		}, []string{"a", "b", "c/d"}, ""},
		{"sibling require without replace", map[string]*goMod{
			"a":   modReq("x/a", "x/b", "v0.1.0", "ext.example/z", "v1.2.3"),
			"b":   modReq("x/b", "x/c", "v0.1.0"),
			"c/d": mod("x/c"),
		}, []string{"a", "b", "c/d"}, ""},
		{"module version", map[string]*goMod{"a": mod("x/a", "x/b", "example.com/b@v1.0.0")}, []string{"a"}, ""},
		{"outside the repository", map[string]*goMod{"a": mod("x/a", "x/b", "../../b")}, nil, "outside the repository"},
		{"no module there", map[string]*goMod{"a": mod("x/a", "x/b", "./b")}, nil, "holds no module"},
	}
	for _, tt := range tests {
		got, err := localModules("a", tt.mods)
		if tt.err != "" {
			if err == nil || !strings.Contains(err.Error(), tt.err) {
				t.Errorf("%s: err %v, want %q", tt.name, err, tt.err)
			}
			continue
		}
		if err != nil || !slices.Equal(got, tt.want) {
			t.Errorf("%s: %q %v, want %q", tt.name, got, err, tt.want)
		}
	}
}
