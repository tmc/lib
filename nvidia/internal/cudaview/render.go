package cudaview

import (
	_ "embed"
	"fmt"
	"html/template"
	"io"
	"strings"

	"github.com/tmc/lib/nvidia/internal/cudareport"
)

//go:embed pipeline.html
var pipelineHTML string

//go:embed listing.css
var listingCSS string

func reportCSS() template.CSS {
	return template.CSS(cudareport.CSS + listingCSS)
}

//go:embed listing.js
var listingJS string

//go:embed core.js
var coreJS string

//go:embed hierarchy.js
var hierarchyJS string

// Render writes a self-contained pipeline page.
func Render(w io.Writer, data *PipelineViewData) error {
	tmpl, err := template.New("pipeline").Funcs(template.FuncMap{
		"reportCSS":   reportCSS,
		"coreJS":      func() template.JS { return template.JS(coreJS) },
		"hierarchyJS": func() template.JS { return template.JS(hierarchyJS) },
		"join":        strings.Join,
		"listingJS":   func() template.JS { return template.JS(listingJS) },
	}).Parse(pipelineHTML)
	if err != nil {
		return fmt.Errorf("parse template: %w", err)
	}
	return tmpl.Execute(w, struct {
		*PipelineViewData
		Snapshot snapshot
	}{data, makeSnapshot(data)})
}
