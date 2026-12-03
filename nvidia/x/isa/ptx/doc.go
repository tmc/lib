// Package ptx parses and audits NVIDIA PTX modules, parses ptxas -v resource
// diagnostics, and verifies PTX barrier/fence schedules and recorded-run
// campaign verdicts.
//
// This package is outside the compatibility promise of github.com/tmc/lib/nvidia.
// Its API may change or be removed in patch releases.
package ptx

//go:generate go run github.com/tmc/lib/nvidia/internal/cmd/genptxtables -libgen-env LIBGENDIR -expect-version 9.5 -out tables.gen.go -docout ptx95doc.jsonl -docnames trace,trace.mark,.metadata_section,%locality_domain_id,%locality_domain_supplemental_sm,%perctamemoryoffset,%perctamemorysize,sin,cos,tensormap

//go:generate go run github.com/tmc/lib/nvidia/internal/cmd/genptxaudit -html-env PTX_ISA_HTML
