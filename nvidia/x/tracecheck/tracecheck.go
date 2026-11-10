package tracecheck

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"slices"

	"github.com/tmc/lib/nvidia/x/cudaotlp"
	"github.com/tmc/lib/nvidia/x/spanschema"
)

// A Claim is one statement a report makes about the spans of a trace.
type Claim struct {
	Name string `json:"name"`           // how the report refers to the claim
	Kind string `json:"kind,omitempty"` // select spans whose span_kind is Kind
	Span string `json:"span,omitempty"` // select spans named Span

	Count *int     `json:"count,omitempty"` // exactly this many spans are selected
	Keys  []string `json:"keys,omitempty"`  // every selected span carries these attributes
	Timed bool     `json:"timed,omitempty"` // every selected span has a start and a later end
}

// ReadClaims reads a JSON array of claims from r and checks that each
// names itself, selects by a registered kind or a name, claims something,
// and names only registered keys.
func ReadClaims(r io.Reader) ([]Claim, error) {
	dec := json.NewDecoder(r)
	dec.DisallowUnknownFields()
	var claims []Claim
	if err := dec.Decode(&claims); err != nil {
		return nil, fmt.Errorf("read claims: %w", err)
	}
	if len(claims) == 0 {
		return nil, errors.New("read claims: no claims")
	}
	for i, c := range claims {
		if err := c.valid(); err != nil {
			return nil, fmt.Errorf("claim %d: %w", i, err)
		}
	}
	return claims, nil
}

func (c Claim) valid() error {
	switch {
	case c.Name == "":
		return errors.New("no name")
	case c.Kind == "" && c.Span == "":
		return fmt.Errorf("%q selects no kind or span name", c.Name)
	case c.Kind != "" && !slices.Contains(spanschema.Kinds(), c.Kind):
		return fmt.Errorf("%q: unregistered span kind %q", c.Name, c.Kind)
	case c.Count == nil && len(c.Keys) == 0 && !c.Timed:
		return fmt.Errorf("%q claims nothing", c.Name)
	case c.Count != nil && *c.Count < 0:
		return fmt.Errorf("%q: negative count", c.Name)
	}
	for _, k := range c.Keys {
		if !spanschema.Valid(k) {
			return fmt.Errorf("%q: unregistered key %q", c.Name, k)
		}
	}
	return nil
}

// ReadSpans reads the spans of a trace file, either newline-delimited
// spans as [cudaotlp.WriteSpansJSONL] writes them or OTLP/JSON documents
// as [cudaotlp.WriteTracesJSON] writes them.
func ReadSpans(path string) ([]cudaotlp.Span, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var first map[string]json.RawMessage
	if err := json.NewDecoder(bytes.NewReader(data)).Decode(&first); err != nil {
		return nil, fmt.Errorf("read spans %s: %w", path, err)
	}
	var spans []cudaotlp.Span
	if _, ok := first["resourceSpans"]; ok {
		spans, err = cudaotlp.ReadTracesJSON(bytes.NewReader(data))
	} else {
		spans, err = cudaotlp.ReadSpansJSONL(bytes.NewReader(data))
	}
	if err != nil {
		return nil, fmt.Errorf("read spans %s: %w", path, err)
	}
	return spans, nil
}

// Check checks each claim against spans and returns an error with one
// line for each way a claim does not hold, or nil if all hold.
func Check(spans []cudaotlp.Span, claims []Claim) error {
	var errs []error
	for _, c := range claims {
		for _, err := range c.check(spans) {
			errs = append(errs, fmt.Errorf("claim %q: %w", c.Name, err))
		}
	}
	return errors.Join(errs...)
}

func (c Claim) check(spans []cudaotlp.Span) []error {
	if err := c.valid(); err != nil {
		return []error{err}
	}
	var sel []cudaotlp.Span
	for _, s := range spans {
		kind, _ := s.Attrs["span_kind"].(string)
		if (c.Kind == "" || kind == c.Kind) && (c.Span == "" || s.Name == c.Span) {
			sel = append(sel, s)
		}
	}
	var errs []error
	if c.Count != nil && len(sel) != *c.Count {
		errs = append(errs, fmt.Errorf("%d spans, report says %d", len(sel), *c.Count))
	}
	if len(sel) == 0 && (len(c.Keys) > 0 || c.Timed) {
		errs = append(errs, errors.New("selects no spans to carry its keys or timings"))
	}
	for _, k := range c.Keys {
		missing := 0
		for _, s := range sel {
			if _, ok := s.Attrs[k]; !ok {
				missing++
			}
		}
		if missing > 0 {
			errs = append(errs, fmt.Errorf("%s missing on %d of %d spans", k, missing, len(sel)))
		}
	}
	if c.Timed {
		untimed := 0
		for _, s := range sel {
			if s.Start == 0 || s.End <= s.Start {
				untimed++
			}
		}
		if untimed > 0 {
			errs = append(errs, fmt.Errorf("no timings on %d of %d spans", untimed, len(sel)))
		}
	}
	return errs
}
