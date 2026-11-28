package cuptix

import (
	"context"
	"errors"
	"slices"
	"testing"

	"github.com/tmc/lib/nvidia/cupti"
)

// fakeCatalog reports a fixed inventory. It answers the two submetric spellings
// CUPTI uses, so the walk is exercised against both.
type fakeCatalog struct {
	base            map[cupti.MetricType][]string
	subs            map[string][]string
	props           map[string]RangeMetricProperties
	err             error
	subCalls        []string
	propCalls       []string
	afterProperties func()
}

func (f *fakeCatalog) BaseMetrics(kind cupti.MetricType, _, _ int) ([]string, error) {
	return f.base[kind], nil
}

func (f *fakeCatalog) SubMetrics(name string, _ cupti.MetricType, _, _ int) ([]string, error) {
	f.subCalls = append(f.subCalls, name)
	if f.err != nil {
		return nil, f.err
	}
	return f.subs[name], nil
}

func (f *fakeCatalog) Properties(name string, _ int) (RangeMetricProperties, error) {
	f.propCalls = append(f.propCalls, name)
	if f.afterProperties != nil {
		f.afterProperties()
	}
	prop, ok := f.props[name]
	if !ok {
		return RangeMetricProperties{}, errors.New("no such metric")
	}
	return prop, nil
}

func TestInventoryQualifiesAndClassifies(t *testing.T) {
	f := &fakeCatalog{
		base: map[cupti.MetricType][]string{
			cupti.MetricTypeCounter:    {"sm__ctas_launched", "widget__events"},
			cupti.MetricTypeThroughput: {"dram__throughput"},
		},
		subs: map[string][]string{
			// Fully qualified, as CUPTI reports for some bases.
			"sm__ctas_launched": {"sm__ctas_launched.sum", "sm__ctas_launched.avg"},
			// Bare rollups, the other spelling.
			"widget__events":   {"sum", ".max"},
			"dram__throughput": {"dram__throughput.sum"},
		},
		props: map[string]RangeMetricProperties{
			"sm__ctas_launched.sum": {Dimension: "cta", Type: cupti.MetricTypeCounter},
			"sm__ctas_launched.avg": {Dimension: "cta", Type: cupti.MetricTypeCounter},
			"widget__events.sum":    {Dimension: "event", Type: cupti.MetricTypeCounter},
			"widget__events.max":    {Dimension: "event", Type: cupti.MetricTypeCounter},
			"dram__throughput.sum":  {Dimension: "byte/s", Type: cupti.MetricTypeThroughput},
		},
	}
	got, total, err := inventory(context.Background(), f, MetricFilter{})
	if err != nil {
		t.Fatalf("inventory: %v", err)
	}
	want := []struct {
		name     string
		base     string
		additive bool
	}{
		{"dram__throughput.sum", "dram__throughput", false},   // throughput never sums
		{"sm__ctas_launched.avg", "sm__ctas_launched", false}, // wrong rollup
		{"sm__ctas_launched.sum", "sm__ctas_launched", true},  // curated, expected unit
		{"widget__events.max", "widget__events", false},       // bare rollup, wrong kind
		{"widget__events.sum", "widget__events", true},        // discovered counter rollup
	}
	if len(got) != len(want) || total != len(want) {
		t.Fatalf("got %d metrics, want %d: %+v", len(got), len(want), got)
	}
	for i, w := range want {
		// Sorted by name, so position is part of the contract.
		if got[i].Name != w.name || got[i].Base != w.base || got[i].Additive != w.additive {
			t.Errorf("metric %d = %q base %q additive %v, want %q base %q additive %v",
				i, got[i].Name, got[i].Base, got[i].Additive, w.name, w.base, w.additive)
		}
	}
}

// A partial inventory must not read as a complete one.
func TestInventoryPropagatesListingFailure(t *testing.T) {
	f := &fakeCatalog{
		base: map[cupti.MetricType][]string{cupti.MetricTypeCounter: {"sm__ctas_launched"}},
		err:  errors.New("bounds exceeded"),
	}
	if _, _, err := inventory(context.Background(), f, MetricFilter{}); err == nil {
		t.Fatal("inventory hid a failed submetric listing")
	}
}

func TestQualifySpellings(t *testing.T) {
	for _, tc := range []struct{ base, sub, want string }{
		{"a__b", "a__b.sum", "a__b.sum"},
		{"a__b", "sum", "a__b.sum"},
		{"a__b", ".sum", "a__b.sum"},
		{"a__b", "", "a__b"},
	} {
		if got := qualify(tc.base, tc.sub); got != tc.want {
			t.Errorf("qualify(%q, %q) = %q, want %q", tc.base, tc.sub, got, tc.want)
		}
	}
}

func TestInventoryFiltersBeforeProperties(t *testing.T) {
	for _, tc := range []struct {
		name                string
		filter              MetricFilter
		subCalls, propCalls []string
		total               int
		wantErr             string
	}{
		{"suffix substring", MetricFilter{Match: "avg"}, []string{"sm__one", "sm__two"}, []string{"sm__one.avg"}, 4, ""},
		{"substring absent", MetricFilter{Match: "absent"}, []string{"sm__one", "sm__two"}, nil, 4, ""},
		{"exact", MetricFilter{Names: []string{"sm__one.avg"}}, []string{"sm__one"}, []string{"sm__one.avg"}, 1, ""},
		{"exact already prefixed", MetricFilter{Names: []string{"sm__two_rollup"}}, []string{"sm__two"}, []string{"sm__two_rollup"}, 1, ""},
		{"partial exact", MetricFilter{Names: []string{"sm__one.avg", "sm__one.max"}}, []string{"sm__one"}, []string{"sm__one.avg"}, 0, `metric "sm__one.max" is not reachable`},
	} {
		t.Run(tc.name, func(t *testing.T) {
			f := &fakeCatalog{
				base:  map[cupti.MetricType][]string{cupti.MetricTypeCounter: {"sm__one", "sm__two"}},
				subs:  map[string][]string{"sm__one": {"avg", "sum"}, "sm__two": {".sum", "sm__two_rollup"}},
				props: map[string]RangeMetricProperties{"sm__one.avg": {Dimension: "cycle", Type: cupti.MetricTypeCounter}, "sm__two_rollup": {}},
			}
			got, total, err := inventory(context.Background(), f, tc.filter)
			if tc.wantErr == "" {
				if err != nil || len(got) != len(tc.propCalls) || total != tc.total {
					t.Fatalf("inventory = %v, %v", got, err)
				}
			} else if err == nil || err.Error() != tc.wantErr || got != nil {
				t.Fatalf("inventory = %v, %v, want %q", got, err, tc.wantErr)
			}
			if !slices.Equal(f.subCalls, tc.subCalls) || !slices.Equal(f.propCalls, tc.propCalls) {
				t.Fatalf("submetrics %v and properties %v, want %v and %v", f.subCalls, f.propCalls, tc.subCalls, tc.propCalls)
			}
		})
	}
}

func TestInventoryCancellationBetweenQueries(t *testing.T) {
	f := &fakeCatalog{
		base:  map[cupti.MetricType][]string{cupti.MetricTypeCounter: {"sm__metric"}},
		subs:  map[string][]string{"sm__metric": {"sum", "avg"}},
		props: map[string]RangeMetricProperties{"sm__metric.sum": {}},
	}
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	f.afterProperties = cancel
	got, total, err := inventory(ctx, f, MetricFilter{Match: "sm__metric"})
	if got != nil || total != 0 || !errors.Is(err, context.Canceled) || len(f.propCalls) != 1 {
		t.Fatalf("returned %d metrics out of %d, %v, after %d queries", len(got), total, err, len(f.propCalls))
	}
}

func TestMetricFilterValidation(t *testing.T) {
	for _, filter := range []MetricFilter{
		{Match: "x", Names: []string{"x"}},
		{Names: []string{"x", "x"}},
		{Names: []string{"x", ""}},
		{Names: make([]string, maxFilteredMetrics+1)},
	} {
		if err := filter.validate(); err == nil {
			t.Errorf("accepted invalid filter %+v", filter)
		}
	}
}
