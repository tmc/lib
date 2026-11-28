package cuptix

import (
	"context"
	"errors"
	"fmt"
	"sort"
	"strings"

	"github.com/tmc/lib/nvidia/cupti"
	"github.com/tmc/lib/nvidia/x/cuda"
)

// MetricInfo describes one metric a device offers. It is a definition, not a
// measurement: CUPTI listing a metric does not prove that collecting it is
// permitted, that it schedules with other metrics, or that it fits a pass
// budget. Additive follows the rule in additiveMetric, so a listed metric that
// is not additive must not be summed across ranges.
type MetricInfo struct {
	Name        string
	Base        string
	Unit        string
	Description string
	Type        cupti.MetricType
	Additive    bool
}

// reachableBounds keeps the native inventory queries bounded. A chip offering
// more than this fails rather than returning a partial inventory that would
// read as a complete one.
const (
	maxMetricNames = 1 << 16
	maxMetricBytes = 512
)

// Reachable lists every metric dev's chip offers, sorted by name. It expands
// each base metric into the submetrics CUPTI reports for it rather than
// appending rollup suffixes, because not every base supports the same ones.
//
// It reads properties for every metric the chip defines. Use ReachableFiltered
// for targeted queries.
//
// The result is an inventory for choosing metrics, not a collectable set:
// asking for all of them at once would exceed any sane pass budget, since each
// scheduling group costs a replay pass. Pass the names you want to Config, or
// name them through Resolve, and let New report the pass count.
func Reachable(dev *cuda.Device) ([]MetricInfo, error) {
	metrics, _, err := ReachableFiltered(context.Background(), dev, MetricFilter{})
	return metrics, err
}

// MetricFilter selects one literal substring or a list of exact metric names.
// The zero value selects the full catalog.
type MetricFilter struct {
	Match string
	Names []string
}

// ReachableFiltered inventories the selected metrics, sorted by name. Exact
// names must all be reachable and are limited to 128 property queries. The
// count is the full catalog size for substring selections and unfiltered
// inventories, or the number of requested exact names. Cancellation is checked
// between CUPTI calls. An in-flight CUPTI call must return first.
func ReachableFiltered(ctx context.Context, dev *cuda.Device, filter MetricFilter) ([]MetricInfo, int, error) {
	if err := filter.validate(); err != nil {
		return nil, 0, err
	}
	if err := ctx.Err(); err != nil {
		return nil, 0, err
	}
	if dev == nil {
		return nil, 0, errors.New("cuptibench: nil device")
	}
	var primary *cuda.Context
	if err := dev.WithContext(func() error {
		c, e := dev.PrimaryContext()
		if e != nil {
			return e
		}
		primary = c
		return nil
	}); err != nil {
		return nil, 0, err
	}
	var out []MetricInfo
	var total int
	err := primary.Run(func() (err error) {
		if err := ctx.Err(); err != nil {
			return err
		}
		chip, err := DeviceChipName(uint32(dev.Ordinal()))
		if err != nil {
			return err
		}
		if err := ctx.Err(); err != nil {
			return err
		}
		availability, err := RangeCounterAvailability(dev, 1<<20)
		if err != nil {
			return err
		}
		if err := ctx.Err(); err != nil {
			return err
		}
		catalog, err := NewCatalog(chip, availability)
		if err != nil {
			return err
		}
		defer func() {
			if cleanup := catalog.Close(); cleanup != nil && err == nil {
				err = cleanup
			}
		}()
		out, total, err = inventory(ctx, catalog, filter)
		return err
	})
	if err != nil {
		return nil, 0, err
	}
	return out, total, nil
}

// lister is the part of cuptirange.Catalog inventory needs, so the walk can be
// tested without a device.
type lister interface {
	BaseMetrics(kind cupti.MetricType, maxNames, maxNameBytes int) ([]string, error)
	SubMetrics(name string, kind cupti.MetricType, maxNames, maxNameBytes int) ([]string, error)
	Properties(name string, maxStringBytes int) (RangeMetricProperties, error)
}

const maxFilteredMetrics = 128

func (f MetricFilter) validate() error {
	if f.Match != "" && len(f.Names) != 0 {
		return errors.New("metric substring and exact names are mutually exclusive")
	}
	if len(f.Names) > maxFilteredMetrics {
		return fmt.Errorf("at most %d exact metric names are supported", maxFilteredMetrics)
	}
	seen := make(map[string]bool, len(f.Names))
	for _, name := range f.Names {
		if name == "" || len(name) > maxMetricBytes || strings.ContainsAny(name, " ,\t\r\n") || seen[name] {
			return fmt.Errorf("invalid or duplicate exact metric name %q", name)
		}
		seen[name] = true
	}
	return nil
}

func inventory(ctx context.Context, catalog lister, filter MetricFilter) ([]MetricInfo, int, error) {
	names, bases := make(map[string]bool), make(map[string]bool)
	for _, name := range filter.Names {
		names[name] = true
		// Every spelling accepted by qualify starts with its base.
		for i := 1; i <= len(name); i++ {
			bases[name[:i]] = true
		}
	}
	var out []MetricInfo
	seen := make(map[string]bool)
	for kind := cupti.MetricTypeCounter; kind < cupti.MetricTypeCount; kind++ {
		if err := ctx.Err(); err != nil {
			return nil, 0, err
		}
		base, err := catalog.BaseMetrics(kind, maxMetricNames, maxMetricBytes)
		if err != nil {
			return nil, 0, fmt.Errorf("cuptibench: list base metrics for type %d: %w", kind, err)
		}
		for _, b := range base {
			if len(names) != 0 && !bases[b] {
				continue
			}
			if err := ctx.Err(); err != nil {
				return nil, 0, err
			}
			subs, err := catalog.SubMetrics(b, kind, maxMetricNames, maxMetricBytes)
			if err != nil {
				return nil, 0, fmt.Errorf("cuptibench: list submetrics of %q: %w", b, err)
			}
			for _, sub := range subs {
				name := qualify(b, sub)
				if seen[name] || (len(names) != 0 && !names[name]) {
					continue
				}
				seen[name] = true
				if !strings.Contains(name, filter.Match) {
					continue
				}
				if err := ctx.Err(); err != nil {
					return nil, 0, err
				}
				prop, err := catalog.Properties(name, 1<<20)
				if err != nil {
					return nil, 0, fmt.Errorf("cuptibench: metric properties for %q: %w", name, err)
				}
				unit := prop.Dimension
				if unit == "" {
					unit = "unknown"
				}
				out = append(out, MetricInfo{
					Name: name, Base: b, Unit: unit, Description: prop.Description,
					Type: prop.Type, Additive: additiveMetric(name, unit, prop.Type),
				})
			}
		}
	}
	if err := ctx.Err(); err != nil {
		return nil, 0, err
	}
	for _, name := range filter.Names {
		if !seen[name] {
			return nil, 0, fmt.Errorf("metric %q is not reachable", name)
		}
	}
	sort.Slice(out, func(i, j int) bool { return out[i].Name < out[j].Name })
	return out, len(seen), nil
}

// qualify joins a base metric and one of its submetrics. CUPTI reports
// submetrics either fully qualified or as the trailing rollup alone, so this
// uses what was returned instead of assuming one form.
func qualify(base, sub string) string {
	if sub == "" {
		return base
	}
	if len(sub) > len(base) && sub[:len(base)] == base {
		return sub
	}
	if sub[0] == '.' {
		return base + sub
	}
	return base + "." + sub
}
