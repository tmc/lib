package modelceiling

import (
	"cmp"
	"slices"
)

// An OpRate is one op's model bytes per step against its device time.
type OpRate struct {
	Op      string  `json:"op"`
	Bytes   uint64  `json:"model_bytes_per_step"`
	Nanos   float64 `json:"device_ns_per_step"`
	GBps    float64 `json:"model_gbps"`
	Percent float64 `json:"pct_of_streaming_read"`
}

// Rates divides each op's bytes in row by its device time per step.
// nanos maps op name to device nanoseconds per step. Ops absent from nanos,
// or with no time, are returned in missing, with their bytes.
func (r *Report) Rates(row Row, nanos map[string]float64) (rates []OpRate, missing []OpBytes, err error) {
	for _, o := range row.Ops {
		ns, ok := nanos[o.Op]
		if !ok || !(ns > 0) {
			missing = append(missing, o)
			continue
		}
		rate, err := r.Rate(o.Op, o.Bytes, ns)
		if err != nil {
			return nil, nil, err
		}
		rates = append(rates, rate)
	}
	slices.SortFunc(rates, func(a, b OpRate) int { return cmp.Compare(a.Op, b.Op) })
	return rates, missing, nil
}

// Rate returns the rate at which bytes were read in nanos nanoseconds, in
// GB/s and as a percentage of the rate r's bandwidth record allows. One
// GB/s is one byte per nanosecond.
func (r *Report) Rate(op string, bytes uint64, nanos float64) (OpRate, error) {
	m, err := newModel(r.Record)
	if err != nil {
		return OpRate{}, err
	}
	floor, err := floorNs(m, op, bytes)
	if err != nil {
		return OpRate{}, err
	}
	return OpRate{
		Op:      op,
		Bytes:   bytes,
		Nanos:   nanos,
		GBps:    float64(bytes) / nanos,
		Percent: 100 * floor / nanos,
	}, nil
}
