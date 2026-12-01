# Gauge calibration

Run the Go workspace's `gaugecal` command with the trace on stdin.

```sh
go run github.com/tmc/lib/nvidia/x/cmd/gaugecal < trace.json > report.json
```

Choose one fixed reference workload before capture. For GB10, collect device
event times in microseconds with the host quiet. Save the raw ABBA blocks as
`abba_blocks` using the `A1`, `B1`, `B2`, and `A2` fields from
`timing.Block`. For M4 Max, use IOReport energy deltas from the same rail in
millijoules. An observed zero energy delta is valid. Device event times must
be positive. Record the capture command, workload, device, clock or rail, and
cadence with the raw trace. An integrated powersample total cannot reconstruct
the time series. Keep any powermetrics fallback separate from IOReport data.

```json
{
  "source": "m4max-ioreport",
  "effect": 0.40,
  "reference": 1.25,
  "sessions": [
    [{"a1": 1.24, "a2": 1.25}, {"a1": 1.25, "a2": 1.24}],
    [{"a1": 1.25, "a2": 1.26}, {"a1": 1.26, "a2": 1.25}]
  ],
  "series": {"interval_seconds": 0.1, "values": [1.25, 1.26, 1.24]}
}
```

Use source `gb10-abba` for GB10. Each session starts after a cold restart
and has the same number of consecutive A-A pairs. Supply an independently
fixed effect magnitude and reference magnitude in the same units as the A-A
measurements. The effect normalizes GRR and the reference normalizes MRE.
Omit either if the capture lacks it. ABBA data are a separate record from
the genuine back-to-back A-A pairs used for Gauge R&R.

The example shows the format with a short series. For a full sweep, record at
least 900 uninterrupted seconds in equal 0.1 s windows. Do not fill gaps or
join across restarts. The report includes the number of adjacent block-mean
differences available at each averaging time. At 300 s a 15-minute capture
has only two differences. The candidate knee is the strict interior minimum
of the sampled Allan variance. Ties, a minimum at the boundary, or absent
measurements leave it unresolved. The report gives point estimates and
compares them with the Week 1 predictions. It does not calculate confidence
intervals. The input hash binds the report to the provided trace. The source
field records the caller's declaration.
