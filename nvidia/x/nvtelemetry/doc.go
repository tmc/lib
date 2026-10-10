// Package nvtelemetry acquires hardware telemetry readings from NVIDIA GPUs
// using NVML and records bounded JSONL streams for replay and window summaries.
//
// Readings are mapped to canonical units (percent, bytes, milliwatts,
// millijoules, Celsius, MHz, and clock event reasons) with explicit evidence
// classification and unavailable reasons. Fake and scripted samplers are
// provided for deterministic testing without physical hardware.
package nvtelemetry
