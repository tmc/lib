package cuptix

// PMSample represents one decoded hardware Performance Monitor (PM) counter observation.

// PMReader provides a streaming reader interface over decoded PM samples.

// SamplerConfig specifies high-level configuration for hardware PM counter sampling.

// NewPMReader creates a streaming PM counter reader over decoded samples.

// DecodeMockPMSamples decodes a serialized PM sample fixture for offline testing.
func DecodeMockPMSamples(data []byte) ([]PMSample, error) {
	return DecodeMockCounterData(data)
}

// EncodeMockPMSamples encodes PM samples into a portable fixture.
func EncodeMockPMSamples(samples []PMSample) ([]byte, error) {
	return EncodeMockCounterData(samples)
}
