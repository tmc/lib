package main

import "errors"

var errTPGPUVisSamplerQuarantined = errors.New("TP serving quarantined: GPUVis sampler still owned native state")

// serveTPGPUVisSampler is owned by the serialized TP step. Once quarantined,
// serving stays disabled even if shutdown later releases the sampler.
type serveTPGPUVisSampler struct {
	close       func() (released bool, err error)
	quarantined error
}

func (s *serveTPGPUVisSampler) quarantine(cause error, close func() (bool, error)) error {
	s.close = close
	s.quarantined = errors.Join(errTPGPUVisSamplerQuarantined, cause)
	return s.quarantined
}

func (s *serveTPGPUVisSampler) retry() error {
	if s.close == nil {
		return nil
	}
	released, err := s.close()
	if released {
		s.close = nil
		return err
	}
	return errors.Join(s.quarantined, err)
}
