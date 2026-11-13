package main

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"

	"github.com/tmc/lib/nvidia/x/cudaadmit"
	"github.com/tmc/lib/nvidia/x/servecert"
)

// servingCertSettings is the encoding of the settings a certificate binds:
// the precision, which selects the kernels. Settings changed at run time
// through the settings manager are not bound.
func servingCertSettings(precision string) []byte {
	return []byte("precision=" + precision + "\n")
}

// loadServingCert reads the certificate at path, refuses it unless its ID
// is id, and checks that it covers the model configuration in modelPath
// and the settings of precision.
func loadServingCert(path, id, modelPath, precision string) (*servecert.Manifest, error) {
	if id == "" {
		return nil, errors.New("-serve-cert requires -serve-cert-id")
	}
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	m, err := servecert.Load(f, id)
	if err != nil {
		return nil, err
	}
	model, err := os.ReadFile(filepath.Join(modelPath, "config.json"))
	if err != nil {
		return nil, err
	}
	if err := m.Check(servecert.Image{Model: model, Settings: servingCertSettings(precision)}); err != nil {
		return nil, fmt.Errorf("serving certificate %.12s: %w", id, err)
	}
	return m, nil
}

// admitModule admits a module about to load with native image cubin, nil
// if it is loaded from PTX, against the clauses registered in r. With
// -serve-cert, main registers the certificate's clause in
// cudaadmit.Default, which then refuses a module whose cubin the
// certificate does not cover, and one loaded from PTX: what would run is
// not known until the driver compiles it.
func admitModule(r *cudaadmit.Registry, cubin []byte) error {
	if err := r.Admit(cudaadmit.Subject{Point: cudaadmit.Load, Native: cubin}); err != nil {
		return fmt.Errorf("module admission: %w", err)
	}
	return nil
}
