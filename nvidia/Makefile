# Checks over the generated packages: provenance portability, the API
# availability changelog, and the version decision. None of these is a
# runtime, ABI or hardware qualification gate.
CUDA_API_BASELINE ?=
VERSION_BASELINE ?=
VERSION_REF ?=
VERSION_EXPORTS ?=
VERSION_ARTIFACTS ?=
VERSION_PROFILE ?=
VERSION_DECISION ?=
VERSION_FIRST_RELEASE ?= false

.PHONY: provenance-check cuda-api-check version-check

provenance-check:
	go run ./internal/cmd/provenancecheck

cuda-api-check:
	go run ./internal/cmd/cudachangelog -check $(if $(CUDA_API_BASELINE),-baseline '$(CUDA_API_BASELINE)')

version-check:
	go run ./internal/cmd/versioncheck -baseline '$(VERSION_BASELINE)' -baseline-ref '$(VERSION_REF)' -baseline-exports '$(VERSION_EXPORTS)' -artifacts '$(VERSION_ARTIFACTS)' -profile '$(VERSION_PROFILE)' -first-release=$(VERSION_FIRST_RELEASE) $(if $(VERSION_DECISION),-decision '$(VERSION_DECISION)')
