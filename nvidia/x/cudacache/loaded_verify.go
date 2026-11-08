package cudacache

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"

	"github.com/tmc/lib/nvidia/x/cudakernel"
)

// LaunchContract records the execution launch bounds associated with a loaded
// CUDA kernel module.
type LaunchContract struct {
	// BlockThreads specifies the (x, y, z) thread block dimensions.
	BlockThreads [3]uint32

	// DynamicSharedMemBytes specifies the per-block dynamic shared memory in bytes.
	DynamicSharedMemBytes uint32

	// MaxRegisters specifies the maximum registers per thread observed or configured for launch.
	MaxRegisters uint32
}

// LoadedModuleSummary describes the in-memory module image and launch contract
// of a loaded CUDA executable to be verified against a cached [cudakernel.Artifact].
type LoadedModuleSummary struct {
	// Kind is the executable image format (such as [cudakernel.KindPTX] or [cudakernel.KindCUBIN]).
	Kind cudakernel.Kind

	// RawImage is the exact byte payload loaded into the CUDA driver.
	RawImage []byte

	// EntryPoint is the kernel symbol resolved from the loaded module.
	EntryPoint string

	// Target is the SM architecture target of the active device (for example "sm_121a").
	Target string

	// Launch records the launch configuration contract bound to the loaded module.
	Launch LaunchContract
}

// LoadVerificationReport summarizes the verification of a [LoadedModuleSummary]
// against a cached [cudakernel.Artifact] and records whether a bucket fallback
// artifact was activated.
type LoadVerificationReport struct {
	// Verified reports whether the loaded module matched the cached artifact contract.
	Verified bool

	// CacheKey is the cache lookup key when verified via [Cache.GetAndVerifyLoaded].
	CacheKey string

	// ExpectedDigest is the SHA-256 hex digest of the cached artifact payload.
	ExpectedDigest string

	// LoadedDigest is the SHA-256 hex digest of LoadedModuleSummary.RawImage.
	LoadedDigest string

	// EntryPoint is the verified or expected kernel symbol name.
	EntryPoint string

	// Target is the verified target architecture.
	Target string

	// UsedFallback reports whether ActiveArtifact was switched to a validated fallback artifact.
	UsedFallback bool

	// ActiveArtifact is the verified cached artifact on success, or the validated fallback
	// artifact when verification fails and a valid fallback is supplied.
	ActiveArtifact *cudakernel.Artifact

	// Reason records the verification failure message when Verified is false.
	Reason string
}

// VerifyLoadedArtifact checks that loaded matches the cryptographic digest,
// artifact kind, entry point symbol, target compatibility, and JIT launch bounds
// of cached.
//
// Byte tampering, kind/symbol mismatches, and launch-bound violations wrap
// [ErrCorruptArtifact]. Target architecture incompatibilities wrap
// [ErrIncompatibleTarget].
func VerifyLoadedArtifact(cached *cudakernel.Artifact, loaded LoadedModuleSummary) (LoadVerificationReport, error) {
	var report LoadVerificationReport
	if len(loaded.RawImage) > 0 {
		sum := sha256.Sum256(loaded.RawImage)
		report.LoadedDigest = hex.EncodeToString(sum[:])
	}
	if cached != nil {
		report.ExpectedDigest = cached.Digest()
		report.EntryPoint = cached.EntryPoint()
		report.Target = cached.Target()
	}
	if loaded.Target != "" {
		report.Target = loaded.Target
	}

	if err := cached.Validate(); err != nil {
		verr := fmt.Errorf("%w: invalid cached artifact: %w", ErrCorruptArtifact, err)
		report.Reason = verr.Error()
		return report, verr
	}

	if len(loaded.RawImage) == 0 {
		verr := fmt.Errorf("%w: loaded module raw image is empty", ErrCorruptArtifact)
		report.Reason = verr.Error()
		return report, verr
	}

	if report.LoadedDigest != report.ExpectedDigest {
		verr := fmt.Errorf("%w: loaded digest %s does not match cached digest %s", ErrCorruptArtifact, report.LoadedDigest, report.ExpectedDigest)
		report.Reason = verr.Error()
		return report, verr
	}

	if loaded.Kind != cached.Kind() {
		verr := fmt.Errorf("%w: loaded kind %s does not match cached kind %s", ErrCorruptArtifact, loaded.Kind, cached.Kind())
		report.Reason = verr.Error()
		return report, verr
	}

	if loaded.EntryPoint != cached.EntryPoint() {
		verr := fmt.Errorf("%w: loaded entry point %q does not match cached entry point %q", ErrCorruptArtifact, loaded.EntryPoint, cached.EntryPoint())
		report.Reason = verr.Error()
		return report, verr
	}

	if loaded.Target != "" {
		if err := cached.ValidateTarget(loaded.Target); err != nil {
			verr := fmt.Errorf("%w: %w", ErrIncompatibleTarget, err)
			report.Reason = verr.Error()
			return report, verr
		}
	}

	jit := cached.JITOptions()
	if jit.ThreadsPerBlock > 0 {
		threads := uint64(loaded.Launch.BlockThreads[0]) *
			uint64(loaded.Launch.BlockThreads[1]) *
			uint64(loaded.Launch.BlockThreads[2])
		if threads != uint64(jit.ThreadsPerBlock) {
			verr := fmt.Errorf("%w: loaded block threads (%d*%d*%d=%d) do not match cached JIT threads_per_block %d",
				ErrCorruptArtifact,
				loaded.Launch.BlockThreads[0],
				loaded.Launch.BlockThreads[1],
				loaded.Launch.BlockThreads[2],
				threads,
				jit.ThreadsPerBlock,
			)
			report.Reason = verr.Error()
			return report, verr
		}
	}

	if jit.MaxRegisters > 0 && loaded.Launch.MaxRegisters > jit.MaxRegisters {
		verr := fmt.Errorf("%w: loaded max_registers %d exceeds cached JIT max_registers %d",
			ErrCorruptArtifact,
			loaded.Launch.MaxRegisters,
			jit.MaxRegisters,
		)
		report.Reason = verr.Error()
		return report, verr
	}

	report.Verified = true
	report.ActiveArtifact = cached
	return report, nil
}

// GetAndVerifyLoaded retrieves the artifact for key from c and verifies loaded
// against it via [VerifyLoadedArtifact].
//
// If retrieval or verification fails and fallback is a valid [cudakernel.Artifact],
// the returned [LoadVerificationReport] sets UsedFallback to true and ActiveArtifact
// to fallback alongside the non-nil verification error so the caller can dispatch
// the fallback bucket while logging the mismatch reason.
func (c *Cache) GetAndVerifyLoaded(ctx context.Context, key string, loaded LoadedModuleSummary, fallback *cudakernel.Artifact) (LoadVerificationReport, error) {
	var report LoadVerificationReport
	report.CacheKey = key
	if len(loaded.RawImage) > 0 {
		sum := sha256.Sum256(loaded.RawImage)
		report.LoadedDigest = hex.EncodeToString(sum[:])
	}
	report.EntryPoint = loaded.EntryPoint
	report.Target = loaded.Target

	if c == nil {
		err := errors.New("cudacache: nil cache")
		report.Reason = err.Error()
		applyFallback(&report, fallback)
		return report, err
	}

	cached, err := c.GetArtifact(ctx, key)
	if err != nil {
		report.Reason = err.Error()
		applyFallback(&report, fallback)
		return report, err
	}

	report, err = VerifyLoadedArtifact(cached, loaded)
	report.CacheKey = key
	if err != nil {
		applyFallback(&report, fallback)
		return report, err
	}
	return report, nil
}

func applyFallback(report *LoadVerificationReport, fallback *cudakernel.Artifact) {
	if fallback != nil && fallback.Validate() == nil {
		report.UsedFallback = true
		report.ActiveArtifact = fallback
	}
}
