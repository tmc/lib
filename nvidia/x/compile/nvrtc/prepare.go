package nvrtc

import (
	"fmt"
	rawnvrtc "github.com/tmc/lib/nvidia/nvrtc"
	"github.com/tmc/lib/nvidia/x/cuda/kernel"
	"maps"
	"reflect"
)

// CompilerIdentity identifies NVRTC's loaded image. Qualified reports whether
// Image is bound to the loaded library rather than just its path; when it is
// not, Reason says why.
type CompilerIdentity struct {
	Major, Minor int32
	Path, Image  string
	Qualified    bool
	Reason       string
}

// Identity describes resolved inputs. Key is opaque; only Reusable permits
// retained reuse. Options preserves order and includes the target architecture.
// Dependency scanning is conservative, not proof of arbitrary preprocessing.
type Identity struct {
	Version      int
	Key          string
	Reusable     bool
	Reason       string
	Output       OutputKind
	Options      []string
	JIT          kernel.JITOptions
	Compiler     CompilerIdentity
	Dependencies []kernel.Dependency
}

// Prepared owns copied compilation inputs. Its zero value is not usable.
// External files are revalidated before and after compilation.
type Prepared struct {
	src         string
	raw, cfg    options
	sourceFlags []string
	identity    Identity
	compiler    func() (CompilerIdentity, error)
	preflight   *compileCachePreflight
}

// Prepare resolves Compile's inputs without compiling. It loads NVRTC but does
// not require a CUDA device. It may install bundled headers when requested.
func Prepare(src string, opts ...Option) (*Prepared, error) {
	return prepare(src, currentCompilerIdentity, opts...)
}

func currentCompilerIdentity() (CompilerIdentity, error) {
	major, minor, err := rawnvrtc.Version()
	if err != nil {
		return CompilerIdentity{}, fmt.Errorf("nvrtcx: compiler version: %w", err)
	}
	path := rawnvrtc.Path()
	image, reason, err := loadedCompilerIdentity(path)
	return CompilerIdentity{Major: major, Minor: minor, Path: path, Image: image, Qualified: image != "", Reason: reason}, err
}

func copyOptions(o options) options {
	o.flags = append([]string(nil), o.flags...)
	o.expressions = append([]string(nil), o.expressions...)
	o.headers = maps.Clone(o.headers)
	return o
}

// Identity returns a copy of the resolved identity.
func (p *Prepared) Identity() Identity {
	id := p.identity
	id.Options = append([]string(nil), id.Options...)
	id.Dependencies = append([]kernel.Dependency(nil), id.Dependencies...)
	return id
}

// Revalidate resolves the original inputs again, including include search-path
// winners. Call immediately before publishing or reusing retained images.
// Files can change after this check; no filesystem lock is held.
func (p *Prepared) Revalidate() error {
	if p == nil || p.compiler == nil {
		return fmt.Errorf("nvrtcx: uninitialized preparation")
	}
	fresh, err := prepare(p.src, p.compiler, func(o *options) { *o = copyOptions(p.raw) })
	if err != nil {
		return err
	}
	if !reflect.DeepEqual(p.identity, fresh.identity) {
		return fmt.Errorf("nvrtcx: compilation inputs changed after preparation")
	}
	if p.preflight != nil {
		return p.preflight.verify(p.preflight.path, p.preflight.identity)
	}
	return nil
}

// Compile compiles prepared inputs, refusing results if inputs changed.
func (p *Prepared) Compile() (*CompiledModule, error) {
	if err := p.Revalidate(); err != nil {
		return nil, err
	}
	return p.compile()
}
