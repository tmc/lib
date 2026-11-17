package hotswap

import (
	"context"
	"crypto/sha256"
	"errors"
	"fmt"
	cudakernel "github.com/tmc/lib/nvidia/x/cuda/kernel"
	"path/filepath"
	"reflect"
)

// moduleNamed returns the registered module called name, or nil.
func (s *Service) moduleNamed(name string) *Module {
	s.modules.mu.RLock()
	defer s.modules.mu.RUnlock()
	return s.modules.entries[name]
}

// moduleSnapshot returns the registered modules by name.
func (s *Service) moduleSnapshot() map[string]*Module {
	s.modules.mu.RLock()
	defer s.modules.mu.RUnlock()
	modules := make(map[string]*Module, len(s.modules.entries))
	for name, m := range s.modules.entries {
		modules[name] = m
	}
	return modules
}

// SetWatchFiles sets or disables watching of the module's compile unit. A nil
// paths disables it. Otherwise paths names, in order, the disk file of each
// ModuleFile of the selected source. Service.Watch then follows all of them
// and the tracked headers of the last compilation, and on a change to any one
// reads every file and pushes the whole unit through Module.Push under the
// label "watch: " followed by the first path. Paths are made absolute. This
// advances ConfigRevision without compiling, loading or selecting code.
func (m *Module) SetWatchFiles(paths []string, label string) (State, error) {
	if m == nil {
		return State{}, errors.New("set watch files: nil module")
	}
	s := m.service
	var files []string
	for _, path := range paths {
		file, err := filepath.Abs(path)
		if err != nil {
			return State{}, err
		}
		if _, err := readWatchFile(file); err != nil {
			return State{}, fmt.Errorf("set watch files: %w", err)
		}
		files = append(files, file)
	}
	s.mutations.Lock()
	defer s.mutations.Unlock()
	var watch *WatchPaths
	if paths != nil {
		s.mu.Lock()
		input, ok := s.watch.inputs[m.name]
		n := len(m.source.Files)
		s.mu.Unlock()
		if len(files) != n {
			return State{}, fmt.Errorf("set watch files: %d paths for a compile unit of %d files", len(files), n)
		}
		if !ok {
			return State{}, errors.New("set watch files: compiler inputs are unavailable")
		}
		if _, err := watchDependencies(input); err != nil {
			return State{}, err
		}
		watch = &WatchPaths{SourceFile: files[0]}
	}
	state, err := s.setSettingsLocked(m.name, label, func(c *kernelSettings) { c.watch, m.watchFiles = watch, files })
	if err == nil {
		s.mu.Lock()
		s.watchChangedLocked()
		s.mu.Unlock()
	}
	return state, err
}

// pushWatchedModule reads the whole compile unit and pushes it when the
// unit or a tracked header differs from the last attempt.
func (s *Service) pushWatchedModule(ctx context.Context, kernel watchedKernel, last map[string][32]byte, notify func(string, *PushResult, error) error) error {
	m := kernel.module
	s.mu.Lock()
	current := reflect.DeepEqual(m.watchFiles, kernel.files) && len(kernel.files) != 0 && !s.closed && s.poison == nil
	s.mu.Unlock()
	if !current {
		return nil
	}
	source := ModuleSource{Files: make([]ModuleFile, len(kernel.files))}
	var readErr error
	for i, file := range kernel.files {
		data, err := readWatchFile(file)
		if err != nil {
			readErr = errors.Join(readErr, err)
			data = []byte("missing: " + err.Error())
		}
		source.Files[i] = ModuleFile{Name: file, Code: string(data)}
	}
	deps := append([]cudakernel.Dependency(nil), kernel.deps...)
	for i := range deps {
		data, err := readWatchFile(deps[i].Path)
		if err != nil {
			deps[i].Digest = "missing: " + err.Error()
		} else {
			deps[i].Digest = fmt.Sprintf("%x", sha256.Sum256(data))
		}
	}
	// The fingerprint is of the translation unit, as for a kernel's source:
	// Watch seeds it from the last compiled unit, so files that already hold
	// the selected source cause no Push.
	unit, _ := source.unit()
	digest := watchFingerprint([]byte(unit), deps)
	if digest == last[kernel.name] {
		return nil
	}
	last[kernel.name] = digest
	var result *PushResult
	var err error
	if readErr != nil {
		state, _ := s.Status(kernel.name)
		result = &PushResult{State: state, Selected: state, Report: Report{Task: kernel.name, Candidate: "watch", Outcome: OutcomeHarnessError}}
		err = s.finishPush(result, fmt.Errorf("watch source: %w", readErr), false)
	} else {
		result, err = m.Push(ctx, source, "watch: "+kernel.files[0])
		// A successful compilation may discover new headers. Use its complete
		// input identity before restarting scans, avoiding a duplicate Push.
		s.mu.Lock()
		input := s.watch.inputs[kernel.name]
		s.mu.Unlock()
		if input.source.Code == unit {
			if deps, depErr := watchDependencies(input); depErr == nil {
				last[kernel.name] = watchFingerprint([]byte(unit), deps)
			}
		}
	}
	if notify != nil {
		if notifyErr := notify(kernel.name, result, err); notifyErr != nil {
			return notifyErr
		}
	}
	return s.available()
}
