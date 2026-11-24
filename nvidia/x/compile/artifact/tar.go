package artifact

import (
	"archive/tar"
	"errors"
	"fmt"
	"io"
	"os"
	"path"
	"path/filepath"
	"slices"
	"strings"
)

var (
	// ErrUnsafePath reports a tar member or link target that escapes its target directory.
	ErrUnsafePath = errors.New("artifact: unsafe path")

	// ErrExtractTooLarge reports that extracting a tar archive would exceed the configured byte limit.
	ErrExtractTooLarge = errors.New("artifact: extracted size exceeds limit")
)

// CacheRoot pairs a named source directory and target directory for multi-root
// bundling and readiness checks.
type CacheRoot struct {
	Name       string
	SourceRoot string
	TargetRoot string
	Optional   bool
}

// PackRoots archives each root in roots into a dedicated bundleDir and returns
// the sealed Manifest and 64-hex-character ArtifactID for bundleDir.
//
// The primary root (roots[0]) is archived as "artifact.tar"; each subsequent
// root is archived as "<root.Name>.tar". PackRoots rejects bundleDir when it is
// equal to or inside any SourceRoot, or when bundleDir already contains
// unexpected files. Optional roots that do not exist produce an empty tar
// archive. Symlinks inside source roots are skipped.
func PackRoots(roots []CacheRoot, bundleDir string, kind SourceKind, chunkSize int64) (*Manifest, string, error) {
	if len(roots) == 0 {
		return nil, "", errors.New("artifact: at least one cache root is required")
	}
	if bundleDir == "" {
		return nil, "", errors.New("artifact: bundle directory cannot be empty")
	}
	if chunkSize == 0 {
		chunkSize = DefaultChunkSize
	}

	type archiveSpec struct {
		tarName string
		root    CacheRoot
	}
	specs := make([]archiveSpec, 0, len(roots))
	seenNames := make(map[string]struct{}, len(roots))
	for i, r := range roots {
		var tarName string
		if i == 0 {
			tarName = "artifact.tar"
		} else {
			if r.Name == "" {
				return nil, "", fmt.Errorf("artifact: secondary root %d has empty name", i)
			}
			tarName = r.Name + ".tar"
		}
		if filepath.Base(tarName) != tarName || strings.ContainsAny(tarName, `/\`) || tarName == "." || tarName == ".." {
			return nil, "", fmt.Errorf("%w: invalid archive name %q", ErrUnsafePath, tarName)
		}
		if _, dup := seenNames[tarName]; dup {
			return nil, "", fmt.Errorf("artifact: duplicate archive name %q", tarName)
		}
		seenNames[tarName] = struct{}{}
		specs = append(specs, archiveSpec{tarName: tarName, root: r})
	}

	absBundle, err := filepath.Abs(bundleDir)
	if err != nil {
		return nil, "", fmt.Errorf("artifact: resolve bundle dir: %w", err)
	}
	resolvedBundle := resolveBestEffort(absBundle)

	resolvedSources := make([]string, len(specs))
	for i, sp := range specs {
		if sp.root.SourceRoot == "" {
			return nil, "", fmt.Errorf("artifact: root %q has empty source root", sp.root.Name)
		}
		absSrc, err := filepath.Abs(sp.root.SourceRoot)
		if err != nil {
			return nil, "", fmt.Errorf("artifact: resolve source root %q: %w", sp.root.SourceRoot, err)
		}
		resSrc := resolveBestEffort(absSrc)
		if isSameOrSubpath(resSrc, resolvedBundle) {
			return nil, "", fmt.Errorf("%w: bundle directory %q must not be inside source root %q", ErrUnsafePath, bundleDir, sp.root.SourceRoot)
		}

		info, err := os.Stat(absSrc)
		if err != nil {
			if os.IsNotExist(err) && sp.root.Optional && i > 0 {
				resolvedSources[i] = ""
				continue
			}
			return nil, "", fmt.Errorf("artifact: stat source root %q: %w", sp.root.SourceRoot, err)
		}
		if !info.IsDir() {
			return nil, "", fmt.Errorf("artifact: source root is not a directory: %s", absSrc)
		}
		canonSrc, err := filepath.EvalSymlinks(absSrc)
		if err != nil {
			return nil, "", fmt.Errorf("artifact: canonicalize source root %q: %w", absSrc, err)
		}
		resolvedSources[i] = canonSrc
	}

	if err := os.MkdirAll(absBundle, 0o755); err != nil {
		return nil, "", fmt.Errorf("artifact: create bundle dir: %w", err)
	}
	existing, err := os.ReadDir(absBundle)
	if err != nil {
		return nil, "", fmt.Errorf("artifact: read bundle dir: %w", err)
	}
	for _, entry := range existing {
		if _, allowed := seenNames[entry.Name()]; !allowed {
			return nil, "", fmt.Errorf("artifact: bundle directory must be dedicated; unexpected entry %q", entry.Name())
		}
	}
	for _, sp := range specs {
		tarPath := filepath.Join(absBundle, sp.tarName)
		if err := os.Remove(tarPath); err != nil && !os.IsNotExist(err) {
			return nil, "", fmt.Errorf("artifact: remove prior archive %s: %w", tarPath, err)
		}
	}

	for i, sp := range specs {
		tarPath := filepath.Join(absBundle, sp.tarName)
		if err := writeTarArchive(tarPath, resolvedSources[i]); err != nil {
			return nil, "", err
		}
	}

	return BuildManifest(absBundle, kind, chunkSize)
}

func writeTarArchive(tarPath, sourceRoot string) error {
	f, err := os.OpenFile(tarPath, os.O_CREATE|os.O_WRONLY|os.O_TRUNC, 0o644)
	if err != nil {
		return fmt.Errorf("artifact: create tar %s: %w", tarPath, err)
	}
	tw := tar.NewWriter(f)
	closeErr := func(err error) error {
		_ = tw.Close()
		_ = f.Close()
		return err
	}

	if sourceRoot != "" {
		type tarEntry struct {
			rel  string
			full string
		}
		var entries []tarEntry
		if err := collectRegularFiles(sourceRoot, sourceRoot, func(rel, full string) {
			entries = append(entries, tarEntry{rel: rel, full: full})
		}); err != nil {
			return closeErr(err)
		}
		slices.SortFunc(entries, func(a, b tarEntry) int {
			return strings.Compare(a.rel, b.rel)
		})

		for _, e := range entries {
			info, err := os.Stat(e.full)
			if err != nil {
				return closeErr(fmt.Errorf("artifact: stat %s: %w", e.full, err))
			}
			hdr := &tar.Header{
				Typeflag: tar.TypeReg,
				Name:     e.rel,
				Size:     info.Size(),
				Mode:     int64(info.Mode().Perm()),
				ModTime:  info.ModTime(),
			}
			if err := tw.WriteHeader(hdr); err != nil {
				return closeErr(fmt.Errorf("artifact: write tar header %s: %w", e.rel, err))
			}
			src, err := os.Open(e.full)
			if err != nil {
				return closeErr(fmt.Errorf("artifact: open %s: %w", e.full, err))
			}
			_, copyErr := io.Copy(tw, io.LimitReader(src, info.Size()))
			_ = src.Close()
			if copyErr != nil {
				return closeErr(fmt.Errorf("artifact: write tar body %s: %w", e.rel, copyErr))
			}
		}
	}

	if err := tw.Close(); err != nil {
		_ = f.Close()
		return fmt.Errorf("artifact: close tar writer %s: %w", tarPath, err)
	}
	if err := f.Close(); err != nil {
		return fmt.Errorf("artifact: close tar file %s: %w", tarPath, err)
	}
	return nil
}

// ExtractTar extracts a tar stream from r into targetDir after validating every
// entry against path traversal, absolute paths, symlink/hardlink escapes,
// special device entries, and an optional cumulative byte limit (maxBytes > 0).
func ExtractTar(r io.Reader, targetDir string, maxBytes int64) error {
	if r == nil {
		return errors.New("artifact: nil tar reader")
	}
	if targetDir == "" {
		return errors.New("artifact: target directory cannot be empty")
	}
	if maxBytes < 0 {
		return fmt.Errorf("artifact: negative maxBytes %d", maxBytes)
	}

	if err := os.MkdirAll(targetDir, 0o755); err != nil {
		return fmt.Errorf("artifact: create target dir: %w", err)
	}
	absTarget, err := filepath.Abs(targetDir)
	if err != nil {
		return fmt.Errorf("artifact: resolve target dir: %w", err)
	}
	canonTarget, err := filepath.EvalSymlinks(absTarget)
	if err != nil {
		return fmt.Errorf("artifact: canonicalize target dir: %w", err)
	}

	tr := tar.NewReader(r)
	var written int64

	for {
		hdr, err := tr.Next()
		if errors.Is(err, io.EOF) {
			break
		}
		if err != nil {
			return fmt.Errorf("artifact: read tar header: %w", err)
		}

		if hdr.Typeflag == tar.TypeXHeader || hdr.Typeflag == tar.TypeXGlobalHeader ||
			hdr.Typeflag == tar.TypeGNULongName || hdr.Typeflag == tar.TypeGNULongLink {
			continue
		}

		cleanRel, err := validateTarMemberPath(hdr.Name)
		if err != nil {
			return err
		}
		if cleanRel == "." {
			if hdr.Typeflag == tar.TypeDir {
				continue
			}
			return fmt.Errorf("%w: non-directory root entry %q", ErrUnsafePath, hdr.Name)
		}

		destPath := filepath.Join(canonTarget, filepath.FromSlash(cleanRel))
		if !isSameOrSubpath(canonTarget, destPath) {
			return fmt.Errorf("%w: %q escapes target directory", ErrUnsafePath, hdr.Name)
		}

		switch hdr.Typeflag {
		case tar.TypeDir:
			if err := ensureNoSymlinkPrefix(canonTarget, destPath); err != nil {
				return err
			}
			if err := os.MkdirAll(destPath, 0o755); err != nil {
				return fmt.Errorf("artifact: create dir %s: %w", cleanRel, err)
			}

		case tar.TypeReg, tar.TypeRegA:
			if hdr.Size < 0 {
				return fmt.Errorf("%w: negative size %d for %q", ErrUnsafePath, hdr.Size, hdr.Name)
			}
			if maxBytes > 0 && (hdr.Size > maxBytes || written > maxBytes-hdr.Size) {
				return fmt.Errorf("%w: %q exceeds limit %d", ErrExtractTooLarge, hdr.Name, maxBytes)
			}
			parentDir := filepath.Dir(destPath)
			if err := ensureNoSymlinkPrefix(canonTarget, parentDir); err != nil {
				return err
			}
			if err := os.MkdirAll(parentDir, 0o755); err != nil {
				return fmt.Errorf("artifact: create parent dir for %s: %w", cleanRel, err)
			}
			if err := rejectExistingSymlink(destPath); err != nil {
				return err
			}
			mode := os.FileMode(hdr.Mode).Perm()
			if mode == 0 {
				mode = 0o644
			}
			out, err := os.OpenFile(destPath, os.O_CREATE|os.O_WRONLY|os.O_TRUNC, mode)
			if err != nil {
				return fmt.Errorf("artifact: create file %s: %w", cleanRel, err)
			}
			limit := hdr.Size
			if maxBytes > 0 && maxBytes-written < limit {
				limit = maxBytes - written
			}
			n, copyErr := io.Copy(out, io.LimitReader(tr, limit+1))
			closeErr := out.Close()
			if copyErr != nil {
				return fmt.Errorf("artifact: extract %s: %w", cleanRel, copyErr)
			}
			if closeErr != nil {
				return fmt.Errorf("artifact: close %s: %w", cleanRel, closeErr)
			}
			if n != hdr.Size {
				return fmt.Errorf("%w: %q size mismatch (copied %d, header %d)", ErrExtractTooLarge, hdr.Name, n, hdr.Size)
			}
			written += n
			if maxBytes > 0 && written > maxBytes {
				return fmt.Errorf("%w: extracted %d bytes, limit %d", ErrExtractTooLarge, written, maxBytes)
			}

		case tar.TypeSymlink:
			if err := validateTarLinkTarget(cleanRel, hdr.Linkname); err != nil {
				return err
			}
			parentDir := filepath.Dir(destPath)
			if err := ensureNoSymlinkPrefix(canonTarget, parentDir); err != nil {
				return err
			}
			if err := os.MkdirAll(parentDir, 0o755); err != nil {
				return fmt.Errorf("artifact: create parent dir for symlink %s: %w", cleanRel, err)
			}
			if err := os.Remove(destPath); err != nil && !os.IsNotExist(err) {
				return fmt.Errorf("artifact: replace symlink %s: %w", cleanRel, err)
			}
			if err := os.Symlink(hdr.Linkname, destPath); err != nil {
				return fmt.Errorf("artifact: create symlink %s: %w", cleanRel, err)
			}

		case tar.TypeLink:
			linkRel, err := validateTarMemberPath(hdr.Linkname)
			if err != nil {
				return fmt.Errorf("%w: unsafe hardlink target %q", ErrUnsafePath, hdr.Linkname)
			}
			linkTarget := filepath.Join(canonTarget, filepath.FromSlash(linkRel))
			if !isSameOrSubpath(canonTarget, linkTarget) {
				return fmt.Errorf("%w: hardlink %q escapes target directory", ErrUnsafePath, hdr.Linkname)
			}
			parentDir := filepath.Dir(destPath)
			if err := ensureNoSymlinkPrefix(canonTarget, parentDir); err != nil {
				return err
			}
			if err := os.MkdirAll(parentDir, 0o755); err != nil {
				return fmt.Errorf("artifact: create parent dir for hardlink %s: %w", cleanRel, err)
			}
			if err := os.Remove(destPath); err != nil && !os.IsNotExist(err) {
				return fmt.Errorf("artifact: replace hardlink %s: %w", cleanRel, err)
			}
			if err := os.Link(linkTarget, destPath); err != nil {
				return fmt.Errorf("artifact: create hardlink %s: %w", cleanRel, err)
			}

		default:
			return fmt.Errorf("%w: unsupported tar entry type %q for %q", ErrUnsafePath, hdr.Typeflag, hdr.Name)
		}
	}

	return nil
}

func validateTarMemberPath(name string) (string, error) {
	if name == "" || strings.ContainsRune(name, 0) {
		return "", fmt.Errorf("%w: empty or NUL tar path", ErrUnsafePath)
	}
	if strings.HasPrefix(name, "/") || strings.HasPrefix(name, `\`) {
		return "", fmt.Errorf("%w: absolute tar path %q", ErrUnsafePath, name)
	}
	if strings.Contains(name, `\`) {
		return "", fmt.Errorf("%w: backslash in tar path %q", ErrUnsafePath, name)
	}
	for _, part := range strings.Split(name, "/") {
		if part == ".." {
			return "", fmt.Errorf("%w: parent traversal in tar path %q", ErrUnsafePath, name)
		}
	}
	cleaned := path.Clean(name)
	if cleaned == ".." || strings.HasPrefix(cleaned, "../") || strings.HasPrefix(cleaned, "/") {
		return "", fmt.Errorf("%w: tar path %q escapes root", ErrUnsafePath, name)
	}
	return cleaned, nil
}

func validateTarLinkTarget(memberRel, linkname string) error {
	if linkname == "" || strings.ContainsRune(linkname, 0) {
		return fmt.Errorf("%w: empty or NUL symlink target for %q", ErrUnsafePath, memberRel)
	}
	if strings.HasPrefix(linkname, "/") || strings.HasPrefix(linkname, `\`) || filepath.IsAbs(linkname) {
		return fmt.Errorf("%w: absolute symlink target %q for %q", ErrUnsafePath, linkname, memberRel)
	}
	if strings.Contains(linkname, `\`) {
		return fmt.Errorf("%w: backslash in symlink target %q for %q", ErrUnsafePath, linkname, memberRel)
	}
	parent := path.Dir(memberRel)
	resolved := path.Clean(path.Join(parent, linkname))
	if resolved == ".." || strings.HasPrefix(resolved, "../") || strings.HasPrefix(resolved, "/") {
		return fmt.Errorf("%w: symlink %q -> %q escapes target directory", ErrUnsafePath, memberRel, linkname)
	}
	return nil
}

func ensureNoSymlinkPrefix(root, target string) error {
	rel, err := filepath.Rel(root, target)
	if err != nil || rel == ".." || strings.HasPrefix(rel, ".."+string(filepath.Separator)) {
		return fmt.Errorf("%w: path %q escapes root", ErrUnsafePath, target)
	}
	if rel == "." {
		return nil
	}
	cur := root
	for _, part := range strings.Split(rel, string(filepath.Separator)) {
		cur = filepath.Join(cur, part)
		info, err := os.Lstat(cur)
		if err != nil {
			if os.IsNotExist(err) {
				return nil
			}
			return fmt.Errorf("artifact: lstat %s: %w", cur, err)
		}
		if info.Mode()&os.ModeSymlink != 0 {
			return fmt.Errorf("%w: path traverses symlink %q", ErrUnsafePath, cur)
		}
	}
	return nil
}

func rejectExistingSymlink(dest string) error {
	info, err := os.Lstat(dest)
	if err != nil {
		if os.IsNotExist(err) {
			return nil
		}
		return fmt.Errorf("artifact: lstat %s: %w", dest, err)
	}
	if info.Mode()&os.ModeSymlink != 0 {
		return fmt.Errorf("%w: destination %q is a symlink", ErrUnsafePath, dest)
	}
	return nil
}

func resolveBestEffort(p string) string {
	if canon, err := filepath.EvalSymlinks(p); err == nil {
		return canon
	}
	parent := filepath.Dir(p)
	if parent == p {
		return p
	}
	return filepath.Join(resolveBestEffort(parent), filepath.Base(p))
}

func isSameOrSubpath(base, candidate string) bool {
	rel, err := filepath.Rel(base, candidate)
	if err != nil {
		return false
	}
	return rel == "." || (rel != ".." && !strings.HasPrefix(rel, ".."+string(filepath.Separator)))
}
