package kernelhub

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"maps"
	"net/http"
	"net/url"
	"os"
	"path"
	"path/filepath"
	"slices"
	"strings"
)

// DefaultBaseURL is the Hugging Face hub.
const DefaultBaseURL = "https://huggingface.co"

// A Client downloads kernels from the hub. The zero value uses
// [DefaultBaseURL] and [http.DefaultClient], and downloads each variant into
// a new temporary directory that the caller owns.
type Client struct {
	BaseURL string
	HTTP    *http.Client

	// CacheDir, if set, holds downloaded variants under
	// <repo>/<commit>/<variant>/, so a fetch of a commit already there
	// reads no file over the network. Cached files are verified on every
	// fetch like downloaded ones.
	CacheDir string

	// Trust lists repositories to accept from publishers the hub does not
	// mark as trusted. Without it, Fetch refuses them.
	Trust []string
}

// A Repo is what the hub reports about a kernel repository.
type Repo struct {
	ID               string `json:"id"`
	Author           string `json:"author"`
	TrustedPublisher bool   `json:"trustedPublisher"`
	SHA              string `json:"sha"`
}

// A Fetched is one verified build variant on disk.
type Fetched struct {
	Repo     string
	Version  int
	Commit   string // the commit of branch v<Version> that was fetched
	Variant  Variant
	Metadata *Metadata
	Dir      string // the variant directory
}

// Module returns the path of the variant's extension module.
func (f *Fetched) Module() (string, error) {
	for _, name := range slices.Sorted(maps.Keys(f.Metadata.Digest.Files)) {
		if !strings.Contains(name, "/") && strings.HasSuffix(name, ".so") {
			return filepath.Join(f.Dir, name), nil
		}
	}
	return "", fmt.Errorf("%s: variant %s has no extension module", f.Repo, f.Variant.Name)
}

func (c *Client) base() string {
	if c.BaseURL != "" {
		return strings.TrimSuffix(c.BaseURL, "/")
	}
	return DefaultBaseURL
}

func (c *Client) http() *http.Client {
	if c.HTTP != nil {
		return c.HTTP
	}
	return http.DefaultClient
}

func (c *Client) get(ctx context.Context, u string) ([]byte, error) {
	req, err := http.NewRequestWithContext(ctx, "GET", u, nil)
	if err != nil {
		return nil, err
	}
	resp, err := c.http().Do(req)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return nil, fmt.Errorf("GET %s: %s", u, resp.Status)
	}
	return io.ReadAll(resp.Body)
}

func (c *Client) getJSON(ctx context.Context, u string, v any) error {
	b, err := c.get(ctx, u)
	if err != nil {
		return err
	}
	if err := json.Unmarshal(b, v); err != nil {
		return fmt.Errorf("GET %s: %w", u, err)
	}
	return nil
}

// Repo returns the hub's record of a kernel repository.
func (c *Client) Repo(ctx context.Context, repo string) (*Repo, error) {
	var r Repo
	if err := c.getJSON(ctx, c.base()+"/api/kernels/"+repo, &r); err != nil {
		return nil, fmt.Errorf("kernelhub: %w", err)
	}
	return &r, nil
}

// Commit returns the commit branch v<version> of repo points at.
func (c *Client) Commit(ctx context.Context, repo string, version int) (string, error) {
	var refs struct {
		Branches []struct {
			Name         string `json:"name"`
			TargetCommit string `json:"targetCommit"`
		} `json:"branches"`
	}
	if err := c.getJSON(ctx, c.base()+"/api/kernels/"+repo+"/refs", &refs); err != nil {
		return "", fmt.Errorf("kernelhub: %w", err)
	}
	want := fmt.Sprintf("v%d", version)
	for _, b := range refs.Branches {
		if b.Name == want {
			return b.TargetCommit, nil
		}
	}
	return "", fmt.Errorf("kernelhub: %s has no version %d (branch %s)", repo, version, want)
}

// Variants lists the build variants of repo at commit.
func (c *Client) Variants(ctx context.Context, repo, commit string) ([]string, error) {
	var tree []struct {
		Type string `json:"type"`
		Path string `json:"path"`
	}
	if err := c.getJSON(ctx, c.base()+"/api/kernels/"+repo+"/tree/"+commit+"/build", &tree); err != nil {
		return nil, fmt.Errorf("kernelhub: %w", err)
	}
	var names []string
	for _, e := range tree {
		if e.Type == "directory" {
			names = append(names, path.Base(e.Path))
		}
	}
	return names, nil
}

// ErrUntrusted reports a repository from a publisher the hub does not mark
// as trusted, which [Client.Trust] does not list.
var ErrUntrusted = errors.New("untrusted publisher")

// Fetch downloads variant of version of repo and verifies every file it
// lists against its digest. A repository from an untrusted publisher is
// refused unless c.Trust lists it.
func (c *Client) Fetch(ctx context.Context, repo string, version int, variant string) (*Fetched, error) {
	v, err := ParseVariant(variant)
	if err != nil {
		return nil, fmt.Errorf("kernelhub: %w", err)
	}
	r, err := c.Repo(ctx, repo)
	if err != nil {
		return nil, err
	}
	if !r.TrustedPublisher && !slices.Contains(c.Trust, repo) {
		return nil, fmt.Errorf("kernelhub: %s: %w %s", repo, ErrUntrusted, r.Author)
	}
	commit, err := c.Commit(ctx, repo, version)
	if err != nil {
		return nil, err
	}
	dir := c.CacheDir
	if dir == "" {
		if dir, err = os.MkdirTemp("", "kernelhub"); err != nil {
			return nil, fmt.Errorf("kernelhub: %w", err)
		}
	}
	dir = filepath.Join(dir, filepath.FromSlash(repo), commit, variant)
	raw := func(name string) string {
		return c.base() + "/kernels/" + repo + "/resolve/" + commit + "/build/" + url.PathEscape(variant) + "/" + name
	}
	fetch := func(name string) ([]byte, error) {
		p := filepath.Join(dir, filepath.FromSlash(name))
		if b, err := os.ReadFile(p); err == nil {
			return b, nil
		}
		b, err := c.get(ctx, raw(name))
		if err != nil {
			return nil, err
		}
		if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
			return nil, err
		}
		return b, os.WriteFile(p, b, 0o644)
	}
	mb, err := fetch("metadata.json")
	if err != nil {
		return nil, fmt.Errorf("kernelhub: %s %s: %w", repo, variant, err)
	}
	m, err := ParseMetadata(mb)
	if err != nil {
		return nil, fmt.Errorf("kernelhub: %s %s: %w", repo, variant, err)
	}
	for _, name := range slices.Sorted(maps.Keys(m.Digest.Files)) {
		if !validName(name) {
			return nil, fmt.Errorf("kernelhub: %s %s: bad file name %q in metadata", repo, variant, name)
		}
		if _, err := fetch(name); err != nil {
			return nil, fmt.Errorf("kernelhub: %s %s: %w", repo, variant, err)
		}
	}
	if err := m.Verify(os.DirFS(dir)); err != nil {
		return nil, fmt.Errorf("kernelhub: %s %s: %w", repo, variant, err)
	}
	return &Fetched{Repo: repo, Version: version, Commit: commit, Variant: v, Metadata: m, Dir: dir}, nil
}

// validName reports whether a name from metadata stays inside the variant
// directory.
func validName(name string) bool {
	return name != "" && !strings.HasPrefix(name, "/") && !slices.Contains(strings.Split(name, "/"), "..") && !strings.Contains(name, "\\")
}
