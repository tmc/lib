package nvdisasmoracle

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/base64"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"sync"
)

// Environment variable names configuring [FromEnv].
const (
	EnvCommand  = "NVDISASM_CMD"
	EnvCacheDir = "NVDISASM_CACHE"
)

// WordResult is nvdisasm's JSON disassembly of one 128-bit instruction word.
// OK is false when nvdisasm rejects the word as an illegal encoding or emits
// an empty JSON instruction stub.
type WordResult struct {
	OK        bool   `json:"ok"`
	Predicate string `json:"predicate,omitempty"`
	Opcode    string `json:"opcode,omitempty"`
	Operands  string `json:"operands,omitempty"`
}

// Normalized adjusts WordResult for nvdisasm's JSON formatting quirk on P2R
// and R2P, where the destination/source PR token is placed in Predicate
// without "@" while any guarding "@Pn" predicate appears in Operands.
func (w WordResult) Normalized() (predicate, opcode, operands string) {
	predicate, opcode, operands = w.Predicate, w.Opcode, w.Operands
	if predicate != "" && !strings.HasPrefix(predicate, "@") {
		parts := strings.Split(operands, ",")
		guard := ""
		var kept []string
		for _, p := range parts {
			p = strings.TrimSpace(p)
			if strings.HasPrefix(p, "@") {
				guard = p
			} else if p != "" {
				kept = append(kept, p)
			}
		}
		operands = strings.Join(append([]string{predicate}, kept...), ",")
		predicate = guard
	}
	return predicate, opcode, operands
}

func (w WordResult) String() string {
	if !w.OK {
		return "(illegal)"
	}
	p, op, a := w.Normalized()
	s := op
	if p != "" {
		s = p + " " + s
	}
	if a != "" {
		s += " " + a
	}
	return s
}

// An Oracle runs nvdisasm through Command (a local binary, a Lima VM prefix
// such as "limactl shell okcnvcc -- nvdisasm", or an SSH prefix such as
// "ssh dgx /usr/local/cuda-13.5/bin/nvdisasm") with optional SHA-256 caching
// in CacheDir.
//
// When CacheDir is non-empty, cache keys include the full Command slice and
// [Oracle.ToolIdentity] (either the caller-pinned ToolID or a verified
// executable digest and nvdisasm version) so cached results cannot leak across
// different toolkits, command changes, or in-place executable replacements.
type Oracle struct {
	Command  []string
	CacheDir string
	TempDir  string
	// ToolID optionally pins the tool identity used to scope cache keys.
	// When empty, [Oracle.ToolIdentity] hashes the resolved executable (and
	// any regular-file arguments) and records nvdisasm --version output.
	ToolID string

	mu       sync.Mutex
	idCmdKey string
	idValue  string
}

// FromEnv constructs an [Oracle] from [EnvCommand] and [EnvCacheDir]. It
// reports false when [EnvCommand] is unset or blank so gated tests can skip.
func FromEnv() (*Oracle, bool) {
	raw := strings.TrimSpace(os.Getenv(EnvCommand))
	if raw == "" {
		return nil, false
	}
	cmd, err := splitShellWords(raw)
	if err != nil || len(cmd) == 0 {
		return nil, false
	}
	// Allow NVDISASM_CMD="limactl shell okcnvcc --" without trailing binary name.
	if cmd[len(cmd)-1] == "--" {
		cmd = append(cmd, "nvdisasm")
	}
	return &Oracle{
		Command:  cmd,
		CacheDir: strings.TrimSpace(os.Getenv(EnvCacheDir)),
	}, true
}

func splitShellWords(s string) ([]string, error) {
	var args []string
	var cur strings.Builder
	inSingle, inDouble, escaped, hasToken := false, false, false, false
	for i := 0; i < len(s); i++ {
		c := s[i]
		if escaped {
			cur.WriteByte(c)
			escaped = false
			hasToken = true
			continue
		}
		if inSingle {
			if c == '\'' {
				inSingle = false
			} else {
				cur.WriteByte(c)
			}
			hasToken = true
			continue
		}
		if inDouble {
			switch c {
			case '"':
				inDouble = false
			case '\\':
				if i+1 < len(s) && (s[i+1] == '"' || s[i+1] == '\\' || s[i+1] == '$') {
					escaped = true
				} else {
					cur.WriteByte(c)
				}
			default:
				cur.WriteByte(c)
			}
			hasToken = true
			continue
		}
		switch c {
		case ' ', '\t', '\n', '\r':
			if hasToken {
				args = append(args, cur.String())
				cur.Reset()
				hasToken = false
			}
		case '\'':
			inSingle = true
			hasToken = true
		case '"':
			inDouble = true
			hasToken = true
		case '\\':
			escaped = true
			hasToken = true
		default:
			cur.WriteByte(c)
			hasToken = true
		}
	}
	if inSingle || inDouble || escaped {
		return nil, errors.New("unterminated quote or escape in command")
	}
	if hasToken {
		args = append(args, cur.String())
	}
	return args, nil
}

func (o *Oracle) readCache(key [32]byte) ([]byte, bool) {
	if o == nil || o.CacheDir == "" {
		return nil, false
	}
	p := filepath.Join(o.CacheDir, hex.EncodeToString(key[:])+".cache")
	data, err := os.ReadFile(p)
	if err != nil {
		return nil, false
	}
	return data, true
}

func (o *Oracle) writeCache(key [32]byte, data []byte) error {
	if o == nil || o.CacheDir == "" {
		return nil
	}
	if err := os.MkdirAll(o.CacheDir, 0o755); err != nil {
		return err
	}
	dst := filepath.Join(o.CacheDir, hex.EncodeToString(key[:])+".cache")
	tmp, err := os.CreateTemp(o.CacheDir, ".oracle-tmp-*")
	if err != nil {
		return err
	}
	tmpName := tmp.Name()
	if _, err := tmp.Write(data); err != nil {
		tmp.Close()
		os.Remove(tmpName)
		return err
	}
	if err := tmp.Close(); err != nil {
		os.Remove(tmpName)
		return err
	}
	return os.Rename(tmpName, dst)
}

func shellQuote(s string) string {
	return "'" + strings.ReplaceAll(s, "'", `'\''`) + "'"
}

func (o *Oracle) isSSH() (sshArgs []string, remoteCmd []string, ok bool) {
	if len(o.Command) < 2 || filepath.Base(o.Command[0]) != "ssh" {
		return nil, nil, false
	}
	// Find host argument in ssh invocation (skipping flags like -p/-i/-o/-l/-F/-J).
	takesVal := map[string]bool{
		"-B": true, "-b": true, "-c": true, "-D": true, "-E": true, "-e": true,
		"-F": true, "-I": true, "-i": true, "-J": true, "-L": true, "-l": true,
		"-m": true, "-O": true, "-o": true, "-p": true, "-Q": true, "-R": true,
		"-S": true, "-W": true, "-w": true,
	}
	i := 1
	for i < len(o.Command) {
		tok := o.Command[i]
		if tok == "--" {
			i++
			break
		}
		if strings.HasPrefix(tok, "-") {
			if len(tok) == 2 && takesVal[tok] {
				i += 2
			} else {
				i++
			}
			continue
		}
		// tok is destination host
		i++
		break
	}
	sshArgs = o.Command[1:i]
	remoteCmd = o.Command[i:]
	if len(remoteCmd) == 0 {
		remoteCmd = []string{"nvdisasm"}
	}
	return sshArgs, remoteCmd, true
}

func (o *Oracle) isLima() (limaPrefix, innerCmd []string, ok bool) {
	if len(o.Command) < 3 || filepath.Base(o.Command[0]) != "limactl" {
		return nil, nil, false
	}
	for i := 1; i < len(o.Command); i++ {
		if o.Command[i] == "--" {
			limaPrefix = o.Command[:i+1]
			innerCmd = o.Command[i+1:]
			if len(innerCmd) == 0 {
				innerCmd = []string{"nvdisasm"}
			}
			return limaPrefix, innerCmd, true
		}
	}
	return nil, nil, false
}

func commandKey(cmd []string) string {
	var sb strings.Builder
	fmt.Fprintf(&sb, "%d\x00", len(cmd))
	for _, a := range cmd {
		sb.WriteString(a)
		sb.WriteByte(0)
	}
	return sb.String()
}

func hashLocalFile(path string) (resolved, hexDigest string, err error) {
	resolved = path
	if r, rErr := filepath.EvalSymlinks(path); rErr == nil {
		resolved = r
	}
	f, err := os.Open(resolved)
	if err != nil {
		return "", "", err
	}
	defer f.Close()
	h := sha256.New()
	if _, err := io.Copy(h, f); err != nil {
		return "", "", err
	}
	return resolved, hex.EncodeToString(h.Sum(nil)), nil
}

func looksLikeNvdisasm(bin string) bool {
	return strings.Contains(strings.ToLower(filepath.Base(bin)), "nvdisasm")
}

// remoteIdentityProbe hashes the resolved executable (and any regular-file
// arguments passed to it) on a remote SSH or Lima host, and records --version
// output when the executable is nvdisasm.
const remoteIdentityProbe = `
set -eu
bin="$1"
shift
p=$(command -v "$bin")
if command -v readlink >/dev/null 2>&1; then
  rp=$(readlink -f "$p" 2>/dev/null || printf '%s' "$p")
else
  rp="$p"
fi
[ -f "$rp" ]
hash_file() {
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$1" | awk '{print $1}'
  elif command -v shasum >/dev/null 2>&1; then
    shasum -a 256 "$1" | awk '{print $1}'
  else
    python3 -c 'import hashlib, sys; print(hashlib.sha256(open(sys.argv[1], "rb").read()).hexdigest())' "$1"
  fi
}
h=$(hash_file "$rp")
printf 'bin=%s sha256=%s\n' "$rp" "$h"
for a in "$@"; do
  if [ -f "$a" ]; then
    ra=$(readlink -f "$a" 2>/dev/null || printf '%s' "$a")
    ah=$(hash_file "$ra")
    printf 'arg=%s sha256=%s\n' "$ra" "$ah"
  fi
done
case "$(basename "$rp")" in
  *nvdisasm*)
    ver=$("$rp" --version 2>&1 | tr '\n' ';' | sed 's/;*$//')
    printf 'version=%s\n' "$ver"
    ;;
esac
`

// ToolIdentity returns the tool identity string used to scope cache keys for o.
// If o.ToolID is set, it returns that pinned identity. Otherwise it verifies
// the configured executable (locally, over SSH, or inside a Lima VM) by
// hashing the resolved binary and any regular-file arguments, plus capturing
// nvdisasm --version output when invoking nvdisasm.
func (o *Oracle) ToolIdentity(ctx context.Context) (string, error) {
	if o == nil || len(o.Command) == 0 {
		return "", errors.New("nvdisasmoracle: empty command")
	}
	if pinned := strings.TrimSpace(o.ToolID); pinned != "" {
		return "pinned:" + pinned, nil
	}

	if sshArgs, remoteCmd, ok := o.isSSH(); ok {
		ck := commandKey(o.Command)
		o.mu.Lock()
		if o.idCmdKey == ck && o.idValue != "" {
			v := o.idValue
			o.mu.Unlock()
			return v, nil
		}
		o.mu.Unlock()

		var q partsBuilder
		for _, tok := range remoteCmd {
			q.add(shellQuote(tok))
		}
		remoteLine := fmt.Sprintf("sh -c %s _ %s", shellQuote(remoteIdentityProbe), q.String())
		fullArgs := append(append([]string{"-o", "BatchMode=yes"}, sshArgs...), remoteLine)
		cmd := exec.CommandContext(ctx, o.Command[0], fullArgs...)
		var stdout, stderr bytes.Buffer
		cmd.Stdout = &stdout
		cmd.Stderr = &stderr
		if err := cmd.Run(); err != nil {
			return "", fmt.Errorf("nvdisasmoracle: probe remote tool identity: %w: %s", err, strings.TrimSpace(stderr.String()))
		}
		id := "ssh:" + strings.Join(strings.Fields(strings.TrimSpace(stdout.String())), " ")
		o.mu.Lock()
		o.idCmdKey = ck
		o.idValue = id
		o.mu.Unlock()
		return id, nil
	}

	if limaPrefix, innerCmd, ok := o.isLima(); ok {
		ck := commandKey(o.Command)
		o.mu.Lock()
		if o.idCmdKey == ck && o.idValue != "" {
			v := o.idValue
			o.mu.Unlock()
			return v, nil
		}
		o.mu.Unlock()

		fullArgs := make([]string, 0, len(limaPrefix)+3+len(innerCmd))
		fullArgs = append(fullArgs, limaPrefix[1:]...)
		fullArgs = append(fullArgs, "sh", "-c", remoteIdentityProbe, "_")
		fullArgs = append(fullArgs, innerCmd...)
		cmd := exec.CommandContext(ctx, limaPrefix[0], fullArgs...)
		var stdout, stderr bytes.Buffer
		cmd.Stdout = &stdout
		cmd.Stderr = &stderr
		if err := cmd.Run(); err != nil {
			return "", fmt.Errorf("nvdisasmoracle: probe lima tool identity: %w: %s", err, strings.TrimSpace(stderr.String()))
		}
		id := "lima:" + strings.Join(strings.Fields(strings.TrimSpace(stdout.String())), " ")
		o.mu.Lock()
		o.idCmdKey = ck
		o.idValue = id
		o.mu.Unlock()
		return id, nil
	}

	// Local execution: always hash fresh so in-place executable or script
	// replacements invalidate cached results even within the same Oracle.
	binPath, err := exec.LookPath(o.Command[0])
	if err != nil {
		return "", fmt.Errorf("nvdisasmoracle: lookup %q: %w", o.Command[0], err)
	}
	resolved, digest, err := hashLocalFile(binPath)
	if err != nil {
		return "", fmt.Errorf("nvdisasmoracle: hash %q: %w", binPath, err)
	}
	var sb strings.Builder
	fmt.Fprintf(&sb, "local:bin=%s sha256=%s", resolved, digest)
	for _, arg := range o.Command[1:] {
		if info, sErr := os.Stat(arg); sErr == nil && info.Mode().IsRegular() {
			rArg, aDigest, hErr := hashLocalFile(arg)
			if hErr != nil {
				return "", fmt.Errorf("nvdisasmoracle: hash arg %q: %w", arg, hErr)
			}
			fmt.Fprintf(&sb, " arg=%s sha256=%s", rArg, aDigest)
		}
	}
	if looksLikeNvdisasm(resolved) {
		cmd := exec.CommandContext(ctx, resolved, "--version")
		out, vErr := cmd.CombinedOutput()
		if vErr != nil {
			return "", fmt.Errorf("nvdisasmoracle: %s --version: %w: %s", resolved, vErr, strings.TrimSpace(string(out)))
		}
		ver := strings.Join(strings.Fields(strings.TrimSpace(string(out))), " ")
		fmt.Fprintf(&sb, " version=%s", ver)
	}
	return sb.String(), nil
}

func (o *Oracle) writeCacheScope(ctx context.Context, buf *bytes.Buffer) error {
	id, err := o.ToolIdentity(ctx)
	if err != nil {
		return err
	}
	fmt.Fprintf(buf, "cmd=%d\x00", len(o.Command))
	for _, tok := range o.Command {
		buf.WriteString(tok)
		buf.WriteByte(0)
	}
	buf.WriteString("id=")
	buf.WriteString(id)
	buf.WriteByte(0)
	return nil
}

func (o *Oracle) scratchParent() (string, error) {
	if o.TempDir != "" {
		if err := os.MkdirAll(o.TempDir, 0o755); err != nil {
			return "", err
		}
		return o.TempDir, nil
	}
	// Lima mounts $HOME via virtiofs rather than macOS /var/folders.
	if len(o.Command) > 0 && filepath.Base(o.Command[0]) == "limactl" {
		if home, err := os.UserHomeDir(); err == nil {
			dir := filepath.Join(home, "tmp", "lib", "nvdisasmoracle-scratch")
			if mkErr := os.MkdirAll(dir, 0o755); mkErr == nil {
				return dir, nil
			}
		}
	}
	return "", nil
}

// RunCUBIN runs nvdisasm with flags on cubin and returns its raw stdout bytes.
// When CacheDir is set, successful outputs are keyed by SHA-256 of Command,
// [Oracle.ToolIdentity], flags, and cubin bytes.
func (o *Oracle) RunCUBIN(ctx context.Context, cubin []byte, flags ...string) ([]byte, error) {
	if o == nil || len(o.Command) == 0 {
		return nil, errors.New("nvdisasmoracle: empty command")
	}
	if len(cubin) == 0 {
		return nil, errors.New("nvdisasmoracle: empty cubin")
	}
	var key [32]byte
	if o.CacheDir != "" {
		var keyBuf bytes.Buffer
		keyBuf.WriteString("cubin-v2\x00")
		if err := o.writeCacheScope(ctx, &keyBuf); err != nil {
			return nil, err
		}
		for _, f := range flags {
			keyBuf.WriteString(f)
			keyBuf.WriteByte(0)
		}
		keyBuf.Write(cubin)
		key = sha256.Sum256(keyBuf.Bytes())
		if cached, ok := o.readCache(key); ok {
			return cached, nil
		}
	}

	out, stderr, err := o.execOnFile(ctx, cubin, ".cubin", flags...)
	if err != nil {
		return nil, fmt.Errorf("nvdisasm %v: %w: %s", flags, err, strings.TrimSpace(string(stderr)))
	}
	if o.CacheDir != "" {
		_ = o.writeCache(key, out)
	}
	return out, nil
}

func (o *Oracle) execOnFile(ctx context.Context, input []byte, suffix string, flags ...string) (stdout, stderr []byte, err error) {
	if sshArgs, remoteCmd, ok := o.isSSH(); ok {
		var q partsBuilder
		for _, tok := range remoteCmd {
			q.add(shellQuote(tok))
		}
		for _, fl := range flags {
			q.add(shellQuote(fl))
		}
		script := fmt.Sprintf("tmp=$(mktemp /tmp/nvdisasmoracle-XXXXXX%s) && trap 'rm -f \"$tmp\"' EXIT && cat > \"$tmp\" && %s \"$tmp\"", suffix, q.String())
		fullArgs := append(append([]string{"-o", "BatchMode=yes"}, sshArgs...), script)
		cmd := exec.CommandContext(ctx, o.Command[0], fullArgs...)
		cmd.Stdin = bytes.NewReader(input)
		var outBuf, errBuf bytes.Buffer
		cmd.Stdout = &outBuf
		cmd.Stderr = &errBuf
		err := cmd.Run()
		return outBuf.Bytes(), errBuf.Bytes(), err
	}

	parent, err := o.scratchParent()
	if err != nil {
		return nil, nil, err
	}
	dir, err := os.MkdirTemp(parent, "nvdisasmoracle-*")
	if err != nil {
		return nil, nil, err
	}
	defer os.RemoveAll(dir)

	inPath := filepath.Join(dir, "input"+suffix)
	if err := os.WriteFile(inPath, input, 0o600); err != nil {
		return nil, nil, err
	}
	fullArgs := append(append([]string{}, o.Command[1:]...), flags...)
	fullArgs = append(fullArgs, inPath)
	cmd := exec.CommandContext(ctx, o.Command[0], fullArgs...)
	var outBuf, errBuf bytes.Buffer
	cmd.Stdout = &outBuf
	cmd.Stderr = &errBuf
	runErr := cmd.Run()
	return outBuf.Bytes(), errBuf.Bytes(), runErr
}

type partsBuilder struct {
	sb strings.Builder
}

func (p *partsBuilder) add(s string) {
	if p.sb.Len() > 0 {
		p.sb.WriteByte(' ')
	}
	p.sb.WriteString(s)
}

func (p *partsBuilder) String() string { return p.sb.String() }

// nopWord is an unconditional sm_90..sm_121a NOP with no barriers, substituted
// for rejected slots during batched raw-binary disassembly so one illegal word
// does not abort disassembly of the remaining words in its batch.
var nopWord = [16]byte{
	0x18, 0x79, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
	0x00, 0x00, 0x00, 0x00, 0x00, 0xc0, 0x0f, 0x00,
}

var illegalAddrRE = regexp.MustCompile(`at address 0x([0-9a-fA-F]+)`)

const remoteWordsPython = `
import json, os, re, struct, subprocess, sys, tempfile
cmd = json.loads(sys.argv[1])
arch = sys.argv[2]
nop = struct.pack("<QQ", 0x0000000000007918, 0x000fc00000000000)
ill_re = re.compile(r"at address 0x([0-9a-fA-F]+)")
raw = sys.stdin.buffer.read()
n = len(raw) // 16
BATCH = 4096
res = []
with tempfile.TemporaryDirectory(prefix="nvdisasmoracle-") as td:
    bp = os.path.join(td, "b.bin")
    for s in range(0, n, BATCH):
        e = min(s + BATCH, n)
        cnt = e - s
        buf = bytearray(raw[s*16:e*16])
        bad = set()
        base = s * 16
        while True:
            with open(bp, "wb") as f:
                f.write(buf)
            p = subprocess.run(cmd + ["-b", arch, "-json", "-base", hex(base), bp], capture_output=True, text=True)
            rej = [int(m.group(1), 16) for m in ill_re.finditer(p.stderr)]
            if rej:
                prog = False
                for a in rej:
                    idx = (a - base) // 16
                    if 0 <= idx < cnt and idx not in bad:
                        bad.add(idx)
                        buf[idx*16:(idx+1)*16] = nop
                        prog = True
                if not prog:
                    sys.exit("nvdisasm stuck on rejected address: " + p.stderr)
                continue
            if p.returncode != 0:
                sys.exit(f"nvdisasm exited {p.returncode}: {p.stderr}")
            doc = json.loads(p.stdout)
            ins = []
            for fn in doc[1]:
                ins.extend(fn.get("sass-instructions", []))
            if len(ins) != cnt:
                sys.exit(f"expected {cnt} instructions, got {len(ins)}")
            for idx, it in enumerate(ins):
                op = it.get("opcode", "")
                pr = it.get("predicate", "")
                ar = it.get("operands", "")
                if idx in bad or (op == "" and pr == "" and ar == ""):
                    res.append({"ok": False})
                else:
                    res.append({"ok": True, "predicate": pr, "opcode": op, "operands": ar})
            break
json.dump(res, sys.stdout, separators=(",", ":"))
`

// Words disassembles a slice of 16-byte little-endian instruction words via
// "nvdisasm -b <arch> -json", placing word i at byte offset 16*i. Words that
// nvdisasm rejects (either via an illegal-encoding error on stderr or an empty
// JSON instruction record) return WordResult{OK: false}.
func (o *Oracle) Words(ctx context.Context, arch string, words [][16]byte) ([]WordResult, error) {
	if o == nil || len(o.Command) == 0 {
		return nil, errors.New("nvdisasmoracle: empty command")
	}
	arch = strings.TrimSpace(arch)
	if arch == "" {
		return nil, errors.New("nvdisasmoracle: empty architecture")
	}
	if len(words) == 0 {
		return nil, nil
	}

	raw := make([]byte, len(words)*16)
	for i, w := range words {
		copy(raw[i*16:(i+1)*16], w[:])
	}

	var key [32]byte
	if o.CacheDir != "" {
		var keyBuf bytes.Buffer
		keyBuf.WriteString("words-v3\x00")
		if err := o.writeCacheScope(ctx, &keyBuf); err != nil {
			return nil, err
		}
		keyBuf.WriteString(arch)
		keyBuf.WriteByte(0)
		keyBuf.Write(raw)
		key = sha256.Sum256(keyBuf.Bytes())

		if cached, ok := o.readCache(key); ok {
			var out []WordResult
			if err := json.Unmarshal(cached, &out); err == nil && len(out) == len(words) {
				return out, nil
			}
		}
	}

	var out []WordResult
	var err error
	if sshArgs, remoteCmd, ok := o.isSSH(); ok {
		out, err = o.wordsSSH(ctx, sshArgs, remoteCmd, arch, raw, len(words))
	} else {
		out, err = o.wordsLocal(ctx, arch, words)
	}
	if err != nil {
		return nil, err
	}
	if o.CacheDir != "" {
		if encoded, jErr := json.Marshal(out); jErr == nil {
			_ = o.writeCache(key, encoded)
		}
	}
	return out, nil
}

func (o *Oracle) wordsSSH(ctx context.Context, sshArgs, remoteCmd []string, arch string, raw []byte, want int) ([]WordResult, error) {
	cmdJSON, err := json.Marshal(remoteCmd)
	if err != nil {
		return nil, err
	}
	pyB64 := base64.StdEncoding.EncodeToString([]byte(remoteWordsPython))
	remoteLine := fmt.Sprintf("python3 -c 'import base64; exec(base64.b64decode(%q).decode())' %s %s",
		pyB64, shellQuote(string(cmdJSON)), shellQuote(arch))
	fullArgs := append(append([]string{"-o", "BatchMode=yes"}, sshArgs...), remoteLine)
	cmd := exec.CommandContext(ctx, o.Command[0], fullArgs...)
	cmd.Stdin = bytes.NewReader(raw)
	var stdout, stderr bytes.Buffer
	cmd.Stdout = &stdout
	cmd.Stderr = &stderr
	if err := cmd.Run(); err != nil {
		return nil, fmt.Errorf("remote nvdisasm words (%s): %w: %s", arch, err, strings.TrimSpace(stderr.String()))
	}
	var out []WordResult
	if err := json.Unmarshal(stdout.Bytes(), &out); err != nil {
		return nil, fmt.Errorf("parse remote nvdisasm json: %w", err)
	}
	if len(out) != want {
		return nil, fmt.Errorf("remote nvdisasm returned %d results, want %d", len(out), want)
	}
	return out, nil
}

func (o *Oracle) wordsLocal(ctx context.Context, arch string, words [][16]byte) ([]WordResult, error) {
	const batchSize = 4096
	parent, err := o.scratchParent()
	if err != nil {
		return nil, err
	}
	dir, err := os.MkdirTemp(parent, "nvdisasmoracle-words-*")
	if err != nil {
		return nil, err
	}
	defer os.RemoveAll(dir)

	out := make([]WordResult, len(words))
	seq := 0
	for start := 0; start < len(words); start += batchSize {
		end := min(start+batchSize, len(words))
		ws := make([][16]byte, end-start)
		copy(ws, words[start:end])
		bad := make(map[int]bool)
		base := uint64(start) * 16
		for {
			buf := make([]byte, len(ws)*16)
			for i, w := range ws {
				copy(buf[i*16:(i+1)*16], w[:])
			}
			seq++
			binPath := filepath.Join(dir, fmt.Sprintf("batch-%d.bin", seq))
			if err := os.WriteFile(binPath, buf, 0o600); err != nil {
				return nil, err
			}
			args := append(append([]string{}, o.Command[1:]...),
				"-b", arch, "-json", "-base", fmt.Sprintf("%#x", base), binPath)
			cmd := exec.CommandContext(ctx, o.Command[0], args...)
			var stdout, stderr bytes.Buffer
			cmd.Stdout = &stdout
			cmd.Stderr = &stderr
			runErr := cmd.Run()
			_ = os.Remove(binPath)

			var rej []uint64
			for _, m := range illegalAddrRE.FindAllStringSubmatch(stderr.String(), -1) {
				if addr, pErr := strconv.ParseUint(m[1], 16, 64); pErr == nil {
					rej = append(rej, addr)
				}
			}
			if len(rej) > 0 {
				progressed := false
				for _, addr := range rej {
					if addr < base {
						continue
					}
					idx := int((addr - base) / 16)
					if idx >= 0 && idx < len(ws) && !bad[idx] {
						bad[idx] = true
						ws[idx] = nopWord
						progressed = true
					}
				}
				if !progressed {
					return nil, fmt.Errorf("nvdisasm repeatedly rejected %v: %s", rej, strings.TrimSpace(stderr.String()))
				}
				continue
			}
			if runErr != nil {
				return nil, fmt.Errorf("nvdisasm -b %s: %w: %s", arch, runErr, strings.TrimSpace(stderr.String()))
			}
			parsed, err := parseRawJSONBatch(stdout.Bytes())
			if err != nil {
				return nil, err
			}
			if len(parsed) != len(ws) {
				return nil, fmt.Errorf("nvdisasm returned %d instructions for %d words", len(parsed), len(ws))
			}
			for i, item := range parsed {
				if bad[i] || (item.Opcode == "" && item.Predicate == "" && item.Operands == "") {
					out[start+i] = WordResult{OK: false}
				} else {
					out[start+i] = WordResult{
						OK:        true,
						Predicate: item.Predicate,
						Opcode:    item.Opcode,
						Operands:  item.Operands,
					}
				}
			}
			break
		}
	}
	return out, nil
}

type rawJSONInsn struct {
	Predicate string `json:"predicate"`
	Opcode    string `json:"opcode"`
	Operands  string `json:"operands"`
}

func parseRawJSONBatch(data []byte) ([]rawJSONInsn, error) {
	var doc []json.RawMessage
	if err := json.Unmarshal(data, &doc); err != nil || len(doc) < 2 {
		return nil, fmt.Errorf("nvdisasm json: invalid top-level array: %w", err)
	}
	var fns []struct {
		Insns []rawJSONInsn `json:"sass-instructions"`
	}
	if err := json.Unmarshal(doc[1], &fns); err != nil {
		return nil, fmt.Errorf("nvdisasm json: invalid function array: %w", err)
	}
	var out []rawJSONInsn
	for _, fn := range fns {
		out = append(out, fn.Insns...)
	}
	return out, nil
}

// EncodeWord packs Lo and Hi into a 16-byte little-endian SASS instruction word.
func EncodeWord(lo, hi uint64) [16]byte {
	var b [16]byte
	binary.LittleEndian.PutUint64(b[0:8], lo)
	binary.LittleEndian.PutUint64(b[8:16], hi)
	return b
}
