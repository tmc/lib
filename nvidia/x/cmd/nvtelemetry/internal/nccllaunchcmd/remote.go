//go:build unix

package nccllaunchcmd

import "strings"

// sshArgv returns the command that runs the agent with args on host:
// -ssh-cmd split into words with %h replaced, then the remote command as
// one shell-quoted word.
func sshArgv(o *options, host string, args []string) []string {
	var argv []string
	for _, w := range strings.Fields(o.sshCmd) {
		argv = append(argv, strings.ReplaceAll(w, "%h", host))
	}
	remote := strings.Fields(o.lock)
	remote = append(remote, o.launcher)
	remote = append(remote, args...)
	return append(argv, shellJoin(remote))
}

// shellJoin quotes words for a POSIX shell. A leading "~/" stays unquoted
// so the remote shell expands it.
func shellJoin(words []string) string {
	var b strings.Builder
	for i, w := range words {
		if i > 0 {
			b.WriteByte(' ')
		}
		b.WriteString(shellQuote(w))
	}
	return b.String()
}

func shellQuote(w string) string {
	if w != "" && strings.Trim(w, "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_./:=,@%+") == "" {
		return w
	}
	if rest, ok := strings.CutPrefix(w, "~/"); ok {
		return "~/" + shellQuote(rest)
	}
	return "'" + strings.ReplaceAll(w, "'", `'\''`) + "'"
}
