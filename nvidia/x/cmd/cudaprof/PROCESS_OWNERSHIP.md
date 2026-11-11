# Capture process ownership

Capture cancellation currently supports Linux and Darwin on amd64 and arm64.
Other platforms refuse before spawning. The command exclusively owns the child
wait and requires a quiescent SIGCHLD policy without SIG_IGN or SA_NOCLDWAIT.
There must be no competing wait(-1) reaper or disposition changes. Read-only
policy queries reject observed auto-reaping; they do not enforce this contract
against concurrent application changes.

The target starts in its own process group. One owner observes the child with
waitid(P_PID, WEXITED|WNOWAIT|WNOHANG). It keeps the leader unreaped through all
TERM/KILL decisions, then calls Cmd.Wait exactly once. No numeric signal is sent
after reaping. The actual target PID, exit code and signal remain the target's;
a cooperative zero exit does not erase cancellation. ECHILD, unavailable APIs,
policy changes and signal failures produce errors, not guessed cleanup.

Darwin observation uses public libc waitid/sigaction and reads errno on the same
locked OS thread. Its public siginfo_t is 104 bytes and sigaction is 16 bytes on
the supported ABIs. Linux uses the existing x/sys Waitid and the amd64/arm64
kernel sigaction query with an eight-byte kernel signal set. STOP/CONT are never
accepted as exits, including Darwin's stopped-child waitid quirk. Owned test
processes change their own SIGCHLD dispositions; the parent policy is untouched.

A process group is not arbitrary descendant containment: a target can create a
new group or session. A successful signal request does not prove every member
has terminated. After KILL, readiness is bounded; failure reports unknown
closure. A failed final group signal can retain a known native leader status
while group closure remains unknown. No PID scans, reuse experiments or
bystander signals supply authority.

Cmd.WaitDelay bounds ordinary pipe draining after the leader exits. It cannot
interrupt a caller's blocked stdin Read or output Write method. A reaped leader is not proof that
escaped descendants or all streams have closed. CLI SIGINT/SIGTERM cancellation
uses a context; abrupt CLI death does not guarantee its independently grouped
target is contained. LanguageStack execution remains blocked until the separate
inherited-group harness policy is reviewed.

## Delegated group cleanup

`--process-group=inherited` is an explicit opt-in for a caller that owns the
surrounding group and its cleanup. Capture does not create a target group and
signals only the held positive child PID. It never signals `-childPID` or the
inherited group. Once that target is waitable, cancellation disables further
signals and reaps it; cleanup of other group members remains the caller's duty.
The status records `process_group=inherited` and
`process_cleanup_scope=target_only_group_cleanup_delegated`. These fields declare
the policy, not proof that an external owner exists or all descendants closed.
The default `new` mode and its group cancellation are unchanged.
