# Move one existing window

Only the owning chat window performs this cutover. Keep the original directory as a backup.

1. Extract project paths, outstanding obligations and project-specific dispatch rules from the old BRIEF.md into a private project file. From the installed bridge directory run `scheduler/sched init window-a --project-brief /path/to/project.md`. Leave the new instance stopped.
2. Pause senders and old watchers. In the old directory (for example `~/workspace/scheduler/`) request STOP and let the current batch finish. Confirm the old PID and its provider processes have exited. Check the last turn for failed or partially recorded dispatches before replaying anything.
3. Copy the following files by value into `~/.local/state/llm-scheduler/window-a/`, retaining names and replacing initialized placeholders. Never link state directories.

| Old path | Destination and purpose |
| --- | --- |
| neon.conv, neon.conv.history | Same names for Neon resume and history |
| backend, every session file named in the chain (neon.conv, opus.session, astra.thread), config.json, routing.json, HANDOFF-scheduler.md | Same names if present, preserving the active scheduler and any instance override of the chain |
| LEDGER.md, watch.tsv, handled.txt | Same names, copied together from the stopped snapshot, including exact timestamps |
| inbox/*.msg, inbox/done/, turns/ | Preserve pending names, completed messages and turn evidence |
| attn/, attn-seen.txt | Preserve unread markers and acknowledgements. Old absolute links still point to the backup |
| ROTATE | Copy only if a fresh session is pending |

4. Compare the copied files and pending message names against the snapshot. Leave STOP, PID, locks, programs and old logs behind. Rotation counters start over. Check that resumed providers use the new working directory and update old paths in project instructions. If resume is tied to the old workspace, create ROTATE before starting and resume work from the ledger.
5. Keep the new instance stopped until an explicit restart. Leave STOP in the original directory. Set ROTATE for a fresh session after a workspace move. A retired backend must never run a final handoff. Review any pending messages and READY keys without consuming them.
6. When resumption is authorized, run `scheduler/sched start window-a`, check `scheduler/sched status window-a`, redirect senders and arm `scheduler/sched watch window-a` in the background. Check active and archived bridge states against the ledger. Only the latest state per ID is visible. Inspect error markers and turns before explicitly resending failed requests. A completed attempt consumes its batch even on failure.

To roll back, pause senders, stop the new instance, wait for stopped status and reconcile changed IDs, ledger, watches, handled keys, inbox and attention receipts back into the backup before restarting the original. Never run both.
