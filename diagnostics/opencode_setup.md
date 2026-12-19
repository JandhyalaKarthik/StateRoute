# Local OpenCode and MLX setup diagnosis

## Root cause

The OpenCode CLI failed before dispatching a prompt. The reproduced error was:

```text
PlatformError: PermissionDenied: FileSystem.open
(~/.local/share/opencode/log/opencode.log)
EPERM: operation not permitted, open .../opencode.log
```

The workspace sandbox permits writes in this repository and `/private/tmp`, but
not in `~/.local/share/opencode`. The failure was therefore a log/data-directory
permission problem, not a bad model name, provider configuration, or MLX
inference error. OpenCode's normal data directory follows `XDG_DATA_HOME`; setting
only `XDG_CONFIG_HOME` would not fix the log path.

## Reproducible fix

Keep the existing user config and move the writable OpenCode data/log directory
to `/private/tmp` for this sandboxed run:

```sh
TASK_OC=/private/tmp/stateroute-opencode-data
mkdir -p "$TASK_OC"
XDG_DATA_HOME="$TASK_OC" opencode debug paths
XDG_DATA_HOME="$TASK_OC" opencode --version
```

`debug paths` then reports logs and session database beneath
`/private/tmp/stateroute-opencode-data/opencode/`; config remains at
`~/.config/opencode`, including the configured local provider at
`http://127.0.0.1:8080/v1`.

## End-to-end smoke check

With local host access enabled for the loopback MLX service, this command
completed and returned `LOCAL_MLX_OK`:

```sh
TASK_OC=/private/tmp/stateroute-opencode-data
TASK_STATE=/private/tmp/stateroute-opencode-state
mkdir -p "$TASK_OC" "$TASK_STATE"
XDG_DATA_HOME="$TASK_OC" XDG_STATE_HOME="$TASK_STATE" \
  opencode run --format json \
  --model mlx/mlx-community/Qwen3-Coder-Next-4bit \
  "Reply with exactly: LOCAL_MLX_OK"
```

The run used the existing local OpenCode configuration and the model endpoint
on port 8080. The temporary data path is appropriate for this sandboxed session;
for a persistent setup, set `XDG_DATA_HOME` to a user-writable directory that
is also permitted by the active sandbox policy.
