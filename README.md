# colab-mcp

An MCP server that lets Claude (Claude Code, Claude Desktop, or any MCP client) run code on
**Google Colab runtimes, including free and Pro GPUs and TPUs, entirely in the background**.
You don't need a browser tab or a "Connect" button.

- **Starts runtimes by itself.** The first time code runs, a CPU runtime is created automatically.
  Ask for a GPU (`T4`, `L4`, `A100`, ...) or TPU at any time.
- **Edits notebooks.** It can add, edit, find-and-replace, move, delete, run and run-all cells in a
  real `.ipynb` file. Outputs, including plots as images, are saved into the file, so you can open
  it in VS Code, Jupyter or Colab.
- **Gives readable errors.** Every failure says which stage broke (`[auth]`, `[colab-api]`,
  `[runtime]`, `[kernel]`, `[notebook]`, `[files]`) and **how to fix it**. You never get a bare `false`.
- **Handles long jobs.** Training runs keep going after a tool call times out. Poll them with
  `wait_for_execution` and stop them with `interrupt_kernel`.
- **Survives restarts.** If Claude restarts, the server reconnects to the same runtime, so your
  variables are still there.

It uses the same public Colab API (`colaboratory.googleapis.com`) as Google's official Colab VS
Code extension.

## Tools

| Area | Tools |
|---|---|
| Setup / diagnostics | `status`, `login`, `logout`, `setup_help` |
| Runtime | `start_runtime`, `change_runtime_type`, `stop_runtime`, `list_runtime_types`, `list_runtimes`, `runtime_info`, `restart_kernel`, `interrupt_kernel` |
| Notebook | `open_notebook`, `list_cells`, `get_cell`, `add_cell`, `edit_cell`, `replace_in_cell`, `delete_cell`, `move_cell`, `run_cell`, `run_cells`, `clear_outputs` |
| Code | `execute_code` (scratch, not saved to the notebook), `wait_for_execution` |
| Files on the VM | `upload_file`, `download_file`, `list_runtime_files`, `delete_runtime_file` |

## One-time setup (about 5 minutes)

The server signs in as **you**, using an OAuth client in your own Google Cloud project:

1. Install [`uv`](https://docs.astral.sh/uv/): `pip install uv`
2. Create (or pick) a Google Cloud project: https://console.cloud.google.com/projectcreate
3. Enable the **Colab API** in it: https://console.cloud.google.com/apis/library/colaboratory.googleapis.com
4. Configure the OAuth consent screen (**External**) and add your Google account as a **test user**:
   https://console.cloud.google.com/auth/overview
5. Create an OAuth client of type **Desktop app**: https://console.cloud.google.com/auth/clients.
   Download its JSON and save it as `~/.colab-mcp/client_secret.json`
   (on Windows, `C:\Users\<you>\.colab-mcp\client_secret.json`).
6. Sign in once and check everything:

   ```
   uv run --directory /path/to/colab-mcp colab-mcp login
   uv run --directory /path/to/colab-mcp colab-mcp doctor --start
   ```

   `doctor` checks each step and prints exactly what's wrong. `--start` also spins up a CPU
   runtime, runs a line of Python, and shuts the runtime down again.

> Alternative to steps 2–5: if you already use `gcloud`, run
> `gcloud auth application-default login --scopes=openid,https://www.googleapis.com/auth/userinfo.email,https://www.googleapis.com/auth/cloud-platform,https://www.googleapis.com/auth/colaboratory`
> and the server will use those credentials. Your ADC quota project must have the Colab API enabled.

## Add it to Claude

### Claude Code

```
claude mcp add colab --scope user -- uv run --directory /path/to/colab-mcp colab-mcp
```

or straight from GitHub:

```
claude mcp add colab --scope user -- uvx --from git+https://github.com/StivoMix/colab-mcp colab-mcp
```

### Claude Desktop

Edit `claude_desktop_config.json` (Settings → Developer → Edit Config):

```json
{
  "mcpServers": {
    "colab": {
      "command": "uv",
      "args": ["run", "--directory", "C:/path/to/colab-mcp", "colab-mcp"],
      "env": {
        "COLAB_MCP_WORKDIR": "C:/Users/<you>/Documents/colab-notebooks"
      }
    }
  }
}
```

Set `COLAB_MCP_WORKDIR` for Claude Desktop. Relative notebook paths resolve against it, because
Desktop's own working directory isn't a useful place for notebooks.

## Configuration (environment variables)

| Variable | Default | Meaning |
|---|---|---|
| `COLAB_MCP_HOME` | `~/.colab-mcp` | Where the client secret, login token, state and logs live |
| `COLAB_MCP_CLIENT_SECRETS` | `$COLAB_MCP_HOME/client_secret.json` | OAuth client file |
| `COLAB_MCP_WORKDIR` | current directory | Base for relative notebook / download paths |
| `COLAB_MCP_DEFAULT_ACCELERATOR` | `NONE` (CPU) | Runtime type that gets auto-started, e.g. `T4` |
| `COLAB_MCP_DEFAULT_HIGH_RAM` | `false` | Auto-start a High-RAM machine |
| `COLAB_MCP_EAGER_START` | `false` | Start the default runtime as soon as the server boots (only if already signed in) |
| `COLAB_MCP_STOP_ON_EXIT` | `false` | Delete the runtime when the server shuts down cleanly |
| `COLAB_MCP_LOGIN_TIMEOUT` | `300` | Seconds `login` waits for you in the browser |

By default runtimes are **not** stopped when Claude quits, so your variables survive a restart.
Colab reclaims idle runtimes on its own. Call `stop_runtime` when you're done with a GPU to stop
using compute units.

## Troubleshooting

Ask Claude to call **`status`**, or run `colab-mcp doctor`. Both show sign-in state, runtime and
kernel state, the last error, and the path of the log file (`~/.colab-mcp/logs/`).

| Message | Meaning |
|---|---|
| `[auth] No OAuth client file found` | Setup step 5 is missing. |
| `[colab-api] ... Colab API is not enabled` | Do setup step 3 using the link in the error, wait a minute, then retry. |
| `[auth] ... access_denied` | Your account isn't a test user on the consent screen (step 4). |
| `[runtime] ... usage limit` / `isn't eligible` | Out of GPU quota, or the GPU needs Pro. Use `accelerator="NONE"` or `list_runtime_types`. |
| `[runtime] ... maximum number of active runtimes` | Use `list_runtimes` and `stop_runtime` on one. |
| `[runtime] The runtime was shut down by Colab` | It idled out. `start_runtime` gets a fresh one. |
| `NOTE: ... drive.mount()` | Features that need the Colab web page (Drive mount, `google.colab.auth`, `input()`) don't work headlessly. Use `upload_file` / `download_file`. |

## Development

```
uv sync
uv run pytest      # end-to-end tests against a fake Colab API + fake Jupyter kernel
uv run ruff check src tests && uv run ruff format src tests
```

Licensed under Apache 2.0. Derived from [googlecolab/colab-mcp](https://github.com/googlecolab/colab-mcp).
