# `environments.install`

```python
environments.install(
    profile, *, mode="venv", backend=None, workers=1, policy="reuse",
    inherit=False, offline=False, allow_system_mutation=False, root=None,
    verbose=True, max_log_lines=25, log_interval=1, log_timezone=None,
    log_color=False, save_logs=True,
)
```

Install one registered profile, a sequence of profiles, or `"all"`.
The default creates managed virtual environments with uv. Conda and
explicitly authorized system installations are also supported.
The `reuse` policy reuses registered environments in the ready state.
Use `repair` or `recreate` explicitly for an incomplete installation.
Environments become ready after dependency and profile post-install steps
finish. The return value is an `Environment` for one profile or a list in
the requested order.

`verbose` controls display, and `max_log_lines` and `log_interval`
control the live display history and refresh interval. `log_timezone`
accepts a numeric UTC hour offset, a `datetime.tzinfo`, or `None` for
local time. `log_color` colors the status tags. With `save_logs=True`,
subprocess output is also appended to the environment's log file.

With uv installed and network access available, run this script to prepare
Ultralytics and launch a command in its interpreter.

```python
import subprocess

from klygo import environments

env = environments.install("ultralytics")
subprocess.run([str(env.python), "--version"], env=env.environ, check=True)
```

See the [standalone example](../../../examples/environments/install.py) and
the [environment tests](../../../test/environments/test_environments.py).
