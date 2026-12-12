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

Managed Venv and Conda installs synchronize Klygo and its Core requirements
from the root interpreter, including installed `cupy`, `py7zr` and `rarfile`
extras. A reused prefix is checked again before use. Keep `inherit=False`
for managed virtual environments. The Core installer uses uv and its package
cache. For index installations, it resolves the exact root version through
the configured indices because installed metadata does not identify the
original index.

`mode="system"` runs profile post-install steps with the current interpreter
after the initial dependencies. System mutation requires
`allow_system_mutation=True` and still honors PEP 668 protections.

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
with env.lease():
    subprocess.run([str(env.python), "-I", "-c", "import klygo; print(klygo.__version__)"],
                   env=env.environ, check=True)
```

See the [standalone example](../../../examples/environments/install.py) and
the [environment tests](../../../test/environments/test_environments.py).
