# Python environments

Use [`environments.install()`](api/install.md) to prepare registered model
profiles for standalone jobs. [`models.benchmark()`](../models/api/benchmark.md)
provisions profiles and runs jobs in their designated interpreters.

Managed Venv and Conda prefixes install Klygo from the root interpreter's
installation source and version. They also install the declared Core
dependencies and Core extras detected in that root. The Core extras are
`cupy`, `py7zr` and `rarfile`. Each backend profile supplies its own dependencies.

Klygo checks Core on creation, on lookup or profile reuse, and before issuing
a child environment mapping or lease. Installing a Core extra in the root
adds it to each managed prefix the next time Klygo prepares that prefix.
The registry records the original interpreter so a managed child can use the
same source. Synchronization installs missing or incompatible requirements
and leaves installed extras in place when they are removed from the root.

Use `register()` for an externally managed prefix. Launching an interpreter
directly bypasses the synchronization check.
