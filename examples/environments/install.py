"""Prepare a managed profile and verify its Klygo installation."""

import argparse
import subprocess

from klygo import environments


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", help="Registered profile to install")
    args = parser.parse_args()
    environment = environments.install(args.profile)
    with environment.lease():
        subprocess.run(
            [str(environment.python), "-I", "-c", "import klygo; print(klygo.__version__)"],
            env=environment.environ, check=True,
        )
