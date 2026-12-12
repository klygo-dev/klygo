"""Prepare a registered profile and inspect its Python interpreter."""

import argparse
import subprocess

from klygo import environments


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", help="Registered profile to install")
    args = parser.parse_args()
    environment = environments.install(args.profile)
    subprocess.run([str(environment.python), "--version"], env=environment.environ, check=True)
