"""Executable package shim: ``python -m cloud_assimilator``."""
from assimilator import main

if __name__ == "__main__":
    raise SystemExit(main())
