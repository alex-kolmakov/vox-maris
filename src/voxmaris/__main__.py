"""`python -m voxmaris` runs the same command line as the `voxmaris` script."""

import sys

from voxmaris.cli import main

if __name__ == "__main__":
    sys.exit(main())
