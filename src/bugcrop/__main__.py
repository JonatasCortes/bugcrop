"""``python -m bugcrop``: the same as the ``bugcrop`` command."""

import sys

from bugcrop._cli import main

sys.exit(main())
