#!/usr/bin/env python3
"""CLI wrapper for Shortest-Job-First (SJF) GPU lock queue."""

from __future__ import annotations

import sys

from fast_shared.gpu_queue import main

if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
