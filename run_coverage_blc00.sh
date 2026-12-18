#!/bin/bash
# Full (GPU) test suite with coverage, uploaded to Codecov. Needs CODECOV_TOKEN.
rm -f coverage.xml
pixi run -e gpu test --cov-report=xml
codecov -t "$CODECOV_TOKEN"
