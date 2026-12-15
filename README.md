# EvoWorld

![CI](https://github.com/Prithith/evoworld/actions/workflows/ci.yml/badge.svg)

A reproducible artificial-life simulation built to study one question:

> When is an inner "mind" (memory and learning) worth its energy cost in a changing environment?

**Status:** early development (Stage 0, foundation). No simulation results yet.

## Setup

    python -m venv .venv
    .venv\Scripts\activate
    pip install -e ".[dev]"
    pytest

## Principles

- Every run is reproducible from an explicit integer seed.
- Learning (within one lifetime) and evolution (across generations) are separate mechanisms.
- Claims are about this model only, supported by multi-seed experiments with controls.