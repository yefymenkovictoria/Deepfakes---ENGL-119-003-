# Copyright (C) 2026 Victoria Yefymenko
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Safeguard hook points (placeholders for the next project phase).

Author: Victoria Yefymenko

The report evaluates four safeguard layers. Each will plug in here as a `Safeguard`
that sees the original frame and the deepfaked frame and returns a verdict. They are
deliberately NOT implemented yet: this phase is the live simulator only.

  detection   -> classifier score / AUC under adversarial edits (Carlini & Farid)
  watermark   -> embed + recover a mark, then attack it (Saberi et al.)
  hash match  -> perceptual hash vs. a blocklist; Hamming threshold (Jain et al.)
  literacy    -> prompts that train people to look for artefacts (Kobis; Vogler)
"""
from __future__ import annotations

from abc import ABC, abstractmethod


class Safeguard(ABC):
    name = "unnamed"

    @abstractmethod
    def inspect(self, original, fake) -> dict:
        """Return {'flagged': bool, 'score': float, ...} for one frame."""


REGISTRY: list[Safeguard] = []


def run_all(original, fake) -> list[dict]:
    return [{"name": s.name, **s.inspect(original, fake)} for s in REGISTRY]
