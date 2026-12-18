"""Test setup: a temporary data folder and tiny fake models.

The fakes let the whole pipeline run in seconds without downloading
models or calling an API, so the tests check our logic, not the models.
"""
from __future__ import annotations

import hashlib
import re

import numpy as np
import pytest

from trusttutor.config import settings
from trusttutor.llm.base import BaseLLM, set_llm
from trusttutor import models
from trusttutor.store import db


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


class FakeEmbedder:
    name = "fake-hash-embedder"
    dim = 256

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype="float32")
        for w in _words(text):
            v[int(hashlib.md5(w.encode()).hexdigest(), 16) % self.dim] += 1.0
        n = np.linalg.norm(v)
        return v / n if n else v

    def embed_passages(self, texts):
        return np.stack([self._vec(t) for t in texts])

    def embed_query(self, text):
        return self._vec(text)


class FakeReranker:
    name = "fake-overlap-reranker"
    STOP = {"what", "is", "the", "a", "an", "of", "explain", "how", "does", "in", "to", "and"}

    def score(self, query, passages):
        q = {w for w in _words(query) if w not in self.STOP}
        out = []
        for p in passages:
            pw = set(_words(p))
            out.append(len(q & pw) / len(q) if q else 0.0)
        return out


class FakeVerifier:
    """Entailment = share of the claim's content words found in the source text."""
    name = "fake-overlap-verifier"
    STOP = {"the", "and", "for", "with", "that", "this", "are", "into", "its", "each", "from", "same"}

    def entailment(self, pairs):
        out = []
        for premise, claim in pairs:
            cw = {w for w in _words(claim) if len(w) > 2 and w not in self.STOP}
            pw = set(_words(premise))
            out.append(len(cw & pw) / len(cw) if cw else 0.0)
        return out


class FakeLLM(BaseLLM):
    provider = "fake"

    def __init__(self):
        super().__init__("fake-model")
        self.reply = "Paging divides memory into fixed-size pages [S1]."
        self.calls = 0

    def _wait_for_rate_limit(self):
        return

    def _call(self, system, prompt, temperature, max_tokens):
        self.calls += 1
        return self.reply


@pytest.fixture()
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "data_dir", tmp_path / "data")
    db._initialised_for.clear()
    models.set_embedder(FakeEmbedder())
    models.set_reranker(FakeReranker())
    models.set_verifier(FakeVerifier())
    llm = FakeLLM()
    set_llm("fake", llm)
    monkeypatch.setattr(settings, "llm_provider", "fake")
    yield {"llm": llm, "tmp": tmp_path}
    models.set_embedder(None)
    models.set_reranker(None)
    models.set_verifier(None)


OS_NOTES = """# Unit 3: Memory Management

## Paging

Paging is a memory management scheme that divides the logical address space of a process
into fixed-size blocks called pages and physical memory into frames of the same size.
The page table maps each page number to a frame number. Paging avoids external fragmentation.

## Segmentation

Segmentation divides a program into variable-size logical units called segments, such as code,
stack and heap. Each segment has a base and a limit stored in the segment table.

# Unit 4: Deadlocks

## Necessary conditions

A deadlock can arise only if four conditions hold together: mutual exclusion, hold and wait,
no preemption and circular wait. Breaking any one of them prevents deadlock.

## Banker's algorithm

The Banker's algorithm avoids deadlock by checking whether granting a request leaves the system
in a safe state, where some order exists in which every process can finish.
"""


@pytest.fixture()
def notes_file(tmp_path):
    p = tmp_path / "os_notes.md"
    p.write_text(OS_NOTES)
    return p
