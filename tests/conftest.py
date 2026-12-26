"""Shared fixtures. The index store goes to a throwaway folder, and a hashing embedder stands in for the model."""
import asyncio
import hashlib
import os
import re
import tempfile

# before the package is imported: never touch the index store of the machine that runs the tests
for name in [n for n in os.environ if n.startswith("VECGREP_")]:
    del os.environ[name]
os.environ["VECGREP_HOME"] = tempfile.mkdtemp(prefix="vecgrep_test_home_")

import numpy as np
import pytest


class HashingProvider:
    """Bag of words hashed into 384 dimensions: texts that share words are close. No download, same answer each time."""

    name, model, dims, batch_size = "local", "test-hashing", 384, 64

    def embed(self, texts):
        out = np.zeros((len(texts), self.dims), dtype=np.float32)
        for row, text in zip(out, texts):
            for word in re.findall(r"[a-z]+", text.lower()):
                row[int(hashlib.md5(word.encode()).hexdigest(), 16) % self.dims] += 1.0
            row /= max(float(np.linalg.norm(row)), 1e-6)
        return out


FILES = {
    "src/engine.h": """#pragma once

class Actor {
public:
    virtual ~Actor() = default;
    virtual void Update(float dt);
};

class Player : public Actor {
public:
    void Update(float dt) override;
    int health = 100;
};
""",
    "src/engine.cpp": """#include "engine.h"

#define TICK_RATE 60

static float ClampStep(float dt) {
    return dt > 1.0f ? 1.0f : dt;
}

void Actor::Update(float dt) {
    // ClampStep in a comment is no use of it
    ClampStep(dt);
}

void Player::Update(float dt) {
    Actor::Update(dt);
}
""",
    "tools/retry.py": '''"""Retry helpers."""

DEFAULT_ATTEMPTS = 3


def backoff_delay(attempt):
    """Seconds to wait before the next network attempt."""
    return 2 ** attempt


def run_with_retry(action):
    for attempt in range(DEFAULT_ATTEMPTS):
        if action():
            return backoff_delay(attempt)
    return None


def never_called():
    return "backoff_delay"
''',
    "secret/hidden.py": "def ignored_function():\n    pass\n",
    ".vecgrepignore": "secret/\n",
}


@pytest.fixture
def project(tmp_path, monkeypatch):
    """An indexed project: (call, root), where call(tool, **arguments) runs an MCP tool the way the server does."""
    from vecgrep import server

    provider = HashingProvider()
    monkeypatch.setattr(server, "_local_provider", lambda model: provider)
    root = tmp_path / "app"
    for rel, text in FILES.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_bytes(text.encode("utf-8"))

    def call(tool, **arguments):
        return asyncio.run(getattr(server, tool)(path=str(root), **arguments))

    assert call("index_codebase").startswith("Indexed 3 file(s)")
    assert call("index_graph").startswith("Graph built")
    return call, root
