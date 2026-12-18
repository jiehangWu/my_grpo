"""Verifier for the hello-world task. Copied to /tests/ and run by test.sh."""

from pathlib import Path

HELLO = Path("/app/hello.txt")


def test_file_exists():
    assert HELLO.exists(), "/app/hello.txt was not created"


def test_file_contents():
    assert HELLO.read_text().strip() == "Hello, world!"
