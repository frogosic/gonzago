from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / ".env.example"
PLACEHOLDERS = (
    "ANTHROPIC_API_KEY=replace-with-your-anthropic-key",
    "OPENAI_API_KEY=replace-with-your-openai-key",
    "MISTRAL_API_KEY=replace-with-your-mistral-key",
    "GEMINI_API_KEY=replace-with-your-gemini-key",
    "GONZAGO_LOCAL_BASE_URL=http://127.0.0.1:11434/v1",
    "GONZAGO_LOCAL_API_KEY=replace-with-your-local-key",
)


def test_env_example_lists_the_live_key_placeholders() -> None:
    text = EXAMPLE.read_text(encoding="utf-8")
    lines = [line for line in text.splitlines() if line and not line.startswith("#")]

    assert lines == list(PLACEHOLDERS)
    assert "sk-" not in text


def test_gitignore_keeps_dotenv_out_of_git() -> None:
    ignored = (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()

    assert ".env" in ignored
    assert ".env.example" not in ignored
