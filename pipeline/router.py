"""Validated session-level language state for the Concierge AI hotel agent."""

from __future__ import annotations

from dataclasses import dataclass


# Languages the session can be switched into. The locale is handed to TTS so the
# reply is spoken with the right accent, not just the right words.
#
# Every entry needs its name written in BOTH English and the language itself:
# explicit_language_request() only accepts a switch when the caller actually
# named the target, and a French speaker asks for "français", not "French".
LANGUAGES = {
    "en": {"name": "English", "locale": "en-US", "native": "English"},
    "es": {"name": "Spanish", "locale": "es-ES", "native": "Español"},
    "fr": {"name": "French", "locale": "fr-FR", "native": "Français"},
    "de": {"name": "German", "locale": "de-DE", "native": "Deutsch"},
    "it": {"name": "Italian", "locale": "it-IT", "native": "Italiano"},
    "pt": {"name": "Portuguese", "locale": "pt-BR", "native": "Português"},
    "hi": {"name": "Hindi", "locale": "hi-IN", "native": "हिन्दी"},
    "ar": {"name": "Arabic", "locale": "ar-SA", "native": "العربية"},
    "zh": {"name": "Chinese", "locale": "zh-CN", "native": "中文"},
    "ja": {"name": "Japanese", "locale": "ja-JP", "native": "日本語"},
    "ur": {"name": "Urdu", "locale": "ur-PK", "native": "اردو"},
}

# Built once, from the table above. The prompt, the tool enum, and the caller UI
# all read these instead of restating the list  -  a hardcoded copy is how the
# agent once told callers it spoke two languages while supporting ten.
LANGUAGE_CODES = list(LANGUAGES)
LANGUAGE_CHOICES = ", ".join(config["name"] for config in LANGUAGES.values())


@dataclass(frozen=True)
class Route:
    language: str
    locale: str
    changed: bool
    reason: str


class AgentRouter:
    """Keep validated language state selected by the agent's control tool."""

    def __init__(self, default_language: str = "en"):
        self.language = default_language if default_language in LANGUAGES else "en"

    def route(self) -> Route:
        """Return current session state; intent detection belongs to the LLM tool."""
        config = LANGUAGES[self.language]
        return Route(
            language=self.language,
            locale=config["locale"],
            changed=False,
            reason="session",
        )

    def set_language(self, language: str) -> Route:
        """Validate and persist a language requested through `set_language`."""
        if language not in LANGUAGES:
            raise ValueError(f"Unsupported language {language!r}")
        previous = self.language
        self.language = language
        config = LANGUAGES[self.language]
        return Route(
            language=self.language,
            locale=config["locale"],
            changed=self.language != previous,
            reason="set_language_tool",
        )

    def instruction(self) -> str:
        name = LANGUAGES[self.language]["name"]
        return (
            f"Current response language: {name}. Respond only in {name}. "
            "Keep hotel names, room names, prices, email addresses, and confirmation IDs unchanged."
        )
