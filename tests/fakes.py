"""Test doubles shared by the test modules."""

from collections.abc import Iterator

from core.model_metadata import GenerationParams, Message, ProviderStatus, StreamEvent, Usage


class FakeProvider:
    """An in-memory inference provider that replays fixed chunks."""

    name = "fake"

    def __init__(
        self,
        chunks: tuple[str, ...] = ("Hello", " world"),
        usage: Usage | None = Usage(3, 2),
        installed: frozenset[str] = frozenset(),
        available: bool = True,
    ) -> None:
        self.chunks = chunks
        self.usage = usage
        self.installed = installed
        self.available = available
        self.calls: list[tuple[str, list[Message], GenerationParams]] = []

    def status(self) -> ProviderStatus:
        return ProviderStatus(self.available, "fake provider", self.installed)

    def stream_chat(
        self, model_id: str, messages: list[Message], params: GenerationParams
    ) -> Iterator[StreamEvent]:
        self.calls.append((model_id, messages, params))
        for chunk in self.chunks:
            yield StreamEvent(delta=chunk)
        yield StreamEvent(usage=self.usage)
