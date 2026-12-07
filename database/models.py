"""Record types stored in the experiments table."""

from dataclasses import dataclass

from core.model_metadata import GenerationParams, GenerationResult

EXPERIMENT_KINDS = ("chat", "lab", "arena")
VERDICTS = ("win", "loss", "tie")


@dataclass(frozen=True)
class NewExperiment:
    """One model run, ready to be inserted."""

    kind: str  # one of EXPERIMENT_KINDS
    provider: str
    model_id: str
    system_prompt: str
    user_prompt: str
    response: str
    temperature: float
    top_p: float
    max_tokens: int
    latency_s: float
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    group_id: str | None = None  # arena runs of one comparison share a group id
    label: str = ""

    @classmethod
    def from_result(
        cls,
        kind: str,
        result: GenerationResult,
        system_prompt: str,
        user_prompt: str,
        params: GenerationParams,
        group_id: str | None = None,
        label: str = "",
    ) -> "NewExperiment":
        return cls(
            kind=kind,
            provider=result.provider,
            model_id=result.model_id,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            response=result.text,
            temperature=params.temperature,
            top_p=params.top_p,
            max_tokens=params.max_tokens,
            latency_s=result.latency_s,
            prompt_tokens=result.prompt_tokens,
            completion_tokens=result.completion_tokens,
            group_id=group_id,
            label=label,
        )
