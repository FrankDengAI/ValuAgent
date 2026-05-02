"""Model zoo: ValuAgent core + baselines (registered)."""

from valuagent.models.valuagent import ValuAgentModel
from valuagent.utils.registry import MODEL_REGISTRY

MODEL_REGISTRY.register("valuagent")(ValuAgentModel)

# Baselines self-register on import (after core model is registered).
import valuagent.models.baselines  # noqa: E402,F401

__all__ = ["MODEL_REGISTRY", "ValuAgentModel"]
