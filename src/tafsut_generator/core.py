"""Public imports retained for clients of the original generator module."""

from .generator import SyntheticTimeSeriesGenerator
from .models._shared import SignalProperties
from .models.atomic import generate_atomic_shape
from .models.calendar import LatentCalendarLayer
from .models.calendar_templates import (
    CanonicalWaveTemplate, EventMixTemplate, EventSpec, EventTypeSpec, LatentCalendarBasis,
    MotifShapeSpec, MotifSlotTemplate, PiecewiseTemplate, SlotTemplate,
)
from .models.canonical import CanonicalProcessModule
from .models.events import ChangepointModule, ImpulseResponseModule
from .models.intermittency import IntermittencyModule
from .models.lagged import LaggedDriverModule
from .models.modulation import AMModule, FMModule
from .models.observation import ObservationModule, ScaleOffsetModule
from .models.residuals import ARResidualModule, LongRangeDependenceModule
from .models.seasonality import PeriodicLayer, SeasonalityModule
from .models.trend import TrendModule
from .settings import GeneratorConfig, IntermittencyMode, NoiseFamilyType

__all__ = [
    "AMModule",
    "ARResidualModule",
    "CanonicalProcessModule",
    "CanonicalWaveTemplate",
    "ChangepointModule",
    "EventMixTemplate",
    "EventSpec",
    "EventTypeSpec",
    "FMModule",
    "GeneratorConfig",
    "ImpulseResponseModule",
    "IntermittencyMode",
    "IntermittencyModule",
    "LaggedDriverModule",
    "LatentCalendarBasis",
    "LatentCalendarLayer",
    "LongRangeDependenceModule",
    "MotifShapeSpec",
    "MotifSlotTemplate",
    "NoiseFamilyType",
    "ObservationModule",
    "PeriodicLayer",
    "PiecewiseTemplate",
    "ScaleOffsetModule",
    "SeasonalityModule",
    "SignalProperties",
    "SlotTemplate",
    "SyntheticTimeSeriesGenerator",
    "TrendModule",
    "generate_atomic_shape",
]
