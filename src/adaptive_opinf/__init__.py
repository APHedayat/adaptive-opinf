"""Adaptive operator inference: OpInf reduced models whose basis and learned
operator are adapted online from occasional correction signals."""

from .model import OpInfModel
from .pod import pod_basis
from .static import StaticOpInf
from .adaptive import AdaptiveOpInf
from .trackers import Tracker, ISVD, Oja, OneStep, GROUSE, PAST, WindowedSVD, Direct
from .updates import OperatorUpdate, RLS, TransportOnly, Refit, TransportRefit
from .corrections import Correction, CoarseFOM, ROMInitialized, SensorCorrection
from .sensors import SensorArray, calibrate_beta, periodic_laplacian
from .metrics import relative_error, error_history, projection_floor

__version__ = "0.1.0"

__all__ = [
    "OpInfModel", "pod_basis", "StaticOpInf", "AdaptiveOpInf",
    "Tracker", "ISVD", "Oja", "OneStep", "GROUSE", "PAST", "WindowedSVD", "Direct",
    "OperatorUpdate", "RLS", "TransportOnly", "Refit", "TransportRefit",
    "Correction", "CoarseFOM", "ROMInitialized", "SensorCorrection",
    "SensorArray", "calibrate_beta", "periodic_laplacian",
    "relative_error", "error_history", "projection_floor",
]
