"""Reference full-order models for the test cases of the paper.

Every solver has initial_condition(), step(q, t) and simulate(q0, n_steps).
"""
from .burgers import Burgers
from .fisher_kpp import FisherKPP
from .shear_layer import ShearLayer
from .thermals import Thermals
from .turbulence import ForcedTurbulence
from .fitzhugh_nagumo import FitzHughNagumo, LiftedFHN

__all__ = ["Burgers", "FisherKPP", "ShearLayer", "Thermals", "ForcedTurbulence",
           "FitzHughNagumo", "LiftedFHN"]
