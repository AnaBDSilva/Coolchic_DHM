from dataclasses import dataclass, field
from typing import Optional
import numpy as np

@dataclass
class ReconstructionState:
    hologram: np.ndarray
    distance: float
    zextr: float
    roi: Optional[tuple] = None
    mask: Optional[np.ndarray] = None
    phase: Optional[np.ndarray] = None

@dataclass(frozen=True)
class ReconstructionParams:
    BASE_PIXEL_SIZE = 2.2e-6

    wavelength: float
    mtransv: float # Ampliação da objetiva do microscópio [x]
    decmt: bool # Subamostrar os píxeis (1/2)?
    dx: float = field(init=False) # passo entre píxeis
    nout: int     # Tamanho do holograma

    def __post_init__(self):
        # Subamostragem de píxeis para câmaras a cores (False -> câmara monocromática: Guppy Pro 503b; True -> câmara a cores: Guppy Pro 503c)
        object.__setattr__(self, "dx", 2 * self.BASE_PIXEL_SIZE if self.decmt else self.BASE_PIXEL_SIZE)
        
    def zi_to_zo(self, zi: float) -> float:
        fl = 16
        zo = 1000*zi*fl/(self.mtransv*(zi + fl*self.mtransv))
        return zo

    def zo_to_zi(self, zo: float) -> float:
        fl = 16
        zi = (zo*fl*self.mtransv**2)/(-zo*self.mtransv + fl)
        return zi