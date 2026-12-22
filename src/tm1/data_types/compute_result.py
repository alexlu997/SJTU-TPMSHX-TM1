from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

@dataclass
class ComputeResult:

    Q_W: float = 0.0
    dP_A_Pa: float = 0.0
    dP_B_Pa: float = 0.0
    T_out_A_K: float = 0.0
    T_out_B_K: float = 0.0

    converged: bool = True

    fields: Dict[str, Any] = field(default_factory=dict)

    coeffs: Dict[str, Any] = field(default_factory=dict)

    props: Dict[str, Any] = field(default_factory=dict)

    residuals: Dict[str, float] = field(default_factory=dict)

    zones: Optional[Dict[str, Any]] = None

    warnings: List[str] = field(default_factory=list)
    extrap_reasons: List[str] = field(default_factory=list)

    diagnostics: Dict[str, Any] = field(default_factory=dict)

    metadata: Dict[str, Any] = field(default_factory=dict)

__all__ = ['ComputeResult']
