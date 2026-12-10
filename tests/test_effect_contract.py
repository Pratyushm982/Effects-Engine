"""Runs every contract check for every registered effect (PLAN.md §5.8)."""
import pytest

from engine.core.contract import CHECKS
from engine.core.registry import all_effects

EFFECT_IDS = [s.id for s in all_effects()]


@pytest.mark.parametrize("check", sorted(CHECKS))
@pytest.mark.parametrize("effect_id", EFFECT_IDS)
def test_contract(effect_id, check):
    CHECKS[check](effect_id)
