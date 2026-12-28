# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for ignition.preparation.frontend.decision_settings validation."""

import pytest

from ignition.preparation.frontend import decision_settings


def test_decision_settings_validates_and_normalizes():
    payload = decision_settings(
        has_template=True,
        max_slots=256,
        slot_token_ids=[10, 20, 30],
        vocabulary=1000,
        prefix_boundary_token_id=99,
    )
    assert payload == {
        "has_template": True,
        "max_slots": 256,
        "slot_token_ids": [10, 20, 30],
        "prefix_boundary_token_id": 99,
    }


def test_decision_settings_rejects_invalid_inputs():
    with pytest.raises(TypeError, match="has_template"):
        decision_settings(has_template=1, max_slots=4, slot_token_ids=[1], vocabulary=100)
    with pytest.raises(ValueError, match="max_slots"):
        decision_settings(has_template=True, max_slots=0, slot_token_ids=[1], vocabulary=100)
    with pytest.raises(ValueError, match="slot_token_ids"):
        decision_settings(has_template=True, max_slots=4, slot_token_ids=[], vocabulary=100)
    with pytest.raises(ValueError, match="duplicate"):
        decision_settings(has_template=True, max_slots=4, slot_token_ids=[1, 1], vocabulary=100)
    with pytest.raises(ValueError, match="out of vocabulary"):
        decision_settings(has_template=True, max_slots=4, slot_token_ids=[100], vocabulary=100)
    with pytest.raises(ValueError, match="prefix_boundary_token_id"):
        decision_settings(
            has_template=True,
            max_slots=4,
            slot_token_ids=[1],
            vocabulary=100,
            input_vocabulary=50,
            prefix_boundary_token_id=50,
        )
