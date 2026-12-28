# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for ignition.preparation.frontend.decision_settings validation."""

import json
import pytest

from ignition.preparation.frontend import decision_settings, frontend_assets, prepare_frontend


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
    with pytest.raises(ValueError, match="has_template=True"):
        decision_settings(
            has_template=False,
            max_slots=4,
            slot_token_ids=[1],
            vocabulary=100,
            prefix_boundary_token_id=10,
        )
    with pytest.raises(ValueError, match="prefix_boundary_token_id"):
        decision_settings(
            has_template=True,
            max_slots=4,
            slot_token_ids=[1],
            vocabulary=100,
            input_vocabulary=50,
            prefix_boundary_token_id=50,
        )


def test_prepare_frontend_and_assets_wire_decision_spec_and_template(tmp_path):
    (tmp_path / "tokenizer.json").write_text("{}")
    (tmp_path / "tokenizer_config.json").write_text(json.dumps({"bos_token": "<bos>", "eos_token": "<eos>"}))
    (tmp_path / "chat_template.jinja").write_text("{{ messages }}")
    dec_tpl = tmp_path / "decision_template.jinja"
    dec_tpl.write_text("{{ state }}{% mark %}{{ instructions }}")

    assets = frontend_assets(tmp_path, decision_template=dec_tpl)
    assert set(assets) == {"tokenizer", "chat_template", "decision_template"}
    assert assets["decision_template"]["path"] == str(dec_tpl)

    frontend = prepare_frontend(
        tmp_path,
        eos_token_ids=[1],
        decision_spec={
            "has_template": True,
            "max_slots": 4,
            "slot_token_ids": [10, 11],
            "vocabulary": 100,
        },
    )
    assert frontend["decision"] == {
        "has_template": True,
        "max_slots": 4,
        "slot_token_ids": [10, 11],
    }

    with pytest.raises(ValueError, match="encode_only"):
        prepare_frontend(
            tmp_path,
            eos_token_ids=[1],
            encode_only=True,
            decision_spec={
                "has_template": True,
                "max_slots": 4,
                "slot_token_ids": [10, 11],
                "vocabulary": 100,
            },
        )
