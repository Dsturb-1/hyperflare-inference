# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for generic PREFILL_SPAN_LEFT / PREFILL_SPAN_RIGHT packing."""

from types import SimpleNamespace
import numpy as np
import pytest

from ignition.direct.packing import pack
from ignition.preparation import runtime_core_pb2 as pb


def _step_and_layout(tokens: int, spans: tuple[tuple[int, int], ...], start: int = 0):
    request = SimpleNamespace(
        slot=0,
        generation=1,
        prompt=list(range(start + tokens + 4)),
        pending_token=0,
        pages=[0, 1],
        consumed=start,
        spans=spans,
        core_parameters={},
    )
    lane = SimpleNamespace(request=request, start=start, tokens=tokens)
    step = SimpleNamespace(kind="prefill", lanes=[lane], graph="prefill_1")
    layout = SimpleNamespace(
        bindings={
            "prefill_1": [
                {"buffer": "span_left", "source": pb.PREFILL_SPAN_LEFT, "indexing": pb.PACKED_TOKEN, "value_offset": 0},
                {"buffer": "span_right", "source": pb.PREFILL_SPAN_RIGHT, "indexing": pb.PACKED_TOKEN, "value_offset": 0},
            ]
        },
        buffer_specs={
            "span_left": (np.int32, (tokens,)),
            "span_right": (np.int32, (tokens,)),
        },
        capacity=1,
        page_views={},
        eos=[],
        execution_rows=1,
        state_row=lambda slot: slot,
        snapshot_row=lambda snap: 0,
    )
    return step, layout


def _decode(uploads, name: str) -> list[int]:
    for buf, offset, raw in uploads:
        if buf == name:
            assert offset == 0
            return np.frombuffer(raw, dtype=np.int32).tolist()
    raise AssertionError(f"missing upload for {name}")


def test_prefill_span_left_and_right_pack_two_blocks_and_warm_suffix():
    assert pb.PREFILL_SPAN_LEFT == 54
    assert pb.PREFILL_SPAN_RIGHT == 55

    # Cold two-block prefill: [0..4) and [4..7)
    step, layout = _step_and_layout(7, ((0, 4), (4, 7)), start=0)
    uploads = pack(layout, step)
    assert _decode(uploads, "span_left") == [0, 1, 2, 3, 0, 1, 2]
    assert _decode(uploads, "span_right") == [3, 2, 1, 0, 2, 1, 0]

    # Warm suffix prefill: prefix [0..4) cached, prefilling [4..7)
    step_warm, layout_warm = _step_and_layout(3, ((0, 4), (4, 7)), start=4)
    uploads_warm = pack(layout_warm, step_warm)
    assert _decode(uploads_warm, "span_left") == [0, 1, 2]
    assert _decode(uploads_warm, "span_right") == [2, 1, 0]


def test_prefill_span_split_across_chunk_fails_closed():
    step, layout = _step_and_layout(4, ((0, 6),), start=0)
    with pytest.raises(ValueError, match="prefill splits an atomic prefill span"):
        pack(layout, step)
