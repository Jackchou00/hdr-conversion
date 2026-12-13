from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from hdrconv.convert.gainmap import gainmap_to_hdr, hdr_to_gainmap
from hdrconv.convert.resolve import (
    AlternateColourPolicy,
    resolve_colour_image,
    resolve_gainmap,
)
from hdrconv.core import (
    DEFAULT_GAINMAP_OFFSET,
    ColourImage,
    EncodedImage,
    GainmapMetadata,
    GainmapPayload,
    GainmapPlane,
    Primaries,
    Transfer,
)

ICC_DIR = Path(__file__).resolve().parents[1] / "icc"
P3_SDR_ICC = (ICC_DIR / "p3_sdr.icc").read_bytes()
BT2020_SDR_ICC = (ICC_DIR / "bt2020_sdr.icc").read_bytes()
BT2020_PQ_ICC = (ICC_DIR / "bt2020_pq.icc").read_bytes()


def _synthetic_linear_hdr(peak: float = 8.0) -> np.ndarray:
    rng = np.random.default_rng(7)
    data = rng.random((64, 64, 3), dtype=np.float32)
    data[:16] *= peak  # highlights above SDR white
    return data


def _p3_baseline() -> ColourImage:
    return ColourImage(
        data=np.full((64, 64, 3), [0.8, 0.3, 0.1], dtype=np.float32),
        transfer=Transfer.SRGB,
        primaries=Primaries.P3_D65,
    )


def test_round_trip_recovers_hdr_and_headroom():
    hdr_data = _synthetic_linear_hdr(peak=8.0)
    hdr = ColourImage(
        data=hdr_data, transfer=Transfer.LINEAR, primaries=Primaries.P3_D65
    )

    payload = hdr_to_gainmap(hdr)
    reconstructed = gainmap_to_hdr(payload)

    assert payload.metadata.alternate_hdr_headroom == pytest.approx(
        np.log2(8.0), abs=1e-2
    )
    assert payload.metadata.use_base_colour_space is True
    assert payload.baseline.icc_profile == P3_SDR_ICC
    assert payload.gainmap_icc is None
    assert reconstructed.primaries is Primaries.P3_D65
    assert reconstructed.transfer is Transfer.LINEAR

    np.testing.assert_allclose(reconstructed.data, hdr_data, rtol=0.005, atol=0.0001)


@pytest.mark.parametrize("convert_first", [False, True])
def test_p3_baseline_recovers_bt2020_hdr(convert_first):
    hdr = ColourImage(
        data=_synthetic_linear_hdr(),
        transfer=Transfer.LINEAR,
        primaries=Primaries.BT2020,
    )
    baseline = _p3_baseline()
    if convert_first:
        baseline = baseline.to_primaries(Primaries.BT2020)

    payload = hdr_to_gainmap(hdr, baseline=baseline)

    assert payload.baseline.icc_profile == (
        BT2020_SDR_ICC if convert_first else P3_SDR_ICC
    )
    assert payload.metadata.use_base_colour_space is convert_first
    assert payload.gainmap_icc == (None if convert_first else BT2020_PQ_ICC)

    reconstructed = gainmap_to_hdr(payload)
    assert reconstructed.primaries is Primaries.BT2020
    np.testing.assert_allclose(reconstructed.data, hdr.data, rtol=0.013, atol=0.00021)


@pytest.mark.parametrize("transfer", list(Transfer))
def test_baseline_transfer_preserves_sdr_gray_and_white(transfer):
    linear = ColourImage(
        data=np.array(
            [[[0.0, 0.0, 0.0], [0.5, 0.5, 0.5], [1.0, 1.0, 1.0]]], dtype=np.float32
        ),
        transfer=Transfer.LINEAR,
        primaries=Primaries.P3_D65,
    )
    hdr = replace(linear, data=linear.data * 4, primaries=Primaries.BT2020)
    payload = hdr_to_gainmap(
        hdr.to_transfer(Transfer.PQ), baseline=linear.to_transfer(transfer)
    )
    np.testing.assert_array_equal(payload.baseline.data[0, :, 0], [0, 188, 255])
    assert payload.baseline.icc_profile == P3_SDR_ICC
    assert payload.gainmap_icc == BT2020_PQ_ICC
    np.testing.assert_allclose(gainmap_to_hdr(payload).data, hdr.data, atol=0.01)


@pytest.mark.parametrize("transfer", list(Transfer))
def test_explicit_hdr_baseline_is_not_silently_clipped(transfer):
    image = ColourImage(
        data=np.full((1, 1, 3), 1.5, dtype=np.float32),
        transfer=Transfer.LINEAR,
        primaries=Primaries.P3_D65,
    )
    with pytest.raises(ValueError, match="baseline"):
        hdr_to_gainmap(image, baseline=image.to_transfer(transfer))


def test_unknown_primaries_cannot_select_a_profile():
    unknown = replace(_p3_baseline(), primaries=None)
    with pytest.raises(ValueError, match="primaries"):
        hdr_to_gainmap(unknown)
    with pytest.raises(ValueError, match="primaries"):
        hdr_to_gainmap(_p3_baseline(), baseline=unknown)


@pytest.mark.parametrize("depth", [8, 10])
def test_quantized_gainmap_recovers_hdr(depth):
    hdr_data = _synthetic_linear_hdr(peak=4.0)
    hdr = ColourImage(
        data=hdr_data, transfer=Transfer.LINEAR, primaries=Primaries.P3_D65
    )
    baseline = ColourImage(
        data=np.clip(hdr_data * 0.25, 0.0, 1.0),
        transfer=Transfer.LINEAR,
        primaries=Primaries.P3_D65,
    )

    payload = hdr_to_gainmap(
        hdr,
        baseline=baseline,
        baseline_bit_depth=depth,
        gainmap_bit_depth=depth,
    )

    for plane in (payload.baseline, payload.gainmap):
        assert plane.bit_depth == depth
        assert plane.data.max() == (1 << depth) - 1

    reconstructed = gainmap_to_hdr(payload)
    decoded_baseline = resolve_colour_image(payload.baseline).to_linear().data
    expected_log = np.log2(
        (hdr_data + DEFAULT_GAINMAP_OFFSET)
        / (np.clip(decoded_baseline, 0.0, 1.0) + DEFAULT_GAINMAP_OFFSET)
    )

    np.testing.assert_allclose(
        payload.metadata.gainmap_min, expected_log.min(axis=(0, 1)), atol=1e-6
    )
    np.testing.assert_allclose(
        payload.metadata.gainmap_max, expected_log.max(axis=(0, 1)), atol=1e-6
    )
    half_step = np.ptp(expected_log, axis=(0, 1)) / (2 * ((1 << depth) - 1))
    error_limit = (hdr_data + DEFAULT_GAINMAP_OFFSET) * (np.exp2(half_step) - 1)
    assert np.all(np.abs(reconstructed.data - hdr_data) <= error_limit + 1e-6)


def test_strict_resolution_requires_gainmap_icc_for_alternate_space():
    payload = GainmapPayload(
        baseline=EncodedImage(
            data=np.zeros((4, 4, 3), dtype=np.uint8),
            bit_depth=8,
            icc_profile=P3_SDR_ICC,
        ),
        gainmap=GainmapPlane(data=np.zeros((4, 4, 3), dtype=np.uint8), bit_depth=8),
        metadata=GainmapMetadata(
            is_multichannel=True,
            use_base_colour_space=False,
            gainmap_min=(0.0, 0.0, 0.0),
            gainmap_max=(1.0, 1.0, 1.0),
            gainmap_gamma=(1.0, 1.0, 1.0),
            baseline_offset=(0.0, 0.0, 0.0),
            alternate_offset=(0.0, 0.0, 0.0),
        ),
        gainmap_icc=None,
    )

    with pytest.raises(ValueError, match="gainmap stream has no ICC"):
        resolve_gainmap(payload, alternate_policy=AlternateColourPolicy.STRICT)

    with pytest.warns(UserWarning, match="falling back to the baseline"):
        fallback = resolve_gainmap(
            payload, alternate_policy=AlternateColourPolicy.FALLBACK_BASELINE
        )
    assert fallback.alternate.primaries is Primaries.P3_D65
    assert fallback.alternate.source == "fallback-baseline"
