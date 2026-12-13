"""Resolve coded samples using explicit colour settings, ICC profiles and fallback policies."""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from enum import StrEnum

import numpy as np

from hdrconv.core import (
    ColourImage,
    EncodedImage,
    GainmapMetadata,
    GainmapPayload,
    Primaries,
    Transfer,
)
from hdrconv.icc.infer import infer_from_icc


class InferencePolicy(StrEnum):
    """Policy for missing colour metadata during resolution."""

    STRICT = "strict"
    #: Use sRGB only when the source carries no ICC profile at all.
    ASSUME_SRGB = "assume_srgb"


class AlternateColourPolicy(StrEnum):
    """Policy for a gainmap that declares an alternate application space."""

    STRICT = "strict"
    #: Follow the ISO 21496-1 default and use the baseline space when the
    #: alternate colour space cannot be determined.
    FALLBACK_BASELINE = "fallback_baseline"


@dataclass(frozen=True, slots=True, kw_only=True)
class ColourSpace:
    """A colour-space descriptor, optionally recording where it came from."""

    primaries: Primaries | None
    transfer: Transfer | None = None
    source: str = "unknown"


@dataclass(frozen=True, slots=True, kw_only=True)
class ResolvedGainmap:
    """Colour-resolved baseline/alternate pair and decoded gainmap codes.

    ``gainmap`` holds float32 gainmap codes in ``[0, 1]``. They are still
    gainmap codes, not colour samples; :func:`hdrconv.convert.gainmap_to_hdr`
    applies the gamma/min/max/offset transform.
    """

    baseline: ColourImage
    alternate: ColourSpace
    gainmap: np.ndarray
    metadata: GainmapMetadata


def resolve_colour_image(
    encoded: EncodedImage,
    *,
    primaries: Primaries | None = None,
    transfer: Transfer | None = None,
    policy: InferencePolicy = InferencePolicy.ASSUME_SRGB,
) -> ColourImage:
    """Resolve transfer and primaries, preferring explicit values over ICC tags.

    Only a missing profile permits the sRGB fallback. Strict mode also
    requires known primaries.
    """
    data = encoded.normalized()

    if encoded.icc_profile is not None and (primaries is None or transfer is None):
        inferred = infer_from_icc(encoded.icc_profile)
        primaries = primaries or inferred.primaries
        transfer = transfer or inferred.transfer
    elif transfer is None and policy is InferencePolicy.ASSUME_SRGB:
        transfer = Transfer.SRGB
        primaries = primaries or Primaries.SRGB_709

    if transfer is None:
        raise ValueError(
            "cannot determine the transfer function; pass transfer "
            "explicitly or provide a readable ICC profile"
        )
    if primaries is None and policy is InferencePolicy.STRICT:
        raise ValueError(
            "cannot determine the colour primaries; pass primaries explicitly "
            "or provide a readable ICC profile"
        )
    return ColourImage(data=data, transfer=transfer, primaries=primaries)


def _alternate_space(
    payload: GainmapPayload, baseline: ColourImage, policy: AlternateColourPolicy
) -> ColourSpace:
    source = "baseline"
    if not payload.metadata.use_base_colour_space:
        if payload.gainmap_icc is None:
            reason = "use_base_colour_space is false but the gainmap stream has no ICC profile"
        else:
            inferred = infer_from_icc(payload.gainmap_icc)
            if inferred.primaries is not None:
                return ColourSpace(
                    primaries=inferred.primaries,
                    transfer=inferred.transfer,
                    source=inferred.primaries_source,
                )
            reason = "the gainmap ICC profile does not describe a known alternate colour space"
        if policy is AlternateColourPolicy.STRICT:
            if payload.gainmap_icc is None:
                reason += "; provide gainmap_icc or convert the baseline to the HDR colour space before encoding"
            raise ValueError(reason)
        warnings.warn(
            f"{reason}; falling back to the baseline colour space", stacklevel=3
        )
        source = "fallback-baseline"
    return ColourSpace(
        primaries=baseline.primaries, transfer=baseline.transfer, source=source
    )


def resolve_gainmap(
    payload: GainmapPayload,
    *,
    baseline_policy: InferencePolicy = InferencePolicy.ASSUME_SRGB,
    alternate_policy: AlternateColourPolicy = AlternateColourPolicy.STRICT,
    baseline_primaries: Primaries | None = None,
    baseline_transfer: Transfer | None = None,
) -> ResolvedGainmap:
    """Resolve the baseline and the colour space in which to apply the gainmap.

    When ``use_base_colour_space`` is false, the gainmap ICC describes the
    alternate space. ``alternate_policy`` controls fallback to the baseline.
    """
    metadata = payload.metadata
    baseline = resolve_colour_image(
        payload.baseline,
        primaries=baseline_primaries,
        transfer=baseline_transfer,
        policy=baseline_policy,
    )

    gainmap = payload.gainmap.normalized()
    if gainmap.ndim == 2:
        gainmap = gainmap[:, :, np.newaxis]

    return ResolvedGainmap(
        baseline=baseline,
        alternate=_alternate_space(payload, baseline, alternate_policy),
        gainmap=gainmap,
        metadata=metadata,
    )


__all__ = [
    "AlternateColourPolicy",
    "ColourSpace",
    "InferencePolicy",
    "ResolvedGainmap",
    "resolve_colour_image",
    "resolve_gainmap",
]
