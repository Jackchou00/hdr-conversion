"""Tests for UltraHDR XMP metadata parsing."""

import pytest

from hdrconv.io.ultrahdr import _hdrgm_to_gainmap_metadata, _parse_hdrgm_metadata

HDRGM_NS_DECL = 'xmlns:hdrgm="http://ns.adobe.com/hdr-gain-map/1.0/"'
RDF_NS_DECL = 'xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"'

# -----------------------------------------------------------------------------
# _hdrgm_to_gainmap_metadata defaults (Adobe Gain Map 1.0)
# -----------------------------------------------------------------------------


@pytest.mark.parametrize("channels", [1, 3])
def test_scalar_xmp_defaults_apply_to_each_gainmap_channel(channels):
    meta = _hdrgm_to_gainmap_metadata(
        {"Version": 1.0, "GainMapMin": -0.5, "GainMapMax": 2.3}, channels
    )
    assert meta.is_multichannel == (channels == 3)
    assert meta.gainmap_min == (-0.5,) * channels
    assert meta.gainmap_max == (2.3,) * channels
    assert meta.baseline_offset == (0.015625,) * channels
    assert meta.alternate_offset == (0.015625,) * channels
    assert meta.baseline_hdr_headroom == 0.0
    assert meta.alternate_hdr_headroom == 2.3


def test_explicit_offsets_are_kept():
    meta = _hdrgm_to_gainmap_metadata(
        {"Version": 1.0, "GainMapMax": 2.3, "OffsetSDR": 0.0, "OffsetHDR": 0.0},
        1,
    )
    assert meta.baseline_offset == (0.0,)
    assert meta.alternate_offset == (0.0,)


# -----------------------------------------------------------------------------
# _parse_hdrgm_metadata XMP serialization variants
# -----------------------------------------------------------------------------


def test_parse_attribute_form():
    xmp = (
        '<x:xmpmeta xmlns:x="adobe:ns:meta/">'
        f"<rdf:RDF {RDF_NS_DECL}>"
        f'<rdf:Description {HDRGM_NS_DECL} hdrgm:Version="1.0" '
        'hdrgm:GainMapMax="2.3" hdrgm:Gamma="1.2"/>'
        "</rdf:RDF></x:xmpmeta>"
    )
    parsed = _parse_hdrgm_metadata(xmp)
    assert parsed == {"Version": 1.0, "GainMapMax": 2.3, "Gamma": 1.2}


def test_parse_element_form_simple_properties():
    xmp = (
        '<x:xmpmeta xmlns:x="adobe:ns:meta/">'
        f"<rdf:RDF {RDF_NS_DECL}>"
        f"<rdf:Description {HDRGM_NS_DECL}>"
        "<hdrgm:Version>1.0</hdrgm:Version>"
        "<hdrgm:GainMapMax>2.3</hdrgm:GainMapMax>"
        "</rdf:Description></rdf:RDF></x:xmpmeta>"
    )
    parsed = _parse_hdrgm_metadata(xmp)
    assert parsed == {"Version": 1.0, "GainMapMax": 2.3}


def test_parse_multiple_descriptions_merged():
    xmp = (
        '<x:xmpmeta xmlns:x="adobe:ns:meta/">'
        f"<rdf:RDF {RDF_NS_DECL}>"
        f'<rdf:Description {HDRGM_NS_DECL} hdrgm:Version="1.0"/>'
        f'<rdf:Description {HDRGM_NS_DECL} hdrgm:GainMapMax="2.3" hdrgm:Gamma="1.2"/>'
        "</rdf:RDF></x:xmpmeta>"
    )
    parsed = _parse_hdrgm_metadata(xmp)
    assert parsed == {"Version": 1.0, "GainMapMax": 2.3, "Gamma": 1.2}


def test_parse_bare_rdf_root():
    xmp = (
        f"<rdf:RDF {RDF_NS_DECL}>"
        f'<rdf:Description {HDRGM_NS_DECL} hdrgm:GainMapMax="2.3"/>'
        "</rdf:RDF>"
    )
    parsed = _parse_hdrgm_metadata(xmp)
    assert parsed == {"GainMapMax": 2.3}


def test_parse_seq_form_still_works():
    xmp = (
        '<x:xmpmeta xmlns:x="adobe:ns:meta/">'
        f"<rdf:RDF {RDF_NS_DECL}>"
        f"<rdf:Description {HDRGM_NS_DECL}>"
        "<hdrgm:GainMapMax><rdf:Seq>"
        "<rdf:li>1.0</rdf:li><rdf:li>2.0</rdf:li><rdf:li>3.0</rdf:li>"
        "</rdf:Seq></hdrgm:GainMapMax>"
        "</rdf:Description></rdf:RDF></x:xmpmeta>"
    )
    parsed = _parse_hdrgm_metadata(xmp)
    assert parsed == {"GainMapMax": [1.0, 2.0, 3.0]}
