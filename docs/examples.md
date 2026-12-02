# Examples

See GitHub repository for complete example code: [hdr-conversion/examples](https://github.com/Jackchou00/hdr-conversion/tree/main/examples)

## ISO 21496-1 Gainmap → PQ AVIF

Convert ISO 21496-1 Gainmap JPEG to PQ AVIF format:

```python
import hdrconv.io as io
import hdrconv.convert as convert
from hdrconv.core import Primaries, Transfer

# Read Gainmap file
gainmap_data = io.read_21496("images/iso21496.jpg")

# Convert to linear HDR. The result's ICC profile and primaries describe the
# reconstruction color space (BT.2020 for the reference file).
hdr = convert.gainmap_to_hdr(gainmap_data)

# Encode to PQ AVIF (Image uses a 203-nit reference white).
pq_image = hdr.to_primaries(Primaries.BT2020).to_transfer(Transfer.PQ)
io.write_22028_pq(pq_image, "output.avif")
```

## Apple HEIC → PQ AVIF

Convert Apple HEIC HDR format to standard PQ AVIF:

```python
import hdrconv.io as io
import hdrconv.convert as convert
from hdrconv.core import Primaries, Transfer

# Read Apple HEIC
heic_data = io.read_apple_heic("photo.HEIC")

# Convert to linear HDR (Display P3), then encode to PQ BT.2020 AVIF
hdr = convert.apple_heic_to_hdr(heic_data)
pq_image = hdr.to_primaries(Primaries.BT2020).to_transfer(Transfer.PQ)
io.write_22028_pq(pq_image, "output.avif")
```

## Apple HEIC → Gainmap JPEG (ISO 21496-1 + UltraHDR)

Generate both ISO 21496-1 and UltraHDR JPEGs from Apple HEIC:

```python
import hdrconv.io as io
import hdrconv.convert as convert

# Read Apple HEIC
heic_data = io.read_apple_heic("photo.HEIC")

# Convert to linear HDR (Display P3)
hdr = convert.apple_heic_to_hdr(heic_data)

# Load Display P3 ICC
with open("icc/Display P3.icc", "rb") as f:
    p3_icc = f.read()

# Generate Gainmap (baseline in P3)
gainmap_data = convert.hdr_to_gainmap(
    hdr,
    baseline=None,  # Auto-generate SDR baseline
    icc_profile=p3_icc,
    gamma=1.0,
)

# Write ISO 21496-1 and UltraHDR
io.write_21496(gainmap_data, "output_iso21496.jpg")
io.write_ultrahdr(gainmap_data, "output_uhdr.jpg")
```

## PQ AVIF/PNG/TIFF → ISO 21496-1 Gainmap

Convert pure PQ HDR data to ISO 21496-1 Gainmap format:

```python
import hdrconv.io as io
import hdrconv.convert as convert

# Read pure PQ HDR data; color metadata is caller-supplied
pq_data = io.read_22028(
    "image.avif", color_space="bt2020", transfer_function="pq"
)

# BT.2020 SDR profile: the auto-generated baseline is sRGB-encoded, not PQ/HLG
with open("icc/bt2020_sdr.icc", "rb") as f:
    bt2020_sdr_icc = f.read()

# Generate Gainmap (auto-create SDR baseline)
gainmap_data = convert.hdr_to_gainmap(
    pq_data,
    baseline=None,
    icc_profile=bt2020_sdr_icc,
    gamma=1.0,
)

# Write ISO 21496-1
io.write_21496(gainmap_data, "output_gainmap.jpg")
```

## iOS HDR Screenshot → UltraHDR

Convert iOS HDR screenshots (HEIC with tile-based HEVC) to UltraHDR:

!!! note "External Dependencies"
    Requires `MP4Box` (GPAC) and `ffmpeg`. Install on macOS: `brew install gpac ffmpeg`

```python
from hdrconv.io import read_ios_hdr_screenshot, write_ultrahdr

# Read iOS HDR screenshot
gainmap_image = read_ios_hdr_screenshot("screenshot.HEIC")

# Load and embed Display P3 ICC profile
with open("icc/Display P3.icc", "rb") as f:
    p3_icc = f.read()

gainmap_image["baseline_icc"] = p3_icc
gainmap_image["gainmap_icc"] = p3_icc

# Write directly as UltraHDR (no conversion needed)
write_ultrahdr(gainmap_image, "output_uhdr.jpg")
```