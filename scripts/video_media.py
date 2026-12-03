"""Shared FFmpeg image conversion and FFprobe metadata handling."""
import math
from fractions import Fraction


def video_duration(metadata, stream):
    for source in (stream, metadata.get("format", {})):
        try:
            duration = float(source.get("duration"))
        except (TypeError, ValueError):
            continue
        if math.isfinite(duration) and duration > 0:
            return duration
    raise ValueError("视频轨道和容器均未提供有效时长")


def sample_rate(stream, duration):
    target = min(10.0, 90.0 / duration)
    for field in ("avg_frame_rate", "r_frame_rate"):
        try:
            rate = Fraction(str(stream.get(field)))
        except (ValueError, ZeroDivisionError):
            continue
        if rate > 0:
            return min(target, float(rate))
    count = str(stream.get("nb_frames", ""))
    return min(target, int(count) / duration) if count.isdigit() and int(count) > 0 else target


def frame_filter(stream, max_side):
    scale = f"scale={max_side}:{max_side}:force_original_aspect_ratio=decrease:force_divisible_by=2"
    if stream.get("color_transfer") in {"arib-std-b67", "smpte2084"}:
        scale += (":out_transfer=linear:out_primaries=bt709,format=gbrpf32le,"
                  "tonemap=mobius:desat=0:peak=10,"
                  "scale=out_transfer=bt709:out_primaries=bt709:out_color_matrix=bt709")
    return scale
