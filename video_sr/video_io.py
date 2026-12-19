"""Sequential RGB input and H.264/AAC output for VideoSR."""

from contextlib import contextmanager
from fractions import Fraction
from itertools import chain

import av
import numpy as np
import torch

from comfy_api.latest import InputImpl


def _file_frames(container, start, duration, crop):
    stream = container.streams.video[0]
    if start:
        container.seek(int(start / stream.time_base), stream=stream)
    for frame in container.decode(stream):
        if frame.time is not None:
            if frame.time < start:
                continue
            if duration and frame.time >= start + duration:
                break
        image = torch.from_numpy(frame.to_ndarray(format="rgb24"))
        if frame.rotation:
            image = image.rot90(round(frame.rotation / 90))
        if crop:
            x, y, w, h = crop
            image = image[y : y + h, x : x + w]
        yield image


def _audio_frames(container, start, duration):
    stream = container.streams.audio[0]
    resampler = av.AudioResampler(format="fltp", layout="stereo", rate=48000)
    for packet in container.decode(stream):
        for frame in resampler.resample(packet):
            time = frame.time or 0
            first = max(0, round((start - time) * frame.sample_rate))
            last = (
                round((start + duration - time) * frame.sample_rate)
                if duration
                else frame.samples
            )
            if last <= 0:
                return
            if first < frame.samples:
                yield frame.to_ndarray()[:, first:last]
    for frame in resampler.resample(None):
        yield frame.to_ndarray()


@contextmanager
def read_video(video):
    if isinstance(video, InputImpl.VideoFromFile):
        start, duration = video.get_active_trim_window()
        count, fps = video.get_frame_count(), video.get_frame_rate()
        crop = video.get_active_crop_rect()
        with av.open(video.get_stream_source()) as container:
            frames = _file_frames(container, start, duration, crop)

            # Decode the audio after the video so BytesIO sources can also rewind safely.
            def audio():
                with av.open(video.get_stream_source()) as source:
                    yield from _audio_frames(source, start, duration)

            yield (
                frames,
                count,
                fps,
                (audio(), 48000) if container.streams.audio else None,
            )
    else:
        parts = video.get_components()
        frames = (
            frame[..., :3].mul(255).round_().clamp_(0, 255).to("cpu", torch.uint8)
            for frame in parts.images
        )
        audio = None
        if parts.audio is not None:
            samples = parts.audio["waveform"][0, :2]
            audio = (
                (chunk.cpu().float().numpy() for chunk in samples.split(16384, dim=1)),
                parts.audio["sample_rate"],
            )
        yield frames, len(parts.images), parts.frame_rate, audio


def write_video(path, chunks, fps, audio):
    complete = False
    try:
        first = next(chunks)
        with av.open(str(path), "w") as output:
            video = output.add_stream(
                "libx264", rate=Fraction(fps), options={"crf": "14"}
            )
            video.height, video.width = first.shape[1:3]
            video.pix_fmt = "yuv420p"
            if audio is not None:
                samples, rate = audio
                sound = output.add_stream("aac", rate=rate, layout="stereo")
            written = 0
            frames = chain((first,), chunks)
            del first
            for chunk in frames:
                for image in chunk.numpy():
                    output.mux(
                        video.encode(av.VideoFrame.from_ndarray(image, format="rgb24"))
                    )
                written += len(chunk)
            output.mux(video.encode())
            if audio is not None:
                remaining = round(written * rate / fps)
                pts = 0
                for block in samples:
                    if remaining <= 0:
                        break
                    block = block[:, :remaining]
                    frame = av.AudioFrame.from_ndarray(
                        np.ascontiguousarray(block),
                        format="fltp",
                        layout="mono" if block.shape[0] == 1 else "stereo",
                    )
                    frame.sample_rate = rate
                    frame.pts = pts
                    frame.time_base = Fraction(1, rate)
                    pts += frame.samples
                    output.mux(sound.encode(frame))
                    remaining -= frame.samples
                output.mux(sound.encode())
        complete = True
    finally:
        if not complete:
            path.unlink(missing_ok=True)
