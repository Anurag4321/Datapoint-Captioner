from typing import List, Tuple
import base64
import io
import numpy as np
from PIL import Image
from openai import OpenAI
import os
import dotenv
dotenv.load_dotenv()
import cv2
from .schemas import FrameEvidence, ClipCaption


class OpenAIVideoCaptioner:
    def __init__(
        self,
        model: str = "gpt-4o-mini",
        resize_long_side: int = 256,
        jpeg_quality: int = 60,
        max_frames: int = 6,
    ):
        self.client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
        self.model = model
        self.resize_long_side = resize_long_side
        self.jpeg_quality = jpeg_quality
        self.max_frames = max_frames

        self.prompt = (
            "These frames are consecutive from a lab workflow."
            "Identify:"
            "- If utensil is picked"
            "- If analysis is performed"
            "- If writing in record occurs"
            "- If utensil is placed back"

            "Return structured list of detected actions."
            "Do not describe background."
        )

    def _resize(self, frame):
        h, w = frame.shape[:2]
        scale = self.resize_long_side / max(h, w)
        new_w = int(w * scale)
        new_h = int(h * scale)
        return cv2.resize(frame, (new_w, new_h))

    def _encode(self, frame):
        rgb = frame[:, :, ::-1]
        img = Image.fromarray(rgb)
        img = img.resize(
            (self.resize_long_side, int(img.height * self.resize_long_side / img.width))
        )
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=self.jpeg_quality)
        return base64.b64encode(buf.getvalue()).decode("utf-8")

    def caption(self, timed_frames: List[Tuple[float, np.ndarray]]) -> ClipCaption:
        if not timed_frames:
            return ClipCaption(0.0, 0.0, "Empty clip.", [])

        timed_frames = sorted(timed_frames, key=lambda x: x[0])

        # Reduce frames (VERY important)
        if len(timed_frames) > self.max_frames:
            idx = np.linspace(0, len(timed_frames) - 1, self.max_frames).astype(int)
            timed_frames = [timed_frames[i] for i in idx]

        images_payload = []

        for t, frame in timed_frames:
            img_b64 = self._encode(frame)
            images_payload.append({
                "type": "input_image",
                "image_url": f"data:image/jpeg;base64,{img_b64}"
            })

        response = self.client.responses.create(
            model=self.model,
            input=[{
                "role": "user",
                "content": [
                    {"type": "input_text", "text": self.prompt},
                    *images_payload
                ]
            }],
            max_output_tokens=150,
        )

        caption_text = response.output_text.strip()

        evidence = [
            FrameEvidence(
                t_sec=t,
                tags=["captioned_openai"],
                extra={"frames_used": len(timed_frames)}
            )
            for t, _ in timed_frames
        ]

        return ClipCaption(
            start_sec=timed_frames[0][0],
            end_sec=timed_frames[-1][0],
            caption=caption_text,
            evidence=evidence,
        )