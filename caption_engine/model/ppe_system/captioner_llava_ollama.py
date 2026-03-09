from typing import List, Tuple
import base64
import io
import requests
import numpy as np
from PIL import Image

from .schemas import FrameEvidence, ClipCaption


class OllamaLlavaCaptioner:
    """
    Captions each frame by calling Ollama's /api/chat with LLaVA.
    Works offline if Ollama is running locally.
    """

    def __init__(
        self,
        model: str = "minicpm-v",
        base_url: str = "http://localhost:11434",
        prompt: str | None = None,
        resize_long_side: int = 192,
        jpeg_quality: int = 60,
        timeout_sec: int = 180,
        batch_size: int = 8,
    ):
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.resize_long_side = int(resize_long_side)
        self.jpeg_quality = int(jpeg_quality)
        self.timeout_sec = int(timeout_sec)
        self.batch_size = max(1, int(batch_size))
        # This prompt style works well for CCTV / industrial scenes
        self.prompt = prompt or (
            "Analyze the sequence of frames as a continuous video clip. "
            "Identify the most important physical actions performed by the person(s). "
            "Focus on dynamic movements such as jumps, flips, gestures, posture changes, "
            "transitions between actions, and interactions with objects or other people. "
            "Ignore minor background details unless directly relevant to the action. "
            "Describe the key events in chronological order in 1 precise sentences. "
            "Try to keep the output not more than 50 lines of sentences. "
            "Be specific about body movement and activity type. "
            "Do not speculate about location, identity, or unseen context. "
            "No extra commentary."
        )

    def _bgr_to_pil(self, frame_bgr: np.ndarray) -> Image.Image:
        rgb = frame_bgr[:, :, ::-1]
        return Image.fromarray(rgb)

    def _resize_pil(self, img: Image.Image) -> Image.Image:
        w, h = img.size
        m = max(w, h)
        if m <= self.resize_long_side:
            return img
        scale = self.resize_long_side / float(m)
        nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
        return img.resize((nw, nh), resample=Image.BILINEAR)

    def _pil_to_base64_jpeg(self, img: Image.Image) -> str:
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=self.jpeg_quality)
        return base64.b64encode(buf.getvalue()).decode("utf-8")

    def _caption_batch(self, imgs_b64: List[str]) -> str:
        """
        Send multiple images in a single Ollama chat request.
        Most Ollama vision models accept a list of base64 images under "images".
        """
        url = f"{self.base_url}/api/chat"
        payload = {
            "model": self.model,
            "stream": False,
            "messages": [
                {
                    "role": "user",
                    "content": self.prompt,
                    "images": imgs_b64,
                }
            ],
        }
        r = requests.post(url, json=payload, timeout=self.timeout_sec)
        r.raise_for_status()
        data = r.json()
        text = data.get("message", {}).get("content", "")
        return (text or "").strip()
    
    def caption(self, timed_frames: List[Tuple[float, np.ndarray]]) -> ClipCaption:
        """
        timed_frames: list of (time_sec, frame_bgr)
        Returns a ClipCaption containing a joined caption and per-frame evidence.
        """
        if not timed_frames:
            return ClipCaption(0.0, 0.0, "Empty clip.", [])

        timed_frames = sorted(timed_frames, key=lambda x: x[0])
        evidence: List[FrameEvidence] = []
        caps: List[Tuple[float, str]] = []

        # Process in batches to reduce HTTP overhead and improve GPU utilization in Ollama
        bs = self.batch_size
        for i in range(0, len(timed_frames), bs):
            chunk = timed_frames[i : i + bs]
            imgs: List[str] = []
            times: List[float] = []

            for t, frame in chunk:
                pil = self._bgr_to_pil(frame)
                pil = self._resize_pil(pil)
                imgs.append(self._pil_to_base64_jpeg(pil))
                times.append(t)

            try:
                batch_caption = self._caption_batch(imgs)
            except Exception as e:
                batch_caption = f"[caption_error: {e}]"

            # Attach the same batch-level caption to each frame timestamp
            # (If you want distinct captions per frame, we can change the prompt and response parsing.)
            for t in times:
                caps.append((t, batch_caption))
                evidence.append(FrameEvidence(t_sec=t, tags=["captioned_ollama_batch"], extra={"batch_size": len(times)}))

        joined = " | ".join([f"t={t:.1f}s: {c}" for t, c in caps])

        return ClipCaption(
            start_sec=timed_frames[0][0],
            end_sec=timed_frames[-1][0],
            caption=joined,
            evidence=evidence,
        )
