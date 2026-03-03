# caption_engine/test_caption.py

from caption_engine.run import run_caption

video_path = r"C:\Users\Santhosh\Desktop\video_caption_llm\ppe_video_caption_llm\test\video1000.mp4"

result = run_caption(video_path)

print("\n=== CAPTION OUTPUT ===")
print(result)