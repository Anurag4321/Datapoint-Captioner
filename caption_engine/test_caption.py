# caption_engine/test_caption.py

from caption_engine.run import run_caption

video_path = r"D:\anurag\internship\action_understanding_system\data\raw_videos\video4132.mp4"

result = run_caption(video_path)

print("\n=== CAPTION OUTPUT ===")
print(result)