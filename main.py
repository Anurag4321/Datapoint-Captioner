# main.py

from orchestrator.parallel_runner import run_parallel
from orchestrator.synchronizer import synchronize
from fusion_engine.llm_fusion import generate_summary


def main():
    print("\n=== MULTIMODAL VIDEO INTELLIGENCE ===\n")

    video_path = r"D:\anurag\internship\action_understanding_system\data\cctv\clips\clip_017.mp4"

    caption_data, motion_data = run_parallel(video_path)

    merged = synchronize(caption_data, motion_data)

    print("Generating final multimodal summary...\n")

    final_summary = generate_summary(caption_data, motion_data)

    print("=== FINAL VIDEO SUMMARY ===\n")
    print(final_summary)
    print("\n=================================\n")


if __name__ == "__main__":
    main()