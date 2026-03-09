# main.py

from orchestrator.parallel_runner import run_parallel
from orchestrator.synchronizer import synchronize
from fusion_engine.llm_fusion import generate_summary


def main():
    print("\n=== MULTIMODAL VIDEO INTELLIGENCE ===\n")

    video_path = r"C:\Users\Santhosh\Desktop\cap_data\Datapoint-Captioner\video\clip_014.mp4"

    caption_data, motion_data = run_parallel(video_path)
    print("Caption entries:", len(caption_data))
    print(caption_data)
    print("Motion entries:", len(motion_data))
    print(motion_data)

    merged = synchronize(caption_data, motion_data)

    print("Generating final multimodal summary...\n")
    

    final_summary = generate_summary(caption_data, motion_data, video_path)

    print("=== FINAL VIDEO SUMMARY ===\n")
    print(final_summary)
    print("\n=================================\n")


if __name__ == "__main__":
    main()