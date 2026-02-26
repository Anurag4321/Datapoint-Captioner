from concurrent.futures import ThreadPoolExecutor
from caption_engine.run import run_caption
from motion_engine.run import run_motion


def run_parallel(video_path):
    with ThreadPoolExecutor() as executor:
        caption_future = executor.submit(run_caption, video_path)
        motion_future = executor.submit(run_motion, video_path)

        caption_data = caption_future.result()
        motion_data = motion_future.result()

    return caption_data, motion_data