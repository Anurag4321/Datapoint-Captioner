import ffmpeg

(
    ffmpeg
    .input("video/video7016.ts")
    .filter("scale", 1280, -1)
    .output(
        "video/clips/clip_%03d.mp4",
        vcodec="libx264",
        preset="veryfast",
        crf=23,
        f="segment",
        segment_time=30,
        map="0:v"
    )
    .run()
)