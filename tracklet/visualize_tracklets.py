import os
import cv2
import h5py
import numpy as np
from collections import defaultdict

def load_tracklets(h5_path):
    tracklets = []
    with h5py.File(h5_path, "r") as f:
        keys = sorted(list(f["/"].keys()), key=lambda x: int(x))
        for k in keys:
            fstart = int(f[f"/{k}/fstart"][()])
            score = float(f[f"/{k}/score"][()])
            bboxes = f[f"/{k}/bboxes"][:]
            tracklets.append({
                "tid": int(k),
                "fstart": fstart,
                "score": score,
                "bboxes": bboxes
            })
    return tracklets

def color_for_tid(tid):
    np.random.seed(tid + 123)
    c = np.random.randint(0, 255, size=3)
    return int(c[0]), int(c[1]), int(c[2])

def to_pixel_box(box, width, height):
    if box.max() <= 1.5:
        x1 = int(box[0] * width)
        y1 = int(box[1] * height)
        x2 = int(box[2] * width)
        y2 = int(box[3] * height)
    else:
        x1, y1, x2, y2 = [int(v) for v in box]
    return x1, y1, x2, y2

def box_center(box, width, height):
    x1, y1, x2, y2 = to_pixel_box(box, width, height)
    return int((x1 + x2) / 2), int((y1 + y2) / 2)

def draw_tracklets_on_video(video_path, tracklet_h5, out_path, start_frame=0, end_frame=30, tail_len=10):
    tracklets = load_tracklets(tracklet_h5)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 25.0

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(out_path, fourcc, fps, (width, height))

    history = defaultdict(list)
    frame_id = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_id < start_frame:
            frame_id += 1
            continue
        if frame_id >= end_frame:
            break

        local_fid = frame_id - start_frame

        for tr in tracklets:
            rel_idx = local_fid - tr["fstart"]
            if 0 <= rel_idx < len(tr["bboxes"]):
                box = tr["bboxes"][rel_idx]
                x1, y1, x2, y2 = to_pixel_box(box, width, height)

                x1 = max(0, min(x1, width - 1))
                y1 = max(0, min(y1, height - 1))
                x2 = max(0, min(x2, width - 1))
                y2 = max(0, min(y2, height - 1))

                color = color_for_tid(tr["tid"])

                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)
                cv2.putText(
                    frame,
                    f"id={tr['tid']}",
                    (x1, max(20, y1 - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    color,
                    2,
                    cv2.LINE_AA
                )

                cx, cy = box_center(box, width, height)
                history[tr["tid"]].append((cx, cy))
                history[tr["tid"]] = history[tr["tid"]][-tail_len:]

                pts = history[tr["tid"]]
                for i in range(1, len(pts)):
                    cv2.line(frame, pts[i-1], pts[i], color, 2)

                cv2.circle(frame, (cx, cy), 4, color, -1)

        cv2.putText(
            frame,
            f"frame={frame_id}",
            (20, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 255),
            2,
            cv2.LINE_AA
        )

        writer.write(frame)
        frame_id += 1

    cap.release()
    writer.release()
    print(f"[done] saved to: {out_path}")

if __name__ == "__main__":
    video_path = "/root/autodl-tmp/imagenet-vidvrd-dataset/videos/ILSVRC2015_train_00290023.mp4"
    tracklet_h5 = "/root/autodl-tmp/imagenet-vidvrd-baseline-output/object_detection/clip_seqnms_backup/ILSVRC2015_train_00290023/ILSVRC2015_train_00290023-0000-0030.h5"
    out_path = "/root/autodl-tmp/VidVRD-II/vis_00290023_seq.mp4"

    draw_tracklets_on_video(
        video_path=video_path,
        tracklet_h5=tracklet_h5,
        out_path=out_path,
        start_frame=0,
        end_frame=30,
        tail_len=10
    )