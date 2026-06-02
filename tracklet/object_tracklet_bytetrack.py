import os
import sys
from collections import defaultdict

import h5py
import numpy as np

# 让脚本能找到 common
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import common

# 让脚本能找到 ByteTrack
# 按你的实际安装路径修改
sys.path.append('/root/autodl-tmp/ByteTrack')
sys.path.append('/root/autodl-tmp/ByteTrack/yolox')

from yolox.tracker.byte_tracker import BYTETracker


# -----------------------------
# 读取 frame-level 检测结果
# -----------------------------
def load_frame_detections(dname, vid, fstart, fend):
    input_path = common.get_object_detection_path(dname, 'frame', '{}.h5'.format(vid))
    print('[info] loading frame detections from:', input_path)

    frames = []

    with h5py.File(input_path, 'r') as fin:
        for fid in range(fstart, fend):
            if str(fid) in fin['/'].keys():
                bboxes = fin['/{}/bboxes'.format(fid)][:]      # 原始 bbox
                scores = fin['/{}/scores'.format(fid)][:]      # 分数
                features = fin['/{}/features'.format(fid)][:]  # 每个框的特征
                autotags = [t.decode() for t in fin['/{}/autotags'.format(fid)]]

                if bboxes.shape[0] > 0:
                    # 原仓库里会把 [y1,x1,y2,x2] 改成 [x1,y1,x2,y2]
                    bboxes = bboxes[:, [1, 0, 3, 2]]
                else:
                    bboxes = np.zeros((0, 4), dtype=np.float32)
                    scores = np.zeros((0,), dtype=np.float32)
                    features = np.zeros((0, 1536), dtype=np.float32)
                    autotags = []
            else:
                bboxes = np.zeros((0, 4), dtype=np.float32)
                scores = np.zeros((0,), dtype=np.float32)
                features = np.zeros((0, 1536), dtype=np.float32)
                autotags = []

            frames.append({
                'fid': fid,
                'bboxes': bboxes,
                'scores': scores,
                'features': features,
                'tags': autotags
            })

    return frames


# -----------------------------
# IoU 计算
# -----------------------------
def bbox_iou_np(b1, b2):
    x1 = max(b1[0], b2[0])
    y1 = max(b1[1], b2[1])
    x2 = min(b1[2], b2[2])
    y2 = min(b1[3], b2[3])

    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    a1 = max(0.0, b1[2] - b1[0]) * max(0.0, b1[3] - b1[1])
    a2 = max(0.0, b2[2] - b2[0]) * max(0.0, b2[3] - b2[1])
    union = a1 + a2 - inter
    return inter / union if union > 0 else 0.0


# -----------------------------
# ByteTrack 参数
# -----------------------------
class ByteTrackArgs:
    def __init__(self,
                 track_thresh=0.5,
                 track_buffer=30,
                 match_thresh=0.8,
                 mot20=False):
        self.track_thresh = track_thresh
        self.track_buffer = track_buffer
        self.match_thresh = match_thresh
        self.mot20 = mot20


def make_bytetrack_tracker(track_thresh=0.5, track_buffer=30, match_thresh=0.8):
    args = ByteTrackArgs(
        track_thresh=track_thresh,
        track_buffer=track_buffer,
        match_thresh=match_thresh,
        mot20=False
    )
    return BYTETracker(args, frame_rate=30)


# -----------------------------
# 单类别 ByteTrack
# 只处理一个 tag 的检测框
# 输出格式和你之前 fake tracker 尽量一致
# -----------------------------
def run_single_tag_bytetrack(
    frames,
    tag_name,
    topk=10,
    score_th=0.5,
    track_thresh=0.5,
    track_buffer=30,
    match_thresh=0.8,
    det_match_iou_th=0.3
):
    tracker = make_bytetrack_tracker(
        track_thresh=track_thresh,
        track_buffer=track_buffer,
        match_thresh=match_thresh
    )

    # tid -> list of items
    all_tracks = defaultdict(list)

    for fr in frames:
        fid = fr['fid']
        bboxes = fr['bboxes']
        scores = fr['scores']
        tags = fr['tags']

        # 取当前 tag 的检测框
        cand = []
        for i in range(len(scores)):
            tag_i = tags[i] if i < len(tags) else 'N.A.'
            if tag_i == tag_name and scores[i] >= score_th:
                cand.append(i)

        # 按分数排序，取 topk
        cand = sorted(cand, key=lambda i: scores[i], reverse=True)
        cand = cand[:min(topk, len(cand))]

        if len(cand) == 0:
            dets = np.zeros((0, 5), dtype=np.float32)
            det_meta = []
        else:
            det_boxes = bboxes[cand]
            det_scores = scores[cand][:, None]
            dets = np.concatenate([det_boxes, det_scores], axis=1).astype(np.float32)

            det_meta = []
            for did in cand:
                det_meta.append({
                    'det_idx': int(did),
                    'bbox': bboxes[did],
                    'score': float(scores[did]),
                    'tag': tag_name
                })

        # 这里 img_info / img_size 先用占位
        # 对 ByteTrack 来说主要用 dets
        online_targets = tracker.update(
            dets,
            img_info=(1, 1),
            img_size=(1, 1)
        )

        # 将 ByteTrack 输出的轨迹框 tlbr 对回当前帧原始 det_idx
        for tr in online_targets:
            tid = f'{tag_name}_{tr.track_id}'
            tlbr = tr.tlbr  # [x1, y1, x2, y2]

            if len(det_meta) == 0:
                continue

            best_iou = -1.0
            best_j = -1

            for j, det in enumerate(det_meta):
                iou = bbox_iou_np(tlbr, det['bbox'])
                if iou > best_iou:
                    best_iou = iou
                    best_j = j

            if best_j >= 0 and best_iou >= det_match_iou_th:
                det = det_meta[best_j]
                all_tracks[tid].append({
                    'frame_idx': fid,
                    'det_idx': det['det_idx'],
                    'bbox': det['bbox'],
                    'score': det['score'],
                    'tag': det['tag']
                })

    # 转成 list
    tracks = []
    for tid, items in all_tracks.items():
        tracks.append({
            'tid': tid,
            'items': items
        })

    return tracks


# -----------------------------
# 按 tag 分组跑 ByteTrack
# -----------------------------
def run_bytetrack_tracker_by_tag(
    frames,
    topk=10,
    score_th=0.5,
    track_thresh=0.5,
    track_buffer=30,
    match_thresh=0.8,
    det_match_iou_th=0.3,
    min_len=3
):
    all_tags = set()
    for fr in frames:
        for tag in fr['tags']:
            all_tags.add(tag)

    # 去掉无效标签
    all_tags = [t for t in all_tags if t != 'N.A.']
    all_tags = sorted(list(all_tags))

    print('[info] all tags in segment:', all_tags)

    all_tracks = []
    for tag_name in all_tags:
        tag_tracks = run_single_tag_bytetrack(
            frames=frames,
            tag_name=tag_name,
            topk=topk,
            score_th=score_th,
            track_thresh=track_thresh,
            track_buffer=track_buffer,
            match_thresh=match_thresh,
            det_match_iou_th=det_match_iou_th
        )

        # 过滤短轨迹
        tag_tracks = [tr for tr in tag_tracks if len(tr['items']) >= min_len]

        print(f'[info] tag={tag_name}, num_tracks={len(tag_tracks)}')
        all_tracks.extend(tag_tracks)

    return all_tracks


# -----------------------------
# 转成 VidVRD-II tracklet 格式
# -----------------------------
def build_tracklets_from_tracks(frames, tracks):
    frame_map = {fr['fid']: fr for fr in frames}
    tracklets = []

    for tr in tracks:
        items = sorted(tr['items'], key=lambda x: x['frame_idx'])

        bboxes = []
        scores = []
        feats = []

        for it in items:
            fid = it['frame_idx']
            did = it['det_idx']

            frame = frame_map[fid]
            bboxes.append(frame['bboxes'][did])
            scores.append(frame['scores'][did])

            if did < frame['features'].shape[0]:
                feats.append(frame['features'][did])

        if len(bboxes) == 0 or len(feats) == 0:
            continue

        bboxes = np.stack(bboxes, axis=0)
        score = float(np.mean(scores))
        feature = np.mean(np.stack(feats, axis=0), axis=0)

        tracklets.append({
            'fstart': int(items[0]['frame_idx'] - frames[0]['fid']),
            'score': score,
            'feature': feature,
            'bboxes': bboxes
        })

    return tracklets


# -----------------------------
# 保存成 clip-level h5
# -----------------------------
def save_tracklets(dname, vid, fstart, fend, tracklets, clip_dir_name='clip_bytetrack'):
    vsig = common.get_segment_signature(vid, fstart, fend)

    output_dir = common.get_object_detection_path(dname, clip_dir_name, vid)
    os.makedirs(output_dir, exist_ok=True)

    output_path = os.path.join(output_dir, '{}.h5'.format(vsig))
    print('[info] saving tracklets to:', output_path)

    with h5py.File(output_path, 'w') as fout:
        for i, trac in enumerate(tracklets):
            fout.create_dataset('{}/fstart'.format(i), data=trac['fstart'])
            fout.create_dataset('{}/score'.format(i), data=trac['score'])
            fout.create_dataset('{}/feature'.format(i), data=trac['feature'])
            fout.create_dataset('{}/bboxes'.format(i), data=trac['bboxes'])

import glob

def get_all_video_ids(dname):
    frame_dir = common.get_object_detection_path(dname, 'frame', '')
    frame_files = sorted(glob.glob(os.path.join(frame_dir, '*.h5')))
    vids = [os.path.splitext(os.path.basename(p))[0] for p in frame_files]
    return vids

def get_num_frames_of_video(dname, vid):
    frame_path = common.get_object_detection_path(dname, 'frame', f'{vid}.h5')
    with h5py.File(frame_path, 'r') as f:
        frame_ids = sorted([int(k) for k in f['/'].keys()])
    if len(frame_ids) == 0:
        return 0
    return max(frame_ids) + 1

def generate_segments(num_frames, segment_length=30, segment_stride=15):
    segments = []
    if num_frames < segment_length:
        return segments
    fstart = 0
    while fstart + segment_length <= num_frames:
        fend = fstart + segment_length
        segments.append((fstart, fend))
        fstart += segment_stride
    return segments

def run_all_videos_bytetrack(
    dname='imagenet-vidvrd',
    segment_length=30,
    segment_stride=15,
    topk=10,
    score_th=0.5,
    track_thresh=0.5,
    track_buffer=30,
    match_thresh=0.8,
    det_match_iou_th=0.3,
    min_len=3,
    skip_existing=True
):
    vids = get_all_video_ids(dname)
    print(f'[info] total videos = {len(vids)}')

    total_segments = 0
    total_success = 0
    total_failed = 0

    for vid_idx, vid in enumerate(vids, 1):
        try:
            num_frames = get_num_frames_of_video(dname, vid)
            segments = generate_segments(
                num_frames=num_frames,
                segment_length=segment_length,
                segment_stride=segment_stride
            )
            print(f'[info] [{vid_idx}/{len(vids)}] vid={vid}, num_frames={num_frames}, num_segments={len(segments)}')

            for fstart, fend in segments:
                total_segments += 1
                vsig = common.get_segment_signature(vid, fstart, fend)
                out_dir = common.get_object_detection_path(dname, 'clip_bytetrack', vid)
                out_path = os.path.join(out_dir, f'{vsig}.h5')

                if skip_existing and os.path.exists(out_path):
                    print(f'[skip] exists: {out_path}')
                    total_success += 1
                    continue

                try:
                    get_object_tracklets_bytetrack(
                        dname=dname,
                        vid=vid,
                        fstart=fstart,
                        fend=fend,
                        topk=topk,
                        score_th=score_th,
                        track_thresh=track_thresh,
                        track_buffer=track_buffer,
                        match_thresh=match_thresh,
                        det_match_iou_th=det_match_iou_th,
                        min_len=min_len
                    )
                    total_success += 1
                except Exception as e:
                    total_failed += 1
                    print(f'[error] vid={vid}, segment=({fstart},{fend}), err={e}')

        except Exception as e:
            total_failed += 1
            print(f'[error] vid={vid}, err={e}')

    print('[done]')
    print(f'total_segments = {total_segments}')
    print(f'total_success  = {total_success}')
    print(f'total_failed   = {total_failed}')

# -----------------------------
# 主流程
# -----------------------------
def get_object_tracklets_bytetrack(
    dname,
    vid,
    fstart,
    fend,
    topk=10,
    score_th=0.5,
    track_thresh=0.5,
    track_buffer=30,
    match_thresh=0.8,
    det_match_iou_th=0.3,
    min_len=3
):
    frames = load_frame_detections(dname, vid, fstart, fend)

    tracks = run_bytetrack_tracker_by_tag(
        frames=frames,
        topk=topk,
        score_th=score_th,
        track_thresh=track_thresh,
        track_buffer=track_buffer,
        match_thresh=match_thresh,
        det_match_iou_th=det_match_iou_th,
        min_len=min_len
    )

    tracklets = build_tracklets_from_tracks(frames, tracks)
    save_tracklets(dname, vid, fstart, fend, tracklets, clip_dir_name='clip_bytetrack')
    return tracklets

if __name__ == "__main__":
    run_all_videos_bytetrack(
        dname='imagenet-vidvrd',
        segment_length=30,
        segment_stride=15,
        topk=10,
        score_th=0.5,
        track_thresh=0.5,
        track_buffer=30,
        match_thresh=0.8,
        det_match_iou_th=0.3,
        min_len=3,
        skip_existing=True
    )
# -----------------------------
# 测试入口
# -----------------------------
# if __name__ == "__main__":
#     dname = 'imagenet-vidvrd'
#     vid = 'ILSVRC2015_train_00024003'
#     fstart, fend = 0, 30

#     tracklets = get_object_tracklets_bytetrack(
#         dname=dname,
#         vid=vid,
#         fstart=fstart,
#         fend=fend,
#         topk=10,
#         score_th=0.5,
#         track_thresh=0.5,
#         track_buffer=30,
#         match_thresh=0.8,
#         det_match_iou_th=0.3,
#         min_len=3
#     )

#     print('num tracklets =', len(tracklets))
#     if len(tracklets) > 0:
#         print(tracklets[0].keys())
#         print('feature shape =', tracklets[0]['feature'].shape)
#         print('bboxes shape =', tracklets[0]['bboxes'].shape)
#         print('fstart =', tracklets[0]['fstart'])
#         print('score =', tracklets[0]['score'])
#         lens = [t['bboxes'].shape[0] for t in tracklets]
#         print('tracklet lengths =', lens)
