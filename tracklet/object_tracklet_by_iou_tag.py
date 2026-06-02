import os
import sys
from collections import defaultdict

import h5py
import numpy as np

# 让脚本能找到 common
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import common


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
# 单类别 IoU tracker
# 这里只处理一个 tag 的检测框
# -----------------------------
def run_single_tag_tracker_iou(frames, tag_name, topk=10, iou_th=0.2, min_len=3, score_th=0.5, max_miss=1):
    active_tracks = []
    finished_tracks = []
    next_tid = 0

    for fr in frames:
        fid = fr['fid']
        bboxes = fr['bboxes']
        scores = fr['scores']
        tags = fr['tags']

        # 只取当前 tag 的检测框
        cand = []
        for i in range(len(scores)):
            tag_i = tags[i] if i < len(tags) else 'N.A.'
            if tag_i == tag_name and scores[i] >= score_th:
                cand.append(i)

        # 按分数从高到低排序，再取 topk
        cand = sorted(cand, key=lambda i: scores[i], reverse=True)
        cand = cand[:min(topk, len(cand))]

        dets = []
        for did in cand:
            dets.append({
                'det_idx': int(did),
                'bbox': bboxes[did],
                'score': float(scores[did]),
                'tag': tag_name
            })

        # 当前帧这个类别没有检测框
        if len(dets) == 0:
            new_active_tracks = []
            for tr in active_tracks:
                tr['miss'] += 1
                if tr['miss'] <= max_miss:
                    new_active_tracks.append(tr)
                else:
                    finished_tracks.append(tr)
            active_tracks = new_active_tracks
            continue

        used_det = set()
        new_active_tracks = []

        # 先让已有轨迹去匹配当前帧检测
        for tr in active_tracks:
            last_bbox = tr['items'][-1]['bbox']

            best_iou = -1.0
            best_j = -1

            for j, det in enumerate(dets):
                if j in used_det:
                    continue

                iou = bbox_iou_np(last_bbox, det['bbox'])
                if iou > best_iou:
                    best_iou = iou
                    best_j = j

            if best_j >= 0 and best_iou >= iou_th:
                det = dets[best_j]
                used_det.add(best_j)
                tr['items'].append({
                    'frame_idx': fid,
                    'det_idx': det['det_idx'],
                    'bbox': det['bbox'],
                    'score': det['score'],
                    'tag': det['tag']
                })
                tr['miss'] = 0
                new_active_tracks.append(tr)
            else:
                tr['miss'] += 1
                if tr['miss'] <= max_miss:
                    new_active_tracks.append(tr)
                else:
                    finished_tracks.append(tr)

        # 没匹配到的检测框，新开轨迹
        for j, det in enumerate(dets):
            if j in used_det:
                continue

            tr = {
                'tid': f'{tag_name}_{next_tid}',
                'miss': 0,
                'items': [{
                    'frame_idx': fid,
                    'det_idx': det['det_idx'],
                    'bbox': det['bbox'],
                    'score': det['score'],
                    'tag': det['tag']
                }]
            }
            next_tid += 1
            new_active_tracks.append(tr)

        active_tracks = new_active_tracks

    finished_tracks.extend(active_tracks)

    # 过滤短轨迹
    finished_tracks = [tr for tr in finished_tracks if len(tr['items']) >= min_len]
    return finished_tracks


# -----------------------------
# 按 tag 分组跑 tracker
# -----------------------------
def run_fake_tracker_iou_by_tag(frames, topk=10, iou_th=0.2, min_len=3, score_th=0.5, max_miss=1):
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
        tag_tracks = run_single_tag_tracker_iou(
            frames,
            tag_name=tag_name,
            topk=topk,
            iou_th=iou_th,
            min_len=min_len,
            score_th=score_th,
            max_miss=max_miss
        )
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
def save_tracklets(dname, vid, fstart, fend, tracklets, clip_dir_name='clip_fake_iou_tag'):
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


# -----------------------------
# 主流程
# -----------------------------
def get_object_tracklets_fake_iou_by_tag(dname, vid, fstart, fend, topk=10, iou_th=0.2, min_len=3, score_th=0.5, max_miss=1):
    frames = load_frame_detections(dname, vid, fstart, fend)
    tracks = run_fake_tracker_iou_by_tag(
        frames,
        topk=topk,
        iou_th=iou_th,
        min_len=min_len,
        score_th=score_th,
        max_miss=max_miss
    )
    tracklets = build_tracklets_from_tracks(frames, tracks)
    save_tracklets(dname, vid, fstart, fend, tracklets, clip_dir_name='clip_fake_iou_tag')
    return tracklets


# -----------------------------
# 测试入口
# -----------------------------
if __name__ == "__main__":
    dname = 'imagenet-vidvrd'
    vid = 'ILSVRC2015_train_00020000'
    fstart, fend = 0, 30

    tracklets = get_object_tracklets_fake_iou_by_tag(
        dname=dname,
        vid=vid,
        fstart=fstart,
        fend=fend,
        topk=10,
        iou_th=0.2,
        min_len=3,
        score_th=0.5,
        max_miss=1
    )

    print('num tracklets =', len(tracklets))
    if len(tracklets) > 0:
        print(tracklets[0].keys())
        print('feature shape =', tracklets[0]['feature'].shape)
        print('bboxes shape =', tracklets[0]['bboxes'].shape)
        print('fstart =', tracklets[0]['fstart'])
        print('score =', tracklets[0]['score'])
        lens = [t['bboxes'].shape[0] for t in tracklets]
        print('tracklet lengths =', lens)