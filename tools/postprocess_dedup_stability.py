import json
import argparse

def temporal_iou(d1, d2):
    s1, e1 = d1
    s2, e2 = d2
    inter = max(0, min(e1, e2) - max(s1, s2))
    union = max(e1, e2) - min(s1, s2)
    return inter / union if union > 0 else 0.0

def bbox_iou(b1, b2):
    x1 = max(b1[0], b2[0])
    y1 = max(b1[1], b2[1])
    x2 = min(b1[2], b2[2])
    y2 = min(b1[3], b2[3])

    inter = max(0, x2 - x1) * max(0, y2 - y1)
    a1 = max(0, b1[2] - b1[0]) * max(0, b1[3] - b1[1])
    a2 = max(0, b2[2] - b2[0]) * max(0, b2[3] - b2[1])
    union = a1 + a2 - inter
    return inter / union if union > 0 else 0.0

def avg_traj_iou(t1, t2):
    n = min(len(t1), len(t2))
    if n == 0:
        return 0.0
    vals = [bbox_iou(t1[i], t2[i]) for i in range(n)]
    return sum(vals) / len(vals)

def box_center(box):
    x1, y1, x2, y2 = box
    return (x1 + x2) / 2.0, (y1 + y2) / 2.0

def traj_stability(sub_traj, obj_traj):
    n = min(len(sub_traj), len(obj_traj))
    if n <= 1:
        return 0.0

    dxs, dys = [], []
    for i in range(n):
        sx, sy = box_center(sub_traj[i])
        ox, oy = box_center(obj_traj[i])
        dxs.append(sx - ox)
        dys.append(sy - oy)

    mean_dx = sum(dxs) / len(dxs)
    mean_dy = sum(dys) / len(dys)

    var_dx = sum((x - mean_dx) ** 2 for x in dxs) / len(dxs)
    var_dy = sum((y - mean_dy) ** 2 for y in dys) / len(dys)

    var_total = var_dx + var_dy
    return 1.0 / (1.0 + var_total)

def is_duplicate(r1, r2, temporal_th=0.7, traj_th=0.5):
    if r1['triplet'] != r2['triplet']:
        return False
    if temporal_iou(r1['duration'], r2['duration']) < temporal_th:
        return False
    if avg_traj_iou(r1['sub_traj'], r2['sub_traj']) < traj_th:
        return False
    if avg_traj_iou(r1['obj_traj'], r2['obj_traj']) < traj_th:
        return False
    return True

def final_score(r, lam):
    stability = traj_stability(r['sub_traj'], r['obj_traj'])
    return r['score'] * (1.0 + lam * stability), stability

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', type=str, required=True)
    parser.add_argument('--output', type=str, required=True)
    parser.add_argument('--temporal_th', type=float, default=0.7)
    parser.add_argument('--traj_th', type=float, default=0.5)
    parser.add_argument('--lam', type=float, default=0.2)
    args = parser.parse_args()

    with open(args.input, 'r') as f:
        data = json.load(f)

    results = data['results']
    new_results = {}

    for vid, rels in results.items():
        enriched = []
        for r in rels:
            s_final, stability = final_score(r, args.lam)
            nr = dict(r)
            nr['score_raw'] = r['score']
            nr['stability'] = stability
            nr['score_final'] = s_final
            enriched.append(nr)

        enriched = sorted(enriched, key=lambda x: x['score_final'], reverse=True)

        kept = []
        for r in enriched:
            duplicated = False
            for k in kept:
                if is_duplicate(r, k, args.temporal_th, args.traj_th):
                    duplicated = True
                    break
            if not duplicated:
                # 评测还是读 score，这里把 score 替换成 score_final
                r['score'] = r['score_final']
                kept.append(r)

        new_results[vid] = kept

    out = dict(data)
    out['results'] = new_results

    with open(args.output, 'w') as f:
        json.dump(out, f)

    print('done')
    print('lambda =', args.lam)
    print('temporal_th =', args.temporal_th)
    print('traj_th =', args.traj_th)

if __name__ == '__main__':
    main()