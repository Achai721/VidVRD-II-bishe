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

def same_pair(r1, r2, temporal_th=0.7, traj_th=0.7):
    if temporal_iou(r1['duration'], r2['duration']) < temporal_th:
        return False
    if avg_traj_iou(r1['sub_traj'], r2['sub_traj']) < traj_th:
        return False
    if avg_traj_iou(r1['obj_traj'], r2['obj_traj']) < traj_th:
        return False
    return True

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', type=str, required=True)
    parser.add_argument('--output', type=str, required=True)
    parser.add_argument('--topk', type=int, default=2)
    parser.add_argument('--temporal_th', type=float, default=0.7)
    parser.add_argument('--traj_th', type=float, default=0.7)
    args = parser.parse_args()

    with open(args.input, 'r') as f:
        data = json.load(f)

    results = data['results']
    new_results = {}

    for vid, rels in results.items():
        rels = sorted(rels, key=lambda x: x['score'], reverse=True)
        groups = []

        for r in rels:
            assigned = False
            for g in groups:
                if same_pair(r, g[0], args.temporal_th, args.traj_th):
                    g.append(r)
                    assigned = True
                    break
            if not assigned:
                groups.append([r])

        kept = []
        for g in groups:
            g = sorted(g, key=lambda x: x['score'], reverse=True)
            kept.extend(g[:args.topk])

        new_results[vid] = kept

    out = dict(data)
    out['results'] = new_results

    with open(args.output, 'w') as f:
        json.dump(out, f)

    print('done')

if __name__ == '__main__':
    main()