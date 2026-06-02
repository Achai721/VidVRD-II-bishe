import json
import argparse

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
    stability = 1.0 / (1.0 + var_total)
    return stability

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', type=str, required=True)
    parser.add_argument('--output', type=str, required=True)
    parser.add_argument('--lam', type=float, default=0.2)
    args = parser.parse_args()

    with open(args.input, 'r') as f:
        data = json.load(f)

    results = data['results']
    new_results = {}

    for vid, rels in results.items():
        updated = []
        for r in rels:
            stability = traj_stability(r['sub_traj'], r['obj_traj'])
            new_r = dict(r)
            new_r['stability'] = stability
            new_r['score_raw'] = r['score']
            new_r['score'] = r['score'] * (1.0 + args.lam * stability)
            updated.append(new_r)

        updated = sorted(updated, key=lambda x: x['score'], reverse=True)
        new_results[vid] = updated

    out = dict(data)
    out['results'] = new_results

    with open(args.output, 'w') as f:
        json.dump(out, f)

    print('done')
    print('lambda =', args.lam)

if __name__ == '__main__':
    main()