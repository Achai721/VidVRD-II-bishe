import json
import argparse

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', type=str, required=True)
    parser.add_argument('--output', type=str, required=True)
    parser.add_argument('--score_thres', type=float, default=0.2)
    args = parser.parse_args()

    with open(args.input, 'r') as f:
        data = json.load(f)

    if 'results' not in data:
        raise ValueError('Input json does not contain "results" key.')

    results = data['results']
    new_results = {}

    for vid, rels in results.items():
        filtered = []
        for r in rels:
            score = r.get('score', 0.0)
            if score >= args.score_thres:
                filtered.append(r)
        new_results[vid] = filtered

    new_data = dict(data)
    new_data['results'] = new_results

    with open(args.output, 'w') as f:
        json.dump(new_data, f)

    print('done')
    print('threshold =', args.score_thres)

if __name__ == '__main__':
    main()