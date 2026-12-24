# -*- coding: UTF-8 -*-
"""Prepare MovieLens-1M for ReChorus Top-K experiments (leave-one-out).

The protocol follows Section 3.2 of the ReChorus paper:
  * every rating is treated as an implicit interaction;
  * for each user, the most recent interaction is the test target, the
    second most recent one is the dev target, and all earlier ones are train;
  * 99 negative items are sampled without replacement from items the user
    never interacted with, and are shared by the sampled-ranking protocol.

Usage:
  python scripts/prepare_movielens1m.py --ratings path/to/ratings.dat --out data/MovieLens_1M
"""
import argparse
import os
import numpy as np
import pandas as pd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--ratings', required=True, help='Raw MovieLens-1M ratings.dat')
    parser.add_argument('--out', default='data/MovieLens_1M')
    parser.add_argument('--neg', type=int, default=99)
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()

    rows = []
    with open(args.ratings, 'r', encoding='latin-1') as f:
        for line in f:
            uid, iid, _rating, ts = line.strip().split('::')
            rows.append((int(uid), int(iid), int(ts)))
    df = pd.DataFrame(rows, columns=['user_id', 'item_id', 'time'])
    df = df.drop_duplicates(['user_id', 'item_id', 'time'])
    # Stable sort: earlier interactions come first; keep original order for ties.
    df = df.sort_values(['user_id', 'time'], kind='mergesort').reset_index(drop=True)
    # Re-index users/items to contiguous ids from 1 (the raw movie ids have gaps).
    user_ids = np.sort(df.user_id.unique())
    item_ids = np.sort(df.item_id.unique())
    user_map = {old: new for new, old in enumerate(user_ids, start=1)}
    item_map = {old: new for new, old in enumerate(item_ids, start=1)}
    df['user_id'] = df.user_id.map(user_map)
    df['item_id'] = df.item_id.map(item_map)
    n_users, n_items = len(user_ids), len(item_ids)
    assert set(df.user_id.unique()) == set(range(1, n_users + 1))
    assert set(df.item_id.unique()) == set(range(1, n_items + 1))

    clicked = {u: set(g.item_id) for u, g in df.groupby('user_id', sort=False)}
    # tail(1) per user is the test item; remove, then tail(1) is the dev item.
    test_df = df.groupby('user_id', sort=False).tail(1).copy()
    rest = df.drop(test_df.index)
    dev_df = rest.groupby('user_id', sort=False).tail(1).copy()
    train_df = rest.drop(dev_df.index).copy()
    train_df = train_df.sort_values(['user_id', 'time'], kind='mergesort').reset_index(drop=True)

    rng = np.random.RandomState(args.seed)
    all_items = np.arange(1, n_items + 1)
    for frame in (dev_df, test_df):
        neg = np.empty((len(frame), args.neg), dtype=np.int64)
        for i, uid in enumerate(frame.user_id.to_numpy()):
            pool = np.setdiff1d(all_items, np.fromiter(clicked[uid], dtype=np.int64), assume_unique=True)
            assert len(pool) >= args.neg
            neg[i] = rng.choice(pool, size=args.neg, replace=False)
        frame['neg_items'] = [row.tolist() for row in neg]

    os.makedirs(args.out, exist_ok=True)
    train_df.to_csv(os.path.join(args.out, 'train.csv'), sep='\t', index=False)
    dev_df.to_csv(os.path.join(args.out, 'dev.csv'), sep='\t', index=False)
    test_df.to_csv(os.path.join(args.out, 'test.csv'), sep='\t', index=False)

    print('users=%d items=%d interactions=%d train=%d dev=%d test=%d' % (
        n_users, n_items, len(df), len(train_df), len(dev_df), len(test_df)))
    print('mean train history=%.3f' % (len(train_df) / n_users))
    print('negative items globally unique:', all(len(set(x)) == args.neg for x in dev_df['neg_items']))
    print('saved to', os.path.abspath(args.out))


if __name__ == '__main__':
    main()
