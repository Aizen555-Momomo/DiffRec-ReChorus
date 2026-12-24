# -*- coding: UTF-8 -*-
"""ReChorus runner for dense diffusion reconstruction models (DiffRec).

Training consumes one binary user interaction vector per user. Prediction
uses the reverse process once per unique evaluation user and supports both
full ranking and sampled-candidate evaluation.
"""

import gc
import logging
import os
import numpy as np
import torch
from time import time
from tqdm import tqdm
from torch.utils.data import DataLoader

from helpers.BaseRunner import BaseRunner
from utils import utils


class DiffRecRunner(BaseRunner):
    @staticmethod
    def parse_runner_args(parser):
        parser = BaseRunner.parse_runner_args(parser)
        parser.add_argument('--eval_every', type=int, default=1,
                            help='Run dev evaluation every N training epochs.')
        return parser

    def __init__(self, args):
        super().__init__(args)
        self.eval_every = max(1, int(args.eval_every))

    def fit(self, dataset, epoch=-1):
        """One epoch over all non-empty user histories (dense x0 rows)."""
        model = dataset.model
        if model.optimizer is None:
            model.optimizer = self._build_optimizer(model)
        dataset.actions_before_epoch()
        model.train()
        losses = []
        # Dense batches are copied to the GPU one at a time; workers are disabled
        # because the matrix is large and Windows uses spawn-based workers.
        dl = DataLoader(dataset, batch_size=self.batch_size, shuffle=True, num_workers=0,
                        collate_fn=dataset.collate_batch, pin_memory=False)
        for batch in tqdm(dl, leave=False, desc='Epoch {:<3}'.format(epoch), ncols=100,
                           mininterval=1):
            x_start = batch['x_start'].to(model.device)
            model.optimizer.zero_grad()
            out_dict = model({'x_start': x_start, 'phase': 'train'})
            loss = model.loss(out_dict)
            loss.backward()
            model.optimizer.step()
            losses.append(float(loss.detach().cpu().item()))
        return np.mean(losses).item()

    def train(self, data_dict):
        """Adapted from BaseRunner.train, with configurable (expensive) dev checks."""
        model = data_dict['train'].model
        dev_results, main_metric_results, eval_epochs = [], [], []
        self._check_time(start=True)
        best_index = -1
        try:
            for epoch in range(self.epoch):
                self._check_time()
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                loss = self.fit(data_dict['train'], epoch=epoch + 1)
                if np.isnan(loss):
                    logging.info('Loss is Nan. Stop training at %d.' % (epoch + 1))
                    break
                training_time = self._check_time()

                should_eval = ((epoch + 1) % self.eval_every == 0) or (epoch + 1 == self.epoch)
                if should_eval:
                    dev_result = self.evaluate(data_dict['dev'], [self.main_topk], self.metrics)
                    dev_results.append(dev_result)
                    main_metric_results.append(dev_result[self.main_metric])
                    eval_epochs.append(epoch + 1)
                    logging_str = 'Epoch {:<5} loss={:<.6f} [{:<3.1f} s]\tdev=({})'.format(
                        epoch + 1, loss, training_time, utils.format_metric(dev_result))
                    # Save only a strict improvement; ties keep the earlier checkpoint.
                    if len(main_metric_results) == 1 or main_metric_results[-1] > max(main_metric_results[:-1]):
                        best_index = len(main_metric_results) - 1
                        model.save_model()
                        logging_str += ' *'
                    evaluation_time = self._check_time()
                    logging_str += ' [{:<.1f} s]'.format(evaluation_time)
                    logging.info(logging_str)
                    if self.early_stop > 0 and self.eval_termination(main_metric_results):
                        logging.info('Early stop at epoch %d (dev check %d) based on dev result.' % (
                            epoch + 1, len(main_metric_results)))
                        break
                else:
                    logging.info('Epoch {:<5} loss={:<.6f} [{:<3.1f} s]'.format(
                        epoch + 1, loss, training_time))
        except KeyboardInterrupt:
            logging.info('Training interrupted manually; evaluating last saved checkpoint.')

        if len(main_metric_results) == 0:
            logging.info('No dev evaluation was completed.')
            return
        best_index = int(np.argmax(main_metric_results))
        logging.info(os.linesep + 'Best Iter(dev)=%5d (epoch %d)\t dev=(%s) [%.1f s]' % (
            best_index + 1, eval_epochs[best_index],
            utils.format_metric(dev_results[best_index]), self.time[1] - self.time[0]))
        model.load_model()

    def predict(self, dataset, save_prediction=False):
        """Return [n_instances, n_candidates] with ground truth in column 0."""
        model = dataset.model
        model.eval()
        user_ids = np.asarray(dataset.data['user_id'], dtype=np.int64)
        unique_users, inverse = np.unique(user_ids, return_inverse=True)
        score_blocks = []
        with torch.no_grad():
            for start in range(0, len(unique_users), self.eval_batch_size):
                users = torch.as_tensor(unique_users[start:start + self.eval_batch_size],
                                        dtype=torch.long)
                x0 = model.train_matrix.index_select(0, users).to(model.device)
                scores = model.denoise(x0)
                score_blocks.append(scores.detach().cpu().float().numpy())
        user_scores = np.concatenate(score_blocks, axis=0) if score_blocks else np.zeros((0, model.item_num))

        if getattr(model, 'test_all', 0):
            # Full ranking, matching DiffRec's original evaluation: candidate items
            # are all non-interacted items.  Column 0 holds the held-out target,
            # columns 1..item_num-1 hold items 1..item_num-1 (item 0 is padding).
            predictions = np.empty((len(user_ids), model.item_num), dtype=np.float32)
            for i in range(len(user_ids)):
                u = int(user_ids[i])
                scores = user_scores[inverse[i]]
                target = int(dataset.data['item_id'][i])
                predictions[i, 0] = scores[target]
                predictions[i, 1:] = scores[1:model.item_num]
                # Column 0 and the raw target column hold the same score;
                # silence the raw copy so that it cannot be counted twice.
                predictions[i, target] = -np.inf
                # Use the same candidate mask as ReChorus's native all-ranking
                # baselines: hide the training history and all other held-out
                # positives for this user.  The current target stays in column 0
                # and its raw copy at the target item index was silenced above.
                seen = (set(dataset.corpus.train_clicked_set.get(u, ())) |
                        set(dataset.corpus.residual_clicked_set.get(u, ())))
                seen.discard(target)
                if seen:
                    predictions[i, list(seen)] = -np.inf
            return predictions

        predictions = []
        for i in range(len(user_ids)):
            feed = dataset._get_feed_dict(i)
            item_ids = np.asarray(feed['item_id'], dtype=np.int64)
            predictions.append(user_scores[inverse[i], item_ids])
        return np.asarray(predictions)
