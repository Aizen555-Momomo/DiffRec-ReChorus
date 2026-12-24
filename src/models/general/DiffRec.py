# -*- coding: UTF-8 -*-
"""DiffRec for ReChorus.

Port of the reference implementation THUwangcy/DiffRec (SIGIR 2023,
"Diffusion Recommender Model") to ReChorus's general Top-K model interface.

The diffusion mathematics, timestep importance sampling, reweighted x0 loss
and deterministic reverse process follow the authors' code.  The surrounding
training/evaluation loop is a ReChorus runner, and the binary user-item
interaction matrix is built from ReChorus's ``corpus.train_clicked_set``.
"""

import math
import ast
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.BaseModel import GeneralModel


# ---------------------------------------------------------------------------
# Gaussian diffusion (ported from DiffRec/models/gaussian_diffusion.py)
# ---------------------------------------------------------------------------
class GaussianDiffusion(nn.Module):
    def __init__(self, mean_type, noise_schedule, noise_scale, noise_min,
                 noise_max, steps, device, history_num_per_term=10,
                 beta_fixed=True):
        super(GaussianDiffusion, self).__init__()
        assert mean_type in ('x0', 'eps'), 'Unknown mean type: %s' % mean_type
        self.mean_type = mean_type
        self.noise_schedule = noise_schedule
        self.noise_scale = noise_scale
        self.noise_min = noise_min
        self.noise_max = noise_max
        self.steps = steps
        self.device = device
        self.history_num_per_term = history_num_per_term

        # non-persistent buffers: saved checkpoints contain only the denoiser
        self.register_buffer(
            'Lt_history',
            torch.zeros(steps, history_num_per_term, dtype=torch.float64, device=device),
            persistent=False)
        self.register_buffer('Lt_count', torch.zeros(steps, dtype=torch.long, device=device),
                             persistent=False)

        if noise_scale != 0.:
            betas = torch.tensor(self.get_betas(), dtype=torch.float64, device=device)
            if beta_fixed:
                # First step small to prevent overfitting (official code).
                betas[0] = 0.00001
            assert betas.dim() == 1 and len(betas) == self.steps
            assert (betas > 0).all() and (betas <= 1).all()
            self.register_buffer('betas', betas, persistent=False)
            self._calculate_for_diffusion(device)
        else:
            # With no noise, the reverse process is simply repeated denoising.
            self.register_buffer('betas', torch.zeros(steps, dtype=torch.float64, device=device),
                                 persistent=False)

    def get_betas(self):
        if self.noise_schedule in ('linear', 'linear-var'):
            start = self.noise_scale * self.noise_min
            end = self.noise_scale * self.noise_max
            if self.noise_schedule == 'linear':
                return np.linspace(start, end, self.steps, dtype=np.float64)
            return betas_from_linear_variance(
                self.steps, np.linspace(start, end, self.steps, dtype=np.float64))
        elif self.noise_schedule == 'cosine':
            return betas_for_alpha_bar(
                self.steps,
                lambda t: math.cos((t + 0.008) / 1.008 * math.pi / 2) ** 2)
        elif self.noise_schedule == 'binomial':
            ts = np.arange(self.steps)
            return [1 / (self.steps - t + 1) for t in ts]
        raise NotImplementedError('unknown beta schedule: %s' % self.noise_schedule)

    def _calculate_for_diffusion(self, device):
        alphas = 1.0 - self.betas
        alphas_cumprod = torch.cumprod(alphas, dim=0).to(device)
        one = torch.ones(1, dtype=torch.float64, device=device)
        zero = torch.zeros(1, dtype=torch.float64, device=device)
        alphas_cumprod_prev = torch.cat([one, alphas_cumprod[:-1]])
        alphas_cumprod_next = torch.cat([alphas_cumprod[1:], zero])
        assert alphas_cumprod_prev.shape == (self.steps,)

        values = {
            'alphas_cumprod': alphas_cumprod,
            'alphas_cumprod_prev': alphas_cumprod_prev,
            'alphas_cumprod_next': alphas_cumprod_next,
            'sqrt_alphas_cumprod': torch.sqrt(alphas_cumprod),
            'sqrt_one_minus_alphas_cumprod': torch.sqrt(1.0 - alphas_cumprod),
            'log_one_minus_alphas_cumprod': torch.log(1.0 - alphas_cumprod),
            'sqrt_recip_alphas_cumprod': torch.sqrt(1.0 / alphas_cumprod),
            'sqrt_recipm1_alphas_cumprod': torch.sqrt(1.0 / alphas_cumprod - 1),
        }
        posterior_variance = (
            self.betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod))
        values['posterior_variance'] = posterior_variance
        values['posterior_log_variance_clipped'] = torch.log(
            torch.cat([posterior_variance[1].unsqueeze(0), posterior_variance[1:]]))
        values['posterior_mean_coef1'] = (
            self.betas * torch.sqrt(alphas_cumprod_prev) / (1.0 - alphas_cumprod))
        values['posterior_mean_coef2'] = (
            (1.0 - alphas_cumprod_prev) * torch.sqrt(alphas) / (1.0 - alphas_cumprod))
        for name, value in values.items():
            self.register_buffer(name, value, persistent=False)

    def q_sample(self, x_start, t, noise=None):
        if noise is None:
            noise = torch.randn_like(x_start)
        assert noise.shape == x_start.shape
        return (
            self._extract_into_tensor(self.sqrt_alphas_cumprod, t, x_start.shape) * x_start
            + self._extract_into_tensor(self.sqrt_one_minus_alphas_cumprod, t, x_start.shape) * noise)

    def q_posterior_mean_variance(self, x_start, x_t, t):
        assert x_start.shape == x_t.shape
        posterior_mean = (
            self._extract_into_tensor(self.posterior_mean_coef1, t, x_t.shape) * x_start
            + self._extract_into_tensor(self.posterior_mean_coef2, t, x_t.shape) * x_t)
        posterior_variance = self._extract_into_tensor(self.posterior_variance, t, x_t.shape)
        posterior_log_variance_clipped = self._extract_into_tensor(
            self.posterior_log_variance_clipped, t, x_t.shape)
        assert (posterior_mean.shape[0] == posterior_variance.shape[0]
                == posterior_log_variance_clipped.shape[0] == x_start.shape[0])
        return posterior_mean, posterior_variance, posterior_log_variance_clipped

    def p_mean_variance(self, model, x, t):
        B, C = x.shape[:2]
        assert t.shape == (B,)
        model_output = model(x, t)
        model_variance = self._extract_into_tensor(self.posterior_variance, t, x.shape)
        model_log_variance = self._extract_into_tensor(
            self.posterior_log_variance_clipped, t, x.shape)
        if self.mean_type == 'x0':
            pred_xstart = model_output
        else:
            pred_xstart = self._predict_xstart_from_eps(x, t, eps=model_output)
        model_mean, _, _ = self.q_posterior_mean_variance(
            x_start=pred_xstart, x_t=x, t=t)
        assert model_mean.shape == model_log_variance.shape == pred_xstart.shape == x.shape
        return {'mean': model_mean, 'variance': model_variance,
                'log_variance': model_log_variance, 'pred_xstart': pred_xstart}

    def _predict_xstart_from_eps(self, x_t, t, eps):
        assert x_t.shape == eps.shape
        return (
            self._extract_into_tensor(self.sqrt_recip_alphas_cumprod, t, x_t.shape) * x_t
            - self._extract_into_tensor(self.sqrt_recipm1_alphas_cumprod, t, x_t.shape) * eps)

    def SNR(self, t):
        return self.alphas_cumprod[t] / (1 - self.alphas_cumprod[t])

    @staticmethod
    def _extract_into_tensor(arr, timesteps, broadcast_shape):
        arr = arr.to(timesteps.device)
        res = arr[timesteps].float()
        while len(res.shape) < len(broadcast_shape):
            res = res[..., None]
        return res.expand(broadcast_shape)

    def p_sample(self, model, x_start, steps, sampling_noise=False):
        """Deterministic (or optionally stochastic) reverse diffusion."""
        assert steps <= self.steps, 'Too much steps in inference.'
        if steps == 0:
            x_t = x_start
        else:
            t = torch.tensor([steps - 1] * x_start.shape[0], device=x_start.device)
            x_t = self.q_sample(x_start, t)
        indices = list(range(self.steps))[::-1]
        if self.noise_scale == 0.:
            for i in indices:
                t = torch.tensor([i] * x_t.shape[0], device=x_start.device)
                x_t = model(x_t, t)
            return x_t
        for i in indices:
            t = torch.tensor([i] * x_t.shape[0], device=x_start.device)
            out = self.p_mean_variance(model, x_t, t)
            if sampling_noise:
                noise = torch.randn_like(x_t)
                nonzero_mask = ((t != 0).float().view(-1, *([1] * (len(x_t.shape) - 1))))
                x_t = out['mean'] + nonzero_mask * torch.exp(0.5 * out['log_variance']) * noise
            else:
                x_t = out['mean']
        return x_t

    def training_losses(self, model, x_start, reweight=False):
        batch_size, device = x_start.size(0), x_start.device
        ts, pt = self._sample_timesteps(batch_size, device, 'importance')
        noise = torch.randn_like(x_start)
        if self.noise_scale != 0.:
            x_t = self.q_sample(x_start, ts, noise)
        else:
            x_t = x_start
        terms = {}
        model_output = model(x_t, ts)
        target = x_start if self.mean_type == 'x0' else noise
        assert model_output.shape == target.shape == x_start.shape
        mse = mean_flat((target - model_output) ** 2)

        if reweight:
            if self.mean_type == 'x0':
                weight = self.SNR(ts - 1) - self.SNR(ts)
                weight = torch.where((ts == 0), 1.0, weight)
                loss = mse
            else:
                weight = ((1 - self.alphas_cumprod[ts])
                          / ((1 - self.alphas_cumprod_prev[ts]) ** 2 * (1 - self.betas[ts])))
                weight = torch.where((ts == 0), 1.0, weight)
                likelihood = mean_flat(
                    (x_start - self._predict_xstart_from_eps(x_t, ts, model_output)) ** 2 / 2.0)
                loss = torch.where((ts == 0), likelihood, mse)
        else:
            weight = torch.ones_like(mse)
            loss = mse
        terms['loss'] = weight * loss

        # Online estimate of E[L_t^2] for importance sampling (same as paper code).
        for t, item_loss in zip(ts, terms['loss']):
            if self.Lt_count[t] == self.history_num_per_term:
                old = self.Lt_history.clone()
                self.Lt_history[t, :-1] = old[t, 1:]
                self.Lt_history[t, -1] = item_loss.detach()
            else:
                self.Lt_history[t, self.Lt_count[t]] = item_loss.detach()
                self.Lt_count[t] += 1
        terms['loss'] = terms['loss'] / pt
        return terms

    def _sample_timesteps(self, batch_size, device, method='uniform', uniform_prob=0.001):
        if method == 'importance':
            if not (self.Lt_count == self.history_num_per_term).all():
                return self._sample_timesteps(batch_size, device, method='uniform')
            Lt_sqrt = torch.sqrt(torch.mean(self.Lt_history ** 2, dim=-1))
            pt_all = Lt_sqrt / torch.sum(Lt_sqrt)
            pt_all *= 1 - uniform_prob
            pt_all += uniform_prob / len(pt_all)
            assert pt_all.sum(-1) - 1. < 1e-5
            t = torch.multinomial(pt_all, num_samples=batch_size, replacement=True)
            pt = pt_all.gather(dim=0, index=t) * len(pt_all)
            return t, pt
        elif method == 'uniform':
            t = torch.randint(0, self.steps, (batch_size,), device=device).long()
            pt = torch.ones_like(t).float()
            return t, pt
        raise ValueError(method)


def betas_from_linear_variance(steps, variance, max_beta=0.999):
    alpha_bar = 1 - variance
    betas = [1 - alpha_bar[0]]
    for i in range(1, steps):
        betas.append(min(1 - alpha_bar[i] / alpha_bar[i - 1], max_beta))
    return np.array(betas)


def betas_for_alpha_bar(num_diffusion_timesteps, alpha_bar, max_beta=0.999):
    betas = []
    for i in range(num_diffusion_timesteps):
        t1 = i / num_diffusion_timesteps
        t2 = (i + 1) / num_diffusion_timesteps
        betas.append(min(1 - alpha_bar(t2) / alpha_bar(t1), max_beta))
    return np.array(betas)


def mean_flat(tensor):
    return tensor.mean(dim=list(range(1, len(tensor.shape))))


# ---------------------------------------------------------------------------
# Denoising MLP (ported from DiffRec/models/DNN.py)
# ---------------------------------------------------------------------------
class DNN(nn.Module):
    def __init__(self, in_dims, out_dims, emb_size, time_type='cat', norm=False, dropout=0.5):
        super(DNN, self).__init__()
        self.in_dims, self.out_dims = in_dims, out_dims
        assert out_dims[0] == in_dims[-1], 'In and out dimensions must equal to each other.'
        assert time_type == 'cat', 'Only concatenation of time embedding is supported.'
        self.time_type, self.time_emb_dim, self.norm = time_type, emb_size, norm
        self.emb_layer = nn.Linear(self.time_emb_dim, self.time_emb_dim)
        in_dims_temp = [self.in_dims[0] + self.time_emb_dim] + self.in_dims[1:]
        out_dims_temp = self.out_dims
        self.in_layers = nn.ModuleList(
            [nn.Linear(d_in, d_out) for d_in, d_out in zip(in_dims_temp[:-1], in_dims_temp[1:])])
        self.out_layers = nn.ModuleList(
            [nn.Linear(d_in, d_out) for d_in, d_out in zip(out_dims_temp[:-1], out_dims_temp[1:])])
        self.drop = nn.Dropout(dropout)
        self._init_weights()

    def _init_weights(self):
        # Same initialization as the reference DNN (not ReChorus's default).
        for layer in list(self.in_layers) + list(self.out_layers) + [self.emb_layer]:
            fan_out, fan_in = layer.weight.size()
            std = np.sqrt(2.0 / (fan_in + fan_out))
            layer.weight.data.normal_(0.0, std)
            layer.bias.data.normal_(0.0, 0.001)

    def forward(self, x, timesteps):
        time_emb = timestep_embedding(timesteps, self.time_emb_dim).to(x.device)
        emb = self.emb_layer(time_emb)
        if self.norm:
            x = F.normalize(x)
        x = self.drop(x)
        h = torch.cat([x, emb], dim=-1)
        for layer in self.in_layers:
            h = torch.tanh(layer(h))
        for i, layer in enumerate(self.out_layers):
            h = layer(h)
            if i != len(self.out_layers) - 1:
                h = torch.tanh(h)
        return h


def timestep_embedding(timesteps, dim, max_period=10000):
    half = dim // 2
    freqs = torch.exp(
        -math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32) / half
    ).to(timesteps.device)
    args = timesteps[:, None].float() * freqs[None]
    embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2:
        embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
    return embedding


# ---------------------------------------------------------------------------
# ReChorus model
# ---------------------------------------------------------------------------
class DiffRec(GeneralModel):
    reader = 'BaseReader'
    runner = 'DiffRecRunner'
    extra_log_args = ['dims', 'emb_size', 'steps', 'noise_scale', 'noise_min', 'noise_max',
                      'sampling_steps', 'reweight', 'diff_dropout', 'batch_size']

    @staticmethod
    def parse_model_args(parser):
        parser.add_argument('--dims', type=str, default='[1000]',
                            help='Hidden dimensions of the denoising MLP, e.g. "[200,600]".')
        parser.add_argument('--steps', type=int, default=100,
                            help='Number of diffusion steps T.')
        parser.add_argument('--mean_type', type=str, default='x0', choices=['x0', 'eps'],
                            help='What the denoiser predicts (the paper uses x0).')
        parser.add_argument('--noise_schedule', type=str, default='linear-var',
                            choices=['linear-var', 'linear', 'cosine', 'binomial'])
        parser.add_argument('--noise_scale', type=float, default=0.1,
                            help='Noise scale s in the variance schedule.')
        parser.add_argument('--noise_min', type=float, default=0.0001,
                            help='Lower bound alpha_min of the variance schedule.')
        parser.add_argument('--noise_max', type=float, default=0.02,
                            help='Upper bound alpha_max of the variance schedule.')
        parser.add_argument('--sampling_noise', type=int, default=0,
                            help='Whether to add noise during reverse sampling (0/1).')
        parser.add_argument('--sampling_steps', type=int, default=0,
                            help='Forward warm-start steps T-prime; 0 starts from x0.')
        parser.add_argument('--reweight', type=int, default=1,
                            help='Whether to use timestep reweighting (0/1).')
        parser.add_argument('--emb_size', type=int, default=10,
                            help='Sinusoidal timestep embedding size.')
        parser.add_argument('--diff_dropout', type=float, default=0.5,
                            help='Dropout of the denoising MLP (paper default 0.5).')
        parser.add_argument('--diff_norm', type=int, default=0,
                            help='L2-normalize x_t before the denoiser (0/1).')
        return GeneralModel.parse_model_args(parser)

    def __init__(self, args, corpus):
        super(DiffRec, self).__init__(args, corpus)
        self.dims = ast.literal_eval(args.dims) if isinstance(args.dims, str) else list(args.dims)
        assert len(self.dims) > 0 and all(isinstance(d, int) and d > 0 for d in self.dims)
        self.steps = args.steps
        self.noise_scale = args.noise_scale
        self.noise_min = args.noise_min
        self.noise_max = args.noise_max
        self.sampling_steps = args.sampling_steps
        self.sampling_noise = bool(args.sampling_noise)
        self.reweight = bool(args.reweight)
        self.emb_size = args.emb_size
        self.diff_dropout = args.diff_dropout

        self.diffusion = GaussianDiffusion(
            args.mean_type, args.noise_schedule, args.noise_scale, args.noise_min,
            args.noise_max, args.steps, self.device)
        out_dims = list(self.dims) + [self.item_num]
        in_dims = out_dims[::-1]
        self.denoiser = DNN(in_dims, out_dims, self.emb_size, time_type='cat',
                            norm=bool(args.diff_norm), dropout=self.diff_dropout)

        # Dense binary user-item matrix built from ReChorus's train statistics.
        # Kept on CPU as a plain attribute (it is data, not model state).
        matrix = torch.zeros((self.user_num, self.item_num), dtype=torch.float32)
        for uid, clicked in corpus.train_clicked_set.items():
            if len(clicked) > 0:
                index = torch.tensor(sorted(int(i) for i in clicked), dtype=torch.long)
                matrix[uid, index] = 1.0
        self.train_matrix = matrix
        self.train_users = torch.tensor(
            [uid for uid in range(1, self.user_num) if len(corpus.train_clicked_set.get(uid, ())) > 0],
            dtype=torch.long)

    def forward(self, feed_dict):
        """Only training uses the dense binary matrix; inference is denoise()."""
        assert 'x_start' in feed_dict, 'DiffRec expects dense user rows during training.'
        losses = self.diffusion.training_losses(
            self.denoiser, feed_dict['x_start'], reweight=self.reweight)
        return {'loss': losses['loss'].mean()}

    def loss(self, out_dict):
        return out_dict['loss']

    def denoise(self, x_start):
        """Map binary histories x0 to reconstructed scores (no gradient)."""
        return self.diffusion.p_sample(
            self.denoiser, x_start, self.sampling_steps, self.sampling_noise)

    def load_model(self, model_path=None):
        if model_path is None:
            model_path = self.model_path
        state = torch.load(model_path, map_location=self.device)
        self.load_state_dict(state)
        import logging
        logging.info('Load model from ' + model_path)

    class Dataset(GeneralModel.Dataset):
        def __init__(self, model, corpus, phase):
            super().__init__(model, corpus, phase)
            self.is_dense = phase == 'train'

        def __len__(self):
            if self.is_dense:
                return len(self.model.train_users)
            return super().__len__()

        def _get_feed_dict(self, index):
            if self.is_dense:
                uid = int(self.model.train_users[index])
                return {'user_id': uid, 'x_start': self.model.train_matrix[uid].clone()}
            return super()._get_feed_dict(index)

        def prepare(self):
            if self.is_dense:
                return
            super().prepare()

        def collate_batch(self, feed_dicts):
            if 'x_start' in feed_dicts[0]:
                return {
                    'user_id': torch.tensor([int(d['user_id']) for d in feed_dicts], dtype=torch.long),
                    'x_start': torch.stack([d['x_start'] for d in feed_dicts]),
                    'batch_size': len(feed_dicts),
                    'phase': 'train',
                }
            return super().collate_batch(feed_dicts)

        def actions_before_epoch(self):
            pass
