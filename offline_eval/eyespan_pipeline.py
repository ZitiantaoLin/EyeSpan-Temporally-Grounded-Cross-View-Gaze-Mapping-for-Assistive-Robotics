"""EyeSpan pipeline with ablation switches (Chapter 4).

Same algorithm as the real-time system (Livewebsite.py). Each component can be
turned on or off:

    use_semantic / use_geometric        information source   (Section 4.2)
    use_ema / use_spatial_prior /
    use_saccade / use_lazy_recalib      temporal grounding   (Section 4.3)

Input per frame: ego and exo images as normalized 1x3x224x224 tensors and the
gaze point (gx, gy) in ego image coordinates.
"""

import os, sys, time, types
import numpy as np
import torch
import torch.nn.functional as F

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault('TORCH_HOME', os.path.join(BASE_DIR, '.torch_cache'))
ZEROCO_ROOT = os.environ.get('ZEROCO_ROOT', os.path.join(BASE_DIR, 'third_party', 'ZeroCo'))
CROCO_WEIGHTS = os.environ.get('CROCO_WEIGHTS',
                               os.path.join(BASE_DIR, 'checkpoints', 'CroCo_V2_ViTLarge_BaseDecoder.pth'))
if ZEROCO_ROOT not in sys.path:
    sys.path.append(ZEROCO_ROOT)
from models.croco.croco import CroCoNet  # noqa: E402

device = 'cuda' if torch.cuda.is_available() else 'cpu'

IMG_SIZE = 224
SCALE = IMG_SIZE / 448.0
CONFIG = {
    'smooth_alpha': 0.4,                 # EMA factor
    'gaussian_sigma': 6.0 * SCALE,       # spatial prior sigma (3.0 px at 224)
    'saccade_thresh': 0.60,              # cosine similarity of intent tokens
    'lazy_recalib_frames': 30,           # re-select neighbourhood radius k every 30 frames
    'k_candidates': (1, 2, 3),
    'fusion_lambda': 0.5,                # H = S * (1 + lambda * G)
}
INIT_EXO_XY = (int(125 * SCALE / 0.5), int(100 * SCALE / 0.5))
DECODER_LAYERS = [0, 1, 2, 3, 4, 5, 7, 10]   # CroCo decoder layers used for cross-attention

# Variants evaluated in Chapter 4
VARIANTS = {
    # 4.2 information source: all four temporal mechanisms on, only the source of the final heatmap changes
    'eyespan':             dict(),                       # semantic x geometric fusion
    'dinov2_temporal':     dict(use_geometric=False),    # semantic only
    'zeroco_temporal':     dict(use_semantic=False),     # geometric only (DINOv2 still runs for saccade detection)
    # 4.3 temporal mechanisms: fusion fixed, the four mechanisms switched off together
    'eyespan_no_temporal': dict(use_ema=False, use_spatial_prior=False, use_saccade=False, use_lazy_recalib=False),
}


def _norm(x):
    return (x - x.min()) / (x.max() - x.min() + 1e-8)


def _entropy(hm):
    p = np.clip(hm / (hm.sum() + 1e-8), 1e-8, 1.0)
    return -np.sum(p * np.log(p))


class EyeSpanPipeline:
    def __init__(self, croco, dino, cfg=CONFIG,
                 use_ema=True, use_spatial_prior=True, use_saccade=True, use_lazy_recalib=True,
                 use_geometric=True, use_semantic=True):
        self.croco, self.dino, self.cfg = croco, dino, cfg
        self.use_ema, self.use_spatial_prior = use_ema, use_spatial_prior
        self.use_saccade, self.use_lazy_recalib = use_saccade, use_lazy_recalib
        self.use_geometric, self.use_semantic = use_geometric, use_semantic
        self.ema_hm = None
        self.last_px, self.last_py = INIT_EXO_XY
        self.prev_intent = None
        self.frames_since_recalib = 0
        self.k = 1

    # ---------- geometric stream: CroCo v2 cross-attention, ZeroCo style ----------
    def _decoder_attn(self, fq, pq, fk, pk):
        q, kv = self.croco.decoder_embed(fq), self.croco.decoder_embed(fk)
        if self.croco.dec_pos_embed is not None:
            q = q + self.croco.dec_pos_embed.to(device)
            kv = kv + self.croco.dec_pos_embed.to(device)
        attn = []
        for blk in self.croco.dec_blocks:
            q, kv, a = blk(q, kv, pq, pk)
            attn.append(a)
        return attn

    def geometric(self, ego, exo, gx, gy):
        ego, exo = ego.to(device), exo.to(device)
        ps = self.croco.patch_embed.patch_size[0]
        hp, wp = ego.shape[2] // ps, ego.shape[3] // ps
        fe, pe, _ = self.croco._encode_image(ego, do_mask=False, return_all_blocks=True)
        fx, px_, _ = self.croco._encode_image(exo, do_mask=False, return_all_blocks=True)

        def corr(attn):
            maps = [attn[i].mean(dim=1) for i in DECODER_LAYERS]
            for m in maps:
                m[:, :, 0] = m.min()
            return torch.stack(maps, dim=1).mean(dim=1)

        c_ab = corr(self._decoder_attn(fe[-1], pe, fx[-1], px_))
        c_ba = corr(self._decoder_attn(fx[-1], px_, fe[-1], pe))
        c = (c_ab + c_ba.transpose(-1, -2)) / 2.0                 # reciprocal averaging
        i = min(max(int(gy // ps), 0), hp - 1) * wp + min(max(int(gx // ps), 0), wp - 1)
        return _norm(c[0, i, :].cpu().numpy().reshape(hp, wp))

    # ---------- semantic stream: DINOv2 patch similarity ----------
    def semantic(self, ego, exo, gx, gy, k):
        ego, exo = ego.to(device), exo.to(device)
        ps = 14
        with torch.no_grad():
            fe = self.dino.forward_features(ego)['x_norm_patchtokens']
            fx = self.dino.forward_features(exo)['x_norm_patchtokens']
        _, _, C = fe.shape
        hp = wp = IMG_SIZE // ps
        fe, fx = fe.reshape(1, hp, wp, C), fx.reshape(1, hp * wp, C)
        cx, cy = int(gx // ps), int(gy // ps)
        toks = [fe[:, max(0, min(cy + dy, hp - 1)), max(0, min(cx + dx, wp - 1)), :]
                for dy in range(-k, k + 1) for dx in range(-k, k + 1)]
        intent = F.normalize(torch.stack(toks, 1).mean(1, keepdim=True), dim=-1)  # intent token
        sim = torch.bmm(intent, F.normalize(fx, dim=-1).transpose(1, 2)).view(1, 1, hp, wp)
        g = IMG_SIZE // 16                                                         # align to CroCo grid
        sim = F.interpolate(sim, size=(g, g), mode='bilinear', align_corners=False)
        return np.maximum(sim.squeeze().cpu().numpy(), 0), intent.cpu().numpy()

    def _select_k(self, ego, exo, gx, gy):
        return min(self.cfg['k_candidates'], key=lambda k: _entropy(self.semantic(ego, exo, gx, gy, k)[0]))

    # ---------- one frame ----------
    def process_frame(self, ego, exo, gx, gy):
        """Returns (final heatmap, geometric heatmap, semantic heatmap)."""
        # lazy recalibration of the semantic neighbourhood radius k
        if not self.use_lazy_recalib:
            self.k = self._select_k(ego, exo, gx, gy)
        elif self.prev_intent is None or self.frames_since_recalib >= self.cfg['lazy_recalib_frames']:
            self.k, self.frames_since_recalib = self._select_k(ego, exo, gx, gy), 0
        else:
            self.frames_since_recalib += 1

        sem, intent = self.semantic(ego, exo, gx, gy, self.k)

        # saccade detection: intent token changes -> reset temporal state
        saccade = False
        if self.use_saccade and self.prev_intent is not None:
            a, b = intent.ravel(), self.prev_intent.ravel()
            if np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8) < self.cfg['saccade_thresh']:
                saccade = True
                self.ema_hm, self.last_px, self.last_py = None, None, None
        self.prev_intent = intent

        # information source
        geom = np.zeros_like(sem)
        if self.use_geometric:
            with torch.no_grad():
                geom = self.geometric(ego, exo, gx, gy)
        if self.use_geometric and self.use_semantic:
            raw = _norm(sem) * (1.0 + self.cfg['fusion_lambda'] * geom)   # semantic-led, bounded geometric boost
        elif self.use_geometric:
            raw = geom   # DINOv2 still runs above, so saccade detection is identical across variants
        else:
            raw = _norm(sem)
        raw = _norm(raw)

        # spatial prior around the previous prediction
        if self.use_spatial_prior and self.last_px is not None and not saccade:
            h, w = raw.shape
            yy, xx = np.indices((h, w))
            cx, cy = self.last_px * w / IMG_SIZE, self.last_py * h / IMG_SIZE
            raw = raw * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * self.cfg['gaussian_sigma'] ** 2))
        hm = _norm(raw)

        # EMA smoothing
        if self.use_ema and not saccade and self.ema_hm is not None:
            self.ema_hm = self.cfg['smooth_alpha'] * hm + (1 - self.cfg['smooth_alpha']) * self.ema_hm
        else:
            self.ema_hm = hm

        self.last_px, self.last_py = heatmap_peak(self.ema_hm)
        return self.ema_hm, geom, sem


def heatmap_peak(hm):
    """Argmax of a heatmap, in 224 image coordinates."""
    y, x = np.unravel_index(np.argmax(hm), hm.shape)
    return float(x * IMG_SIZE / hm.shape[1]), float(y * IMG_SIZE / hm.shape[0])


def load_models():
    class Args:
        model = 'crocov2'; reciprocity = True; output_ca_map = True; softmax_camap = True
        output_flow_interp = False; heuristic_attn_map_refine = True; softargmax_beta = 0.02

    croco = CroCoNet(img_size=(IMG_SIZE, IMG_SIZE), patch_size=16,
                     enc_embed_dim=1024, enc_depth=24, enc_num_heads=16,
                     dec_embed_dim=768, dec_depth=12, dec_num_heads=12,
                     pos_embed='RoPE100', args=Args())
    ckpt = torch.load(CROCO_WEIGHTS, map_location='cpu', weights_only=False)
    croco.load_state_dict(ckpt.get('model', ckpt), strict=False)
    croco = croco.to(device).eval()

    def sdpa_forward(self, x, attn_bias=None):
        B, N, C = x.shape
        q, k, v = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).unbind(2)
        out = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
        return self.proj_drop(self.proj(out.transpose(1, 2).reshape(B, N, C)))

    dino = torch.hub.load('facebookresearch/dinov2', 'dinov2_vitb14').to(device).eval()
    for blk in dino.blocks:
        if type(blk.attn).__name__ == 'MemEffAttention':
            blk.attn.forward = types.MethodType(sdpa_forward, blk.attn)
    return croco, dino


def run_sequence(pipe, frames):
    """Run a pipeline over a frame sequence in order (temporal state carries over).

    frames: iterable of (ego_tensor, exo_tensor, gx, gy)
    yields: (predicted exo point (x, y), processing time of this frame in ms)
    """
    for ego, exo, gx, gy in frames:
        if device == 'cuda':
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        final, _, _ = pipe.process_frame(ego, exo, gx, gy)
        if device == 'cuda':
            torch.cuda.synchronize()
        yield heatmap_peak(final), (time.perf_counter() - t0) * 1000
