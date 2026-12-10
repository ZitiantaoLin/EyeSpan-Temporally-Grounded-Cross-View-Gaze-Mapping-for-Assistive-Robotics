import sys, os
import threading
import time
import types
import json
import queue
import socket
import math
import cv2
import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms as T
import matplotlib.cm as cm
import pyrealsense2 as rs
import imageio
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs
from tobiiglassesctrl import TobiiGlassesController

os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp"
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault('TORCH_HOME', os.path.join(BASE_DIR, '.torch_cache'))

device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"🚀 Live Pipeline on: {device.upper()}")

PROJECT_ROOT_PATH = os.environ.get('ZEROCO_ROOT', os.path.join(BASE_DIR, 'third_party', 'ZeroCo'))
if PROJECT_ROOT_PATH not in sys.path:
    sys.path.append(PROJECT_ROOT_PATH)
from models.croco.croco import CroCoNet

EGO_NATIVE_W, EGO_NATIVE_H = 1920, 1080
EXO_NATIVE_W, EXO_NATIVE_H = 1280, 720
IMG_SIZE = 224

CROCO_CONFIG = "large"
CROCO_WEIGHTS = os.environ.get('CROCO_WEIGHTS', os.path.join(BASE_DIR, 'checkpoints', 'CroCo_V2_ViTLarge_BaseDecoder.pth'))
CROCO_ENC_DIM, CROCO_ENC_DEPTH, CROCO_ENC_HEADS = 1024, 24, 16
CROCO_DEC_DIM, CROCO_DEC_DEPTH, CROCO_DEC_HEADS = 768, 12, 12

SCALE = IMG_SIZE / 448.0
ALGO_CONFIG = {
    'smooth_alpha': 0.4,
    'gaussian_sigma': 6.0 * SCALE,
    'tau_mid': 0.25,
    'sigmoid_k': 20.0,
    'saccade_thresh': 0.60,
    'lazy_recalib_frames': 30
}
LAST_KNOWN_EXO_X = int(125 * SCALE / 0.5)
LAST_KNOWN_EXO_Y = int(100 * SCALE / 0.5)

img_transform = T.Compose([
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

TOBII_IP = "192.168.71.50"
RTSP_URL = f"rtsp://{TOBII_IP}:8554/live/scene"
EXO_FPS = 15
OUTPUT_RES = 448

RECORD_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "recordings")
os.makedirs(RECORD_DIR, exist_ok=True)

WEB_PORT          = 8080
DWELL_TIME        = 3.0
DWELL_RADIUS_224  = 22
DWELL_MIN_SAMPLES = 4
DWELL_SACCADE_224 = 70
DWELL_COOLDOWN    = 1.5
CONFIRM_TIMEOUT   = 15.0


GOOD_DECODER_LAYERS = [0, 1, 2, 3, 4, 5, 7, 10]

class EyeSpanPipeline:
    def __init__(self, croco_model, dino_model, config, device):
        self.croco = croco_model
        self.dino = dino_model
        self.cfg = config
        self.device = device
        
        self.ema_hm = None
        self.last_px = None
        self.last_py = None
        self.prev_intent_token = None
        
        self.frames_since_recalib = 0
        self.locked_k = 1
        
    def _calc_entropy(self, tensor_hm):
        p = tensor_hm / (tensor_hm.sum() + 1e-8)
        p = np.clip(p, 1e-8, 1.0)
        return -np.sum(p * np.log(p))

    def _run_decoder(self, feat_q, pos_q, feat_k, pos_k):
        q_dec = self.croco.decoder_embed(feat_q)
        kv_dec = self.croco.decoder_embed(feat_k)
        if self.croco.dec_pos_embed is not None:
            q_dec = q_dec + self.croco.dec_pos_embed.to(self.device)
            kv_dec = kv_dec + self.croco.dec_pos_embed.to(self.device)
        out_q, out_kv = q_dec, kv_dec
        all_attn = []
        for blk in self.croco.dec_blocks:
            out_q, out_kv, attn = blk(out_q, out_kv, pos_q, pos_k)
            all_attn.append(attn)
        return all_attn

    def _compute_zeroco_geometric(self, ego_t, exo_t, gx, gy):
        ego_t = ego_t.to(self.device)
        exo_t = exo_t.to(self.device)
        ps = self.croco.patch_embed.patch_size[0]
        H_p = ego_t.shape[2] // ps
        W_p = ego_t.shape[3] // ps
        
        feat_ego_all, pos_ego, _ = self.croco._encode_image(ego_t, do_mask=False, return_all_blocks=True)
        feat_exo_all, pos_exo, _ = self.croco._encode_image(exo_t, do_mask=False, return_all_blocks=True)
        feat_ego = feat_ego_all[-1]
        feat_exo = feat_exo_all[-1]
        
        attn_maps_ab = self._run_decoder(feat_ego, pos_ego, feat_exo, pos_exo)
        camap_ab = [attn_maps_ab[i].mean(dim=1) for i in GOOD_DECODER_LAYERS]
        for i in range(len(camap_ab)):
            camap_ab[i][:, :, 0] = camap_ab[i].min()
        corr_ab = torch.stack(camap_ab, dim=1).mean(dim=1)
        
        attn_maps_ba = self._run_decoder(feat_exo, pos_exo, feat_ego, pos_ego)
        camap_ba = [attn_maps_ba[i].mean(dim=1) for i in GOOD_DECODER_LAYERS]
        for i in range(len(camap_ba)):
            camap_ba[i][:, :, 0] = camap_ba[i].min()
        corr_ba = torch.stack(camap_ba, dim=1).mean(dim=1)
        
        corr = (corr_ab + corr_ba.transpose(-1, -2)) / 2.0
        
        px = min(max(int(gx // ps), 0), W_p - 1)
        py = min(max(int(gy // ps), 0), H_p - 1)
        center_idx = py * W_p + px
        
        hm = corr[0, center_idx, :].cpu().numpy()
        hm = hm.reshape(H_p, W_p)
        hm = (hm - hm.min()) / (hm.max() - hm.min() + 1e-8)
        return hm

    def _compute_dinov2_semantic(self, img_ego, img_exo, gx, gy, k_radius):
        img_ego, img_exo = img_ego.to(self.device), img_exo.to(self.device)
        patch_size = 14
        with torch.no_grad():
            feat_ego = self.dino.forward_features(img_ego)['x_norm_patchtokens']
            feat_exo = self.dino.forward_features(img_exo)['x_norm_patchtokens']
        B, N, C = feat_ego.shape
        H_p, W_p = IMG_SIZE // patch_size, IMG_SIZE // patch_size
        feat_ego = feat_ego.reshape(B, H_p, W_p, C)
        feat_exo = feat_exo.reshape(B, H_p, W_p, C)
        
        px, py = int(gx // patch_size), int(gy // patch_size)
        
        tokens = []
        for dy in range(-k_radius, k_radius+1):
            for dx in range(-k_radius, k_radius+1):
                cx, cy = max(0, min(px+dx, W_p-1)), max(0, min(py+dy, H_p-1))
                tokens.append(feat_ego[:, cy, cx, :].unsqueeze(1))
        intent_sem = torch.cat(tokens, dim=1).mean(dim=1, keepdim=True)
        
        feat_exo_flat = feat_exo.view(1, H_p * W_p, C)
        intent_sem_norm = F.normalize(intent_sem, dim=-1)
        feat_exo_flat_norm = F.normalize(feat_exo_flat, dim=-1)
        
        sim = torch.bmm(intent_sem_norm, feat_exo_flat_norm.transpose(1, 2)).squeeze()
        sim = sim.view(H_p, W_p).unsqueeze(0).unsqueeze(0)
        
        croco_grid = IMG_SIZE // 16
        sim_aligned = F.interpolate(sim, size=(croco_grid, croco_grid), mode='bilinear', align_corners=False)
        sim_aligned = sim_aligned.squeeze().cpu().numpy()
        return np.maximum(sim_aligned, 0), intent_sem_norm.cpu().numpy()

    def process_frame(self, curr_ego_t, exo_t, raw_gx, raw_gy):
        if self.frames_since_recalib >= self.cfg['lazy_recalib_frames'] or self.prev_intent_token is None:
            best_ent, best_k = float('inf'), 1
            for test_k in [1, 2, 3]:
                test_hm, _ = self._compute_dinov2_semantic(curr_ego_t, exo_t, raw_gx, raw_gy, test_k)
                ent = self._calc_entropy(test_hm)
                if ent < best_ent: best_ent, best_k = ent, test_k
            self.locked_k = best_k
            self.frames_since_recalib = 0
        else:
            self.frames_since_recalib += 1
        
        heatmap_sem, curr_intent = self._compute_dinov2_semantic(curr_ego_t, exo_t, raw_gx, raw_gy, self.locked_k)
        
        is_saccade = False
        if self.prev_intent_token is not None:
            v1, v2 = curr_intent.flatten(), self.prev_intent_token.flatten()
            sim = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-8)
            if sim < self.cfg['saccade_thresh']:
                is_saccade = True
                self.ema_hm, self.last_px, self.last_py = None, None, None
        self.prev_intent_token = curr_intent
        
        with torch.no_grad():
            heatmap_geom = self._compute_zeroco_geometric(curr_ego_t, exo_t, raw_gx, raw_gy)
        
        norm_geom = (heatmap_geom - heatmap_geom.min()) / (heatmap_geom.max() - heatmap_geom.min() + 1e-8)
        norm_sem  = (heatmap_sem  - heatmap_sem.min())  / (heatmap_sem.max()  - heatmap_sem.min()  + 1e-8)
        heatmap_final_raw = norm_sem * (1.0 + 0.5 * norm_geom)
        heatmap_final_raw = (heatmap_final_raw - heatmap_final_raw.min()) / (heatmap_final_raw.max() - heatmap_final_raw.min() + 1e-8)
        
        if self.last_px is not None and not is_saccade:
            H_f, W_f = heatmap_final_raw.shape
            y_idx, x_idx = np.indices((H_f, W_f))
            scale_x, scale_y = W_f / float(IMG_SIZE), H_f / float(IMG_SIZE)
            center_x, center_y = self.last_px * scale_x, self.last_py * scale_y
            dist_sq = (x_idx - center_x)**2 + (y_idx - center_y)**2
            gaussian_mask = np.exp(-dist_sq / (2 * (self.cfg['gaussian_sigma']**2)))
            heatmap_final = heatmap_final_raw * gaussian_mask
        else:
            heatmap_final = heatmap_final_raw
        
        heatmap_final = (heatmap_final - heatmap_final.min()) / (heatmap_final.max() - heatmap_final.min() + 1e-8)
        if is_saccade or self.ema_hm is None:
            self.ema_hm = heatmap_final
            state_msg = "SACCADE"
        else:
            self.ema_hm = self.cfg['smooth_alpha'] * heatmap_final + (1 - self.cfg['smooth_alpha']) * self.ema_hm
            state_msg = "BLEND"
        
        peak_y, peak_x = np.unravel_index(np.argmax(self.ema_hm), self.ema_hm.shape)
        self.last_px = peak_x * (IMG_SIZE / self.ema_hm.shape[1])
        self.last_py = peak_y * (IMG_SIZE / self.ema_hm.shape[0])
        
        return self.ema_hm, heatmap_geom, heatmap_sem, raw_gx, raw_gy, state_msg


class FreshestRTSP:
    def __init__(self, url):
        self.cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.latest = None
        self.lock = threading.Lock()
        self.running = True
        self.t = threading.Thread(target=self._loop, daemon=True)
        self.t.start()
    
    def _loop(self):
        while self.running:
            ret, frame = self.cap.read()
            if ret:
                with self.lock:
                    self.latest = frame
            else:
                time.sleep(0.005)
    
    def read(self):
        with self.lock:
            return self.latest.copy() if self.latest is not None else None
    
    def release(self):
        self.running = False
        self.t.join(timeout=1)
        self.cap.release()


class LiveIngestor:
    def __init__(self, tobii_ip=TOBII_IP):
        print("[1/2] 启动 Tobii (RTSP + gaze API)...")
        self.tg = TobiiGlassesController(tobii_ip, video_scene=True)
        self.tg.start_streaming()
        time.sleep(2)
        self.ego_stream = FreshestRTSP(RTSP_URL)
        time.sleep(1)
        print("    ✅ Tobii ready")
        
        print("[2/2] 启动 RealSense D455...")
        self.rs_pipe = rs.pipeline()
        rs_cfg = rs.config()
        rs_cfg.enable_stream(rs.stream.color, EXO_NATIVE_W, EXO_NATIVE_H, rs.format.bgr8, EXO_FPS)
        self.rs_pipe.start(rs_cfg)
        print(f"    ✅ RealSense ready ({EXO_FPS} fps)")
        
        self.last_gx_img = IMG_SIZE / 2
        self.last_gy_img = IMG_SIZE * 0.6
    
    def get_frame_data(self):
        ego_bgr = self.ego_stream.read()
        if ego_bgr is None:
            return None, None, None, None, None, None
        
        try:
            rs_frames = self.rs_pipe.wait_for_frames(timeout_ms=200)
        except RuntimeError:
            return None, None, None, None, None, None
        cf = rs_frames.get_color_frame()
        if not cf:
            return None, None, None, None, None, None
        exo_bgr = np.asanyarray(cf.get_data())
        
        data = self.tg.get_data()
        gp_dict = data.get('gp', {})
        if 'gp' in gp_dict:
            gx_n, gy_n = gp_dict['gp']
            if 0 < gx_n < 1 and 0 < gy_n < 1:
                self.last_gx_img = gx_n * IMG_SIZE
                self.last_gy_img = gy_n * IMG_SIZE
        
        ego_rgb = cv2.cvtColor(ego_bgr, cv2.COLOR_BGR2RGB)
        exo_rgb = cv2.cvtColor(exo_bgr, cv2.COLOR_BGR2RGB)
        img_ego_res = cv2.resize(ego_rgb, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_CUBIC)
        img_exo_res = cv2.resize(exo_rgb, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_CUBIC)
        ego_tensor = img_transform(img_ego_res).unsqueeze(0)
        exo_tensor = img_transform(img_exo_res).unsqueeze(0)
        
        return ego_tensor, img_ego_res, exo_tensor, img_exo_res, self.last_gx_img, self.last_gy_img
    
    def release(self):
        self.ego_stream.release()
        self.rs_pipe.stop()
        self.tg.stop_streaming()
        self.tg.close()


def overlay_heatmap(img_bgr, hm, alpha=0.5):
    hm_n = (hm - hm.min()) / (hm.max() - hm.min() + 1e-8)
    hm_color = (cm.jet(hm_n)[:,:,:3][:,:,::-1] * 255).astype(np.uint8)
    if hm_color.shape[:2] != img_bgr.shape[:2]:
        hm_color = cv2.resize(hm_color, (img_bgr.shape[1], img_bgr.shape[0]), interpolation=cv2.INTER_CUBIC)
    return cv2.addWeighted(img_bgr, 1-alpha, hm_color, alpha, 0)

def draw_crosshair(img, x, y, color=(0,255,0), size=12, thick=3):
    x, y = int(x), int(y)
    cv2.line(img, (x-size,y), (x+size,y), color, thick)
    cv2.line(img, (x,y-size), (x,y+size), color, thick)
    return img

def draw_point(img, x, y, color=(255,0,255), radius=10, ring_color=(255,255,255), ring_thick=3):
    x, y = int(x), int(y)
    cv2.circle(img, (x,y), radius+ring_thick, ring_color, -1)
    cv2.circle(img, (x,y), radius, color, -1)
    return img

def add_label(img, text):
    cv2.rectangle(img, (0,0), (img.shape[1], 35), (0,0,0), -1)
    cv2.putText(img, text, (10,25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
    return img

def draw_dwell_ring(combined_bgr, status, gx224, gy224, scale):
    prog = status.get("progress", 0.0)
    if prog <= 0.02:
        return combined_bgr
    cx, cy = int(gx224 * scale), int(gy224 * scale)
    cv2.circle(combined_bgr, (cx, cy), 26, (90, 90, 90), 2)
    cv2.ellipse(combined_bgr, (cx, cy), (26, 26), -90, 0, int(360 * prog),
                (0, 220, 255), 4)
    return combined_bgr


def play_terminal_ding():
    def _beep():
        try:
            if os.name == "nt":
                import winsound
                winsound.Beep(880, 120); winsound.Beep(1320, 160)
            else:
                sys.stdout.write("\a"); sys.stdout.flush()
        except Exception:
            sys.stdout.write("\a"); sys.stdout.flush()
    threading.Thread(target=_beep, daemon=True).start()


class DwellDetector:
    def __init__(self, dwell_time=3.0, radius_px=22, min_samples=4, saccade_px=70):
        self.dwell_time = dwell_time; self.radius_px = radius_px
        self.min_samples = min_samples; self.saccade_px = saccade_px
        self.reset()

    def reset(self):
        self.anchor = None; self.start_t = None
        self.samples = 0; self.last_point = None

    def update(self, point, now):
        if point is None:
            return self._status(now)
        if self.anchor is None:
            self.anchor = (float(point[0]), float(point[1]))
            self.start_t = now; self.samples = 1; self.last_point = point
            return self._status(now)
        if self.last_point is not None and math.dist(point, self.last_point) > self.saccade_px:
            self.anchor = (float(point[0]), float(point[1]))
            self.start_t = now; self.samples = 1; self.last_point = point
            return self._status(now)
        self.last_point = point
        if math.dist(point, self.anchor) <= self.radius_px:
            self.anchor = (self.anchor[0] * 0.8 + point[0] * 0.2,
                           self.anchor[1] * 0.8 + point[1] * 0.2)
            self.samples += 1
        else:
            self.anchor = (float(point[0]), float(point[1]))
            self.start_t = now; self.samples = 1
        return self._status(now)

    def _status(self, now):
        if self.anchor is None:
            return {"anchor": None, "progress": 0.0, "ready": False}
        elapsed = now - self.start_t
        prog = max(0.0, min(1.0, elapsed / self.dwell_time))
        ready = elapsed >= self.dwell_time and self.samples >= self.min_samples
        return {"anchor": (self.anchor[0], self.anchor[1]),
                "progress": prog, "ready": ready}


class DwellShotTrigger:
    def __init__(self, on_fire, dwell_time=3.0, radius_px=22,
                 min_samples=4, saccade_px=70, cooldown_s=1.5):
        self.det = DwellDetector(dwell_time, radius_px, min_samples, saccade_px)
        self.on_fire = on_fire
        self.cooldown_s = cooldown_s
        self.cooldown_until = 0.0
        self.armed = True
        self.fire_anchor = None

    def update(self, point, is_saccade, now):
        if is_saccade:
            self.det.reset()
            self.armed = True
            return {"anchor": None, "progress": 0.0, "ready": False}

        if now < self.cooldown_until:
            if (point is not None and self.fire_anchor is not None and
                    math.dist(point, self.fire_anchor) > self.det.radius_px * 2):
                self.armed = True
            return {"anchor": None, "progress": 0.0, "ready": False}

        if not self.armed:
            if (point is not None and self.fire_anchor is not None and
                    math.dist(point, self.fire_anchor) > self.det.radius_px * 2):
                self.armed = True
                self.det.reset()
            else:
                return {"anchor": None, "progress": 0.0, "ready": False}

        st = self.det.update(point, now)
        if st["ready"]:
            self.fire_anchor = st["anchor"]
            self.armed = False
            self.cooldown_until = now + self.cooldown_s
            self.det.reset()
            try:
                self.on_fire()
            except Exception as e:
                print(f"[DwellShotTrigger] on_fire 异常: {e}")
        return st

    def rearm(self, now, cooldown_s=None):
        self.det.reset()
        self.armed = True
        self.cooldown_until = now + (self.cooldown_s if cooldown_s is None else cooldown_s)


def get_lan_ip():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
    except Exception:
        ip = "127.0.0.1"
    finally:
        s.close()
    return ip


_PAGE = """<!doctype html><html lang="zh"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>EyeSpan — Live Capture Panel</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=Inter:wght@400;500;600&display=swap" rel="stylesheet">
<style>
 :root{
   --bg:#0A0C0E; --panel:#131619; --panel-2:#1A1E22;
   --line:rgba(255,255,255,0.07); --line-strong:rgba(255,255,255,0.14);
   --text:#EDEEEF; --text-dim:#9298A0; --text-faint:#565C63;
   --live:#22C79A; --amber:#F0A93B; --radius:14px;
 }
 *{box-sizing:border-box}
 html,body{margin:0;min-height:100vh;color:var(--text);
   font-family:'Inter',system-ui,sans-serif;-webkit-font-smoothing:antialiased;
   background:
     radial-gradient(1200px 700px at 50% -5%, rgba(34,199,154,0.14), transparent 62%),
     radial-gradient(900px 500px at 100% 100%, rgba(240,169,59,0.06), transparent 60%),
     #0A0C0E;
   background-attachment:fixed;
 }
 body::before{
   content:'';position:fixed;inset:0;pointer-events:none;z-index:0;
   background-image:
     linear-gradient(rgba(255,255,255,0.055) 1px, transparent 1px),
     linear-gradient(90deg, rgba(255,255,255,0.055) 1px, transparent 1px);
   background-size:38px 38px;
 }
 .mono{font-family:'IBM Plex Mono',monospace}
 .shell{position:relative;z-index:1;max-width:1240px;margin:0 auto;
   padding:36px 28px 28px;min-height:100vh;display:flex;flex-direction:column}

 .header{display:flex;align-items:center;gap:12px;margin-bottom:18px}
 .mark{width:32px;height:32px;flex:none}
 .title-block{flex:1;min-width:0}
 .title-block h1{margin:0;font-size:17px;font-weight:600;letter-spacing:-0.01em}
 .title-block p{margin:2px 0 0;font-size:12px;color:var(--text-faint)}
 .status-pill{display:flex;align-items:center;gap:7px;background:var(--panel);
   border:1px solid var(--line);border-radius:100px;padding:6px 12px 6px 10px;
   font-size:12.5px;color:var(--text-dim);flex:none}
 .dot{width:7px;height:7px;border-radius:50%;background:var(--text-faint)}
 .dot.on{background:var(--live);animation:pulse 2.2s ease-in-out infinite}
 @keyframes pulse{0%,100%{box-shadow:0 0 0 0 rgba(34,199,154,.45)}
   50%{box-shadow:0 0 0 5px rgba(34,199,154,0)}}
 .status-pill b{color:var(--text);font-weight:500}

 .card{background:var(--panel);border:1px solid var(--line);border-radius:var(--radius);
   overflow:hidden;box-shadow:0 20px 50px -18px rgba(0,0,0,0.6)}
 .wrap{position:relative;background:#000;aspect-ratio:2/1;overflow:hidden}
 img.live{position:absolute;inset:0;width:100%;height:100%;object-fit:cover;display:block}
 img.live.broken{display:none}
 .placeholder{
   position:absolute;inset:0;display:none;align-items:center;justify-content:center;
   flex-direction:column;gap:8px;color:var(--text-faint);
 }
 .placeholder.show{display:flex}
 .placeholder .ring{
   width:34px;height:34px;border-radius:50%;
   border:2px solid rgba(255,255,255,0.12);border-top-color:var(--live);
   animation:spin 1s linear infinite;
 }
 @keyframes spin{to{transform:rotate(360deg)}}
 .placeholder p{margin:0;font-size:13px}
 .stage-tag{position:absolute;top:12px;left:14px;font-size:11px;z-index:2;
   color:rgba(255,255,255,0.55);letter-spacing:.06em;text-transform:uppercase}

 .toolbar{display:flex;align-items:center;gap:14px;padding:14px 18px;
   border-top:1px solid var(--line);background:var(--panel-2);flex-wrap:wrap}
 .toolbar p{margin:0;font-size:13px;color:var(--text-dim);flex:1;min-width:200px;line-height:1.5}
 button{font-family:inherit;cursor:pointer;transition:.15s;border-radius:9px}
 .btn-ghost{background:transparent;color:var(--text-dim);border:1px solid var(--line-strong);
   padding:8px 14px;font-size:13px}
 .btn-ghost:hover{color:var(--text);border-color:rgba(255,255,255,0.28)}

 .footer{margin-top:auto;padding-top:28px;text-align:center;
   font-size:11.5px;color:var(--text-faint);letter-spacing:.02em}

 #confirm{position:fixed;inset:0;background:rgba(5,6,7,0.78);z-index:30;
   display:none;align-items:center;justify-content:center;padding:12px;
   backdrop-filter:blur(6px)}
 .confirm-card{background:var(--panel);border:1px solid var(--line-strong);border-radius:20px;
   padding:44px 46px 40px;width:min(96vw, 1180px);
   box-shadow:0 24px 60px -16px rgba(0,0,0,0.65);animation:rise .28s cubic-bezier(.2,.8,.2,1)}
 @keyframes rise{from{opacity:0;transform:translateY(10px) scale(.98)}
   to{opacity:1;transform:translateY(0) scale(1)}}
 .confirm-card h3{margin:0 0 8px;font-size:30px;font-weight:600}
 .confirm-card p.sub{margin:0 0 28px;font-size:18px;color:var(--text-faint)}
 .confirm-preview{width:100%;border-radius:16px;overflow:hidden;border:1px solid var(--line);
   margin-bottom:30px;background:#000}
 .confirm-preview img{width:100%;display:block}
 .confirm-btns{display:flex;gap:16px}
 .confirm-btns button{flex:1;padding:19px 0;font-size:19px;border:1px solid var(--line-strong)}
 #ok{background:var(--live);color:#04241B;border-color:var(--live);font-weight:600}
 #ok:hover{filter:brightness(1.08)}
 #no{background:transparent;color:var(--text-dim)}
 #no:hover{color:var(--text);border-color:rgba(255,255,255,0.28)}
 button:disabled{opacity:.5}

 #banner{position:fixed;left:50%;top:20px;transform:translate(-50%,-10px);
   background:var(--live);color:#04241B;font-weight:600;font-size:13.5px;
   padding:9px 18px;border-radius:9px;display:none;opacity:0;pointer-events:none;
   transition:.25s cubic-bezier(.2,.8,.2,1);z-index:40;
   box-shadow:0 8px 24px -6px rgba(34,199,154,0.4)}
</style></head><body>

<div class="shell">
  <div class="header">
    <svg class="mark" viewBox="0 0 34 34" fill="none">
      <circle cx="17" cy="17" r="15.5" stroke="#22C79A" stroke-width="1.4" opacity="0.35"/>
      <circle cx="17" cy="17" r="10.5" stroke="#22C79A" stroke-width="1.6" opacity="0.6"/>
      <circle cx="17" cy="17" r="4" fill="#22C79A"/>
    </svg>
    <div class="title-block">
      <h1>EyeSpan</h1>
      <p>Temporally-Grounded Cross-View Gaze Mapping · Live capture panel</p>
    </div>
    <div class="status-pill">
      <span id="dot" class="dot"></span><span id="stat">连接中…</span>
    </div>
  </div>

  <div class="card">
    <div class="wrap">
      <img class="live" id="liveImg" src="/stream" alt="live"
           onerror="this.classList.add('broken');document.getElementById('ph').classList.add('show')"
           onload="this.classList.remove('broken');document.getElementById('ph').classList.remove('show')"/>
      <div class="placeholder show" id="ph">
        <div class="ring"></div>
        <p>等待画面接入…</p>
      </div>
      <span class="stage-tag">Live feed</span>
    </div>
    <div class="toolbar">
      <p>同一局域网下用手机/平板打开本页即可。盯住物体约 3 秒会弹出预览，由你确认是否保存。</p>
      <button class="btn-ghost" id="snd" onclick="enableSound()">启用声音</button>
    </div>
  </div>

  <div class="footer">EyeSpan · CRAFT Lab</div>
</div>

<div id="confirm">
  <div class="confirm-card">
    <h3>检测到注视停留</h3>
    <p class="sub">保存这一帧的截图？</p>
    <div class="confirm-preview"><img id="pimg" alt="preview"/></div>
    <div class="confirm-btns">
      <button id="no">取消</button>
      <button id="ok">确认保存</button>
    </div>
  </div>
</div>

<div id="banner"></div>

<script>
let actx=null;
function enableSound(){
  if(!actx){actx=new (window.AudioContext||window.webkitAudioContext)();}
  if(actx.state==='suspended'){actx.resume();}
  document.getElementById('snd').textContent='声音已开';
}
function ding(){
  if(!actx) return;
  const t=actx.currentTime;
  [[880,0],[1320,0.12]].forEach(function(p){
    const o=actx.createOscillator(),g=actx.createGain();
    o.frequency.value=p[0]; o.connect(g); g.connect(actx.destination);
    g.gain.setValueAtTime(0.0001,t+p[1]);
    g.gain.exponentialRampToValueAtTime(0.3,t+p[1]+0.01);
    g.gain.exponentialRampToValueAtTime(0.0001,t+p[1]+0.14);
    o.start(t+p[1]); o.stop(t+p[1]+0.16);
  });
}
function banner(msg,isDiscard){
  const b=document.getElementById('banner');
  b.textContent=msg;
  b.style.background = isDiscard ? '#1A1E22' : '#22C79A';
  b.style.color = isDiscard ? '#9298A0' : '#04241B';
  b.style.border = isDiscard ? '1px solid rgba(255,255,255,0.14)' : 'none';
  b.style.display='block';
  requestAnimationFrame(function(){b.style.opacity='1';b.style.transform='translate(-50%,0)';});
  clearTimeout(b._t);
  b._t=setTimeout(function(){
    b.style.opacity='0'; b.style.transform='translate(-50%,-10px)';
    setTimeout(function(){b.style.display='none';},250);
  },2300);
}
function setStat(on,txt){
  document.getElementById('dot').className='dot'+(on?' on':'');
  document.getElementById('stat').textContent=txt;
}

let curId=null;
function showConfirm(id){
  curId=id;
  document.getElementById('pimg').src='/preview?id='+encodeURIComponent(id)+'&_t='+Date.now();
  const c=document.getElementById('confirm'); c.style.display='flex';
  document.getElementById('ok').disabled=false;
  document.getElementById('no').disabled=false;
}
function hideConfirm(){ document.getElementById('confirm').style.display='none'; curId=null; }
function resolve(action){
  if(!curId) return;
  document.getElementById('ok').disabled=true;
  document.getElementById('no').disabled=true;
  fetch('/confirm?id='+encodeURIComponent(curId)+'&action='+action).catch(function(){});
  hideConfirm();
}
document.getElementById('ok').onclick=function(){resolve('save');};
document.getElementById('no').onclick=function(){resolve('discard');};

function connect(){
  const es=new EventSource('/events');
  es.onopen=function(){setStat(true,'已连接');};
  es.onmessage=function(e){
    try{const d=JSON.parse(e.data);
      if(d.type==='preview'){ ding(); showConfirm(d.id); }
      else if(d.type==='saved'){ banner('已保存截图  #'+(d.n||''),false); ding(); hideConfirm(); }
      else if(d.type==='discarded'){ banner(d.reason==='timeout'?'确认超时，已取消':'已取消',true); hideConfirm(); }
    }catch(_){}
  };
  es.onerror=function(){ setStat(false,'重连中…'); es.close(); setTimeout(connect,1500); };
}
connect();
</script></body></html>"""


class WebPanel:
    def __init__(self, port=8080, jpeg_quality=70):
        self.port = port
        self.jpeg_quality = jpeg_quality
        self._jpeg = None
        self._ver = 0
        self._lock = threading.Lock()
        self._subs = []
        self._subs_lock = threading.Lock()
        self.httpd = None
        self.url = None
        self._pending_id = None
        self._pending_jpeg = None
        self._pending_lock = threading.Lock()
        self._confirm_result = None
        self._confirm_lock = threading.Lock()

    def _set_jpeg(self, b):
        with self._lock:
            self._jpeg = b
            self._ver += 1

    def get_jpeg(self):
        with self._lock:
            return self._jpeg, self._ver

    def update_frame(self, bgr_img):
        ok, buf = cv2.imencode(".jpg", bgr_img,
                               [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality])
        if ok:
            self._set_jpeg(buf.tobytes())

    def subscribe(self):
        q = queue.Queue(maxsize=20)
        with self._subs_lock:
            self._subs.append(q)
        return q

    def unsubscribe(self, q):
        with self._subs_lock:
            if q in self._subs:
                self._subs.remove(q)

    def _broadcast(self, ev):
        with self._subs_lock:
            for q in list(self._subs):
                try:
                    q.put_nowait(ev)
                except queue.Full:
                    pass

    def notify_preview(self, info):
        ev = {"type": "preview"}; ev.update(info or {}); self._broadcast(ev)

    def notify_saved(self, info):
        ev = {"type": "saved"}; ev.update(info or {}); self._broadcast(ev)

    def notify_discarded(self, info):
        ev = {"type": "discarded"}; ev.update(info or {}); self._broadcast(ev)

    def set_pending(self, pid, jpeg):
        with self._pending_lock:
            self._pending_id = pid
            self._pending_jpeg = jpeg

    def clear_pending(self):
        with self._pending_lock:
            self._pending_id = None
            self._pending_jpeg = None

    def get_pending_jpeg(self, pid):
        with self._pending_lock:
            if pid and pid == self._pending_id:
                return self._pending_jpeg
            return None

    def _set_confirm(self, action, pid):
        with self._confirm_lock:
            self._confirm_result = (action, pid)

    def take_confirm_result(self):
        with self._confirm_lock:
            r = self._confirm_result
            self._confirm_result = None
            return r

    def clear_confirm(self):
        with self._confirm_lock:
            self._confirm_result = None

    def start(self):
        panel = self
        page = _PAGE.encode("utf-8")

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                if self.path.startswith("/stream"):
                    self._mjpeg()
                elif self.path.startswith("/events"):
                    self._sse()
                elif self.path.startswith("/preview"):
                    self._preview()
                elif self.path.startswith("/confirm"):
                    self._confirm_route()
                elif self.path in ("/", "/index.html"):
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(page)))
                    self.end_headers()
                    self.wfile.write(page)
                else:
                    self.send_response(204); self.end_headers()

            def _mjpeg(self):
                self.send_response(200)
                self.send_header("Age", "0")
                self.send_header("Cache-Control", "no-cache, private")
                self.send_header("Pragma", "no-cache")
                self.send_header("Content-Type",
                                 "multipart/x-mixed-replace; boundary=frame")
                self.end_headers()
                last_ver = -1
                try:
                    while True:
                        jpg, ver = panel.get_jpeg()
                        if jpg is not None and ver != last_ver:
                            last_ver = ver
                            self.wfile.write(b"--frame\r\n")
                            self.wfile.write(b"Content-Type: image/jpeg\r\n")
                            self.wfile.write(
                                ("Content-Length: %d\r\n\r\n" % len(jpg)).encode())
                            self.wfile.write(jpg)
                            self.wfile.write(b"\r\n")
                        time.sleep(0.03)
                except (BrokenPipeError, ConnectionResetError, OSError):
                    return

            def _sse(self):
                q = panel.subscribe()
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "keep-alive")
                self.end_headers()
                try:
                    self.wfile.write(b": connected\n\n"); self.wfile.flush()
                    while True:
                        try:
                            ev = q.get(timeout=15)
                            self.wfile.write(
                                ("data: %s\n\n" % json.dumps(ev)).encode())
                        except queue.Empty:
                            self.wfile.write(b": ping\n\n")
                        self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, OSError):
                    return
                finally:
                    panel.unsubscribe(q)

            def _preview(self):
                qs = parse_qs(urlparse(self.path).query)
                pid = (qs.get("id") or [""])[0]
                jpg = panel.get_pending_jpeg(pid)
                if jpg is None:
                    self.send_response(404); self.end_headers(); return
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", str(len(jpg)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                try:
                    self.wfile.write(jpg)
                except (BrokenPipeError, ConnectionResetError, OSError):
                    pass

            def _confirm_route(self):
                qs = parse_qs(urlparse(self.path).query)
                pid = (qs.get("id") or [""])[0]
                action = (qs.get("action") or ["discard"])[0]
                panel._set_confirm(action, pid)
                body = b"ok"
                self.send_response(200)
                self.send_header("Content-Type", "text/plain")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                try:
                    self.wfile.write(body)
                except (BrokenPipeError, ConnectionResetError, OSError):
                    pass

        self.httpd = ThreadingHTTPServer(("0.0.0.0", self.port), Handler)
        self.httpd.daemon_threads = True
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        ip = get_lan_ip()
        self.url = f"http://{ip}:{self.port}"
        print("=" * 60)
        print(f"  🌐 网页面板已启动：{self.url}")
        print(f"     本机也可用 http://127.0.0.1:{self.port}")
        print(f"     同一 WiFi/局域网下用手机或平板打开上面的地址即可")
        print("=" * 60)
        return self.url

    def stop(self):
        if self.httpd is not None:
            try:
                self.httpd.shutdown()
            except Exception:
                pass


def load_models():
    print(f"\n⚙️ Loading CroCo {CROCO_CONFIG.upper()}...")
    class FakeArgs:
        model = 'crocov2'
        reciprocity = True
        output_ca_map = True
        softmax_camap = True
        output_flow_interp = False
        heuristic_attn_map_refine = True
        softargmax_beta = 0.02
    
    m_croco = CroCoNet(
        img_size=(IMG_SIZE, IMG_SIZE), patch_size=16,
        enc_embed_dim=CROCO_ENC_DIM, enc_depth=CROCO_ENC_DEPTH, enc_num_heads=CROCO_ENC_HEADS,
        dec_embed_dim=CROCO_DEC_DIM, dec_depth=CROCO_DEC_DEPTH, dec_num_heads=CROCO_DEC_HEADS,
        pos_embed='RoPE100', args=FakeArgs()
    )
    ckpt = torch.load(CROCO_WEIGHTS, map_location='cpu', weights_only=False)
    m_croco.load_state_dict(ckpt['model'] if 'model' in ckpt else ckpt, strict=False)
    m_croco = m_croco.to(device).eval()
    print(f"   CroCo 参数量: {sum(p.numel() for p in m_croco.parameters())/1e6:.1f}M")
    
    print("⚙️ Loading DINOv2 vitb14...")
    def native_forward(self, x, attn_bias=None):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads)
        q, k, v = qkv.unbind(2)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v)
        out = out.transpose(1, 2).reshape(B, N, C)
        return self.proj_drop(self.proj(out))
    
    m_dino = torch.hub.load('facebookresearch/dinov2', 'dinov2_vitb14').to(device).eval()
    for block in m_dino.blocks:
        if type(block.attn).__name__ == 'MemEffAttention':
            block.attn.forward = types.MethodType(native_forward, block.attn)
    print("   ✅ Models ready\n")
    return m_croco, m_dino


def main():
    m_croco, m_dino = load_models()
    ingestor = LiveIngestor()
    pipeline = EyeSpanPipeline(m_croco, m_dino, ALGO_CONFIG, device)
    pipeline.last_px = LAST_KNOWN_EXO_X
    pipeline.last_py = LAST_KNOWN_EXO_Y

    web = WebPanel(port=WEB_PORT)
    web.start()

    auto_shot_idx = 0
    auto_shot_enabled = True
    _last_combined = [None]
    awaiting_confirm = [False]
    _pending = {"frame": None, "id": None, "deadline": 0.0}

    def _on_dwell_fire():
        if _last_combined[0] is None:
            return
        frozen = _last_combined[0].copy()
        pid = time.strftime("%Y%m%d_%H%M%S") + f"_{int(time.time()*1000) % 1000:03d}"
        ok, buf = cv2.imencode(".jpg", frozen, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        _pending["frame"] = frozen
        _pending["id"] = pid
        _pending["deadline"] = time.time() + CONFIRM_TIMEOUT
        web.clear_confirm()
        web.set_pending(pid, buf.tobytes() if ok else None)
        awaiting_confirm[0] = True
        print(f"📸 [停留触发] 已推送预览到网页，等待确认... (id={pid})")
        play_terminal_ding()
        web.notify_preview({"id": pid})

    dwell = DwellShotTrigger(
        on_fire=_on_dwell_fire,
        dwell_time=DWELL_TIME, radius_px=DWELL_RADIUS_224,
        min_samples=DWELL_MIN_SAMPLES, saccade_px=DWELL_SACCADE_224,
        cooldown_s=DWELL_COOLDOWN,
    )

    print("=" * 60)
    print("🎬 Live EyeSpan Pipeline 启动 (livewebsite)")
    print(f"    📁 录制保存到: {RECORD_DIR}")
    print(f"    🌐 网页面板:   {web.url}")
    print("    " + "-" * 50)
    print("    S   = 开始录制 mp4")
    print("    F   = 结束录制 & 保存")
    print("    P   = 手动截图 (png)")
    print("    H   = 切换热力图显示")
    print("    A   = 开/关 注视停留检测")
    print("    ESC = 退出")
    print(f"    >> 盯住某物约 {DWELL_TIME:.0f} 秒 -> ding -> 网页弹预览 -> 你点确认才保存")
    print("=" * 60 + "\n")
    
    frame_idx = 0
    t_start = time.time()
    show_heatmap = True
    snapshot_idx = 0
    
    recording = False
    writer = None
    record_path = None
    record_start_time = None
    record_frame_count = 0
    
    try:
        while True:
            t0 = time.time()
            
            ego_t, ego_v, exo_t, exo_v, gx, gy = ingestor.get_frame_data()
            if ego_t is None:
                time.sleep(0.01)
                continue
            
            with torch.no_grad():
                final_hm, hm_geom, hm_sem, gx_out, gy_out, state = pipeline.process_frame(
                    ego_t, exo_t, gx, gy
                )
            
            pred_y_idx, pred_x_idx = np.unravel_index(np.argmax(final_hm), final_hm.shape)
            pred_x = pred_x_idx * (IMG_SIZE / final_hm.shape[1])
            pred_y = pred_y_idx * (IMG_SIZE / final_hm.shape[0])
            
            ego_bgr = cv2.cvtColor(ego_v, cv2.COLOR_RGB2BGR)
            ego_bgr = cv2.resize(ego_bgr, (OUTPUT_RES, OUTPUT_RES), interpolation=cv2.INTER_CUBIC)
            scale = OUTPUT_RES / IMG_SIZE
            ego_bgr = draw_crosshair(ego_bgr, gx_out*scale, gy_out*scale, (0,255,0), 12, 3)
            ego_bgr = draw_point(ego_bgr, gx_out*scale, gy_out*scale, (0,255,255), 6, (0,0,0), 2)
            ego_bgr = add_label(ego_bgr, "Ego View | Gaze Input")
            
            exo_bgr = cv2.cvtColor(exo_v, cv2.COLOR_RGB2BGR)
            exo_bgr = cv2.resize(exo_bgr, (OUTPUT_RES, OUTPUT_RES), interpolation=cv2.INTER_CUBIC)
            
            if show_heatmap:
                exo_disp = overlay_heatmap(exo_bgr, final_hm, 0.5)
                exo_disp = draw_crosshair(exo_disp, pred_x*scale, pred_y*scale, (0,0,0), 18, 5)
                exo_disp = draw_crosshair(exo_disp, pred_x*scale, pred_y*scale, (255,255,255), 16, 3)
                exo_disp = draw_point(exo_disp, pred_x*scale, pred_y*scale, (0,255,0), 12, (0,0,0), 4)
                exo_label = f"Exo Prediction (Heatmap) | F{frame_idx} | {state}"
            else:
                exo_disp = draw_crosshair(exo_bgr, pred_x*scale, pred_y*scale, (0,0,0), 22, 6)
                exo_disp = draw_crosshair(exo_disp, pred_x*scale, pred_y*scale, (0,255,0), 20, 3)
                exo_disp = draw_point(exo_disp, pred_x*scale, pred_y*scale, (0,255,0), 14, (0,0,0), 5)
                exo_label = f"Exo Prediction | F{frame_idx} | {state}"
            exo_disp = add_label(exo_disp, exo_label)
            
            combined = np.hstack([ego_bgr, exo_disp])
            
            dt = time.time() - t0
            fps = 1.0 / max(dt, 1e-3)
            cv2.putText(combined, f"Inference {dt*1000:.0f}ms  {fps:.1f}fps",
                        (10, combined.shape[0]-15), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,255), 2)
            
            if recording:
                rec_elapsed = time.time() - record_start_time
                cv2.circle(combined, (combined.shape[1]-30, 30), 12, (0,0,255), -1)
                cv2.putText(combined, f"REC {rec_elapsed:.1f}s  ({record_frame_count}f)",
                            (combined.shape[1]-260, 38),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,255), 2)
            
            if recording and writer is not None:
                writer.append_data(cv2.cvtColor(combined, cv2.COLOR_BGR2RGB))
                record_frame_count += 1

            _last_combined[0] = combined

            now_t = time.time()
            if auto_shot_enabled and not awaiting_confirm[0]:
                is_sacc = (state == "SACCADE")
                dstatus = dwell.update((gx_out, gy_out), is_sacc, now_t)
                draw_dwell_ring(combined, dstatus, gx_out, gy_out, scale)

            if awaiting_confirm[0]:
                res = web.take_confirm_result()
                if res is not None and res[1] == _pending["id"]:
                    action = res[0]
                    if action == "save" and _pending["frame"] is not None:
                        ts = time.strftime("%Y%m%d_%H%M%S")
                        auto_shot_idx += 1
                        path = os.path.join(RECORD_DIR, f"eyespan_autoshot_{ts}_{auto_shot_idx:03d}.png")
                        cv2.imwrite(path, _pending["frame"])
                        print(f"✅ [网页确认] 已保存 -> {path}")
                        play_terminal_ding()
                        web.notify_saved({"n": auto_shot_idx, "file": os.path.basename(path)})
                    else:
                        print("🚫 [网页确认] 已取消，不保存")
                        web.notify_discarded({})
                    _pending["frame"] = None; _pending["id"] = None
                    web.clear_pending()
                    awaiting_confirm[0] = False
                    dwell.rearm(now_t)
                elif now_t >= _pending["deadline"]:
                    print("⏱ 确认超时，自动取消")
                    web.notify_discarded({"reason": "timeout"})
                    _pending["frame"] = None; _pending["id"] = None
                    web.clear_pending()
                    awaiting_confirm[0] = False
                    dwell.rearm(now_t)

            if awaiting_confirm[0]:
                cv2.putText(combined, "WAIT WEB CONFIRM", (10, 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 2)
            elif auto_shot_enabled:
                cv2.putText(combined, "DWELL ON", (10, 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            else:
                cv2.putText(combined, "DWELL OFF", (10, 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (120, 120, 120), 2)

            web.update_frame(combined)
            
            cv2.imshow("EyeSpan LiveWebsite (S/F rec, P snap, H heatmap, A dwell, ESC quit)", combined)
            
            key = cv2.waitKey(1) & 0xFF
            if key == 27:
                break
            elif key == ord('h'):
                show_heatmap = not show_heatmap
                print(f"   热力图: {'ON' if show_heatmap else 'OFF'}")
            elif key == ord('a'):
                auto_shot_enabled = not auto_shot_enabled
                print(f"   注视停留检测: {'ON' if auto_shot_enabled else 'OFF'}")
            elif key == ord('s'):
                if not recording:
                    ts = time.strftime("%Y%m%d_%H%M%S")
                    record_path = os.path.join(RECORD_DIR, f"eyespan_demo_{ts}.mp4")
                    rec_fps = max(2, min(int(round(fps)), 30))
                    writer = imageio.get_writer(
                        record_path, fps=rec_fps, codec='libx264',
                        quality=8, pixelformat='yuv420p', macro_block_size=1
                    )
                    record_start_time = time.time()
                    record_frame_count = 0
                    recording = True
                    print(f"⏺ 开始录制 -> {record_path}  (写入 fps={rec_fps})")
                else:
                    print("⚠️ 已经在录制中, 按 F 结束")
            elif key == ord('f'):
                if recording and writer is not None:
                    writer.close()
                    rec_duration = time.time() - record_start_time
                    file_size_mb = os.path.getsize(record_path) / (1024 * 1024)
                    print(f"⏹ 录制结束")
                    print(f"   📁 文件: {record_path}")
                    print(f"   ⏱  时长: {rec_duration:.1f}s, {record_frame_count} 帧")
                    print(f"   💾 大小: {file_size_mb:.1f} MB")
                    writer = None
                    recording = False
                    record_path = None
                else:
                    print("⚠️ 当前没有在录制")
            elif key == ord('p'):
                ts = time.strftime("%Y%m%d_%H%M%S")
                snap_path = os.path.join(RECORD_DIR, f"eyespan_snap_{ts}_{snapshot_idx:03d}.png")
                cv2.imwrite(snap_path, combined)
                print(f"📸 截图: {snap_path}")
                snapshot_idx += 1
            
            frame_idx += 1
    
    finally:
        if recording and writer is not None:
            writer.close()
            print(f"\n⚠️ 退出时强制结束录制, 文件已保存: {record_path}")
        web.stop()
        ingestor.release()
        cv2.destroyAllWindows()
        elapsed = time.time() - t_start
        print(f"\n=== 总结 ===")
        print(f"   处理 {frame_idx} 帧, 平均 {frame_idx/max(elapsed,1e-6):.1f} fps")
        print(f"   📁 所有录制/截图保存在: {RECORD_DIR}")


if __name__ == "__main__":
    main()