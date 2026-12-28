"""Saliency model as a synthetic reference viewer (exploratory analysis).

Three steps, each cached:
  download   the 11 stimulus videos from YouTube (IDs from the BBBD READMEs), video only, <= 480p
  saliency   DeepGaze IIE (Linardos et al., 2021) densities with the MIT1003 centre bias at
             SAL_FPS frames per second; the predicted gaze position of a frame is the
             density-weighted centroid of its map (x, y in video pixels)
  early      the same for the first 15 s at EARLY_FPS frames per second

trace_32hz() interpolates the centroid trace to the 32-Hz grid of the gaze traces (t = 0 at
video onset). The synchrony feature itself is computed in early_prediction_analysis.py exactly
like gaze ISC, with the saliency model as a single reference viewer. A correlation does not
change when either axis is shifted or scaled, so the position and size of the video on the
screen do not matter.

Usage:  python saliency_reference.py download | saliency | early | all
"""
import os
import sys
import json
import subprocess
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
VIDEO_DIR = os.environ.get("BBBD_STIMULI", os.path.join(HERE, "stimuli_youtube"))
CACHE = os.path.join(HERE, "outputs", "cache_saliency")
SAL_FPS = 2                     # frames per second passed to the model (10 per 5-s bin)
MAX_S = 390                     # longest recording analysed is 385 s
EARLY_FPS, EARLY_S = 10, 15     # first 15 s at 10 frames per second (50 per 5-s bin)
SAL_WIDTH = 512                 # frame width passed to the model; height keeps the aspect ratio
YOUTUBE = {"Stars": "VVAKFJ8VVp4", "LightBulbs": "oCEKMEeZXug", "Immune": "zQGOcOUBi6s",
           "Internet": "21eFwbb48sE", "BoysGirls": "3IaYhG11ckA", "Mosquitoes": "e0NT9i4Qnak",
           "Related": "mnYSMhR3jCI", "WorkEnergy": "30o4omX5qfo", "Dielectrics": "rkntp3_cZl4",
           "Planets": "bYgV9nvgJ3E", "Enzyme": "lkRZKqDdwzU"}


def download():
    os.makedirs(VIDEO_DIR, exist_ok=True)
    for name, vid in YOUTUBE.items():
        out = os.path.join(VIDEO_DIR, f"{name}.mp4")
        if os.path.exists(out):
            continue
        # yt-dlp needs a recent Python and a JavaScript runtime (Node.js) for YouTube
        cmd = [os.environ.get("YTDLP_PYTHON", sys.executable), "-m", "yt_dlp", "--js-runtimes", "node", "-f",
               "135/18/bestvideo[height<=480][vcodec^=avc1]",
               "-o", out, "--no-playlist", "--no-part", f"https://www.youtube.com/watch?v={vid}"]
        print(" ".join(cmd), flush=True)
        subprocess.run(cmd, check=True)


def video_info(path):
    import cv2
    cap = cv2.VideoCapture(path)
    fps, n = cap.get(cv2.CAP_PROP_FPS), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    return {"fps": fps, "frames": n, "duration_s": n / fps if fps else np.nan, "width": w, "height": h}


def _model():
    import torch
    import types
    import importlib.util
    # import the DeepGaze IIE module only; the package __init__ also loads CLIP and DINOv2
    if "deepgaze_pytorch" not in sys.modules:
        spec = importlib.util.find_spec("deepgaze_pytorch")
        pkg = types.ModuleType("deepgaze_pytorch")
        pkg.__path__ = list(spec.submodule_search_locations)
        sys.modules["deepgaze_pytorch"] = pkg
    from deepgaze_pytorch.deepgaze2e import DeepGazeIIE
    torch.set_num_threads(max(1, (os.cpu_count() or 2) - 1))
    return DeepGazeIIE(pretrained=True).eval()


def _centerbias(h, w):
    """MIT1003 centre-bias log density from the DeepGaze repository, resized to the frame
    (uniform if the file is missing)."""
    from scipy.ndimage import zoom
    from scipy.special import logsumexp
    p = os.path.join(CACHE, "centerbias_mit1003.npy")
    if os.path.exists(p):
        cb = np.load(p)
        cb = zoom(cb, (h / cb.shape[0], w / cb.shape[1]), order=0, mode="nearest")
    else:
        cb = np.zeros((h, w))
    return cb - logsumexp(cb)


def saliency(name, model=None, early=False):
    """Centroid trace (t, x, y) of the DeepGaze IIE densities for one video, cached as .npz.
    early=True samples the first EARLY_S seconds at EARLY_FPS."""
    import cv2
    import torch
    out = os.path.join(CACHE, f"saliency_{name}{'_early' if early else ''}.npz")
    if os.path.exists(out):
        return dict(np.load(out))
    model = model or _model()
    cap = cv2.VideoCapture(os.path.join(VIDEO_DIR, f"{name}.mp4"))
    fps = cap.get(cv2.CAP_PROP_FPS)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    times = (np.arange(0, min(n / fps, EARLY_S), 1 / EARLY_FPS) if early
             else np.arange(0, min(n / fps, MAX_S), 1 / SAL_FPS))
    cx, cy, ent = [], [], []
    cb = None
    for t in times:
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
        ok, fr = cap.read()
        if not ok:
            cx.append(np.nan); cy.append(np.nan); ent.append(np.nan)
            continue
        fr = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)
        h = int(round(fr.shape[0] * SAL_WIDTH / fr.shape[1]))
        fr = cv2.resize(fr, (SAL_WIDTH, h), interpolation=cv2.INTER_AREA)
        if cb is None:
            cb = _centerbias(h, SAL_WIDTH)
            yy, xx = np.mgrid[0:h, 0:SAL_WIDTH]
        with torch.no_grad():
            ld = model(torch.tensor(fr.transpose(2, 0, 1)[None], dtype=torch.float32),
                       torch.tensor(cb[None], dtype=torch.float32))[0, 0].numpy().astype(np.float64)
        p = np.exp(ld - ld.max())
        p /= p.sum()
        cx.append(float((p * xx).sum())); cy.append(float((p * yy).sum()))
        ent.append(float(-(p * np.log(p + 1e-300)).sum()))
    cap.release()
    res = {"t": times, "x": np.array(cx), "y": np.array(cy), "entropy": np.array(ent),
           "fps_video": fps, "width": SAL_WIDTH, "height": h}
    np.savez(out, **res)
    return res


def trace_32hz(name, n_samples, fs=32):
    """Predicted gaze trace on the 32-Hz grid of the gaze traces (n_samples x 2)."""
    s = dict(np.load(os.path.join(CACHE, f"saliency_{name}.npz")))
    pe = os.path.join(CACHE, f"saliency_{name}_early.npz")
    if os.path.exists(pe):                     # first 15 s from the 10-fps pass, the rest from the 2-fps pass
        e = dict(np.load(pe))
        k = s["t"] >= EARLY_S
        s = {c: np.concatenate([e[c], s[c][k]]) for c in ("t", "x", "y")}
    t = np.arange(n_samples) / fs
    ok = ~np.isnan(s["x"])
    tr = np.column_stack([np.interp(t, s["t"][ok], s["x"][ok], right=np.nan),
                          np.interp(t, s["t"][ok], s["y"][ok], right=np.nan)])
    return tr


if __name__ == "__main__":
    step = sys.argv[1] if len(sys.argv) > 1 else "all"
    os.makedirs(CACHE, exist_ok=True)
    if step in ("download", "all"):
        download()
        info = {k: video_info(os.path.join(VIDEO_DIR, f"{k}.mp4")) for k in YOUTUBE}
        with open(os.path.join(CACHE, "video_info.json"), "w") as fh:
            json.dump(info, fh, indent=1)
        print(json.dumps(info, indent=1))
    if step in ("saliency", "all"):
        m = _model()
        for k in YOUTUBE:
            print("saliency", k, flush=True)
            saliency(k, m)
    if step in ("early", "all"):
        m = _model()
        for k in YOUTUBE:
            print("saliency (first 15 s, 10 fps)", k, flush=True)
            saliency(k, m, early=True)
