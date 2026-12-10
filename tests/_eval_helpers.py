"""Shared fixtures for the Stage 2C tests: the tiny random LLaVA (56 px, 16 patches), a synthetic VizWiz-like dataset with a held-out tail that carries a
SENTINEL (so any leak of a held-out record into an output or a file access is detectable), and a tiny-model environment for the CLI.

No GPU, no real data, no checkpoint and no download is used."""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import BatchFeature, CLIPImageProcessor

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src import ladp_eval as ev  # noqa: E402
from src.ht_selection import HardTokenSelector  # noqa: E402
from src.ladp_pipeline import BaselineStrategy, HRRStrategy, HTStrategy, IdentityStrategy, SRStrategy  # noqa: E402
from src.llava_runner import LlavaRunner  # noqa: E402
from src.loss_estimator import LossEstimator, NormStats, ReconstructionNet  # noqa: E402
from src.hrr_reencoding import HighResReencoder  # noqa: E402
from src.random_select import RandomSelectStrategy, RandomSelector  # noqa: E402
from src.relevance_scorer import CLIPRelevanceScorer  # noqa: E402
from src.score_engine import ScoreEngine  # noqa: E402
from src.score_integration import RunnerScorer  # noqa: E402
from src.sr_reweighting import SoftReweighter  # noqa: E402
from _tiny_llava import tiny_inputs, tiny_llava  # noqa: E402

DV, DT, D = 32, 48, 16
GEN = {"max_new_tokens": 6, "do_sample": False}
SIZE_PX = 56
TINY_BUDGETS = (4, 6, 8, 10, 12)
SENTINEL = "HELDOUT-SENTINEL-do-not-leak"
N_TOTAL, N_IMAGES = 3810, 14                    # 3800 tuning records + 10 held-out; images exist only for the first 14 records


class TinyProcessor:
    def __init__(self):
        self.image_processor = CLIPImageProcessor(size={"shortest_edge": SIZE_PX}, crop_size={"height": SIZE_PX, "width": SIZE_PX}, resample=3)

    def __call__(self, images, text, return_tensors):
        pv = self.image_processor(images=images, return_tensors="pt")["pixel_values"]
        ids, _ = tiny_inputs(seed=1 + sum(map(ord, text)) % 97)
        return BatchFeature({"input_ids": ids, "attention_mask": torch.ones_like(ids), "pixel_values": pv})

    def decode(self, ids, skip_special_tokens=True):
        return " ".join(str(int(i)) for i in ids)


class _Text:
    def __call__(self, q):
        return torch.randn(D, generator=torch.Generator().manual_seed(sum(map(ord, q))))


def make_runner_scorer(device="cpu"):
    torch.manual_seed(0)
    net = ReconstructionNet(d_in=DT, d_out=DV, hidden_dim=8, depth="mlp2", dropout=0.1).eval()
    g = torch.Generator().manual_seed(5)
    ns = NormStats(E_mean=torch.randn(DV, generator=g), E_std=torch.rand(DV, generator=g) + 0.5,
                   T_mean=torch.randn(DT, generator=g), T_std=torch.rand(DT, generator=g) + 0.5, L_p5=0.4, L_p95=2.5)
    torch.manual_seed(1)
    clip = CLIPRelevanceScorer.from_components(torch.nn.LayerNorm(DV), torch.randn(DV, D), encode_text=_Text())
    model = tiny_llava()
    runner = LlavaRunner(model.to(device) if device != "cpu" else model, TinyProcessor(), generation=dict(GEN))
    return RunnerScorer(runner, ScoreEngine(LossEstimator(net, ns), clip)), runner


def photo(seed=0, w=120, h=90):
    return Image.fromarray(np.random.default_rng(seed).integers(0, 256, (h, w, 3), dtype=np.uint8))


def make_records(n_total=N_TOTAL, held=ev.HELDOUT_START):
    types = ["other", "unanswerable", "yes/no", "number"]
    recs = []
    for i in range(n_total):
        secret = SENTINEL if i >= held else "x"
        answers = [{"answer": ["white", "unanswerable", "yes", "2"][(i + j) % 4] if j < 6 else f"ans{j}", "answer_confidence": "yes"} for j in range(10)]
        recs.append({"image": f"VizWiz_val_{i:08d}.jpg", "question": f"what is this {i} {secret}?" if i >= held else f"what is this {i}?",
                     "answers": answers if i < held else [{"answer": secret, "answer_confidence": "yes"}] * 10,
                     "answer_type": types[i % 4], "answerable": int(i % 4 != 1)})
    return recs


def write_dataset(tmp: Path, n_total=N_TOTAL, n_images=N_IMAGES):
    """``tmp/data/vizwiz/val.json`` (3810 records, held-out tail with a sentinel) and images only for the first ``n_images`` records."""
    d = tmp / "data" / "vizwiz"
    (d / "val").mkdir(parents=True, exist_ok=True)
    recs = make_records(n_total)
    (d / "val.json").write_text(json.dumps(recs), encoding="utf-8")
    for i in range(n_images):
        photo(100 + i).save(d / "val" / recs[i]["image"])
    return d / "val.json", d / "val", recs


def tiny_slots(runner, seeds=(0, 1, 2), k=4):
    """baseline, identity, ht, random x seeds, sr, hrr as ``Slot`` objects on the 16-patch tiny model (tiny budgets)."""
    S = ev.Slot
    slots = [S("baseline", "baseline", "baseline", None, BaselineStrategy(), {}), S("identity", "identity", "identity", None, IdentityStrategy(), {})]
    ht = HTStrategy(HardTokenSelector(k, budgets=TINY_BUDGETS))
    slots.append(S("ht", "ht", "ht", None, ht, ht.describe()))
    for sd in seeds:
        r = RandomSelectStrategy(RandomSelector(k, seed=sd, budgets=TINY_BUDGETS))
        slots.append(S(f"rnd_s{sd}", "rnd", "random", sd, r, r.describe()))
    sr = SRStrategy(SoftReweighter(form="amplify", gamma=0.5))
    slots.append(S("sr", "sr", "sr", None, sr, sr.describe()))
    hr = HRRStrategy(HighResReencoder.for_runner(runner, side=2))
    slots.append(S("hrr", "hrr", "hrr", None, hr, hr.describe()))
    return slots


def write_project(tmp: Path, evaluation: dict = None, run_name="recon_paper_10k_mlp3_paper", reconstructor="mlp3_paper", heldout=3800):
    """A miniature project root: configs/base.yaml, the synthetic dataset, fake checkpoint files and an evaluation yaml.  Returns (eval_yaml, project_root)."""
    import yaml
    val_json, val_dir, _ = write_dataset(tmp)
    (tmp / "configs").mkdir(exist_ok=True)
    ck = tmp / "checkpoints" / run_name
    ck.mkdir(parents=True, exist_ok=True)
    (ck / "best.pt").write_bytes(b"fake-weights")
    (ck / "norm_stats.pt").write_bytes(b"fake-stats")
    base = {"model": {"name": "tiny", "precision": "fp32", "device": "cpu"}, "clip": {"name": "tiny-clip", "pretrained": "none"},
            "data": {"vizwiz_images": "data/vizwiz/val", "vizwiz_questions": "data/vizwiz/val.json", "vizwiz_heldout_start": heldout},
            "loss": {"reconstructor": reconstructor}, "training": {"run_name": run_name}, "checkpoints_dir": "checkpoints"}
    (tmp / "configs" / "base.yaml").write_text(yaml.safe_dump(base), encoding="utf-8")
    evaluation = evaluation or default_evaluation()
    evaluation = {"evaluation": {"base_config": str(tmp / "configs" / "base.yaml"), **evaluation["evaluation"]}}
    path = tmp / "eval.yaml"
    path.write_text(yaml.safe_dump(evaluation), encoding="utf-8")
    return path, tmp


def default_evaluation(first=6, **over):
    ev_cfg = {"name": "t", "samples": {"first": first}, "detail": "lean", "warmup": 2, "on_error": "stop",
              "strategies": [{"id": "baseline", "name": "baseline"}, {"id": "identity", "name": "identity"},
                             {"id": "sr", "name": "soft_reweight", "sr": {"form": "amplify", "gamma": 0.5}},
                             {"id": "hrr1", "name": "highres_reencode", "hrr": {"crops": 1, "side": 2}}]}
    ev_cfg.update(over)
    return {"evaluation": ev_cfg}
