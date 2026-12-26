# -*- coding: utf-8 -*-
"""
augment_dataset.py — 给已转好的 YOLO 数据集补充合成样本（train / val / real_test 三个 split 都加一点）

背景：原始数据集只有 2000(train)+200(val) 张「单目标、近景、白昼」图，零负样本，
      没有小目标、没有多目标、没有纯背景。这里用「烟头抠图 + 贴背景」造三类难样本：

  far   : 单个烟头缩到 0.25~0.5 倍贴到随机背景上 → 模拟监控远距离的小目标
  multi : 2~4 个烟头缩放 0.4~0.85 贴到同一背景上 → 模拟多烟头 / 难场景
  neg   : 纯背景（无烟头）→ 空 .txt，压误报

关键设计：
  * 背景 canvas 从训练图里「避开标注框」的区域取，并把原烟头区域用同图别处的纹理盖掉，
    再随机环移裁剪 —— 保证背景里没有任何残影烟头，避免标签污染。
  * 贴上去的烟头用羽化 alpha 混合 + 局部亮度对齐，减少「矩形贴纸」感（防止模型学边界捷径）。
  * 烟头框保持为「原框按缩放比例换算后的框」，标签自动跟着生成。

数量（自己控制，见 PLAN）：
  train     : +200 far +100 multi +100 neg = +400  (2000 → 2400)
  val       : + 20 far + 10 multi + 10 neg = + 40  ( 200 →  240)
  real_test : +  4 far +  3 multi +  3 neg = + 10  (  10 →   20，无标签，仅目检)

用法：
  python scripts/augment_dataset.py
  python scripts/augment_dataset.py --seed 42 --clean
"""
from __future__ import annotations

import argparse
import random
import shutil
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "yolo"
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}

# 每个 split 要合成的数量 —— 想加就改这里
PLAN = {
    "train": {"far": 200, "multi": 100, "neg": 100},
    "val": {"far": 20, "multi": 10, "neg": 10},
    "real_test": {"far": 4, "multi": 3, "neg": 3},
}

SIZE = 512


# ------------------------------------------------------------------ 读写
def read_labels(lbl: Path, w: int, h: int):
    """YOLO txt -> [(cls, x1, y1, x2, y2)] 像素。"""
    boxes = []
    if not lbl.exists():
        return boxes
    for line in lbl.read_text(encoding="utf-8").splitlines():
        t = line.split()
        if len(t) < 5:
            continue
        c = int(float(t[0]))
        cx, cy, nw, nh = map(float, t[1:5])
        boxes.append((c, (cx - nw / 2) * w, (cy - nh / 2) * h,
                      (cx + nw / 2) * w, (cy + nh / 2) * h))
    return boxes


def load_split(split: str, orig_only=True):
    """返回 [(img_path, boxes)]；orig_only=True 时忽略 syn_ 开头的合成图。"""
    img_dir = DATA / "images" / split
    lbl_dir = DATA / "labels" / split
    items = []
    for p in sorted(img_dir.iterdir()):
        if p.suffix.lower() not in IMG_EXT:
            continue
        if orig_only and p.name.startswith("syn_"):
            continue
        img = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if img is None:
            continue
        if img.shape[1] != SIZE or img.shape[0] != SIZE:
            img = cv2.resize(img, (SIZE, SIZE))
        boxes = read_labels(lbl_dir / (p.stem + ".txt"), SIZE, SIZE)
        items.append((img, boxes))
    return items


# ------------------------------------------------------------------ 工具
def _inter(a, b):
    return not (a[2] <= b[0] or a[0] >= b[2] or a[3] <= b[1] or a[1] >= b[3])


def feather_mask(h, w):
    f = max(2, int(min(h, w) * 0.18))
    m = np.ones((h, w), np.float32)
    ramp = np.linspace(0.0, 1.0, f, dtype=np.float32)
    m[:f, :] *= ramp[:, None]
    m[-f:, :] *= ramp[::-1][:, None]
    m[:, :f] *= ramp[None, :]
    m[:, -f:] *= ramp[::-1][None, :]
    return m


def jitter(img, rng):
    """轻量光度扰动：亮度/对比度、噪声、轻微模糊。"""
    if rng.random() < 0.85:
        img = cv2.convertScaleAbs(img, alpha=rng.uniform(0.75, 1.25), beta=rng.uniform(-25, 25))
    if rng.random() < 0.5:
        noise = rng.gauss(0, 1) * rng.uniform(2.0, 7.0)
        img = np.clip(img.astype(np.float32) + np.random.normal(0, abs(noise), img.shape), 0, 255).astype(np.uint8)
    if rng.random() < 0.3:
        img = cv2.GaussianBlur(img, (3, 3), 0)
    return img


# ------------------------------------------------------------------ 背景 / 烟头池
def make_background(rng, pool):
    """从训练图里取一块不含烟头的 512×512 自然背景。"""
    for _ in range(25):
        img, boxes = rng.choice(pool)
        canvas = img.copy()
        # 1) 把原烟头区域（含 10px 外扩）整块换成同图别处的纹理；
        #    外扩后再羽化，保证框内原烟头 100% 被盖掉 —— 否则残留的“幽灵烟头”就是未标注目标（标签噪声）。
        ok = True
        for (c, x1, y1, x2, y2) in boxes:
            pad = 10
            rx1, ry1 = max(0, int(x1) - pad), max(0, int(y1) - pad)
            rx2, ry2 = min(SIZE, int(x2) + pad), min(SIZE, int(y2) + pad)
            rw, rh = rx2 - rx1, ry2 - ry1
            pw, ph = min(SIZE, int(rw * 1.5) + 16), min(SIZE, int(rh * 1.5) + 16)
            found = False
            for _ in range(40):
                px = rng.randint(0, SIZE - pw)
                py = rng.randint(0, SIZE - ph)
                r = (px, py, px + pw, py + ph)
                if all(not _inter(r, (b[1] - pad - 4, b[2] - pad - 4, b[3] + pad + 4, b[4] + pad + 4)) for b in boxes):
                    found = True
                    break
            if not found:
                ok = False
                break
            patch = cv2.resize(img[py:py + ph, px:px + pw], (rw, rh))
            m = feather_mask(rh, rw)[..., None]
            region = canvas[ry1:ry2, rx1:rx2].astype(np.float32)
            canvas[ry1:ry2, rx1:rx2] = (region * (1 - m) + patch.astype(np.float32) * m).astype(np.uint8)
        if not ok:
            continue
        # 2) 随机环移 + 中心裁剪，把拼接边界藏起来
        dx, dy = rng.randint(0, SIZE - 1), rng.randint(0, SIZE - 1)
        canvas = np.roll(canvas, (dy, dx), axis=(0, 1))
        o = rng.randint(0, 48)
        canvas = canvas[o:o + SIZE - 48, o:o + SIZE - 48]
        canvas = cv2.resize(canvas, (SIZE, SIZE))
        return jitter(canvas, rng)
    return None


def build_butt_pool(pool):
    """从训练图抠烟头小图：返回 [(crop_bgr, (bx1,by1,bx2,by2) in crop)]"""
    butts = []
    for img, boxes in pool:
        for (c, x1, y1, x2, y2) in boxes:
            mx = max(3.0, 0.25 * (x2 - x1))
            my = max(3.0, 0.25 * (y2 - y1))
            cx1, cy1 = max(0, int(x1 - mx)), max(0, int(y1 - my))
            cx2, cy2 = min(SIZE, int(x2 + mx)), min(SIZE, int(y2 + my))
            if cx2 - cx1 < 6 or cy2 - cy1 < 6:
                continue
            crop = img[cy1:cy2, cx1:cx2].copy()
            butts.append((crop, (x1 - cx1, y1 - cy1, x2 - cx1, y2 - cy1)))
    return butts


def paste(canvas, butt, rng, scale, placed):
    """把烟头按 scale 贴到 canvas，返回 (cls, x1,y1,x2,y2) 或 None（放不下/重叠）。"""
    crop, (bx1, by1, bx2, by2) = butt
    ch, cw = crop.shape[:2]
    nw, nh = max(4, int(round(cw * scale))), max(4, int(round(ch * scale)))
    if nw >= SIZE - 4 or nh >= SIZE - 4:
        return None
    crop_s = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    # 局部亮度对齐：把烟头小图的均值往背景候选区域拉一点，减少贴纸感
    for _ in range(30):
        x0 = rng.randint(2, SIZE - nw - 2)
        y0 = rng.randint(2, SIZE - nh - 2)
        rect = (x0, y0, x0 + nw, y0 + nh)
        if any(_inter(rect, p) for p in placed):
            continue
        region = canvas[y0:y0 + nh, x0:x0 + nw].astype(np.float32)
        adj = np.clip(crop_s.astype(np.float32) + (region.mean() - crop_s.mean()) * 0.55, 0, 255).astype(np.uint8)
        m = feather_mask(nh, nw)[..., None]
        canvas[y0:y0 + nh, x0:x0 + nw] = (region * (1 - m) + adj.astype(np.float32) * m).astype(np.uint8)
        placed.append(rect)
        nb = (x0 + bx1 * scale, y0 + by1 * scale, x0 + bx2 * scale, y0 + by2 * scale)
        return (x0 + bx1 * scale, y0 + by1 * scale, x0 + bx2 * scale, y0 + by2 * scale)
    return None


def to_yolo_line(box):
    x1, y1, x2, y2 = box
    cx = min(max((x1 + x2) / 2 / SIZE, 0), 1)
    cy = min(max((y1 + y2) / 2 / SIZE, 0), 1)
    w = min(max((x2 - x1) / SIZE, 0), 1)
    h = min(max((y2 - y1) / SIZE, 0), 1)
    return f"0 {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}"


# ------------------------------------------------------------------ 主流程
def clean_syn(split: str):
    for sub in ("images", "labels"):
        d = DATA / sub / split
        if d.exists():
            for p in d.glob("syn_*"):
                p.unlink()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--clean", action="store_true", help="先删掉已有的 syn_* 再生成")
    args = ap.parse_args()
    rng = random.Random(args.seed)
    cv2.setRNGSeed(args.seed)

    train_pool = load_split("train")
    butts = build_butt_pool(train_pool)
    print(f"训练图 {len(train_pool)} 张，抠出烟头小图 {len(butts)} 个，用作素材池")

    for split, plan in PLAN.items():
        if args.clean:
            clean_syn(split)
        img_dir = DATA / "images" / split
        lbl_dir = DATA / "labels" / split
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)
        has_label = split != "real_test"
        made = {"far": 0, "multi": 0, "neg": 0}

        # --- far：单目标小目标 ---
        for i in range(plan["far"]):
            bg = make_background(rng, train_pool)
            if bg is None:
                continue
            canvas = bg.copy()
            butt = butts[rng.randrange(len(butts))]
            box = paste(canvas, butt, rng, rng.uniform(0.25, 0.5), [])
            if box is None:
                continue
            name = f"syn_far_{i:04d}"
            cv2.imwrite(str(img_dir / (name + ".jpg")), canvas, [cv2.IMWRITE_JPEG_QUALITY, 92])
            if has_label:
                (lbl_dir / (name + ".txt")).write_text(to_yolo_line(box) + "\n", encoding="utf-8")
            made["far"] += 1

        # --- multi：多目标 ---
        for i in range(plan["multi"]):
            bg = make_background(rng, train_pool)
            if bg is None:
                continue
            canvas = bg.copy()
            n = rng.randint(2, 4)
            placed, boxes = [], []
            for _ in range(n):
                butt = butts[rng.randrange(len(butts))]
                box = paste(canvas, butt, rng, rng.uniform(0.4, 0.85), placed)
                if box is not None:
                    boxes.append(box)
            if len(boxes) < 2:
                continue
            name = f"syn_multi_{i:04d}"
            cv2.imwrite(str(img_dir / (name + ".jpg")), canvas, [cv2.IMWRITE_JPEG_QUALITY, 92])
            if has_label:
                (lbl_dir / (name + ".txt")).write_text("\n".join(to_yolo_line(b) for b in boxes) + "\n", encoding="utf-8")
            made["multi"] += 1

        # --- neg：纯背景负样本 ---
        for i in range(plan["neg"]):
            bg = make_background(rng, train_pool)
            if bg is None:
                continue
            name = f"syn_neg_{i:04d}"
            cv2.imwrite(str(img_dir / (name + ".jpg")), bg, [cv2.IMWRITE_JPEG_QUALITY, 92])
            if has_label:
                (lbl_dir / (name + ".txt")).write_text("", encoding="utf-8")
            made["neg"] += 1

        total = sum(made.values())
        print(f"[{split:9s}] +{total:3d} 张  (far={made['far']} multi={made['multi']} neg={made['neg']})")

    print("完成。可重跑；加 --clean 会先清掉旧的 syn_* 文件。")


if __name__ == "__main__":
    main()
