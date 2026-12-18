"""Choose the teacher's rules against the reviewed reference.

The review split the old teacher masks into accepted and wrong ones. For SAM 3's raw
detections on the same images this reports, per prompt, how many of its detections are
accepted masks and how many wrong ones, and then, for each candidate set of rules and each
scenario, how many accepted masks the rules keep, how many wrong masks survive, and how many
masks they produce that the reviewer never saw (neither confirmed nor refuted).
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from bugcrop_train.pilot import rules
from bugcrop_train.pilot.collect import read_records
from bugcrop_train.pilot.evaluate import greedy, iou_matrix, reference
from bugcrop_train.pilot.rules import SUBTRACTIVE, Rules
from bugcrop_train.pilot.teacher import read_labels, read_raw

if TYPE_CHECKING:
    from pathlib import Path

    from bugcrop_train.pilot.instances import Instance

MATCH = 0.5


@dataclass
class Score:
    accepted: int = 0
    kept: int = 0
    wrong: int = 0  # wrong masks inside the photo
    survived: int = 0
    edge: int = 0  # wrong masks touching the border: mostly specimens the photo cuts off
    edge_survived: int = 0
    unseen: int = 0

    def add(self, other: Score) -> None:
        for key in vars(self):
            setattr(self, key, getattr(self, key) + getattr(other, key))

    def row(self) -> str:
        found = 100 * self.kept / self.accepted if self.accepted else 0.0
        left = 100 * self.survived / self.wrong if self.wrong else 0.0
        return (
            f"accepted kept {self.kept:4}/{self.accepted:<4} ({found:5.1f}%)  "
            f"wrong left {self.survived:3}/{self.wrong:<3} ({left:5.1f}%)  "
            f"at the border {self.edge_survived:3}/{self.edge:<3}  unseen {self.unseen:4}"
        )


def _on_border(o: Instance, width: int, height: int) -> bool:
    x0, y0, x1, y1 = o.box
    return x0 <= 1 or y0 <= 1 or x1 >= width - 1 or y1 >= height - 1


def _matched(found: list[Instance], truth: list[Instance]) -> set[int]:
    """Indexes in ``found`` matching an instance of ``truth`` one to one (mask IoU)."""
    if not found or not truth:
        return set()
    order = sorted(range(len(found)), key=lambda i: -found[i].score)
    return set(greedy(iou_matrix(found, truth), order, MATCH))


def candidates() -> dict[str, Rules]:
    base = Rules()
    return {
        "base (the first labels)": base,
        "vague 0.8": replace(base, vague=rules.VAGUE, vague_threshold=0.8),
        "agree 2": replace(base, agree=2),
        "threshold 0.6": replace(base, threshold=0.6),
        "parts 0.5": replace(base, parts=0.5),
        "holes 0.02": replace(base, holes=0.02),
        "default": rules.DEFAULT,
        "default + threshold 0.55": replace(rules.DEFAULT, threshold=0.55),
    }


def tune(root: Path, raw_path: Path) -> str:
    """Score the candidate rules; ``root`` holds the review, ``raw_path`` SAM 3's detections."""
    records, accepted, _ = reference(root)
    scenario = {r.id: r.scenario for r in read_records(root)}
    size = {r.id: (r.width, r.height) for r in read_records(root)}
    review = json.loads((root / "review.json").read_text(encoding="utf-8"))
    old = read_labels(root / "labels" / "teacher.jsonl")
    wrong = {
        r.id: [old[r.id][int(i)] for i in review[r.id]["wrong"] if int(i) < len(old[r.id])]
        for r in records
    }
    raw = read_raw(raw_path)
    ids = [r.id for r in records if r.id in raw]
    lines = [f"Reference images with raw detections: {len(ids)} of {len(records)}", ""]

    good: Counter[str] = Counter()
    bad: Counter[str] = Counter()
    other: Counter[str] = Counter()
    for image in ids:
        for d in raw[image]:
            if d.prompt in SUBTRACTIVE or d.instance.score < Rules().threshold:
                continue
            if _matched([d.instance], accepted[image]):
                good[d.prompt] += 1
            elif _matched([d.instance], wrong[image]):
                bad[d.prompt] += 1
            else:
                other[d.prompt] += 1
    lines += ["Per prompt, detections scoring >= 0.5:", ""]
    for prompt in sorted(good.keys() | bad.keys() | other.keys(), key=lambda p: -bad[p]):
        judged = good[prompt] + bad[prompt]
        share = 100 * bad[prompt] / judged if judged else 0.0
        lines.append(
            f"  {prompt:13} accepted {good[prompt]:5}  wrong {bad[prompt]:4} "
            f"({share:5.1f}% of judged)  unseen {other[prompt]:5}"
        )
    lines.append("")

    for name, candidate in candidates().items():
        per: dict[str, Score] = {}
        for image in ids:
            width, height = size[image]
            found = rules.apply(raw[image], candidate, (width, height))
            score = per.setdefault(scenario[image], Score())
            hit_ok = _matched(found, accepted[image])
            rest = [o for i, o in enumerate(found) if i not in hit_ok]
            inner = [o for o in wrong[image] if not _on_border(o, width, height)]
            edge = [o for o in wrong[image] if _on_border(o, width, height)]
            hit_inner = _matched(rest, inner)
            rest_after = [o for i, o in enumerate(rest) if i not in hit_inner]
            hit_edge = _matched(rest_after, edge)
            score.accepted += len(accepted[image])
            score.kept += len(hit_ok)
            score.wrong += len(inner)
            score.survived += len(hit_inner)
            score.edge += len(edge)
            score.edge_survived += len(hit_edge)
            score.unseen += len(rest_after) - len(hit_edge)
        total = Score()
        for each in per.values():
            total.add(each)
        lines.append(f"{name}")
        lines.append(f"  {'all':9} {total.row()}")
        lines += [f"  {sc:9} {each.row()}" for sc, each in sorted(per.items())]
        lines.append("")
    return "\n".join(lines)
