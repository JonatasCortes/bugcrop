"""Pilot: how small a model is good enough, measured before paying for full training.

Public images from every scenario are labeled by SAM 3 (the teacher). A reviewed subset
becomes the reference set; the rest trains RF-DETR-Seg Nano for a few epochs. Variants of
the Nano (plain, tiled, tiled with crop refinement) and SAM 3 at reduced resolution are
then scored against the reference, scenario by scenario.
"""
