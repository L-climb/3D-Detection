"""
KITTI-style AP / mAP for SFA3D (lidar frame, 3D IoU via BEV polygon x Z overlap).
Uses the same box convention as the rest of the repo: (x, y, z, h, w, l, yaw) in velodyne
coordinates with z at the bottom of the box and h along the vertical axis.
"""

from __future__ import division

import os
import sys

import cv2
import numpy as np

src_dir = os.path.dirname(os.path.realpath(__file__))
while not src_dir.endswith("sfa"):
    src_dir = os.path.dirname(src_dir)
if src_dir not in sys.path:
    sys.path.append(src_dir)

import config.kitti_config as cnf
from data_process.kitti_bev_utils import get_corners
from data_process.kitti_data_utils import Calibration
from data_process.transformation import camera_to_lidar_box

# KITTI 3D detection IoU thresholds (class index: Pedestrian=0, Car=1, Cyclist=2)
IOU_THRESHOLDS = {0: 0.5, 1: 0.7, 2: 0.5}

CLASS_NAMES = {0: "Pedestrian", 1: "Car", 2: "Cyclist"}


def _filter_labels_boundary(labels):
    minX = cnf.boundary["minX"]
    maxX = cnf.boundary["maxX"]
    minY = cnf.boundary["minY"]
    maxY = cnf.boundary["maxY"]
    minZ = cnf.boundary["minZ"]
    maxZ = cnf.boundary["maxZ"]
    if labels is None or len(labels) == 0:
        return labels
    label_x = (labels[:, 1] >= minX) & (labels[:, 1] < maxX)
    label_y = (labels[:, 2] >= minY) & (labels[:, 2] < maxY)
    label_z = (labels[:, 3] >= minZ) & (labels[:, 3] < maxZ)
    return labels[label_x & label_y & label_z]


def load_gt_labels_lidar(img_path):
    """
    Load KITTI labels for one frame, same pipeline as KittiDataset (val/train).
    Returns (N, 8): [cls_id, x, y, z, h, w, l, yaw] in lidar, cls in {0,1,2}.
    """
    sample_id = int(os.path.basename(img_path).split(".")[0])
    # .../kitti/training/image_2/xxxxxx.png -> kitti root
    dataset_dir = os.path.dirname(os.path.dirname(os.path.dirname(img_path)))
    label_path = os.path.join(dataset_dir, "training", "label_2", "{:06d}.txt".format(sample_id))
    calib_path = os.path.join(dataset_dir, "training", "calib", "{:06d}.txt".format(sample_id))

    if not os.path.isfile(label_path) or not os.path.isfile(calib_path):
        return np.zeros((0, 8), dtype=np.float32)

    calib = Calibration(calib_path)
    labels = []
    for line in open(label_path, "r"):
        line = line.rstrip()
        line_parts = line.split(" ")
        obj_name = line_parts[0]
        cat_id = int(cnf.CLASS_NAME_TO_ID[obj_name])
        if cat_id <= -99:
            continue
        h, w, l = float(line_parts[8]), float(line_parts[9]), float(line_parts[10])
        x, y, z = float(line_parts[11]), float(line_parts[12]), float(line_parts[13])
        ry = float(line_parts[14])
        labels.append([cat_id, x, y, z, h, w, l, ry])

    if len(labels) == 0:
        return np.zeros((0, 8), dtype=np.float32)

    labels = np.array(labels, dtype=np.float32)
    labels[:, 1:] = camera_to_lidar_box(labels[:, 1:], calib.V2C, calib.R0, calib.P2)
    labels = _filter_labels_boundary(labels)
    keep = (labels[:, 0] >= 0) & (labels[:, 0] <= 2)
    return labels[keep].astype(np.float32)


def bev_z_prism_iou(box_a, box_b):
    """
    IoU for two vertical prisms with arbitrary yaw on the XY plane (KITTI road objects).
    box: (x, y, z, h, w, l, yaw) with z = bottom height, h = vertical extent.
    """
    x1, y1, z1, h1, w1, l1, yaw1 = box_a
    x2, y2, z2, h2, w2, l2, yaw2 = box_b

    c1 = get_corners(x1, y1, w1, l1, yaw1).astype(np.float32)
    c2 = get_corners(x2, y2, w2, l2, yaw2).astype(np.float32)

    ret, inter = cv2.intersectConvexConvex(c1, c2)
    if ret == 0 or inter is None or len(inter) < 3:
        inter_area = 0.0
    else:
        inter_area = float(cv2.contourArea(inter))

    area1 = max(float(w1 * l1), 1e-8)
    area2 = max(float(w2 * l2), 1e-8)
    union_bev = area1 + area2 - inter_area
    if union_bev <= 1e-8:
        return 0.0

    z1_hi, z2_hi = z1 + h1, z2 + h2
    z_ov = max(0.0, min(z1_hi, z2_hi) - max(z1, z2))
    vol1 = h1 * w1 * l1
    vol2 = h2 * w2 * l2
    vol_i = inter_area * z_ov
    vol_u = vol1 + vol2 - vol_i
    if vol_u <= 1e-8:
        return 0.0
    return vol_i / vol_u


def _average_precision(recalls, precisions):
    recalls = np.concatenate(([0.0], recalls, [1.0]))
    precisions = np.concatenate(([0.0], precisions, [0.0]))
    for i in range(precisions.size - 1, 0, -1):
        precisions[i - 1] = max(precisions[i - 1], precisions[i])
    indices = np.where(recalls[1:] != recalls[:-1])[0]
    ap = np.sum((recalls[indices + 1] - recalls[indices]) * precisions[indices + 1])
    return float(ap)


def preds_dict_to_list(detections_per_class, peak_thresh):
    """Convert post_processing() dict to list of (score, box7_lidar, cls_id)."""
    from utils.evaluation_utils import convert_det_to_real_values

    out = []
    for cls_id in range(3):
        dets = detections_per_class.get(cls_id, np.zeros((0, 8), dtype=np.float32))
        dets = np.asarray(dets, dtype=np.float32).reshape(-1, 8)
        if dets.size == 0:
            continue
        keep = dets[:, 0] > peak_thresh
        dets = dets[keep]
        if len(dets) == 0:
            continue
        single = {c: np.zeros((0, 8), dtype=np.float32) for c in range(3)}
        single[cls_id] = dets
        kitti = convert_det_to_real_values(single, num_classes=3)
        for ki in range(len(kitti)):
            if ki >= len(dets):
                break
            out.append((float(dets[ki, 0]), kitti[ki, 1:8].astype(np.float32), int(kitti[ki, 0])))
    return out


def compute_kitti_map(all_frame_preds, all_frame_gts, num_classes=3):
    """
    all_frame_preds: list of list of (score, box7, cls)
    all_frame_gts: list of (N,8) ground truth per frame
    """
    aps = {}
    for c in range(num_classes):
        npos = 0
        for gt in all_frame_gts:
            gt = np.asarray(gt, dtype=np.float32).reshape(-1, 8)
            for k in range(gt.shape[0]):
                if int(gt[k, 0]) == c:
                    npos += 1

        preds_c = []
        for frame_idx, preds in enumerate(all_frame_preds):
            for score, box7, cls_id in preds:
                if int(cls_id) == c:
                    preds_c.append((frame_idx, float(score), np.asarray(box7, dtype=np.float32)))

        preds_c.sort(key=lambda x: -x[1])

        gt_matched = {}
        for fb in range(len(all_frame_gts)):
            gt = np.asarray(all_frame_gts[fb], dtype=np.float32).reshape(-1, 8)
            gt_matched[fb] = np.zeros(gt.shape[0], dtype=bool)

        tp = np.zeros(len(preds_c))
        fp = np.zeros(len(preds_c))
        iou_thr = IOU_THRESHOLDS[c]

        for i, (fb, score, pb) in enumerate(preds_c):
            gt_frame = np.asarray(all_frame_gts[fb], dtype=np.float32).reshape(-1, 8)
            best_iou = 0.0
            best_j = -1
            for j in range(gt_frame.shape[0]):
                if int(gt_frame[j, 0]) != c:
                    continue
                if gt_matched[fb][j]:
                    continue
                iou = bev_z_prism_iou(pb, gt_frame[j, 1:8])
                if iou > best_iou:
                    best_iou = iou
                    best_j = j
            if best_iou >= iou_thr and best_j >= 0:
                tp[i] = 1.0
                gt_matched[fb][best_j] = True
            else:
                fp[i] = 1.0

        if npos == 0:
            aps[c] = 0.0
            continue

        tp_c = np.cumsum(tp)
        fp_c = np.cumsum(fp)
        recalls = tp_c / float(npos)
        precisions = tp_c / np.maximum(tp_c + fp_c, 1e-8)
        aps[c] = _average_precision(recalls, precisions)

    mean_ap = float(np.mean([aps[c] for c in range(num_classes)]))
    return aps, mean_ap
