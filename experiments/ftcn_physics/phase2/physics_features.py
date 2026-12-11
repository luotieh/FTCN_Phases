"""Extract five motion representations on a shared, unaligned face crop."""

from time import perf_counter

import cv2
import numpy as np


MODALITIES = ("residual", "flow", "gradient", "phase", "physical")


def previous_and_current(values, offset):
    current = values[offset:]
    previous = values[:-1] if offset else np.concatenate((values[:1], values[:-1]))
    return previous, current


def vector_channels(vector):
    return np.concatenate((vector, np.linalg.norm(vector, axis=-1, keepdims=True)), axis=-1)


def residual(rgb, offset, config):
    previous, current = previous_and_current(rgb.astype(np.float32), offset)
    return (current - previous) / config["residual"]["input_scale"]


def calculate_flow(gray, offset, flow_model):
    previous, current = previous_and_current(gray, offset)
    flow = np.zeros((*current.shape, 2), dtype=np.float32)
    for i in range(0 if offset else 1, len(current)):
        flow[i] = flow_model.calc(previous[i], current[i], None)
    return vector_channels(flow)


def gradient(gray, offset, config):
    values = []
    settings = config["gradient"]
    for frame in gray.astype(np.float32) / settings["gray_scale"]:
        ksize = settings["sobel_ksize"]
        dx = cv2.Sobel(frame, cv2.CV_32F, 1, 0, ksize=ksize, borderType=cv2.BORDER_REFLECT_101)
        dy = cv2.Sobel(frame, cv2.CV_32F, 0, 1, ksize=ksize, borderType=cv2.BORDER_REFLECT_101)
        values.append(vector_channels(np.stack((dx, dy), axis=-1)))
    previous, current = previous_and_current(np.stack(values), offset)
    return current - previous


def phase_kernels(config):
    kernels = []
    for wavelength in config["wavelengths"]:
        sigma = wavelength * config["sigma_to_wavelength"]
        width = 2 * int(np.ceil(config["half_width_in_sigma"] * sigma)) + 1
        for degrees in config["orientations_deg"]:
            quadrature = []
            for shift in (0, np.pi / 2):
                kernel = cv2.getGaborKernel((width, width), sigma, np.deg2rad(degrees), wavelength,
                                             config["gamma"], shift, cv2.CV_32F)
                kernel -= kernel.mean()
                quadrature.append(kernel / np.linalg.norm(kernel))
            kernels.append(quadrature)
    return kernels


def phase(gray, offset, kernels, config):
    settings, eps = config["phase"], config["eps"]
    q = np.zeros(gray[offset:].shape, np.complex64)
    weights = np.zeros(q.shape, np.float32)
    gray = gray.astype(np.float32) / 255.0
    # OpenCV filters channels independently, allowing all temporal samples per call.
    time_channels = np.ascontiguousarray(gray.transpose(1, 2, 0))
    for real_kernel, imag_kernel in kernels:
        real = cv2.filter2D(time_channels, cv2.CV_32F, real_kernel, borderType=cv2.BORDER_REFLECT_101)
        imag = cv2.filter2D(time_channels, cv2.CV_32F, imag_kernel, borderType=cv2.BORDER_REFLECT_101)
        response = (real + 1j * imag).reshape(time_channels.shape).transpose(2, 0, 1)
        previous, current = previous_and_current(response, offset)
        weight = np.minimum(np.abs(current), np.abs(previous))
        delta = current * np.conj(previous)
        magnitude = np.abs(delta)
        unit = np.divide(delta, magnitude, out=np.zeros_like(delta), where=magnitude > eps**2)
        q += weight * unit
        weights += weight
    amplitude = np.abs(q)
    confidence = amplitude / (weights + eps)
    valid = (weights >= settings["min_weight_sum"]) & (confidence >= settings["min_confidence"])
    output = np.stack((q.real / (amplitude + eps), q.imag / (amplitude + eps), confidence), axis=-1)
    if not offset:
        valid[0] = False
    output[~valid] = 0
    return output, valid


def physical(flow, landmarks, face_scores, offset, config):
    cfg = config["physical"]
    indices = cfg["stable_point_indices"]
    previous, current = previous_and_current(landmarks[:, indices], offset)
    prev_score, cur_score = previous_and_current(face_scores, offset)
    rows, cols = np.indices(flow.shape[1:3], dtype=np.float32)
    grid = np.stack((cols, rows), axis=-1)
    rigid = np.zeros(flow.shape[:-1] + (2,), dtype=np.float32)
    field = np.zeros_like(flow)
    quality = []
    for i, (src, dst) in enumerate(zip(previous, current)):
        score = float(min(prev_score[i], cur_score[i]))
        record = dict(valid=False, face_score=score, inlier_fraction=None, reprojection_rmse_px=None,
                      confidence=0.0, reason="missing_or_low_score_landmarks")
        quality.append(record)
        if i == 0 and not offset:
            record["reason"] = "first_video_frame"
            continue
        if score < cfg["min_face_score"] or not np.isfinite(src).all() or not np.isfinite(dst).all():
            continue
        transform, inliers = cv2.estimateAffinePartial2D(
            np.ascontiguousarray(src), np.ascontiguousarray(dst),
            method=cv2.RANSAC, ransacReprojThreshold=cfg["max_reprojection_error_px"],
            maxIters=cfg["ransac_max_iters"], confidence=cfg["ransac_confidence"], refineIters=cfg["refine_iters"])
        record["reason"] = "transform_rejected"
        if transform is None or not np.isfinite(transform).all():
            continue
        fraction = float(inliers.mean())
        matrix, translation = transform[:, :2], transform[:, 2]
        errors = src @ matrix.T + translation - dst
        rmse = float(np.sqrt(np.mean(np.sum(errors ** 2, axis=1))))
        record.update(inlier_fraction=fraction, reprojection_rmse_px=rmse)
        low, high = cfg["allowed_scale_range"]
        scale = np.linalg.norm(matrix[:, 0])
        if fraction < cfg["min_inlier_fraction"] or rmse > cfg["max_reprojection_error_px"] or not low <= scale <= high:
            continue
        rigid[i] = grid @ (matrix - np.eye(2)).T + translation
        field[i] = vector_channels(flow[i, ..., :2] - rigid[i])
        record.update(valid=True, confidence=score * fraction * np.exp(-rmse / cfg["max_reprojection_error_px"]),
                      reason=None)
    return field, vector_channels(rigid), quality


def create_flow(config):
    if not hasattr(cv2, "optflow") or not hasattr(cv2.optflow, "DualTVL1OpticalFlow_create"):
        raise RuntimeError("TV-L1 requires OpenCV contrib with optflow")
    options = config["flow"]
    return cv2.optflow.DualTVL1OpticalFlow_create(
        options["tau"], options["lambda"], options["theta"], options["scales"], options["warpings"],
        options["epsilon"], options["inner_iterations"], options["outer_iterations"], options["scale_step"],
        options["gamma"], options["median_filtering"], options["use_initial_flow"])


def extract(rgb, landmarks, face_scores, offset, config, flow_model, kernels):
    timings = {}

    def timed(name, function, *args):
        start = perf_counter()
        value = function(*args)
        timings[name] = perf_counter() - start
        return value

    gray = timed("gray", lambda: np.stack([cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY) for frame in rgb]))
    fields = {"residual": timed("residual", residual, rgb, offset, config),
              "flow": timed("flow", calculate_flow, gray, offset, flow_model),
              "gradient": timed("gradient", gradient, gray, offset, config)}
    fields["phase"], phase_mask = timed("phase", phase, gray, offset, kernels, config)
    fields["physical"], rigid, quality = timed("physical", physical, fields["flow"], landmarks, face_scores,
                                               offset, config)
    preceding_frame = np.arange(len(gray) - offset) + offset > 0
    masks = {"residual": preceding_frame, "flow": preceding_frame, "gradient": preceding_frame,
             "phase": phase_mask, "physical": np.asarray([entry["valid"] for entry in quality])}
    return fields, masks, rigid, quality, timings
