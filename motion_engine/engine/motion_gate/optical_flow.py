import cv2
import numpy as np


def compute_dense_optical_flow(prev_gray, curr_gray):
    """
    Computes dense optical flow using Farneback method.
    Returns flow vectors of shape (H, W, 2).
    """
    flow = cv2.calcOpticalFlowFarneback(
        prev_gray,
        curr_gray,
        None,
        pyr_scale=0.5,
        levels=3,
        winsize=15,
        iterations=3,
        poly_n=5,
        poly_sigma=1.2,
        flags=0
    )
    return flow


def flow_magnitude(flow):
    """
    Converts flow vectors to magnitude.
    """
    mag, _ = cv2.cartToPolar(flow[..., 0], flow[..., 1])
    return mag
