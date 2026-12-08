import cv2
import numpy as np


def bundle_adjustment(frame_one, frame_two, K):
    fx, fy, _cx, _cy = (
        K[0, 0],
        K[1, 1],
        K[0, 2],
        K[1, 2],
    )

    orb = cv2.ORB_create()

    keypoint_one = orb.detectAndCompute(frame_one, None)
    keypoint_two = orb.detectAndCompute(frame_two, None)

    E, mask = cv2.findEssentialMat(
        keypoint_one,
        keypoint_two,
        cameraMatrix=K,
        method=cv2.RANSAC,
        prob=0.999,
        threshold=1.0,
    )

    _inliers, R, t, _pose_mask = cv2.recoverPose(
        E, keypoint_one, keypoint_two, cameraMatrix=K, mask=mask
    )

    I = np.identity(3)
    P1 = K @ [np.hstack(I, np.array([0, 0, 0]))]
    P2 = K @ [np.hstack((R, t))]

    points_4d = cv2.triangulatePoints(P1, P2, keypoint_one, keypoint_two)
    points_3d = (points_4d[:3] / points_4d[3]).T

    _u1 = fx * (points_3d[:, 0] / points_3d[:, 2])
    _v1 = fy * (points_3d[:, 0] / points_3d[:, 2])

    _u2 = fx * ((points_3d[:, 0] - t[0, 0]) / points_3d[:, 2])
    _v2 = fy * ((points_3d[:, 0]) - t[0, 1] / points_3d[:, 2])
