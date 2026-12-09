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

    u1 = fx * (points_3d[:, 0] / points_3d[:, 2])
    v1 = fy * (points_3d[:, 0] / points_3d[:, 2])

    u2 = fx * ((points_3d[:, 0] - t[0, 0]) / points_3d[:, 2])
    v2 = fy * ((points_3d[:, 0] - t[0, 1]) / points_3d[:, 2])

    proj_point1 = np.array([u1, v1])
    proj_point2 = np.array([u2, v2])

    err1 = keypoint_one - proj_point1
    err2 = keypoint_two - proj_point2
    _E = err1[0] ** 2 + err1[1] ** 2 + err2[0] ** 2 + err2[1] ** 2
