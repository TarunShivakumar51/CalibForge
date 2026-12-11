import cv2
import numpy as np
from scipy.optimize import least_squares


def bundle_adjustment_alg(frame_one, frame_two, K, dist_coeffs):
    _fx, _fy, _cx, _cy = (
        K[0, 0],
        K[1, 1],
        K[0, 2],
        K[1, 2],
    )

    orb = cv2.ORB_create()

    kp1, des1 = orb.detectAndCompute(frame_one, None)
    kp2, des2 = orb.detectAndCompute(frame_two, None)

    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)

    matches = bf.match(des1, des2)
    matches = sorted(matches, key=lambda x: x.distance)

    points_2d_1 = np.float32([kp1[m.queryIdx].pt for m in matches])
    points_2d_2 = np.float32([kp2[m.trainIdx].pt for m in matches])

    E, mask = cv2.findEssentialMat(
        points_2d_1,
        points_2d_2,
        cameraMatrix=K,
        method=cv2.RANSAC,
        prob=0.999,
        threshold=1.0,
    )

    _inliers, R, t, _pose_mask = cv2.recoverPose(
        E, points_2d_1, points_2d_2, cameraMatrix=K, mask=mask
    )

    I = np.identity(3)
    P1 = K @ [np.hstack(I, np.array([0, 0, 0]))]
    P2 = K @ [np.hstack((R, t))]

    points_4d = cv2.triangulatePoints(P1, P2, points_2d_1, points_2d_2)
    points_3d = (points_4d[:3] / points_4d[3]).T

    _pts1 = cv2.projectPoints(points_3d, I, np.array([0, 0, 0]), K, dist_coeffs)

    _pts2, _jacobian = cv2.projectPoints(points_3d, R, t, K, dist_coeffs)

    initial_param = np.concatenate(R.flatten(), t.flatten(), points_3d.flatten())

    _result = least_squares(
        reprojection_error,
        x0=initial_param,
        args=(points_2d_1, points_2d_2, K, dist_coeffs),
        method="lm",
        max_nfev=1000,
    )


def reprojection_error(parameters, points_2d_1, points_2d_2, K, dist_coeffs):

    # Extract camera 2 rotation, translation, and 3D points
    rvec = parameters[:3]
    tvec = parameters[3:6]
    points_3d = parameters[6:].reshape(-1, 3)

    # Camera 1 stays fixed at the origin
    projected_1, _ = cv2.projectPoints(
        points_3d, np.zeros(3), np.zeros(3), K, dist_coeffs
    )

    # Project into camera 2
    projected_2, _ = cv2.projectPoints(points_3d, rvec, tvec, K, dist_coeffs)

    # Calculate residuals
    err1 = points_2d_1 - projected_1.reshape(-1, 2)
    err2 = points_2d_2 - projected_2.reshape(-1, 2)

    return np.concatenate((err1, err2)).flatten()
