import cv2


def bundle_adjustment(frame_one, frame_two, K):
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

    _inliers, _R, _t, _pose_mask = cv2.recoverPose(
        E, keypoint_one, keypoint_two, cameraMatrix=K, mask=mask
    )
