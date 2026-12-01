import cv2


def detect_corners(frame):

    if frame is None:
        return None

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_6X6_250)

    board = cv2.aruco.CharucoBoard(
        size=(6, 8), squareLength=0.03, markerLength=0.022, dictionary=aruco_dict
    )

    detector = cv2.aruco.CharucoDetector(board)

    charuco_corners, charuco_ids = detector.detectMarkers(gray)

    if charuco_ids is not None:
        pixel_charuco_corners = charuco_corners.reshape(-1, 2)

        return pixel_charuco_corners, charuco_ids.flatten()
