import cv2


def detect_corners(frame):

    if frame == None:
        return None

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_6X6_250)

    board = cv2.aruco.CharucoBoard(
        size=(6, 8), squareLength=0.03, markerLength=0.022, dictionary=aruco_dict
    )

    detector = cv2.aruco.CharucoDetector(board)

    corners, ids, rejected = detector.detectMarkers(gray)

    return corners, ids, rejected
