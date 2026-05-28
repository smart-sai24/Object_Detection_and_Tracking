import cv2


def generate_color(track_id):
    red = (37 * track_id) % 255
    green = (17 * track_id + 90) % 255
    blue = (29 * track_id + 170) % 255
    return int(blue), int(green), int(red)


def draw_tracks(frame, tracks):
    for track in tracks:
        x1, y1, x2, y2 = track.box
        color = generate_color(track.track_id)
        label = f"ID {track.track_id} | {track.label} {track.confidence:.2f}"

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.rectangle(frame, (x1, max(0, y1 - 28)), (min(frame.shape[1], x1 + 240), y1), color, -1)
        cv2.putText(
            frame,
            label,
            (x1 + 6, max(18, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

        for point_index in range(1, len(track.history)):
            cv2.line(
                frame,
                track.history[point_index - 1],
                track.history[point_index],
                color,
                2,
                cv2.LINE_AA,
            )


def draw_dashboard(frame, fps, track_count, crossing_count, line_y):
    height, width = frame.shape[:2]
    panel_width = 330
    cv2.rectangle(frame, (0, 0), (panel_width, 96), (20, 24, 31), -1)
    cv2.putText(
        frame,
        "Object Detection + Tracking",
        (14, 26),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        f"FPS: {fps:.1f}   Active IDs: {track_count}",
        (14, 56),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (0, 255, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        f"Line crossings: {crossing_count}",
        (14, 84),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (80, 220, 120),
        2,
        cv2.LINE_AA,
    )

    cv2.line(frame, (0, line_y), (width, line_y), (80, 220, 120), 2, cv2.LINE_AA)
    cv2.putText(
        frame,
        "counting line",
        (width - 170, max(22, line_y - 8)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (80, 220, 120),
        2,
        cv2.LINE_AA,
    )
