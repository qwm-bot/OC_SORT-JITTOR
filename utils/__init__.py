"""Utilities module - Jittor version"""

import numpy as np
import cv2


def draw_bboxes(image, bboxes, track_ids=None, colors=None):
    """
    Draw bounding boxes on image
    
    Args:
        image: numpy array (H, W, 3)
        bboxes: array of shape (N, 4) with format [x1, y1, x2, y2]
        track_ids: array of shape (N,) with track IDs
        colors: list of colors for each track or None for default
    
    Returns:
        image with drawn bboxes
    """
    image = image.copy()
    
    if len(bboxes) == 0:
        return image
    
    if colors is None:
        colors = [(0, 255, 0)] * len(bboxes)
    
    for i, bbox in enumerate(bboxes):
        x1, y1, x2, y2 = [int(v) for v in bbox[:4]]
        color = colors[i % len(colors)]
        
        # Draw rectangle
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
        
        # Draw track ID if provided
        if track_ids is not None:
            track_id = int(track_ids[i])
            cv2.putText(image, f"ID: {track_id}", (x1, y1 - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    
    return image


def load_video(video_path):
    """
    Load video and yield frames
    
    Args:
        video_path: path to video file
    
    Yields:
        (frame, frame_id, fps, frame_shape)
    """
    cap = cv2.VideoCapture(video_path)
    
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    
    frame_id = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        yield frame, frame_id, fps, (frame_h, frame_w)
        frame_id += 1
    
    cap.release()


def save_video(output_path, frames, fps=30):
    """
    Save frames to video file
    
    Args:
        output_path: path to save video
        frames: list of numpy arrays (BGR frames)
        fps: frames per second
    """
    h, w = frames[0].shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (w, h))
    
    for frame in frames:
        out.write(frame)
    
    out.release()


def scale_coords(coords, scale_factor):
    """Scale bounding box coordinates"""
    return coords * scale_factor


def clip_coords(coords, shape):
    """Clip coordinates to image bounds"""
    coords[:, 0] = np.clip(coords[:, 0], 0, shape[1])  # x1
    coords[:, 1] = np.clip(coords[:, 1], 0, shape[0])  # y1
    coords[:, 2] = np.clip(coords[:, 2], 0, shape[1])  # x2
    coords[:, 3] = np.clip(coords[:, 3], 0, shape[0])  # y2
    return coords


__all__ = [
    'draw_bboxes',
    'load_video',
    'save_video',
    'scale_coords',
    'clip_coords'
]
