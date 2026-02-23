"""
Example usage of OC_SORT Jittor version

This example demonstrates how to use the OC-SORT tracker with
dummy detections. Replace with real detector output in practice.
"""

import numpy as np
import cv2
from trackers.ocsort_tracker import OCSort


def example_basic_tracking():
    """
    Basic tracking example with synthetic detections
    """
    print("=== OC-SORT Jittor Version - Basic Tracking Example ===\n")
    
    # Initialize tracker
    tracker = OCSort(
        det_thresh=0.5,
        max_age=30,
        min_hits=3,
        iou_threshold=0.3,
        delta_t=3,
        asso_func="iou",
        inertia=0.2,
        use_byte=False
    )
    
    # Simulate video processing
    img_h, img_w = 720, 1280
    img_info = (img_h, img_w)
    img_size = (640, 640)  # Model input size
    
    # Simulate 10 frames
    num_frames = 10
    num_objects_per_frame = 3
    
    for frame_id in range(num_frames):
        print(f"Processing frame {frame_id + 1}/{num_frames}")
        
        # Generate random detections (in practice, these come from a detector)
        num_dets = np.random.randint(1, num_objects_per_frame + 1)
        x1 = np.random.randint(0, img_w - 100, num_dets)
        y1 = np.random.randint(0, img_h - 100, num_dets)
        x2 = x1 + np.random.randint(50, 200, num_dets)
        y2 = y1 + np.random.randint(50, 200, num_dets)
        scores = np.random.uniform(0.6, 1.0, num_dets)
        
        detections = np.column_stack([x1, y1, x2, y2, scores])
        
        # Update tracker
        online_targets = tracker.update(detections, img_info, img_size)
        
        # Display results
        if len(online_targets) > 0:
            print(f"  Detected {len(online_targets)} objects:")
            for target in online_targets:
                x1, y1, x2, y2, track_id = target
                print(f"    Track ID {int(track_id)}: bbox=({x1:.0f}, {y1:.0f}, {x2:.0f}, {y2:.0f})")
        else:
            print(f"  No objects detected")
        print()
    
    print("=== Tracking Complete ===")


def example_with_motion():
    """
    Example with moving objects to demonstrate velocity tracking
    """
    print("=== OC-SORT Jittor Version - Motion Tracking Example ===\n")
    
    tracker = OCSort(
        det_thresh=0.5,
        max_age=30,
        min_hits=2,
        iou_threshold=0.3,
        delta_t=3,
        asso_func="iou",
        inertia=0.2
    )
    
    img_h, img_w = 720, 1280
    img_info = (img_h, img_w)
    img_size = (640, 640)
    
    # Simulate 20 frames with moving objects
    num_frames = 20
    
    # Initialize object positions
    objects = [
        {'x': 100, 'y': 100, 'vx': 5, 'vy': 2},
        {'x': 500, 'y': 400, 'vx': -3, 'vy': 1},
    ]
    
    for frame_id in range(num_frames):
        print(f"Frame {frame_id + 1}/{num_frames}:")
        
        # Update object positions
        detections_list = []
        for obj in objects:
            obj['x'] += obj['vx']
            obj['y'] += obj['vy']
            
            # Clamp positions to image bounds
            if obj['x'] < 0 or obj['x'] > img_w - 100 or \
               obj['y'] < 0 or obj['y'] > img_h - 100:
                continue
            
            # Create detection (with some noise)
            x1 = obj['x'] + np.random.normal(0, 2)
            y1 = obj['y'] + np.random.normal(0, 2)
            size = 80
            x2 = x1 + size
            y2 = y1 + size
            score = 0.95
            
            detections_list.append([x1, y1, x2, y2, score])
        
        if len(detections_list) > 0:
            detections = np.array(detections_list)
            online_targets = tracker.update(detections, img_info, img_size)
            
            print(f"  Tracked {len(online_targets)} objects:")
            for target in online_targets:
                print(f"    ID {int(target[4])}: ({target[0]:.0f}, {target[1]:.0f})")
        else:
            print(f"  No detections in this frame")
        print()
    
    print("=== Motion Tracking Complete ===")


def example_different_association_methods():
    """
    Compare different association methods
    """
    print("=== OC-SORT Jittor Version - Association Methods Comparison ===\n")
    
    association_methods = ["iou", "giou", "ciou", "diou", "ct_dist"]
    
    img_h, img_w = 720, 1280
    img_info = (img_h, img_w)
    img_size = (640, 640)
    
    # Generate some test detections
    test_detections = np.array([
        [100, 100, 200, 200, 0.9],
        [500, 300, 600, 400, 0.85],
        [300, 150, 400, 250, 0.8],
    ])
    
    for method in association_methods:
        print(f"Testing with association method: {method}")
        
        tracker = OCSort(
            det_thresh=0.5,
            asso_func=method
        )
        
        # Process one frame
        results = tracker.update(test_detections, img_info, img_size)
        print(f"  Created {len(results)} tracks\n")
    
    print("=== Comparison Complete ===")


def example_with_occlusions():
    """
    Example demonstrating occlusion handling
    """
    print("=== OC-SORT Jittor Version - Occlusion Handling Example ===\n")
    
    tracker = OCSort(
        det_thresh=0.5,
        max_age=30,        # Keep tracks alive longer for occlusions
        min_hits=3,
        iou_threshold=0.3,
        delta_t=3,
        asso_func="iou"
    )
    
    img_h, img_w = 720, 1280
    img_info = (img_h, img_w)
    img_size = (640, 640)
    
    # Simulate 30 frames with occlusion
    for frame_id in range(30):
        print(f"Frame {frame_id + 1}/30:")
        
        if frame_id < 10:
            # Object 1: visible
            detections = np.array([[100, 100, 200, 200, 0.9]])
        elif frame_id < 20:
            # Object 1: occluded (no detection)
            detections = np.array([])  # Empty detections
        else:
            # Object 1: visible again
            detections = np.array([[120, 120, 220, 220, 0.9]])
        
        if len(detections) > 0:
            results = tracker.update(detections, img_info, img_size)
            print(f"  Tracked {len(results)} objects")
        else:
            results = tracker.update(np.empty((0, 5)), img_info, img_size)
            print(f"  No detections (occlusion period)")
        print()
    
    print("=== Occlusion Handling Complete ===")


if __name__ == "__main__":
    # Run examples
    print("\n" + "="*70)
    example_basic_tracking()
    
    print("\n" + "="*70)
    example_with_motion()
    
    print("\n" + "="*70)
    example_different_association_methods()
    
    print("\n" + "="*70)
    example_with_occlusions()
    
    print("\n" + "="*70)
    print("All examples completed successfully!")
    print("="*70 + "\n")
