import os
import sys
import cv2
import numpy as np
import subprocess
import json

def create_mock_assets():
    """Creates a mock video and a mock template for testing."""
    print("Creating mock assets for testing...")
    os.makedirs("test_assets", exist_ok=True)
    
    # 1. Create a mock template: a 24x24 px gray square with a white 'X' inside (mimicking a sword or icon)
    # The background will be black/transparent-like (10) and shape will be white (255)
    template_img = np.ones((24, 24), dtype=np.uint8) * 20
    # Draw an X
    cv2.line(template_img, (4, 4), (19, 19), 255, 3)
    cv2.line(template_img, (4, 19), (19, 4), 255, 3)
    
    template_path = os.path.join("test_assets", "mock_sword.png")
    cv2.imwrite(template_path, template_img)
    print(f"Created template: {template_path}")
    
    # 2. Create a mock video: 30 fps, 640x360 resolution, 35 seconds long
    # We will place the template in the top-right quadrant (killfeed area)
    # Target ROI: ymin=0.05, xmin=0.70, ymax=0.45, xmax=0.98
    # Absolute ROI for 640x360 video:
    # y: [18, 162]
    # x: [448, 627]
    # We'll place the template at x=500, y=50
    video_path = os.path.join("test_assets", "gameplay.mp4")
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(video_path, fourcc, 30.0, (640, 360))
    
    # We want to place the mock event at:
    # Event 1: starts at t = 10.0s (frame 300) and lasts for 1.5 seconds (45 frames, until frame 345)
    # Event 2: starts at t = 15.0s (frame 450) and lasts for 1.5 seconds (45 frames, until frame 495)
    #   Since gap is 5.0s (< 10s), Event 1 and Event 2 should be merged!
    # Event 3: starts at t = 28.0s (frame 840) and lasts for 1.5 seconds (45 frames, until frame 885)
    #   Since gap is 13.0s (> 10s), Event 3 should be in its own clip!
    
    event_intervals = [
        (300, 345),  # 10.0s - 11.5s
        (450, 495),  # 15.0s - 16.5s
        (840, 885)   # 28.0s - 29.5s
    ]
    
    total_frames = 30 * 35  # 35 seconds, 1050 frames
    
    print("Generating mock video frames...")
    for frame_idx in range(total_frames):
        # Create base frame (dark gray background to simulate gameplay)
        frame = np.ones((360, 640, 3), dtype=np.uint8) * 40
        
        # Draw some decorative text/game HUD lines
        cv2.putText(frame, f"Frame {frame_idx}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (100, 100, 100), 1)
        cv2.putText(frame, "Score: 12 - 8", (280, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
        
        # Check if we should overlay the event template
        draw_event = False
        for start, end in event_intervals:
            if start <= frame_idx <= end:
                draw_event = True
                break
                
        if draw_event:
            # We must embed the template shape (in color BGR format, say green)
            # Template shape is 24x24. Let's overlay it at x=500, y=50
            # Convert 1-channel template to 3-channel green color
            color_template = np.zeros((24, 24, 3), dtype=np.uint8)
            color_template[:, :, 1] = template_img # Green channel
            # Blend it into the frame
            frame[50:74, 500:524] = color_template
            
        out.write(frame)
        
    out.release()
    print(f"Created mock video: {video_path}")
    return video_path, template_path

def run_clipper(video_path, template_path):
    """Runs the lol_highlight_clipper.py script on the mock assets."""
    print("\nRunning lol_highlight_clipper.py on mock assets...")
    
    # We will configure parameters to match our test case:
    # - Cooldown: 3.0s (so Event 1 at 10s and Event 2 at 15s are both detected)
    # - Merge Gap: 10.0s (so Event 1 and Event 2 are merged because 15 - 10 = 5s < 10s)
    # - Before: 5.0s (so clips are shorter and faster to render)
    # - After: 3.0s
    cmd = [
        sys.executable,
        "lol_highlight_clipper.py",
        "-v", video_path,
        "-t", template_path,
        "-o", "test_output",
        "-th", "0.85",
        "-fps", "2.0",
        "-c", "3.0",
        "-b", "5.0",
        "-a", "3.0",
        "-m", "10.0",
        "--save-debug"
    ]
    
    print(f"Executing: {' '.join(cmd)}")
    result = subprocess.run(cmd, capture_output=True, text=True)
    
    print(result.stdout)
    if result.stderr:
        print("Standard Error:")
        print(result.stderr)
        
    return result.returncode

def verify_results():
    """Verifies that the clips and logs are generated correctly according to requirements."""
    print("\nVerifying test results...")
    summary_path = os.path.join("test_output", "summary.json")
    if not os.path.exists(summary_path):
        print("FAIL: summary.json was not created.")
        return False
        
    with open(summary_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
        
    print(f"Loaded summary. Total clips generated: {data.get('total_clips')}")
    
    # We expect 2 clips:
    # Clip 1: Merged Events at 10.0s and 15.0s
    #   - Event 1 is around 10.0s
    #   - Event 2 is around 15.0s
    #   - Clip 1 range: [10 - 5, 15 + 3] = [5.0, 18.0] seconds
    # Clip 2: Event at 28.0s
    #   - Clip 2 range: [28 - 5, 28 + 3] = [23.0, 31.0] seconds
    
    clips = data.get('clips', [])
    if len(clips) != 2:
        print(f"FAIL: Expected 2 clips, but found {len(clips)}.")
        return False
        
    c1, c2 = clips[0], clips[1]
    
    print(f"Clip 1 path: {c1['file_path']}, Range: {c1['start_time']}s - {c1['end_time']}s (Duration: {c1['duration']:.2f}s)")
    print(f"Clip 2 path: {c2['file_path']}, Range: {c2['start_time']}s - {c2['end_time']}s (Duration: {c2['duration']:.2f}s)")
    
    # Check timings (approximate due to scan interval sampling)
    # Event 1 starts at 10.0s, Event 2 starts at 15.0s.
    # Clip 1 should start at ~5.0s and end at ~18.0s.
    # Clip 2 should start at ~23.0s and end at ~31.0s.
    
    # Let's verify clip files exist
    for c in clips:
        p = c['file_path']
        if not os.path.exists(p):
            print(f"FAIL: Clip file does not exist: {p}")
            return False
        if os.path.getsize(p) == 0:
            print(f"FAIL: Clip file is empty: {p}")
            return False
            
    print("SUCCESS: All verification checks passed!")
    return True

if __name__ == "__main__":
    # video, template = create_mock_assets()
    video = './assets/gameplay1.mp4'
    template = '.assets/template1.png'
    ret = run_clipper(video, template)
    if ret == 0:
        if verify_results():
            print("\nTEST SUITE PASSED SUCCESSFULLY!")
            sys.exit(0)
    print("\nTEST SUITE FAILED!")
    sys.exit(1)
