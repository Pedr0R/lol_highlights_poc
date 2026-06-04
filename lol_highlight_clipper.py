import os
import sys
import argparse
import json
import time
import cv2
import numpy as np
from datetime import timedelta

# Try importing moviepy
try:
    from moviepy import VideoFileClip
except ImportError:
    print("Error: moviepy is not installed. Please install it using: pip install moviepy")
    sys.exit(1)

# Try importing tqdm for progress bars
try:
    from tqdm import tqdm
except ImportError:
    # Fallback to a simple progress bar if tqdm is not installed
    def tqdm(iterable, *args, **kwargs):
        return iterable

# Try importing colorama for colored CLI output
try:
    from colorama import init, Fore, Style
    init(autoreset=True)
except ImportError:
    class MockColor:
        def __getattr__(self, name):
            return ""
    Fore = MockColor()
    Style = MockColor()

def format_time(seconds):
    """Formats seconds into MM:SS.mmm format."""
    td = timedelta(seconds=seconds)
    total_seconds = int(td.total_seconds())
    minutes = total_seconds // 60
    secs = total_seconds % 60
    millis = int(round((seconds % 1) * 1000))
    return f"{minutes:02d}:{secs:02d}.{millis:03d}"

def validate_roi(roi):
    """Validates the normalized ROI coordinates."""
    ymin, xmin, ymax, xmax = roi
    if not (0.0 <= ymin < ymax <= 1.0) or not (0.0 <= xmin < xmax <= 1.0):
        raise ValueError(
            "ROI coordinates must be normalized (between 0.0 and 1.0) "
            "and satisfy ymin < ymax and xmin < xmax."
        )
    return ymin, xmin, ymax, xmax

def load_templates(template_paths):
    """Loads templates in grayscale and maps them by their filename/id."""
    templates = {}
    for path in template_paths:
        if not os.path.exists(path):
            print(f"{Fore.RED}Error: Template file not found: {path}")
            continue
        
        # Read as grayscale
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            print(f"{Fore.RED}Error: Failed to load image {path} (possibly corrupted or unsupported format).")
            continue
        
        name = os.path.splitext(os.path.basename(path))[0]
        templates[name] = {
            'image': img,
            'path': path,
            'shape': img.shape # (height, width)
        }
        print(f"{Fore.GREEN}Loaded template: {Fore.CYAN}{name} {Fore.WHITE}({img.shape[1]}x{img.shape[0]} px)")
    
    if not templates:
        print(f"{Fore.RED}Error: No valid templates loaded. Exiting.")
        sys.exit(1)
        
    return templates

def scan_video(video_path, templates, roi_norm, scan_fps, threshold, cooldown, ref_res, save_debug, output_dir, verbose):
    """
    Scans the video at a reduced frame rate, searching for template images in the specified ROI.
    Returns a list of dictionaries with detection info.
    """
    ymin, xmin, ymax, xmax = roi_norm
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"{Fore.RED}Error: Could not open video file: {video_path}")
        sys.exit(1)
        
    # Get video properties
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    video_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    video_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    if fps <= 0 or total_frames <= 0:
        # Fallback values in case of metadata issues
        fps = 30.0
        total_frames = 1000
        
    duration = total_frames / fps
    print(f"\n{Fore.YELLOW}=== Video Information ===")
    print(f"Path: {video_path}")
    print(f"Resolution: {video_width}x{video_height}")
    print(f"FPS: {fps:.2f} | Total Frames: {total_frames}")
    print(f"Duration: {format_time(duration)} ({duration:.2f}s)")
    
    # Calculate step size
    frame_step = max(1, int(round(fps / scan_fps)))
    actual_scan_fps = fps / frame_step
    print(f"Scanning at {actual_scan_fps:.2f} frames/sec (every {frame_step} frames)")
    
    # Map normalized ROI to absolute pixels
    roi_ymin = int(ymin * video_height)
    roi_ymax = int(ymax * video_height)
    roi_xmin = int(xmin * video_width)
    roi_xmax = int(xmax * video_width)
    roi_h = roi_ymax - roi_ymin
    roi_w = roi_xmax - roi_xmin
    
    print(f"ROI Coordinates (px): X: [{roi_xmin} to {roi_xmax}], Y: [{roi_ymin} to {roi_ymax}] (Size: {roi_w}x{roi_h} px)")
    
    # Create debug directory if requested
    if save_debug:
        debug_dir = os.path.join(output_dir, "debug_matches")
        os.makedirs(debug_dir, exist_ok=True)
        print(f"Debug mode active. Match frames will be saved to: {debug_dir}")
    
    # Pre-process templates (auto-scaling if reference resolution is provided)
    scaled_templates = {}
    for name, t_data in templates.items():
        t_img = t_data['image']
        th, tw = t_img.shape
        
        # Scale if reference resolution is specified and different from current video width
        if ref_res and ref_res[0] != video_width:
            scale = video_width / ref_res[0]
            new_w = max(1, int(tw * scale))
            new_h = max(1, int(th * scale))
            t_img_scaled = cv2.resize(t_img, (new_w, new_h), interpolation=cv2.INTER_AREA)
            print(f"Rescaled template '{name}' by {scale:.3f}x -> {new_w}x{new_h} px (to match video resolution)")
        else:
            t_img_scaled = t_img
            
        # Verify that scaled template fits inside the ROI
        sth, stw = t_img_scaled.shape
        if sth > roi_h or stw > roi_w:
            print(f"{Fore.YELLOW}Warning: Template '{name}' ({stw}x{sth} px) is larger than ROI ({roi_w}x{roi_h} px).")
            print(f"{Fore.YELLOW}It will be automatically downscaled to fit the ROI height.")
            aspect_ratio = stw / sth
            new_h = int(roi_h * 0.9)
            new_w = int(new_h * aspect_ratio)
            t_img_scaled = cv2.resize(t_img_scaled, (new_w, new_h), interpolation=cv2.INTER_AREA)
            print(f"Resized template '{name}' to {new_w}x{new_h} px")
            
        scaled_templates[name] = t_img_scaled

    # Tracking variables
    detections = []
    last_match_time = {name: -999.0 for name in templates.keys()} # template -> timestamp
    
    frame_idx = 0
    scanned_count = 0
    
    print(f"\n{Fore.YELLOW}=== Starting Video Scan ===")
    
    # Initialize tqdm progress bar
    pbar = tqdm(total=total_frames, desc="Processing video", unit="frames")
    
    while frame_idx < total_frames:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = cap.read()
        if not ret:
            break
            
        scanned_count += 1
        timestamp = frame_idx / fps
        
        # Crop ROI
        roi_frame = frame[roi_ymin:roi_ymax, roi_xmin:roi_xmax]
        # Convert ROI to grayscale
        roi_gray = cv2.cvtColor(roi_frame, cv2.COLOR_BGR2GRAY)
        
        # Scan templates
        for name, t_img in scaled_templates.items():
            # Check if this template is in cooldown
            if timestamp - last_match_time[name] < cooldown:
                continue
                
            # Perform template matching
            res = cv2.matchTemplate(roi_gray, t_img, cv2.TM_CCOEFF_NORMED)
            min_val, max_val, min_loc, max_loc = cv2.minMaxLoc(res)
            
            if verbose:
                # To avoid spamming, print only under verbose or if match is relatively high (> 0.5)
                if max_val >= 0.5:
                    print(f"[{format_time(timestamp)}] Temp '{name}': score={max_val:.3f}")
            
            # Check if threshold is met
            if max_val >= threshold:
                last_match_time[name] = timestamp
                detections.append({
                    'timestamp': timestamp,
                    'template': name,
                    'score': float(max_val),
                    'frame': frame_idx
                })
                
                # Format time string for terminal print
                time_str = format_time(timestamp)
                tqdm.write(
                    f"{Fore.GREEN}[FOUND] {Fore.WHITE}{time_str} - "
                    f"Template '{Fore.CYAN}{name}{Fore.WHITE}' matched with score {Fore.GREEN}{max_val:.3f}"
                )
                
                # Save debug image
                if save_debug:
                    debug_frame = frame.copy()
                    # Calculate position in full frame coordinates
                    x_pos = roi_xmin + max_loc[0]
                    y_pos = roi_ymin + max_loc[1]
                    th, tw = t_img.shape
                    
                    # Draw rectangle and text
                    cv2.rectangle(debug_frame, (x_pos, y_pos), (x_pos + tw, y_pos + th), (0, 255, 0), 2)
                    cv2.rectangle(debug_frame, (roi_xmin, roi_ymin), (roi_xmax, roi_ymax), (0, 0, 255), 1) # ROI border
                    cv2.putText(
                        debug_frame, 
                        f"{name} ({max_val:.2f})", 
                        (x_pos, y_pos - 10), 
                        cv2.FONT_HERSHEY_SIMPLEX, 
                        0.5, 
                        (0, 255, 0), 
                        1
                    )
                    
                    # Save to disk
                    debug_filename = f"match_{name}_{int(timestamp)}s.png"
                    debug_filepath = os.path.join(debug_dir, debug_filename)
                    cv2.imwrite(debug_filepath, debug_frame)
                    
        # Update progress bar
        pbar.update(frame_step)
        frame_idx += frame_step
        
    pbar.close()
    cap.release()
    
    print(f"\n{Fore.YELLOW}=== Scan Completed ===")
    print(f"Total frames scanned: {scanned_count} / {total_frames}")
    print(f"Total events detected: {len(detections)}")
    
    return detections

def group_events(detections, merge_gap):
    """
    Groups events that are close to each other.
    If events occur within `merge_gap` seconds of the previous event, they are merged.
    """
    if not detections:
        return []
        
    # Sort detections by timestamp
    sorted_detections = sorted(detections, key=lambda x: x['timestamp'])
    
    groups = []
    current_group = [sorted_detections[0]]
    
    for det in sorted_detections[1:]:
        last_det = current_group[-1]
        gap = det['timestamp'] - last_det['timestamp']
        
        if gap < merge_gap:
            current_group.append(det)
        else:
            groups.append(current_group)
            current_group = [det]
            
    groups.append(current_group)
    return groups

def create_clips(video_path, groups, before, after, output_dir):
    """
    Uses MoviePy to slice the video based on grouped event timestamps.
    Each group will result in a single clip covering:
    [min_timestamp - before, max_timestamp + after]
    """
    if not groups:
        print(f"{Fore.YELLOW}No clips to generate.")
        return
        
    print(f"\n{Fore.YELLOW}=== Slicing Video and Generating Clips ===")
    os.makedirs(output_dir, exist_ok=True)
    
    # Load video with moviepy once to get the duration safely
    try:
        temp_video = VideoFileClip(video_path)
        video_duration = temp_video.duration
        temp_video.close()
    except Exception as e:
        print(f"{Fore.RED}Error loading video with MoviePy: {e}")
        return
        
    generated_clips = []
    
    for idx, group in enumerate(groups, start=1):
        # Find time boundaries of the group
        timestamps = [det['timestamp'] for det in group]
        first_event_t = min(timestamps)
        last_event_t = max(timestamps)
        
        # Calculate clip boundaries
        start_time = max(0.0, first_event_t - before)
        end_time = min(video_duration, last_event_t + after)
        clip_duration = end_time - start_time
        
        print(f"\nGenerating Clip #{idx}:")
        print(f"  - Events in clip: {len(group)}")
        for det in group:
            print(f"    * {det['template']} at {format_time(det['timestamp'])} (score: {det['score']:.3f})")
        print(f"  - Time Range: {format_time(start_time)} to {format_time(end_time)} (Duration: {clip_duration:.2f}s)")
        
        # Clip name
        output_filename = f"clip_{idx:03d}.mp4"
        output_filepath = os.path.join(output_dir, output_filename)
        
        start_wall = time.time()
        
        # Subclip - load VideoFileClip freshly inside the loop to avoid sharing/closing the reader process
        try:
            video = VideoFileClip(video_path)
            if hasattr(video, 'subclipped'):
                subclip = video.subclipped(start_time, end_time)
            else:
                subclip = video.subclip(start_time, end_time)
                
            # Write to output file
            # libx264 is the standard H.264 codec, aac is the standard audio codec
            subclip.write_videofile(
                output_filepath, 
                codec="libx264", 
                audio_codec="aac",
                logger=None # Suppress moviepy's internal text progress bars to keep CLI clean
            )
            subclip.close()
            video.close()
            
            elapsed = time.time() - start_wall
            print(f"  - {Fore.GREEN}Successfully saved: {Fore.CYAN}{output_filepath} {Fore.WHITE}(in {elapsed:.1f}s)")
            
            generated_clips.append({
                'clip_index': idx,
                'file_path': output_filepath,
                'start_time': start_time,
                'end_time': end_time,
                'duration': clip_duration,
                'events': group
            })
            
        except Exception as e:
            print(f"  - {Fore.RED}Error writing clip #{idx}: {e}")
    
    # Save a JSON summary of clips generated
    summary_path = os.path.join(output_dir, "summary.json")
    try:
        with open(summary_path, 'w', encoding='utf-8') as f:
            json.dump({
                'video_source': video_path,
                'total_clips': len(generated_clips),
                'clips': generated_clips
            }, f, indent=4, default=str)
        print(f"\n{Fore.GREEN}Saved extraction summary to: {Fore.CYAN}{summary_path}")
    except Exception as e:
        print(f"{Fore.YELLOW}Warning: Could not save summary.json: {e}")

def main():
    parser = argparse.ArgumentParser(
        description="League of Legends Highlights Clipper MVP - Auto-clips gameplay highlights using Template Matching and MoviePy.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    # Required parameters
    parser.add_argument("-v", "--video", required=True, help="Path to the gameplay video file (.mp4)")
    parser.add_argument("-t", "--templates", required=True, nargs="+", help="Paths to the PNG template images to search for")
    
    # Matching / Detection settings
    parser.add_argument("-o", "--output", default="output_clips", help="Directory where highlight clips and summaries will be saved")
    parser.add_argument("-th", "--threshold", type=float, default=0.50, help="Confidence threshold (0.0 to 1.0) for matching templates")
    parser.add_argument("-fps", "--scan-fps", type=float, default=2.0, help="Target frames per second to scan (1.0 or 2.0 recommended)")
    parser.add_argument("-c", "--cooldown", type=float, default=8.0, help="Cooldown time in seconds to ignore repeats of the same event template")
    
    # ROI Settings
    parser.add_argument(
        "--roi", 
        type=float, 
        nargs=4, 
        default=[0.05, 0.70, 0.45, 0.98], 
        help="Normalized region of interest coordinates: ymin xmin ymax xmax (range 0.0 to 1.0)"
    )
    
    # Reference Resolution for template autoscaling
    parser.add_argument(
        "--ref-resolution", 
        type=int, 
        nargs=2, 
        default=None, 
        metavar=("WIDTH", "HEIGHT"),
        help="Reference screen resolution width and height (e.g. 1920 1080) the templates were taken from"
    )
    
    # Clipping parameters
    parser.add_argument("-b", "--before", type=float, default=15.0, help="Context time (in seconds) to clip before the detected event")
    parser.add_argument("-a", "--after", type=float, default=5.0, help="Context time (in seconds) to clip after the detected event")
    parser.add_argument("-m", "--merge-gap", type=float, default=10.0, help="Maximum gap (in seconds) between events to group them into a single continuous clip")
    
    # Debug / Dev options
    parser.add_argument("--save-debug", action="store_true", help="Save visual frame match snapshots with bounding boxes for troubleshooting")
    parser.add_argument("--verbose", action="store_true", help="Print correlation scores for frames during scan (useful for threshold tuning)")
    
    args = parser.parse_args()
    
    # Verify video path exists
    if not os.path.exists(args.video):
        print(f"{Fore.RED}Error: Video file not found: {args.video}")
        sys.exit(1)
        
    # Validate ROI coordinates
    try:
        roi_coords = validate_roi(args.roi)
    except ValueError as e:
        print(f"{Fore.RED}Error: {e}")
        sys.exit(1)
        
    print(f"{Fore.CYAN}=================================================================")
    print(f"{Fore.CYAN}       League of Legends Highlight Clipper MVP                  ")
    print(f"{Fore.CYAN}=================================================================")
    
    # Load and validate templates
    templates = load_templates(args.templates)
    
    # Perform scan
    detections = scan_video(
        video_path=args.video,
        templates=templates,
        roi_norm=roi_coords,
        scan_fps=args.scan_fps,
        threshold=args.threshold,
        cooldown=args.cooldown,
        ref_res=args.ref_resolution,
        save_debug=args.save_debug,
        output_dir=args.output,
        verbose=args.verbose
    )
    
    if not detections:
        print(f"\n{Fore.RED}No events were detected matching the templates at threshold {args.threshold}.")
        print("Tip: You can try lowering the threshold using '--threshold 0.70' or inspect/adjust the templates or ROI.")
        sys.exit(0)
        
    # Group detections
    groups = group_events(detections, args.merge_gap)
    print(f"\n{Fore.YELLOW}Grouped {len(detections)} detections into {len(groups)} distinct highlight plays (max gap: {args.merge_gap}s).")
    
    # Slice video
    create_clips(
        video_path=args.video,
        groups=groups,
        before=args.before,
        after=args.after,
        output_dir=args.output
    )
    
    print(f"\n{Fore.GREEN}Process finished successfully! Output saved in: {args.output}")

if __name__ == "__main__":
    main()
