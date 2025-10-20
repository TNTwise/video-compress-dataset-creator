import os
import subprocess
import random
import argparse
from pathlib import Path
from typing import List, Tuple
import json
import shutil

class VideoCompressionDataset:
    """
    Generate matched pairs of raw and compressed video frames.
    Ensures exact 1:1 correspondence between raw and compressed frames.
    """
    
    # CRF ranges for different encoders (min, max, default)
    # Ranges are calibrated to produce similar compression ratios across codecs
    # More efficient codecs use higher CRF values for equivalent quality
    ENCODER_CONFIGS = {
        'h264': {
            'codec': 'libx264',
            'crf_range': (23, 38, 30),  # Baseline: mild (23) to heavy (38) compression
            'preset': 'medium'
        },
        'h265': {
            'codec': 'libx265',
            'crf_range': (28, 43, 35),  # H.265 is ~50% more efficient, +5 CRF for similar quality
            'preset': 'medium'
        },
        'av1': {
            'codec': 'libsvtav1',
            'crf_range': (33, 48, 40),  # AV1 most efficient, +10 CRF for similar quality to H.264
            'preset': '6'
        },
        'vp9': {
            'codec': 'libvpx-vp9',
            'crf_range': (28, 43, 35),  # VP9 efficiency similar to H.265, +5 CRF
            'preset': 'good'
        }
    }
    
    def __init__(self, input_dir: str, output_dir: str, encoder: str = 'h264',
                 compression_levels: int = 5, target_resolution: Tuple[int, int] = (1920, 1080),
                 segment_duration: int = 10, num_segments: int = 3,
                 fps: int = 1):
        """
        Initialize the video compression dataset generator.
        
        Args:
            input_dir: Directory containing input videos
            output_dir: Directory to save frame pairs
            encoder: Encoder to use (h264, h265, av1, vp9)
            compression_levels: Number of compression levels to generate
            target_resolution: Target resolution for all frames (width, height)
            segment_duration: Duration of each segment in seconds
            num_segments: Number of random segments to extract per video
            fps: Frame extraction rate (frames per second)
        """
        self.input_dir = Path(input_dir)
        self.output_dir = Path(output_dir)
        self.encoder = encoder
        self.compression_levels = compression_levels
        self.target_resolution = target_resolution
        self.segment_duration = segment_duration
        self.num_segments = num_segments
        self.fps = fps
        
        # Create output directories
        self.raw_frames_dir = self.output_dir / 'raw_frames'
        self.compressed_frames_dir = self.output_dir / 'compressed_frames' / encoder
        self.temp_dir = self.output_dir / 'temp'
        
        self.raw_frames_dir.mkdir(parents=True, exist_ok=True)
        self.compressed_frames_dir.mkdir(parents=True, exist_ok=True)
        self.temp_dir.mkdir(parents=True, exist_ok=True)
        
        if encoder not in self.ENCODER_CONFIGS:
            raise ValueError(f"Encoder must be one of {list(self.ENCODER_CONFIGS.keys())}")
        
        self.config = self.ENCODER_CONFIGS[encoder]
        
        # Metadata storage
        self.metadata = []
    
    def get_crf_values(self) -> List[int]:
        """Generate evenly spaced CRF values for the selected encoder."""
        min_crf, max_crf, _ = self.config['crf_range']
        if self.compression_levels == 1:
            return [self.config['crf_range'][2]]
        
        return [int(min_crf + i * (max_crf - min_crf) / (self.compression_levels - 1))
                for i in range(self.compression_levels)]
    
    def get_video_duration(self, video_path: str) -> float:
        """Get the duration of a video in seconds."""
        cmd = [
            'ffprobe', '-v', 'error', '-show_entries', 'format=duration',
            '-of', 'default=noprint_wrappers=1:nokey=1', video_path
        ]
        result = subprocess.run(cmd, capture_output=True, text=True)
        try:
            return float(result.stdout.strip())
        except:
            return 0.0
    
    def extract_and_scale_segment(self, video_path: Path, output_path: Path,
                                  start_time: float, duration: float = None) -> bool:
        """Extract and scale segment to exact target resolution using random cropping."""
        if duration is None:
            duration = self.segment_duration
            
        print(f"Extracting segment from {video_path.name} at {start_time:.2f}s (duration: {duration:.2f}s)...")
        
        # First, get video dimensions to calculate crop parameters
        probe_cmd = [
            'ffprobe', '-v', 'error', '-select_streams', 'v:0',
            '-show_entries', 'stream=width,height',
            '-of', 'json', str(video_path)
        ]
        
        try:
            probe_result = subprocess.run(probe_cmd, capture_output=True, text=True, check=True)
            video_info = json.loads(probe_result.stdout)
            orig_width = int(video_info['streams'][0]['width'])
            orig_height = int(video_info['streams'][0]['height'])
        except (subprocess.CalledProcessError, KeyError, json.JSONDecodeError) as e:
            print(f"Error getting video dimensions: {e}")
            return False
        
        target_width, target_height = self.target_resolution
        
        # Calculate scale to cover target resolution (not fit inside)
        scale_w = target_width / orig_width
        scale_h = target_height / orig_height
        scale_factor = max(scale_w, scale_h)  # Use max to ensure coverage
        
        scaled_width = int(orig_width * scale_factor)
        scaled_height = int(orig_height * scale_factor)
        
        # Calculate maximum crop offsets
        max_crop_x = max(0, scaled_width - target_width)
        max_crop_y = max(0, scaled_height - target_height)
        
        # Generate random crop offsets
        crop_x = random.randint(0, max_crop_x) if max_crop_x > 0 else 0
        crop_y = random.randint(0, max_crop_y) if max_crop_y > 0 else 0
        
        print(f"  Original: {orig_width}x{orig_height}, Scaled: {scaled_width}x{scaled_height}, Crop offset: ({crop_x}, {crop_y})")
        
        # Build filter: scale to cover, then crop randomly
        vf = f'scale={scaled_width}:{scaled_height},crop={target_width}:{target_height}:{crop_x}:{crop_y}'
        
        cmd = [
            'ffmpeg', '-ss', str(start_time), '-i', str(video_path),
            '-t', str(duration),
            '-vf', vf,
            '-r', str(self.fps),  # Force exact FPS
            '-c:v', 'libx264', '-crf', '0', '-preset', 'ultrafast',
            '-an', '-y', str(output_path)
        ]
        
        try:
            subprocess.run(cmd, check=True, capture_output=True)
            return True
        except subprocess.CalledProcessError as e:
            print(f"Error extracting segment: {e.stderr.decode() if e.stderr else 'Unknown error'}")
            return False
    
    def compress_video_exact(self, input_path: Path, output_path: Path, crf: int) -> bool:
        """Compress video while maintaining exact frame count and timing."""
        print(f"  Compressing with {self.encoder} (CRF={crf})...")
        
        # First pass: ensure exact same properties
        cmd = ['ffmpeg', '-i', str(input_path)]
        
        # Copy frame rate and timing exactly
        cmd.extend(['-vsync', '0'])  # Pass through timestamps
        
        # Add encoder-specific settings
        if self.encoder == 'av1':
            cmd.extend(['-c:v', self.config['codec'], '-preset', self.config['preset'], 
                       '-crf', str(crf)])
        elif self.encoder == 'vp9':
            cmd.extend(['-c:v', self.config['codec'], '-quality', self.config['preset'], 
                       '-crf', str(crf), '-b:v', '0'])
        else:  # h264, h265
            cmd.extend(['-c:v', self.config['codec'], '-preset', self.config['preset'], 
                       '-crf', str(crf)])
        
        cmd.extend(['-an', '-y', str(output_path)])
        
        try:
            subprocess.run(cmd, check=True, capture_output=True)
            return True
        except subprocess.CalledProcessError as e:
            print(f"  Error compressing: {e.stderr.decode() if e.stderr else 'Unknown error'}")
            return False
    
    def extract_frames_exact(self, video_path: Path, output_dir: Path, prefix: str) -> List[Path]:
        """Extract frames ensuring exact frame count and naming."""
        print(f"  Extracting frames from {video_path.name}...")
        
        # Create a temporary directory for this extraction
        temp_extract_dir = self.temp_dir / f"{prefix}_frames"
        temp_extract_dir.mkdir(exist_ok=True)
        
        # Extract frames with exact settings
        output_pattern = temp_extract_dir / "frame_%06d.png"
        
        cmd = [
            'ffmpeg', '-i', str(video_path),
            '-vsync', '0',  # Don't drop or duplicate frames
            '-frame_pts', '1',  # Use presentation timestamp for frame numbering
            '-y', str(output_pattern)
        ]
        
        try:
            result = subprocess.run(cmd, check=True, capture_output=True)
            
            # Get extracted frames in order
            extracted_frames = sorted(temp_extract_dir.glob("frame_*.png"))
            
            # Move frames to final destination with proper naming
            final_frames = []
            for idx, frame_path in enumerate(extracted_frames):
                final_name = f"{prefix}_{idx:06d}.png"
                final_path = output_dir / final_name
                shutil.move(str(frame_path), str(final_path))
                final_frames.append(final_path)
            
            # Clean up temp directory
            if temp_extract_dir.exists():
                temp_extract_dir.rmdir()
            
            print(f"  Extracted {len(final_frames)} frames")
            return final_frames
            
        except subprocess.CalledProcessError as e:
            print(f"  Error extracting frames: {e.stderr.decode() if e.stderr else 'Unknown error'}")
            return []
    
    def verify_frame_match(self, raw_frames: List[Path], compressed_frames: List[Path]) -> bool:
        """Verify that frame counts match."""
        if len(raw_frames) != len(compressed_frames):
            print(f"  WARNING: Frame count mismatch! Raw: {len(raw_frames)}, Compressed: {len(compressed_frames)}")
            return False
        return True
    
    def process_videos(self):
        """Main processing function."""
        video_extensions = {'.mp4', '.avi', '.mkv', '.mov', '.webm'}
        video_files = [f for f in self.input_dir.iterdir() 
                      if f.suffix.lower() in video_extensions]
        
        if not video_files:
            print(f"No video files found in {self.input_dir}")
            return
        
        print(f"Found {len(video_files)} video(s) to process")
        crf_values = self.get_crf_values()
        print(f"Using CRF values: {crf_values}")
        print(f"Target resolution: {self.target_resolution[0]}x{self.target_resolution[1]}")
        print(f"Frame extraction rate: {self.fps} fps")
        
        total_pairs = 0
        failed_segments = 0
        
        for video_idx, video_file in enumerate(video_files):
            print(f"\n{'='*60}")
            print(f"Processing: {video_file.name} ({video_idx + 1}/{len(video_files)})")
            print(f"{'='*60}")
            
            # Get video duration
            duration = self.get_video_duration(str(video_file))
            print(f"Video duration: {duration:.2f}s")
            
            if duration <= 0:
                print(f"Could not determine video duration, skipping...")
                continue
            
            # Calculate how many segments we can actually get
            if duration < self.segment_duration:
                # Video is shorter than segment duration, use entire video
                actual_segments = 1
                start_times = [0.0]
                segment_durations = [duration]
                print(f"Video shorter than segment duration, using entire video")
            else:
                # Calculate available segments
                max_start_time = duration - self.segment_duration
                actual_segments = min(self.num_segments, int(duration / self.segment_duration))
                
                if actual_segments < self.num_segments:
                    print(f"Can only extract {actual_segments} segments from this video")
                
                # Generate random start times
                start_times = sorted([random.uniform(0, max_start_time) 
                                    for _ in range(actual_segments)])
                segment_durations = [self.segment_duration] * actual_segments
            
            for seg_idx, (start_time, seg_duration) in enumerate(zip(start_times, segment_durations)):
                print(f"\n--- Segment {seg_idx + 1}/{actual_segments} (start: {start_time:.2f}s, duration: {seg_duration:.2f}s) ---")
                
                # Create unique identifier for this segment
                segment_id = f"{video_file.stem}_seg{seg_idx:03d}"
                
                # Step 1: Extract raw (lossless) segment at target resolution
                raw_segment_path = self.temp_dir / f"{segment_id}_raw.mp4"
                if not self.extract_and_scale_segment(video_file, raw_segment_path, start_time, seg_duration):
                    print(f"Failed to extract raw segment, skipping...")
                    failed_segments += 1
                    continue
                
                # Step 2: Extract frames from raw segment FIRST
                raw_frame_prefix = f"{segment_id}"
                raw_frames = self.extract_frames_exact(raw_segment_path, 
                                                       self.raw_frames_dir, 
                                                       raw_frame_prefix)
                
                if not raw_frames:
                    print(f"No frames extracted from raw segment, skipping...")
                    raw_segment_path.unlink()
                    failed_segments += 1
                    continue
                
                print(f"Raw frames extracted: {len(raw_frames)}")
                
                # Step 3: Process with different compression levels
                for crf_idx, crf in enumerate(crf_values):
                    print(f"\n  Processing CRF {crf} ({crf_idx + 1}/{len(crf_values)}):")
                    
                    # Compress the raw segment
                    compressed_segment_path = self.temp_dir / f"{segment_id}_crf{crf}.mp4"
                    if not self.compress_video_exact(raw_segment_path, 
                                                     compressed_segment_path, 
                                                     crf):
                        print(f"  Failed to compress segment at CRF {crf}, skipping...")
                        continue
                    
                    # Extract frames from compressed segment
                    compressed_frame_prefix = f"{segment_id}"
                    compressed_frames = self.extract_frames_exact(compressed_segment_path,
                                                                  self.compressed_frames_dir,
                                                                  compressed_frame_prefix)
                    
                    # Verify frame counts match
                    if not self.verify_frame_match(raw_frames, compressed_frames):
                        print(f"  Frame mismatch detected! Cleaning up this compression level...")
                        # Clean up mismatched compressed frames
                        for frame in compressed_frames:
                            if frame.exists():
                                frame.unlink()
                        if compressed_segment_path.exists():
                            compressed_segment_path.unlink()
                        continue
                    
                    print(f"  ✓ Frame match verified: {len(compressed_frames)} pairs")
                    
                    # Store metadata for matched pairs
                    for frame_idx, (raw_frame, comp_frame) in enumerate(zip(raw_frames, compressed_frames)):
                        self.metadata.append({
                            'raw_frame': str(raw_frame.relative_to(self.output_dir)),
                            'compressed_frame': str(comp_frame.relative_to(self.output_dir)),
                            'video_source': video_file.name,
                            'segment_index': seg_idx,
                            'start_time': start_time,
                            'segment_duration': seg_duration,
                            'frame_index': frame_idx,
                            'encoder': self.encoder,
                            'crf': crf,
                            'resolution': f"{self.target_resolution[0]}x{self.target_resolution[1]}",
                            'fps': self.fps
                        })
                    
                    total_pairs += len(compressed_frames)
                    
                    # Clean up compressed segment
                    if compressed_segment_path.exists():
                        compressed_segment_path.unlink()
                
                # Clean up raw segment
                if raw_segment_path.exists():
                    raw_segment_path.unlink()
        
        # Save metadata
        metadata_path = self.output_dir / 'frame_pairs_metadata.json'
        with open(metadata_path, 'w') as f:
            json.dump(self.metadata, f, indent=2)
        
        print(f"\n{'='*60}")
        print(f"Processing complete!")
        print(f"{'='*60}")
        print(f"Total frame pairs generated: {total_pairs}")
        print(f"Failed segments: {failed_segments}")
        print(f"Raw frames directory: {self.raw_frames_dir}")
        print(f"Compressed frames directory: {self.compressed_frames_dir}")
        print(f"Metadata file: {metadata_path}")
        
        # Print summary statistics
        if self.metadata:
            unique_videos = len(set(m['video_source'] for m in self.metadata))
            unique_segments = len(set((m['video_source'], m['segment_index']) for m in self.metadata))
            frames_per_segment = total_pairs / max(1, unique_segments)
            
            print(f"\nDataset Summary:")
            print(f"  Videos processed: {unique_videos}")
            print(f"  Total segments: {unique_segments}")
            print(f"  Compression levels: {len(crf_values)}")
            print(f"  Average frames per segment: {frames_per_segment:.1f}")
            print(f"  Total matched pairs: {total_pairs}")


def main():
    parser = argparse.ArgumentParser(
        description='Generate exactly matched pairs of raw and compressed video frames',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument('input_dir', help='Input directory containing videos')
    parser.add_argument('output_dir', help='Output directory for frame pairs')
    parser.add_argument('--encoder', choices=['h264', 'h265', 'av1', 'vp9'],
                       default='h264', help='Video encoder to use')
    parser.add_argument('--levels', type=int, default=5,
                       help='Number of compression levels')
    parser.add_argument('--width', type=int, default=1920,
                       help='Output width in pixels')
    parser.add_argument('--height', type=int, default=1080,
                       help='Output height in pixels')
    parser.add_argument('--segment-duration', type=int, default=10,
                       help='Segment duration in seconds')
    parser.add_argument('--num-segments', type=int, default=3,
                       help='Number of random segments per video')
    parser.add_argument('--fps', type=int, default=1,
                       help='Frame extraction rate (frames per second)')
    
    args = parser.parse_args()
    
    processor = VideoCompressionDataset(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        encoder=args.encoder,
        compression_levels=args.levels,
        target_resolution=(args.width, args.height),
        segment_duration=args.segment_duration,
        num_segments=args.num_segments,
        fps=args.fps
    )
    
    processor.process_videos()


if __name__ == '__main__':
    main()