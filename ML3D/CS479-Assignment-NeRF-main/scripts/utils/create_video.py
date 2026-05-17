import os
import glob
import imageio
import argparse

def create_video_from_images(img_dir, vid_title, fps=30):
    """Create video from images in a directory."""
    
    # Get all image files (not directories)
    image_extensions = ['*.png', '*.jpg', '*.jpeg', '*.PNG', '*.JPG', '*.JPEG']
    files = []
    
    for ext in image_extensions:
        files.extend(glob.glob(os.path.join(img_dir, ext)))
    
    # Filter out directories and sort files
    files = [f for f in files if os.path.isfile(f)]
    files.sort()
    
    if not files:
        print(f"No image files found in {img_dir}")
        return
    
    print(f"Found {len(files)} image files")
    print(f"First file: {files[0]}")
    
    # Read images, but check if each file is actually a file
    imgs = []
    for file in files:
        if os.path.isfile(file):
            try:
                img = imageio.imread(file)
                imgs.append(img)
            except Exception as e:
                print(f"Error reading {file}: {e}")
        else:
            print(f"Skipping non-file: {file}")
    
    if not imgs:
        print("No valid images could be loaded")
        return
    
    # Create output video path
    output_path = os.path.join(img_dir, f"{vid_title}.mp4")
    
    # Write video
    imageio.mimsave(output_path, imgs)
    print(f"Video saved to: {output_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--img_dir", type=str, required=True, help="Directory containing images")
    parser.add_argument("--vid_title", type=str, required=True, help="Output video filename")
    #parser.add_argument("--fps", type=int, default=30, help="Frames per second")
    
    args = parser.parse_args()
    
    if not os.path.exists(args.img_dir):
        print(f"Directory does not exist: {args.img_dir}")
        exit(1)
    
    create_video_from_images(args.img_dir, args.vid_title)