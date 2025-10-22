# Camera undistortion and image stitching

This project implements a series of seven computer vision tasks focused on camera calibration, image warping, and panorama stitching. The workflow begins with calibrating a camera and correcting image distortions, then progresses through computing and applying geometric transformations between images. Matching points are first selected manually and later automatically detected using the SuperGlue feature-matching framework. The final stages combine these components to stitch multiple images into seamless panoramas, demonstrating both manual and automated approaches to visual alignment and blending.

# Usage

python version: 3.9.13+

<!-- python version: 3.13.0 -->

```
python stitch.py
```

Each task is presented as a function: task1(), task2(), ... task7(), each has its own arguments and returns. Examples of their usage are at the end of stitch.py.

## task 4 instructions

Navigate the image using wasd keys, when you're finished picking points click escape.

Remember to click corresponding points in the same order in both photos and to set the same number of points both times. I recommend picking at least 4 points, best if they're far from each other and make a plane, not a line.

You can change the displayed widths of windows in this task by modifying the constant DISPLAY_WIDTH (pixels).

## task 5 instructions

task5(left_part_image_path, right_part_image_path)

Sometimes the output matplotlib image will require you to use the inbuilt zoom function to see the picture better; the high distortion is because of the low number of points picked/weak choice of points.

Example pictures: seam (`task_5_optimal_seam_along_red_points.png`) and output image. Both taken by stitching number 1 and 4 together. The seam image has both images with lowered opacity, to see the overlap better.

## task 6 instructions

The .txt file which i used to generate the points between `./stitching/img3.png` and `./stitching/img9.png` (and later other pairs as well) is `./image_pairs.txt`

From home directory of SuperGlue I ran:

```
python match_pairs.py --input_dir images/ --input_pairs image_pairs.txt --resize 1280 720 --viz --viz_extension png --match_threshold 0.70
```

which generated the `dump_match_pairs/` directory, where the image of corresponding lines is.

Due to the high confidence parameter (match_threshold) there is no need for RANSAC. If any pairs of photos with automatically generated points are a bit misaligned, lack of RANSAC is not to blame - comparison between my find_homography() and cv2.findHomography() shows nearly exactly the same results.

## task 7 instructions

Remember to put photos in argument list in order of leftmost-rightmost!

---
