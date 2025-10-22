import numpy as np
# import pandas as pd
import matplotlib.pyplot as plt
import cv2
import os

### constants

TAG_SIZE = 168 # mm
TAG_SPACING = 70 # mm
FIGSIZE = (9, 6)
DISPLAY_WIDTH = 1000 # pixels

### tasks

# task 1 - calibrate the camera and undistort the photos
def task1(img_path):
    image = cv2.imread(img_path)
    h, w, _ = image.shape

    # returns corners of six tags and their ids
    def detect_aruco_tags():
        # aruco detector parameters
        dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_16h5)
        parameters = cv2.aruco.DetectorParameters()
        # parameters.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_CONTOUR
        detector = cv2.aruco.ArucoDetector(dictionary, parameters)

        corners, ids, _ = detector.detectMarkers(image)

        # detected_image = cv2.aruco.drawDetectedMarkers(image.copy(), corners, ids)
        # plt.figure(figsize=(10, 7))
        # plt.imshow(cv2.cvtColor(detected_image, cv2.COLOR_BGR2RGB))
        # plt.show()
        # print(corners)

        return corners, ids

    # first method - assume unknown distances between tags
    def stitch_no_information(corners):
        pass

    # second method - known grid layout
    def stitch_information(corners, ids):
        pass
        
    # usage
    corners, ids = detect_aruco_tags()
    
    # # first method
    # _, _, undistorted1 = stitch_no_information(corners)
    # # second method
    # _, _, undistorted2 = stitch_information(corners, ids)

    # _, axes = plt.subplots(1, 3, figsize=FIGSIZE)
    # axes[0].imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    # axes[0].set_title("original")

    # axes[1].imshow(cv2.cvtColor(undistorted1, cv2.COLOR_BGR2RGB))
    # axes[1].set_title("undistorted - first method")

    # axes[2].imshow(cv2.cvtColor(undistorted2, cv2.COLOR_BGR2RGB))
    # axes[2].set_title("undistorted - second method")

    # plt.tight_layout()
    # plt.show()

    print("not implemented")

    # discussion:
    # first method does not use the known layout, making the calibration 
    # less accurate - larger uncertainties, because each tag is treated separately;
    # second method should yield better results (straighter lines), 
    # because it uses all available geometric information

###############################################################################

# task 2 - warp image using given transformation matrix
def transform_image(img_path, homography_matrix, display=False):
    image = cv2.imread(img_path)
    h, w, _ = image.shape
    
    corners = np.array([
        [0, 0, 1],       # top-left corner
        [w, 0, 1],       # top-right corner
        [0, h, 1],       # bottom-left corner
        [w, h, 1]        # bottom-right corner
    ]).T
    
    # transform corners first to find output shape
    transformed_corners = homography_matrix @ corners
    transformed_corners /= transformed_corners[2]
    x_coords = transformed_corners[0]
    y_coords = transformed_corners[1]
    
    x_min, x_max = int(np.floor(x_coords.min())), int(np.ceil(x_coords.max()))
    y_min, y_max = int(np.floor(y_coords.min())), int(np.ceil(y_coords.max()))
    
    output_shape = (y_max - y_min, x_max - x_min)
    
    # now entire picture - using inverse homography
    inverse_homography = np.linalg.inv(homography_matrix)
    transformed_image = np.zeros((output_shape[0], output_shape[1], 3), dtype=np.uint8)
    
    # each pixel
    for y_out in range(output_shape[0]):
        for x_out in range(output_shape[1]):
            pixel_in = inverse_homography @ np.array([x_out + x_min, y_out + y_min, 1])
            pixel_in /= pixel_in[2]
            
            # nearest neighbor
            x_in, y_in = int(round(pixel_in[0])), int(round(pixel_in[1]))
            
            if 0 <= x_in < w and 0 <= y_in < h:
                transformed_image[y_out, x_out] = image[y_in, x_in]
    
    if display:
        plt.figure(figsize=FIGSIZE)
        plt.subplot(1, 2, 1)
        plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        plt.title("original")
        
        plt.subplot(1, 2, 2)
        plt.imshow(cv2.cvtColor(transformed_image, cv2.COLOR_BGR2RGB))
        plt.title("transformed")
        plt.show()
    
    return transformed_image

def task2(img_path, homography_matrix):
    return transform_image(img_path, homography_matrix, display=True)

###############################################################################

# task 3 - find transformation matrix from matching points

# returns the 3x3 homography matrix as a numpy.ndarray object
def find_homography(points_src, points_dst):
    # # for comparison
    # homography, _ = cv2.findHomography(points_src, points_dst, method=cv2.RANSAC)
    # return homography
    
    num_points = points_src.shape[0]
    
    matrix_rows = []
    for i in range(num_points):
        x, y = points_src[i]
        x_prim, y_prim = points_dst[i]
        
        row1 = [-x, -y, -1,
                 0,  0,  0,
                 x * x_prim, y * x_prim, x_prim]
        row2 = [ 0,  0,  0,
                -x, -y, -1,
                x * y_prim, y * y_prim, y_prim]
        
        matrix_rows.append(row1)
        matrix_rows.append(row2)
    
    system_matrix = np.array(matrix_rows)
    _, _, matrix_v = np.linalg.svd(system_matrix)
    homography_flat = matrix_v[-1]

    homography_matrix = homography_flat.reshape(3, 3)
    return homography_matrix

def task3(number_of_tests=10):
    np.random.seed(42)

    for _ in range(number_of_tests):
        random_homography = np.random.rand(3, 3)
        random_homography /= random_homography[-1, -1] # normalize

        # random points in the source image
        n_points = 8
        src_points = np.random.rand(n_points, 2) * 100
        
        # transform points
        src_points_h = np.hstack([src_points, np.ones((src_points.shape[0], 1))])
        dst_points_h = (random_homography @ src_points_h.T).T
        dst_points = dst_points_h[:, :2] / dst_points_h[:, 2:]

        # get matrix back based on point transformation
        estimated_homography = find_homography(src_points, dst_points)
        estimated_homography /= estimated_homography[-1, -1] # normalize as well

        # print("-----")
        # print(random_homography)
        # print(estimated_homography)
        assert np.allclose(random_homography, estimated_homography, atol=1e-6), f"Test failed! {random_homography} vs {estimated_homography}"

    print(f"All {number_of_tests} random tests passed!")

###############################################################################

# task 4 - manually pick matching points in two images

# returns points manually clicked by the user
def manually_select_points(image, zoom_factor=6, window_size=DISPLAY_WIDTH):
    h, w, _ = image.shape
    zoomed_image = cv2.resize(image, (w * zoom_factor, h * zoom_factor), interpolation=cv2.INTER_NEAREST)

    x_center, y_center = w // 2, h // 2 # start in the center of the original image
    selected_points = []
    step = window_size // 16

    def update_window():
        nonlocal x_center, y_center
        x_start = max(0, x_center * zoom_factor - window_size // 2)
        x_end = min(w * zoom_factor, x_start + window_size)
        y_start = max(0, y_center * zoom_factor - window_size // 2)
        y_end = min(h * zoom_factor, y_start + window_size)

        zoomed_portion = zoomed_image[y_start:y_end, x_start:x_end]
        cv2.imshow("select points", zoomed_portion)

    def mouse_callback(event, x, y, flags, param):
        nonlocal x_center, y_center, selected_points
        if event == cv2.EVENT_LBUTTONDOWN:
            x_orig = (x_center * zoom_factor - window_size // 2 + x) // zoom_factor
            y_orig = (y_center * zoom_factor - window_size // 2 + y) // zoom_factor
            selected_points.append((x_orig, y_orig))
            
    cv2.namedWindow("select points")
    cv2.setMouseCallback("select points", mouse_callback)
    update_window()

    while True:
        key = cv2.waitKey(0) & 0xFF
        if key == 27: # esc key
            break
        elif key == ord("w"):
            y_center = max(0, y_center - step)
        elif key == ord("s"):
            y_center = min(h - 1, y_center + step)
        elif key == ord("a"):
            x_center = max(0, x_center - step)
        elif key == ord("d"):
            x_center = min(w - 1, x_center + step)
        update_window()

    cv2.destroyAllWindows()
    print("selected points:", selected_points)
    return selected_points

# returns the transformation matrix using manually selected points and those points
def find_manual_homography(image1, image2):
    points_src = manually_select_points(image1)
    points_dst = manually_select_points(image2)

    points_src = np.array(points_src, dtype=np.float32)
    points_dst = np.array(points_dst, dtype=np.float32)

    homography_matrix = find_homography(points_src, points_dst)
    return homography_matrix, points_src, points_dst

def task4(image1_path, image2_path):
    # display results with correspondence lines
    # scale is width of two images side by side in pixels
    def display_correspondence(image1, image2, points_src, points_dst, scale=DISPLAY_WIDTH):
        h1, w1, _ = image1.shape
        h2, w2, _ = image2.shape

        # scale images to fit the width
        scale_factor = scale / (w1 + w2)
        image1_resized = cv2.resize(image1, (int(w1 * scale_factor), int(h1 * scale_factor)))
        image2_resized = cv2.resize(image2, (int(w2 * scale_factor), int(h2 * scale_factor)))

        h1_resized, w1_resized, _ = image1_resized.shape
        h2_resized, w2_resized, _ = image2_resized.shape

        canvas = np.zeros((max(h1_resized, h2_resized), w1_resized + w2_resized, 3), dtype=np.uint8)
        canvas[:h1_resized, :w1_resized] = image1_resized
        canvas[:h2_resized, w1_resized:w1_resized + w2_resized] = image2_resized

        points_src_scaled = points_src * scale_factor
        points_dst_scaled = points_dst * scale_factor

        # lines
        for (x1, y1), (x2, y2) in zip(points_src_scaled, points_dst_scaled):
            cv2.circle(canvas, (int(x1), int(y1)), 5, (0, 255, 0), -1)
            cv2.circle(canvas, (int(x2 + w1_resized), int(y2)), 5, (0, 0, 255), -1)
            cv2.line(canvas, (int(x1), int(y1)), (int(x2 + w1_resized), int(y2)), (255, 255, 0), 1)

        cv2.imshow("correspondence", canvas)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    # usage
    image1 = cv2.imread(image1_path)
    image2 = cv2.imread(image2_path)

    homography, src_points, dst_points = find_manual_homography(image1, image2)
    print("homography matrix:\n", homography)

    display_correspondence(image1, image2, src_points, dst_points)

###############################################################################

# task 5 - stitch two images together into one panorama, using manual points

# assumes both images have the same dimensions
def algorithm(image1, image2):
    rows, cols, _ = image1.shape

    # the cost of pixel pairs
    diff = np.abs(image1 - image2)
    grayscale_diff = cv2.cvtColor(diff.astype(np.uint8), cv2.COLOR_BGR2GRAY)
    cost_matrix = grayscale_diff ** 2 # emphasize the differences

    # dynamic programming
    dp_table = np.zeros((rows, cols), dtype=np.float32)
    dp_table[0, :] = cost_matrix[0, :]
    backtrack_table = np.zeros((rows, cols), dtype=np.int32)

    for r in range(1, rows):
        for c in range(cols):
            # 3 possible paths from previous row
            min_cost = dp_table[r - 1, c]
            backtrack = c

            if c > 0 and dp_table[r - 1, c - 1] < min_cost:
                min_cost = dp_table[r - 1, c - 1]
                backtrack = c - 1

            if c < cols - 1 and dp_table[r - 1, c + 1] < min_cost:
                min_cost = dp_table[r - 1, c + 1]
                backtrack = c + 1

            dp_table[r, c] = cost_matrix[r, c] + min_cost
            backtrack_table[r, c] = backtrack

    seam_end = np.argmin(dp_table[-1, :])
    seam = [(rows - 1, seam_end)]

    # backtrack
    for r in range(rows - 1, 0, -1):
        seam_end = backtrack_table[r, seam_end]
        seam.append((r - 1, seam_end))
    seam.reverse()
    return seam

def visualize_seam(image1, image2, seam):
    overlap_visual = cv2.addWeighted(image1, 0.5, image2, 0.5, 0)
    for r, c in seam:
        cv2.circle(overlap_visual, (c, r), 2, (0, 0, 255), -1)
    cv2.imshow("optimal seam", overlap_visual)
    cv2.waitKey(0)

# to fix distortion at the stitch after stitching
def apply_fisheye_effect(image, intensity_factor, target_x, target_y):
    h, w, _ = image.shape

    x, y = np.meshgrid(np.arange(w), np.arange(h))
    x = x - target_x
    y = y - target_y

    # normalized radial distance from target pixel
    r = np.sqrt(x ** 2 + y ** 2) / np.sqrt(target_x ** 2 + target_y ** 2)

    r = r ** intensity_factor
    x_new = (x * r).astype(np.float32) + target_x
    y_new = (y * r).astype(np.float32) + target_y

    # for remap
    remap_map = np.stack((x_new, y_new), axis=-1)

    fisheye_image = cv2.remap(image, remap_map, None, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    return fisheye_image

# image1 is supposed to be the left part, image2 right
def stitch_images(image1, image2, homography_matrix):

    # def show_debug_image(title, image):
    #     plt.figure(figsize=(10, 10))
    #     if len(image.shape) == 3:
    #         plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    #     else:
    #         plt.imshow(image, cmap="gray")
    #     plt.title(title)
    #     plt.show()

    h1, w1, _ = image1.shape
    h2, w2, _ = image2.shape

    # max new canvas
    corners_img2 = np.float32([[0, 0], [w2, 0], [w2, h2], [0, h2]]).reshape(-1, 1, 2)
    transformed_corners_img2 = cv2.perspectiveTransform(corners_img2, homography_matrix)

    corners_combined = np.vstack((np.float32([[0, 0], [w1, 0], [w1, h1], [0, h1]]), transformed_corners_img2.reshape(-1, 2)))
    [x_min, y_min] = np.int32(corners_combined.min(axis=0))
    [x_max, y_max] = np.int32(corners_combined.max(axis=0))
    translation_dist = [-x_min, -y_min]

    print(f"Canvas dimensions: width={x_max - x_min}, height={y_max - y_min}")

    translation_matrix = np.array([[1, 0, translation_dist[0]], [0, 1, translation_dist[1]], [0, 0, 1]])
    homography_matrix = translation_matrix @ homography_matrix

    # warp image2
    canvas_width, canvas_height = x_max - x_min, y_max - y_min
    warped_image2 = cv2.warpPerspective(image2, homography_matrix, (canvas_width, canvas_height))

    # show_debug_image("2", warped_image2)

    panorama = np.zeros((canvas_height, canvas_width, 3), dtype=np.uint8)
    panorama[translation_dist[1]:translation_dist[1] + h1, translation_dist[0]:translation_dist[0] + w1] = image1

    # show_debug_image("1", panorama)

    # overlapping region
    overlap_mask1 = (panorama > 0).astype(np.uint8)
    overlap_mask2 = (warped_image2 > 0).astype(np.uint8)
    overlap_region = cv2.bitwise_and(overlap_mask1, overlap_mask2)

    overlap_indices = np.where(overlap_region[:, :, 0] > 0)
    top, left, bottom, right = min(overlap_indices[0]), min(overlap_indices[1]), max(overlap_indices[0]), max(overlap_indices[1])
    overlap_img1 = panorama[top:bottom + 1, left:right + 1]
    overlap_img2 = warped_image2[top:bottom + 1, left:right + 1]

    # optimal seam
    seam = algorithm(overlap_img1, overlap_img2)
    visualize_seam(overlap_img1, overlap_img2, seam)

    # blend reuslt
    for y, x in seam:
        # img1 on the left and img2 on the right
        overlap_img1[y, :x] = overlap_img1[y, :x]
        overlap_img1[y, x:] = overlap_img2[y, x:]

    panorama[top:bottom + 1, left:right + 1] = overlap_img1

    # add remaining non-overlapping part of image2
    warped_mask = (warped_image2 > 0).astype(np.uint8)
    non_overlap_mask = cv2.bitwise_and(warped_mask, cv2.bitwise_not(overlap_mask1))

    remaining_region = cv2.bitwise_and(warped_image2, warped_image2, mask=non_overlap_mask[:, :, 0])
    panorama = cv2.add(panorama, remaining_region)

    # # apply fisheye at stitch
    # overlap_center_x = (left + right) // 2
    # overlap_center_y = (top + bottom) // 2
    # width_of_stitched_images = x_max - x_min
    # fisheye_intensity_factor = width_of_stitched_images / 1000.0
    # panorama = apply_fisheye_effect(panorama, fisheye_intensity_factor, overlap_center_x, overlap_center_y)

    return panorama

def task5(image1_path, image2_path):
    image1 = cv2.imread(image1_path)
    image2 = cv2.imread(image2_path)
    
    homography_matrix, points_src, points_dst = find_manual_homography(image2, image1)
    print(homography_matrix)

    panorama = stitch_images(image1, image2, homography_matrix)

    # plt.figure(figsize=FIGSIZE)
    plt.imshow(cv2.cvtColor(panorama, cv2.COLOR_BGR2RGB))
    plt.title("transformed")
    plt.show()

    # cv2.imwrite('./task_5_stitched.jpg', panorama)
    
###############################################################################

# task 6 - task 5, but this time use SuperGlue to find matching points
def task6(image1_path, image2_path, npz_file_path):
    image1 = cv2.imread(image1_path)
    image2 = cv2.imread(image2_path)

    # superglue's output
    matches = np.load(npz_file_path)
    keypoints1 = matches["keypoints0"]
    keypoints2 = matches["keypoints1"]
    matches_indices = matches["matches"]

    points_src = keypoints1[matches_indices > -1]
    points_dst = keypoints2[matches_indices[matches_indices > -1]]
    
    homography_matrix = find_homography(points_src, points_dst)

    panorama = stitch_images(image1, image2, homography_matrix)

    plt.imshow(cv2.cvtColor(panorama, cv2.COLOR_BGR2RGB))
    plt.title("transformed")
    plt.show()
    
    # cv2.imwrite('./task_6_stitched.jpg', panorama)
    
###############################################################################

# task 7 - task6, but multiple images
def task7(image_paths, npz_paths):
    images = [cv2.imread(img_path) for img_path in image_paths]
    
    cumulative_homography = np.eye(3)
    panorama = images[0]
    print(f"init with {image_paths[0]} - {npz_paths[0]}...")
    for i in range(len(npz_paths)):
        print(f"now adding {image_paths[i+1]} - {npz_paths[i]}...")
        matches = np.load(f"dump_match_pairs/{npz_paths[i]}")
        keypoints1 = matches["keypoints0"]
        keypoints2 = matches["keypoints1"]
        matches_indices = matches["matches"]

        points_src = keypoints1[matches_indices > -1]
        points_dst = keypoints2[matches_indices[matches_indices > -1]]
    
        homography = find_homography(points_src, points_dst)

        cumulative_homography = cumulative_homography @ homography # because of distortion
        panorama = stitch_images(panorama, images[i + 1], cumulative_homography)

    plt.figure(figsize=(15, 10))
    plt.imshow(cv2.cvtColor(panorama, cv2.COLOR_BGR2RGB))
    plt.title("panorama")
    plt.show()

    # cv2.imwrite('./task_7_stitched.jpg', panorama)

###############################################################################

### main

calibration_img_path = "./calibration/img19.png"
stitch_images_list = [
    "./stitching/img1.png",
    "./stitching/img2.png",
    "./stitching/img3.png",
    "./stitching/img4.png",
    "./stitching/img5.png",
    "./stitching/img6.png",
    "./stitching/img7.png",
    "./stitching/img8.png",
    "./stitching/img9.png"
]

homography_matrix1 = np.array([
    [-0.19176677,  0.44194271,  0.16960285],
 [-0.10033174,  0.27322648,  0.66719743],
 [-0.0020141,   0.00281974,  0.45745322]
])
homography_matrix2 = np.array([
    [0.5, -0.2, 0],
    [0, 0.5, 0],
    [0, 0, 1.0]
])

stitch_images_list_task_7 = [
    "./stitching/img5.png",
    "./stitching/img4.png",
    "./stitching/img3.png",
    "./stitching/img2.png",
    "./stitching/img1.png",
]
npz_path_list = [
    "img4_img5_matches.npz",
    "img3_img4_matches.npz",
    "img2_img3_matches.npz",
    "img1_img2_matches.npz",
]

def task7_but_pairs_only():
    task6(stitch_images_list[1], stitch_images_list[0], "dump_match_pairs/img1_img2_matches.npz")
    task6(stitch_images_list[2], stitch_images_list[1], "dump_match_pairs/img1_img2_matches.npz")
    task6(stitch_images_list[3], stitch_images_list[2], "dump_match_pairs/img2_img3_matches.npz")
    task6(stitch_images_list[4], stitch_images_list[3], "dump_match_pairs/img3_img4_matches.npz")

###############################################################################

# tasks

# task1(calibration_img_path)

task2(calibration_img_path, homography_matrix2)
task3()
task4(stitch_images_list[0], stitch_images_list[4])

# task5(stitch_images_list[3], stitch_images_list[0]) # img1 and img4
task5(stitch_images_list[4], stitch_images_list[0]) # img1 and img5

task6(stitch_images_list[2], stitch_images_list[0], "dump_match_pairs/img1_img3_matches.npz")
# task6(stitch_images_list[5], stitch_images_list[2], "dump_match_pairs/img3_img6_matches.npz")
# task6(stitch_images_list[8], stitch_images_list[2], "dump_match_pairs/img3_img9_matches.npz")

# task7_but_pairs_only()
task7(stitch_images_list_task_7, npz_path_list)
