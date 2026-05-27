import numpy as np
from utils import draw_save_plane_with_points, normalize


if __name__ == "__main__":


    np.random.seed(0)
    # load data, total 130 points inlcuding 100 inliers and 30 outliers
    # to simplify this problem, we provide the number of inliers and outliers here

    noise_points = np.loadtxt("HM1_ransac_points.txt")


    #RANSAC
    # Please formulate the palnace function as:  A*x+B*y+C*z+D=0     

    
    w = 100 / 130  
    p = 0.999
    s = 3  
    sample_time = int(np.ceil(np.log(1 - p) / np.log(1 - (w**s))))
    distance_threshold = 0.05


    N = noise_points.shape[0]
    indices = np.random.choice(N, size=(sample_time, 3), replace=True)
    sample = noise_points[indices]  # (T, 3, 3)

    # estimate the plane with sampled points group
    p1 = sample[:, 0, :]
    p2 = sample[:, 1, :]
    p3 = sample[:, 2, :]
    normal = np.cross(p2 - p1, p3 - p1)  
    norms = np.linalg.norm(normal, axis=1)  
    valid = norms > 1e-12  
    normal_unit = np.zeros_like(normal)
    normal_unit[valid] = normal[valid] / norms[valid, None]
    D = np.zeros(sample_time)
    D[valid] = -(normal_unit[valid, 0] * p1[valid, 0] +
                 normal_unit[valid, 1] * p1[valid, 1] +
                 normal_unit[valid, 2] * p1[valid, 2]) 

    #evaluate inliers (with point-to-plance distance < distance_threshold)
    distance = np.abs(normal_unit @ noise_points.T + D[:, np.newaxis])
    distance[~valid] = np.inf
    inliers_mask = distance < distance_threshold  
    inlier_counts = np.sum(inliers_mask, axis=1)  
    best_idx = np.argmax(inlier_counts)
    best_inliers = noise_points[inliers_mask[best_idx]]  

    # minimize the sum of squared perpendicular distances of all inliers with least-squared method 
    centroid = np.mean(best_inliers, axis=0)
    X = best_inliers - centroid
    U, S, Vt = np.linalg.svd(X)
    normal = Vt[-1]          
    D = -normal @ centroid
    pf = np.array([normal[0], normal[1], normal[2], D]) 

    # draw the estimated plane with points and save the results 
    # check the utils.py for more details
    # pf: [A,B,C,D] contains the parameters of palnace function  A*x+B*y+C*z+D=0  
    pf = normalize(pf)
    draw_save_plane_with_points(pf, noise_points,"result/HM1_RANSAC_fig.png") 
    np.savetxt("result/HM1_RANSAC_plane.txt", pf)
    np.savetxt('result/HM1_RANSAC_sample_time.txt', np.array([sample_time]))
