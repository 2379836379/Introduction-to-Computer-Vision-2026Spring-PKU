import numpy as np
from HM1_Convolve import Gaussian_filter, Sobel_filter_x, Sobel_filter_y
from utils import read_img, write_img

def compute_gradient_magnitude_direction(x_grad, y_grad):
    """
        The function you need to implement for Q2 a).
        Inputs:
            x_grad: array(float) 
            y_grad: array(float)
        Outputs:
            magnitude_grad: array(float)
            direction_grad: array(float) you may keep the angle of the gradient at each pixel
    """
    magnitude_grad = np.hypot(x_grad, y_grad)
    direction_grad = np.arctan2(y_grad, x_grad)
    return magnitude_grad, direction_grad 



def non_maximal_suppressor(grad_mag, grad_dir):
    
    """
        The function you need to implement for Q2 b).
        Inputs:
            grad_mag: array(float) 
            grad_dir: array(float)
        Outputs:
            output: array(float)
    """   
    x ,y =grad_mag.shape
    NMS_output = np.zeros((x,y))

    right = np.zeros((x,y))
    right[:,:-1] = grad_mag[:,1:]
    left = np.zeros((x,y))
    left[:,1:] = grad_mag[:,:-1]
    down = np.zeros((x,y))
    down[:-1,:] = grad_mag[1:,:]
    up = np.zeros((x,y))
    up[1:,:] = grad_mag[:-1,:]

    right_down = np.zeros((x,y))
    right_down[:-1,:-1] = grad_mag[1:,1:]
    right_up = np.zeros((x,y))
    right_up[1:,:-1] = grad_mag[:-1,1:]
    left_down = np.zeros((x,y))
    left_down[:-1,1:] = grad_mag[1:,:-1]
    left_up = np.zeros((x,y))
    left_up[1:,1:] = grad_mag[:-1,:-1]

    pi = np.pi
    max1 = (grad_mag>left)&(grad_mag>right)
    dir1 = ((grad_dir >= -pi/8) & (grad_dir < pi/8)) | (grad_dir >= 7*pi/8) | (grad_dir < -7*pi/8)
    max2 = (grad_mag>up)&(grad_mag>down)
    dir2 = ((grad_dir >= 3*pi/8) & (grad_dir < 5*pi/8)) | ((grad_dir >= -5*pi/8) & (grad_dir < -3*pi/8))
    max3 = (grad_mag>left_up)&(grad_mag>right_down)
    dir3 = ((grad_dir >= 5*pi/8) & (grad_dir < 7*pi/8)) | ((grad_dir >= -3*pi/8) & (grad_dir < -pi/8))
    max4 = (grad_mag>left_down)&(grad_mag>right_up)
    dir4 = ((grad_dir >= pi/8) & (grad_dir < 3*pi/8)) | ((grad_dir >= -7*pi/8) & (grad_dir < -5*pi/8))
    # y轴向下，向下为pi/2，向右为0，向上为- pi/2，向左为pi或- pi
    mask = (max1&dir1)|(max2&dir2)|(max3&dir4)|(max4&dir3)
    NMS_output = grad_mag*mask
    return NMS_output 
            


def hysteresis_thresholding(img) :
    """
        The function you need to implement for Q2 c).
        Inputs:
            img: array(float) 
        Outputs:
            output: array(float)
    """
    #you can adjust the parameters to fit your own implementation 
    low_ratio = 0.10
    high_ratio = 0.30
    row, col = img.shape
    img_above_zero = img[img>0]
    if img_above_zero.size == 0:
        return np.zeros((row, col))
    avg_mag = np.mean(img_above_zero)
    #high_threshold = avg_mag*high_ratio
    #low_threshold = avg_mag*low_ratio
    high_threshold = img.max()*high_ratio
    low_threshold = img.max()*low_ratio
    strong_x, strong_y = np.where(img>=high_threshold)
    output = np.zeros((row, col))
    stack = list(zip(strong_x, strong_y))
    visited = set()
    while stack:
        x, y = stack.pop()
        if(x, y) in visited:
            continue
        output[x, y] = img[x, y]
        for i in range(-1, 2):
            for j in range(-1, 2):
                if(i==0 and j==0):
                    continue
                if (x+i<0) or (x+i>=row) or (y+j<0) or (y+j>=col):
                    continue
                if (img[x+i, y+j]>=low_threshold) and ((x+i, y+j) not in visited):
                    stack.append((x+i, y+j))
                    output[x+i, y+j] = img[x+i, y+j]
        visited.add((x, y))
    return output 



if __name__=="__main__":

    #Load the input images
    input_img = read_img("Lenna.png")/255

    #Apply gaussian blurring
    blur_img = Gaussian_filter(input_img)

    x_grad = Sobel_filter_x(blur_img)
    y_grad = Sobel_filter_y(blur_img)

    #Compute the magnitude and the direction of gradient
    magnitude_grad, direction_grad = compute_gradient_magnitude_direction(x_grad, y_grad)

    #NMS
    NMS_output = non_maximal_suppressor(magnitude_grad, direction_grad)

    #Edge linking with hysteresis
    output_img = hysteresis_thresholding(NMS_output)
    
    write_img("result/HM1_Canny_result.png", output_img*255)
