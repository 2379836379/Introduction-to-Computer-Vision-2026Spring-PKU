import numpy as np
from utils import read_img, write_img

def padding(img, padding_size, type):
    """
        The function you need to implement for Q1 a).
        Inputs:
            img: array(float)
            padding_size: int
            type: str, zeroPadding/replicatePadding
        Outputs:
            padding_img: array(float)
    """
    row, col = img.shape
    padding_img = np.zeros((row+2*padding_size, col+2*padding_size))
    padding_img[padding_size:padding_size+row, padding_size:padding_size+col] = img
    if type=="zeroPadding":
        return padding_img
    elif type=="replicatePadding":
        padding_img[:padding_size, padding_size:padding_size+col] = img[0, :]
        padding_img[-padding_size:, padding_size:padding_size+col] = img[-1, :]
        padding_img[:, :padding_size] = padding_img[:, padding_size:padding_size+1]
        padding_img[:, -padding_size:] = padding_img[:, padding_size+col-1:padding_size+col]
        return padding_img


def convol_with_Toeplitz_matrix(img, kernel):
    """
        The function you need to implement for Q1 b).
        Inputs:
            img: array(float) 6*6
            kernel: array(float) 3*3
        Outputs:
            output: array(float)
    """
    #zero padding
    # flip kernel for true convolution
    kernel = np.flip(kernel, (0, 1))
    row, col = img.shape
    padding_img = padding(img, 1, "zeroPadding")
    row_p, col_p = padding_img.shape
    row_k, col_k = kernel.shape
    padding_img_flat = padding_img.reshape(row_p*col_p)
    kernel_flat = kernel.reshape(-1)
    # 第i个结果对应k*k的左上角
    x = np.repeat(np.arange(row), col)  
    y = np.tile(np.arange(col), row)   
    # kernel行列索引
    kx = np.repeat(np.arange(row_k), col_k) 
    ky = np.tile(np.arange(col_k), row_k)   
    # toeplitz行列索引
    rows = np.repeat(np.arange(row*col), row_k*col_k)  
    cols = ((x.repeat(row_k*col_k) + np.tile(kx,row*col)) * col_p + 
            (y.repeat(row_k*col_k) + np.tile(ky, row*col))) 
    #build the Toeplitz matrix and compute convolution
    toeplitz = np.zeros((row*col, row_p*col_p))
    toeplitz[rows, cols] = np.tile(kernel_flat, row*col)
    output_flat = toeplitz @ padding_img_flat
    output = output_flat.reshape(row, col)
    return output


def convolve(img, kernel):
    """
        The function you need to implement for Q1 c).
        Inputs:
            img: array(float)
            kernel: array(float)
        Outputs:
            output: array(float)
    """
    
    #build the sliding-window convolution here
    row, col = img.shape
    row_k, col_k = kernel.shape
    row_out = row - row_k + 1
    col_out = col - col_k + 1
    # flip kernel for true convolution
    kernel_flat = np.flip(kernel, (0, 1)).reshape(-1)
    image_flat = img.reshape(-1)
    # kernel索引
    kx, ky = np.meshgrid(np.arange(row_k), np.arange(col_k), indexing='ij')
    kx = kx.flatten()
    ky = ky.flatten()
    # 窗口左上角索引
    x, y = np.meshgrid(np.arange(row_out), np.arange(col_out), indexing='ij')
    x = x.flatten()
    y = y.flatten()
    # 窗口内全部索引 (row_k*col_k, row_out*col_out)
    rows = kx[:, None] + x[None, :]  
    cols = ky[:, None] + y[None, :]
    index = rows*col + cols
    index_flat = index.flatten()
    im2col = (image_flat[index_flat]).reshape(row_k*col_k, row_out*col_out)
    out_flat = kernel_flat @ im2col  
    output = out_flat.reshape(row_out, col_out)
    return output


def Gaussian_filter(img):
    padding_img = padding(img, 1, "zeroPadding")
    gaussian_kernel = np.array([[1/16,1/8,1/16],[1/8,1/4,1/8],[1/16,1/8,1/16]])
    output = convolve(padding_img, gaussian_kernel)
    return output

def Sobel_filter_x(img):
    padding_img = padding(img, 1, "replicatePadding")
    sobel_kernel_x = np.array([[-1,0,1],[-2,0,2],[-1,0,1]])
    output = convolve(padding_img, sobel_kernel_x)
    return output

def Sobel_filter_y(img):
    padding_img = padding(img, 1, "replicatePadding")
    sobel_kernel_y = np.array([[-1,-2,-1],[0,0,0],[1,2,1]])
    output = convolve(padding_img, sobel_kernel_y)
    return output



if __name__=="__main__":

    np.random.seed(111)
    input_array=np.random.rand(6,6)
    input_kernel=np.random.rand(3,3)


    # task1: padding
    zero_pad =  padding(input_array,1,"zeroPadding")
    np.savetxt("result/HM1_Convolve_zero_pad.txt",zero_pad)

    replicate_pad = padding(input_array,1,"replicatePadding")
    np.savetxt("result/HM1_Convolve_replicate_pad.txt",replicate_pad)


    #task 2: convolution with Toeplitz matrix
    result_1 = convol_with_Toeplitz_matrix(input_array, input_kernel)
    np.savetxt("result/HM1_Convolve_result_1.txt", result_1)

    #task 3: convolution with sliding-window
    result_2 = convolve(input_array, input_kernel)
    np.savetxt("result/HM1_Convolve_result_2.txt", result_2)

    #task 4/5: Gaussian filter and Sobel filter
    input_img = read_img("Lenna.png")/255

    img_gadient_x = Sobel_filter_x(input_img)
    img_gadient_y = Sobel_filter_y(input_img)
    img_blur = Gaussian_filter(input_img)

    write_img("result/HM1_Convolve_img_gadient_x.png", img_gadient_x*255)
    write_img("result/HM1_Convolve_img_gadient_y.png", img_gadient_y*255)
    write_img("result/HM1_Convolve_img_blur.png", img_blur*255)




    
