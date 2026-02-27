
#include "cuda_runtime.h"
#include "device_launch_parameters.h"
#include <windows.h>
#include <fstream>
#include <iostream>

#include <stdio.h>
#include <vector>
#include <chrono>
#include <string>
#include <sstream>

#ifdef __INTELLISENSE__
#define KERNEL_SIZE(...)
#else
#define KERNEL_SIZE(...) <<<__VA_ARGS__>>>
#endif

#ifdef _DEBUG
#define cudaCheckError(e) {                                         \
    if(e!=cudaSuccess) {                                            \
        printf("Cuda failure %s:%d: '%s'\n",__FILE__,__LINE__,      \
               cudaGetErrorString(e));                              \
        exit(EXIT_FAILURE);                                         \
    }                                                               \
}
#define cudaCheckErrorGoto(e, gt) {                                 \
    if (e != cudaSuccess) {                                         \
        printf("Cuda failure %s:%d: '%s'\n",__FILE__,__LINE__,      \
               cudaGetErrorString(e));                              \
        goto gt;                                                    \
    }                                                               \
}
#else
#define cudaCheckError()
#endif

bool g_IsRunning = true;
// up, down, left, right, zoom in, zoom out
bool g_Input[6] = { false, false, false, false, false, false };
double g_CenterX = 0.;
double g_CenterY = 0.;
double g_Scale = 1.;

LRESULT CALLBACK WndProc(_In_ HWND hWnd, _In_ UINT message, _In_ WPARAM wParam, _In_ LPARAM lParam);

cudaError_t mandelbrot(uint8_t* image, uint32_t imageDimX, uint32_t imageDimY, double centerX, double centerY, double scale, bool rgb = true);

cudaError_t makeHistogram(uint8_t* image, uint32_t** hist, uint32_t imageDimX, uint32_t imageDimY);

__device__ void mandelbrotIt(double& x, double& y, int& it, int maxIt, double xScaled, double yScaled)
{
    while (x * x + y * y < 4.0 && it < maxIt)
    {
        double xTemp = x * x - y * y + xScaled;
        y = 2.0 * x * y + yScaled;
        x = xTemp;
        ++it;
    }
}

__global__ void mandelbrotKernel(uint8_t* imageData)
{
    int px = blockIdx.x * blockDim.x + threadIdx.x;
    int py = blockIdx.y * blockDim.y + threadIdx.y;

    double xScaled = (double(px) / double(gridDim.x * blockDim.x)) * 2.47 - 2.0; // scale to -2.0 to 0.47
    double yScaled = (double(py) / double(gridDim.y * blockDim.y)) * 2.24 - 1.12;  // scale to -1.12 to 1.12

    double x = 0.0;
    double y = 0.0;

    int it = 0;
    constexpr int maxIt = 255;

    mandelbrotIt(x, y, it, maxIt, xScaled, yScaled);

    imageData[int(py * gridDim.x * blockDim.x + px)] = uint8_t(it);
}

__global__ void mandelbrotRGBKernel(uint8_t* imageData, int dimX, int dimY, double centerX, double centerY, double scale)
{
    int px = blockIdx.x * blockDim.x + threadIdx.x;
    int py = blockIdx.y * blockDim.y + threadIdx.y;

    int width = gridDim.x * blockDim.x;
    int height = gridDim.y * blockDim.y;

    double xScaled = centerX + ((double(px) / double(width)) * 2.47 - 2.0) * scale; // scale to -2.0 to 0.47
    double yScaled = centerY + ((double(py) / double(height)) * 2.24 - 1.12) * scale;  // scale to -1.12 to 1.12

    double x = 0.0;
    double y = 0.0;

    int it = 0;
    constexpr int maxIt = 255;

    mandelbrotIt(x, y, it, maxIt, xScaled, yScaled);

    int idx = (py * width + px) * 3;
    if (it == maxIt)
    {
        imageData[idx + 0] = 0;
        imageData[idx + 1] = 0;
        imageData[idx + 2] = 0;
        return;
    }
    uint8_t r = it % 8 * 32;
    uint8_t g = it % 16 * 16;
    uint8_t b = it % 32 * 8;

    imageData[idx + 0] = r;
    imageData[idx + 1] = g;
    imageData[idx + 2] = b;
}

__global__ void makeHistogramKernel(uint8_t* imageData, uint32_t* globalHist, uint32_t dimX, uint32_t dimY)
{
    uint32_t dataIdx = blockIdx.x * blockDim.x + threadIdx.x;

    __shared__ uint32_t localHist[256];

    while (threadIdx.x < 1)
    {
        for (int i = 0; i < 256; ++i)
            localHist[i] = 0;
    }
    __syncthreads();

    atomicAdd(localHist + imageData[dataIdx], 1);

    __syncthreads();

    while (threadIdx.x < 1)
    {
        for (int i = 0; i < 256; ++i)
            atomicAdd(globalHist + i, localHist[i]);
    }
}

void CopyToScreen(HWND hwnd, uint8_t* data, int width, int height)
{
    HDC hdc = GetDC(hwnd);

    BITMAPINFO bmi = {};
    bmi.bmiHeader.biSize = sizeof(BITMAPINFOHEADER);
    bmi.bmiHeader.biWidth = width;
    bmi.bmiHeader.biHeight = -height;  // top-down
    bmi.bmiHeader.biPlanes = 1;
    bmi.bmiHeader.biBitCount = 24;     // 3 bytes per pixel
    bmi.bmiHeader.biCompression = BI_RGB;

    SetDIBitsToDevice(
        hdc,
        0, 0,
        width,
        height,
        0, 0,
        0,
        height,
        data,
        &bmi,
        DIB_RGB_COLORS
    );

    ReleaseDC(hwnd, hdc);
}

uint8_t* readPpmFile(std::string path)
{
    std::ifstream file(path, std::ios_base::binary);
    char format[3]{};
    char dims[10]{};
    char channelRes[4]{};
    file.read(format, 3);
    file.read(dims, 10);
    file.read(channelRes, 4);

    uint8_t* data = new uint8_t[4096 * 4096];
    file.read((char*)data, 4096 * 4096);
    return data;
}

int readPGMImage(const char* filename, char* magicNumber, unsigned int* pwidth, \
                 unsigned int* pheight, unsigned int* pmaxValue, unsigned char** ppixels)
{
    int i, j;
    int pix;
    unsigned char pixel;
    unsigned char* tabpixels;
    int res;
    FILE* pgmfile = fopen(filename, "rb");
    fscanf(pgmfile, "%s", magicNumber);
    fscanf(pgmfile, "%d", pwidth);
    fscanf(pgmfile, "%d", pheight);
    fscanf(pgmfile, "%d", pmaxValue);
    printf("Type=%s Largeur=%d, Hauteur=%d,Val.\ max=%d\n", magicNumber, *pwidth, *pheight, *pmaxValue);
    tabpixels = (uint8_t*)malloc((*pwidth) * (*pheight) * sizeof(unsigned char));
    if (tabpixels == NULL) return -1;
    if (magicNumber[1] == '2')
    { //Format ASCII
        for (i = 0; i < (*pheight); ++i)
            for (j = 0; j < (*pwidth); ++j)
            {
                fscanf(pgmfile, "%d", &pix);
                pixel = pix;
                *(tabpixels + (*pwidth * i) + j) = pixel;
            }
    }
    else
    {
        fgetc(pgmfile);// il y a un \n
        for (i = 0; i < (*pheight); ++i)
        {
            for (j = 0; j < (*pwidth); ++j)
            {
                res = fread(&pixel, 1, 1, pgmfile);
                *(tabpixels + (*pwidth * i) + j) = pixel;
            }
        }
        *ppixels = tabpixels;
        fclose(pgmfile);
        return 1;
    }
}

int main()
{
    constexpr int imageDim = 4096;
    uint8_t* image = new uint8_t[imageDim * imageDim]{};
    cudaDeviceProp prop{};
    cudaCheckError(cudaGetDeviceProperties(&prop, 0));
    std::cout << prop.sharedMemPerBlock << std::endl;
    std::cout << prop.maxThreadsPerBlock << std::endl;
    //cudaTextureDesc
    //cudaResourceDesc

    WNDCLASSEX wcex = {};
    wcex.cbSize = sizeof(WNDCLASSEX);
    wcex.style = CS_HREDRAW | CS_VREDRAW;
    wcex.lpfnWndProc = WndProc;
    wcex.cbClsExtra = 0;
    wcex.cbWndExtra = 0;
    wcex.hCursor = LoadCursor(NULL, IDC_ARROW);
    wcex.hbrBackground = NULL;
    wcex.lpszMenuName = NULL;
    wcex.lpszClassName = "MandelbrotWindowClass";

    if (!RegisterClassEx(&wcex))
    {
        fprintf(stderr, "Failed to register window class!\n");
        return 1;
    }

    constexpr int windowSize = 1024;
    HWND hWnd = CreateWindowEx(0, "MandelbrotWindowClass", "Mandelbrot Set",
                               WS_OVERLAPPEDWINDOW, CW_USEDEFAULT, CW_USEDEFAULT, windowSize, windowSize,
                               NULL, NULL, GetModuleHandle(NULL), NULL);

    ShowWindow(hWnd, SW_SHOW);

    // Add vectors in parallel.
    cudaCheckError(mandelbrot(image, imageDim, imageDim, 0., 0., 1., false));

    // cudaDeviceReset must be called before exiting in order for profiling and
    // tracing tools such as Nsight and Visual Profiler to show complete traces.
    cudaCheckError(cudaDeviceReset());

    std::ofstream ofs("mandelbrot.ppm", std::ios::binary);

    ofs << "P5\n" << imageDim << " " << imageDim << "\n255\n";
    for (unsigned int j = 0; j < imageDim; ++j)
        ofs.write(reinterpret_cast<const char*>(&image[j * imageDim]), imageDim);

    ofs.close();
    delete[] image;

    char* magicNum = new char[2];
    uint32_t width, height, maxValue;
    uint8_t* data;
    readPGMImage("mandelbrot.ppm", magicNum, &width, &height, &maxValue, &data);

    double time = 0.;
    std::chrono::steady_clock::time_point startTime = std::chrono::steady_clock::now();
    uint32_t hist[256]{};
    for (int i = 0; i < width * height; ++i)
        ++hist[data[i]];
    std::chrono::steady_clock::time_point currentTime = std::chrono::steady_clock::now();
    time = std::chrono::duration_cast<std::chrono::milliseconds>(currentTime - startTime).count() / 1000.0;

    std::cout << "CPU time: " << time << std::endl;
    //uint8_t* data = readPpmFile("mandelbrot.ppm");

    MSG msg{};
    std::vector<uint8_t> screenBuffer(windowSize * windowSize * 3);

    while (WM_QUIT != msg.message)
    {
        PeekMessage(&msg, NULL, 0, 0, PM_REMOVE);
        // if there is a message, process it
        if (msg.message != 0)
        {
            TranslateMessage(&msg);
            DispatchMessage(&msg);
        }
        // process input
        if (g_Input[0])
            g_CenterY -= 0.05 * g_Scale;
        if (g_Input[1])
            g_CenterY += 0.05 * g_Scale;
        if (g_Input[2])
            g_CenterX -= 0.05 * g_Scale;
        if (g_Input[3])
            g_CenterX += 0.05 * g_Scale;
        if (g_Input[4])
            g_Scale *= 0.9;
        if (g_Input[5])
            g_Scale *= 1.1;
        // update time
        mandelbrot(screenBuffer.data(), windowSize, windowSize, g_CenterX, g_CenterY, g_Scale);
        CopyToScreen(hWnd, screenBuffer.data(), windowSize, windowSize);
        std::stringstream ss;
        ss << "x: " << g_CenterX << ", y: " << g_CenterY << ", scale: " << g_Scale;
        SetWindowText(hWnd, TEXT(ss.str().c_str()));
    }

    return 0;
}

// Helper function for using CUDA to add vectors in parallel.
cudaError_t mandelbrot(uint8_t* image, uint32_t imageDimX, uint32_t imageDimY, double centerX, double centerY, double scale, bool rgb)
{
    uint8_t* devImage = 0;

    dim3 threadsPerBlock(32, 32);
    dim3 numBlocks((imageDimX + threadsPerBlock.x - 1) / threadsPerBlock.x,
                   (imageDimY + threadsPerBlock.y - 1) / threadsPerBlock.y);

    cudaCheckErrorGoto(cudaSetDevice(0), Error);

    cudaEvent_t start, stop;
    cudaCheckErrorGoto(cudaEventCreate(&start), Error);
    cudaCheckErrorGoto(cudaEventCreate(&stop), Error);

    cudaEventRecord(start, 0);

    size_t imgSize;
    if (rgb)
        imgSize = imageDimX * imageDimY * 3 * sizeof(uint8_t);
    else
        imgSize = imageDimX * imageDimY * sizeof(uint8_t);

    cudaCheckErrorGoto(cudaMalloc((void**)&devImage, imgSize), Error);

    // Launch a kernel on the GPU with one thread for each element.
    if (rgb)
        mandelbrotRGBKernel KERNEL_SIZE(numBlocks, threadsPerBlock)(devImage, imageDimX, imageDimY, centerX, centerY, scale);
    else
        mandelbrotKernel KERNEL_SIZE(numBlocks, threadsPerBlock)(devImage);

    // Check for any errors launching the kernel
    cudaCheckErrorGoto(cudaGetLastError(), Error);

    // Copy output vector from GPU buffer to host memory.
    cudaCheckErrorGoto(cudaMemcpy(image, devImage, imgSize, cudaMemcpyDeviceToHost), Error);

    cudaCheckErrorGoto(cudaEventRecord(stop, 0), Error);
    cudaCheckErrorGoto(cudaEventSynchronize(stop), Error);

    cudaCheckErrorGoto(cudaDeviceSynchronize(), Error);

    float elapsedTime;
    cudaCheckErrorGoto(cudaEventElapsedTime(&elapsedTime, start, stop), Error);

    std::cout << "Time to generate mandelbrot set: " << elapsedTime << " ms" << std::endl;

Error:
    cudaFree(devImage);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    return cudaGetLastError();
}

cudaError_t makeHistogram(uint8_t* image, uint32_t** hist, uint32_t imageDimX, uint32_t imageDimY)
{
    *hist = new uint32_t[256]{};
    uint8_t* imageDev{};
    uint32_t* histDev{};
    size_t imgSize = imageDimX * imageDimY * sizeof(uint8_t);

    dim3 threadsPerBlock(1024, 1, 1);
    dim3 numBlocks(imageDimY * imageDimX / 1024);

    cudaCheckErrorGoto(cudaSetDevice(0), Error);

    cudaEvent_t start, stop;
    cudaCheckErrorGoto(cudaEventCreate(&start), Error);
    cudaCheckErrorGoto(cudaEventCreate(&stop), Error);

    cudaCheckErrorGoto(cudaEventRecord(start, 0), Error);

    cudaCheckErrorGoto(cudaMalloc(&imageDev, imgSize), Error);
    cudaCheckErrorGoto(cudaMalloc(&histDev, 256), Error);
    cudaCheckErrorGoto(cudaMemset(histDev, 0, 256), Error);

    cudaCheckErrorGoto(cudaMemcpy(imageDev, image, imgSize, cudaMemcpyHostToDevice), Error);

    makeHistogramKernel KERNEL_SIZE(numBlocks, threadsPerBlock) (imageDev, histDev, imageDimX, imageDimY);

    cudaCheckErrorGoto(cudaGetLastError(), Error);

    cudaCheckErrorGoto(cudaMemcpy(*hist, histDev, 256, cudaMemcpyDeviceToHost), Error);

    cudaCheckErrorGoto(cudaEventRecord(stop, 0), Error);
    cudaCheckErrorGoto(cudaEventSynchronize(stop), Error);

    cudaCheckErrorGoto(cudaDeviceSynchronize(), Error);

    float elapsedTime;
    cudaCheckErrorGoto(cudaEventElapsedTime(&elapsedTime, start, stop), Error);

    std::cout << "Time to generate mandelbrot set: " << elapsedTime << " ms" << std::endl;

Error:
    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    return cudaGetLastError();
}

LRESULT CALLBACK WndProc(_In_ HWND hWnd, _In_ UINT message, _In_ WPARAM wParam, _In_ LPARAM lParam)
{
    switch (message)
    {
    case WM_PAINT:
    {

        break;
    }
    case WM_DESTROY:
    {
        PostQuitMessage(0);
        g_IsRunning = false;
        break;
    }
    case WM_KEYDOWN:
    {
        switch (wParam)
        {
        case VK_UP:
        case 0x57:
            g_Input[0] = true;
            break;
        case VK_DOWN:
        case 0x53:
            g_Input[1] = true;
            break;
        case VK_LEFT:
        case 0x41:
            g_Input[2] = true;
            break;
        case VK_RIGHT:
        case 0x44:
            g_Input[3] = true;
            break;
        case 0x49:
            g_Input[4] = true;
            break;
        case 0x4F:
            g_Input[5] = true;
            break;
        }
        break;
    }
    case WM_KEYUP:
    {
        switch (wParam)
        {
        case VK_UP:
        case 0x57:
            g_Input[0] = false;
            break;
        case VK_DOWN:
        case 0x53:
            g_Input[1] = false;
            break;
        case VK_LEFT:
        case 0x41:
            g_Input[2] = false;
            break;
        case VK_RIGHT:
        case 0x44:
            g_Input[3] = false;
            break;
        case 0x49:
            g_Input[4] = false;
            break;
        case 0x4F:
            g_Input[5] = false;
            break;
        }
        break;
    }
    //case WM_MOUSEWHEEL:
    //{
    //    int zDelta = GET_WHEEL_DELTA_WPARAM(wParam);
    //    if (zDelta > 0)
    //        g_Scale *= 0.9;
    //    else
    //        g_Scale *= 1.1;
    //    break;
    //}
    default:
        break;
    }
    return DefWindowProc(hWnd, message, wParam, lParam);
}
