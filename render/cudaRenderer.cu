#include <thrust/device_vector.h>
#include <thrust/sort.h>
#include <thrust/sequence.h>
#include <thrust/gather.h>
#include <thrust/execution_policy.h>

#include <string>
#include <algorithm>
#include <math.h>
#include <stdio.h>
#include <vector>

#include <cuda.h>
#include <cuda_runtime.h>
#include <driver_functions.h>

#include "circleBoxTest.cu_inl"
#include "cudaRenderer.h"
#include "image.h"
#include "noise.h"
#include "sceneLoader.h"
#include "util.h"

////////////////////////////////////////////////////////////////////////////////////////
// Putting all the cuda kernels here
///////////////////////////////////////////////////////////////////////////////////////

struct TouchCircle
{
    float3 pos_radius;
    float3 colour;
};

constexpr size_t MAX_SIZE = 1024;
constexpr size_t BLOCK_SIZE = 32;
constexpr ushort MAX_CIRCLES_PER_BLOCK = 1000;
constexpr size_t N_BLOCKS = (MAX_SIZE / BLOCK_SIZE) * (MAX_SIZE / BLOCK_SIZE);
#define myAssert(expr) do { if(!(expr)) { printf("Assert at %s:%d", __FILE__, __LINE__); abort(); } } while(0)

struct GlobalConstants {

    SceneName sceneName;

    int numCircles;
    float* position;
    float* velocity;
    float* color;
    float* radius;

    int imageWidth;
    int imageHeight;
    float* imageData;

    ushort* touchCirclesCount;
    TouchCircle* touchCircles;
};

// Global variable that is in scope, but read-only, for all cuda
// kernels.  The __constant__ modifier designates this variable will
// be stored in special "constant" memory on the GPU. (we didn't talk
// about this type of memory in class, but constant memory is a fast
// place to put read-only variables).
__constant__ GlobalConstants cuConstRendererParams;

// read-only lookup tables used to quickly compute noise (needed by
// advanceAnimation for the snowflake scene)
__constant__ int    cuConstNoiseYPermutationTable[256];
__constant__ int    cuConstNoiseXPermutationTable[256];
__constant__ float  cuConstNoise1DValueTable[256];

// color ramp table needed for the color ramp lookup shader
#define COLOR_MAP_SIZE 5
__constant__ float  cuConstColorRamp[COLOR_MAP_SIZE][3];


// including parts of the CUDA code from external files to keep this
// file simpler and to seperate code that should not be modified
#include "noiseCuda.cu_inl"
#include "lookupColor.cu_inl"


// kernelClearImageSnowflake -- (CUDA device code)
//
// Clear the image, setting the image to the white-gray gradation that
// is used in the snowflake image
__global__ void kernelClearImageSnowflake() {

    int imageX = blockIdx.x * blockDim.x + threadIdx.x;
    int imageY = blockIdx.y * blockDim.y + threadIdx.y;

    int width = cuConstRendererParams.imageWidth;
    int height = cuConstRendererParams.imageHeight;

    if (imageX >= width || imageY >= height)
        return;

    int offset = 4 * (imageY * width + imageX);
    float shade = .4f + .45f * static_cast<float>(height-imageY) / height;
    float4 value = make_float4(shade, shade, shade, 1.f);

    // write to global memory: As an optimization, I use a float4
    // store, that results in more efficient code than if I coded this
    // up as four seperate fp32 stores.
    *(float4*)(&cuConstRendererParams.imageData[offset]) = value;
}

// kernelClearImage --  (CUDA device code)
//
// Clear the image, setting all pixels to the specified color rgba
__global__ void kernelClearImage(float r, float g, float b, float a) {

    int imageX = blockIdx.x * blockDim.x + threadIdx.x;
    int imageY = blockIdx.y * blockDim.y + threadIdx.y;

    int width = cuConstRendererParams.imageWidth;
    int height = cuConstRendererParams.imageHeight;

    if (imageX >= width || imageY >= height)
        return;

    int offset = 4 * (imageY * width + imageX);
    float4 value = make_float4(r, g, b, a);

    // write to global memory: As an optimization, I use a float4
    // store, that results in more efficient code than if I coded this
    // up as four seperate fp32 stores.
    *(float4*)(&cuConstRendererParams.imageData[offset]) = value;
}

// kernelAdvanceFireWorks
// 
// Update the position of the fireworks (if circle is firework)
__global__ void kernelAdvanceFireWorks() {
    const float dt = 1.f / 60.f;
    const float pi = 3.14159;
    const float maxDist = 0.25f;

    float* velocity = cuConstRendererParams.velocity;
    float* position = cuConstRendererParams.position;
    float* radius = cuConstRendererParams.radius;

    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= cuConstRendererParams.numCircles)
        return;

    if (0 <= index && index < NUM_FIREWORKS) { // firework center; no update 
        return;
    }

    // determine the fire-work center/spark indices
    int fIdx = (index - NUM_FIREWORKS) / NUM_SPARKS;
    int sfIdx = (index - NUM_FIREWORKS) % NUM_SPARKS;

    int index3i = 3 * fIdx;
    int sIdx = NUM_FIREWORKS + fIdx * NUM_SPARKS + sfIdx;
    int index3j = 3 * sIdx;

    float cx = position[index3i];
    float cy = position[index3i+1];

    // update position
    position[index3j] += velocity[index3j] * dt;
    position[index3j+1] += velocity[index3j+1] * dt;

    // fire-work sparks
    float sx = position[index3j];
    float sy = position[index3j+1];

    // compute vector from firework-spark
    float cxsx = sx - cx;
    float cysy = sy - cy;

    // compute distance from fire-work 
    float dist = sqrt(cxsx * cxsx + cysy * cysy);
    if (dist > maxDist) { // restore to starting position 
        // random starting position on fire-work's rim
        float angle = (sfIdx * 2 * pi)/NUM_SPARKS;
        float sinA = sin(angle);
        float cosA = cos(angle);
        float x = cosA * radius[fIdx];
        float y = sinA * radius[fIdx];

        position[index3j] = position[index3i] + x;
        position[index3j+1] = position[index3i+1] + y;
        position[index3j+2] = 0.0f;

        // travel scaled unit length 
        velocity[index3j] = cosA/5.0;
        velocity[index3j+1] = sinA/5.0;
        velocity[index3j+2] = 0.0f;
    }
}

// kernelAdvanceHypnosis   
//
// Update the radius/color of the circles
__global__ void kernelAdvanceHypnosis() { 
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= cuConstRendererParams.numCircles) 
        return; 

    float* radius = cuConstRendererParams.radius; 

    float cutOff = 0.5f;
    // place circle back in center after reaching threshold radisus 
    if (radius[index] > cutOff) { 
        radius[index] = 0.02f; 
    } else { 
        radius[index] += 0.01f; 
    }   
}   


// kernelAdvanceBouncingBalls
// 
// Update the positino of the balls
__global__ void kernelAdvanceBouncingBalls() { 
    const float dt = 1.f / 60.f;
    const float kGravity = -2.8f; // sorry Newton
    const float kDragCoeff = -0.8f;
    const float epsilon = 0.001f;

    int index = blockIdx.x * blockDim.x + threadIdx.x; 
   
    if (index >= cuConstRendererParams.numCircles) 
        return; 

    float* velocity = cuConstRendererParams.velocity; 
    float* position = cuConstRendererParams.position; 

    int index3 = 3 * index;
    // reverse velocity if center position < 0
    float oldVelocity = velocity[index3+1];
    float oldPosition = position[index3+1];

    if (oldVelocity == 0.f && oldPosition == 0.f) { // stop-condition 
        return;
    }

    if (position[index3+1] < 0 && oldVelocity < 0.f) { // bounce ball 
        velocity[index3+1] *= kDragCoeff;
    }

    // update velocity: v = u + at (only along y-axis)
    velocity[index3+1] += kGravity * dt;

    // update positions (only along y-axis)
    position[index3+1] += velocity[index3+1] * dt;

    if (fabsf(velocity[index3+1] - oldVelocity) < epsilon
        && oldPosition < 0.0f
        && fabsf(position[index3+1]-oldPosition) < epsilon) { // stop ball 
        velocity[index3+1] = 0.f;
        position[index3+1] = 0.f;
    }
}

// kernelAdvanceSnowflake -- (CUDA device code)
//
// move the snowflake animation forward one time step.  Updates circle
// positions and velocities.  Note how the position of the snowflake
// is reset if it moves off the left, right, or bottom of the screen.
__global__ void kernelAdvanceSnowflake() {

    int index = blockIdx.x * blockDim.x + threadIdx.x;

    if (index >= cuConstRendererParams.numCircles)
        return;

    const float dt = 1.f / 60.f;
    const float kGravity = -1.8f; // sorry Newton
    const float kDragCoeff = 2.f;

    int index3 = 3 * index;

    float* positionPtr = &cuConstRendererParams.position[index3];
    float* velocityPtr = &cuConstRendererParams.velocity[index3];

    // loads from global memory
    float3 position = *((float3*)positionPtr);
    float3 velocity = *((float3*)velocityPtr);

    // hack to make farther circles move more slowly, giving the
    // illusion of parallax
    float forceScaling = fmin(fmax(1.f - position.z, .1f), 1.f); // clamp

    // add some noise to the motion to make the snow flutter
    float3 noiseInput;
    noiseInput.x = 10.f * position.x;
    noiseInput.y = 10.f * position.y;
    noiseInput.z = 255.f * position.z;
    float2 noiseForce = cudaVec2CellNoise(noiseInput, index);
    noiseForce.x *= 7.5f;
    noiseForce.y *= 5.f;

    // drag
    float2 dragForce;
    dragForce.x = -1.f * kDragCoeff * velocity.x;
    dragForce.y = -1.f * kDragCoeff * velocity.y;

    // update positions
    position.x += velocity.x * dt;
    position.y += velocity.y * dt;

    // update velocities
    velocity.x += forceScaling * (noiseForce.x + dragForce.y) * dt;
    velocity.y += forceScaling * (kGravity + noiseForce.y + dragForce.y) * dt;

    float radius = cuConstRendererParams.radius[index];

    // if the snowflake has moved off the left, right or bottom of
    // the screen, place it back at the top and give it a
    // pseudorandom x position and velocity.
    if ( (position.y + radius < 0.f) ||
         (position.x + radius) < -0.f ||
         (position.x - radius) > 1.f)
    {
        noiseInput.x = 255.f * position.x;
        noiseInput.y = 255.f * position.y;
        noiseInput.z = 255.f * position.z;
        noiseForce = cudaVec2CellNoise(noiseInput, index);

        position.x = .5f + .5f * noiseForce.x;
        position.y = 1.35f + radius;

        // restart from 0 vertical velocity.  Choose a
        // pseudo-random horizontal velocity.
        velocity.x = 2.f * noiseForce.y;
        velocity.y = 0.f;
    }

    // store updated positions and velocities to global memory
    *((float3*)positionPtr) = position;
    *((float3*)velocityPtr) = velocity;
}

// shadePixel -- (CUDA device code)
//
// given a pixel and a circle, determines the contribution to the
// pixel from the circle.  Update of the image is done in this
// function.  Called by kernelRenderCircles()
__device__ __inline__ void
shadePixel(int circleIndex, float2 pixelCenter, float3 p, float4* imagePtr) {

    float diffX = p.x - pixelCenter.x;
    float diffY = p.y - pixelCenter.y;
    float pixelDist = diffX * diffX + diffY * diffY;

    float rad = cuConstRendererParams.radius[circleIndex];
    float maxDist = rad * rad;

    // circle does not contribute to the image
    if (pixelDist > maxDist)
        return;

    float3 rgb;
    float alpha;

    // there is a non-zero contribution.  Now compute the shading value

    // suggestion: This conditional is in the inner loop.  Although it
    // will evaluate the same for all threads, there is overhead in
    // setting up the lane masks etc to implement the conditional.  It
    // would be wise to perform this logic outside of the loop next in
    // kernelRenderCircles.  (If feeling good about yourself, you
    // could use some specialized template magic).
    if (cuConstRendererParams.sceneName == SNOWFLAKES || cuConstRendererParams.sceneName == SNOWFLAKES_SINGLE_FRAME) {

        const float kCircleMaxAlpha = .5f;
        const float falloffScale = 4.f;

        float normPixelDist = sqrt(pixelDist) / rad;
        rgb = lookupColor(normPixelDist);

        float maxAlpha = .6f + .4f * (1.f-p.z);
        maxAlpha = kCircleMaxAlpha * fmaxf(fminf(maxAlpha, 1.f), 0.f); // kCircleMaxAlpha * clamped value
        alpha = maxAlpha * exp(-1.f * falloffScale * normPixelDist * normPixelDist);

    } else {
        // simple: each circle has an assigned color
        int index3 = 3 * circleIndex;
        rgb = *(float3*)&(cuConstRendererParams.color[index3]);
        alpha = .5f;
    }

    float oneMinusAlpha = 1.f - alpha;

    // BEGIN SHOULD-BE-ATOMIC REGION
    // global memory read

    float4 existingColor = *imagePtr;
    float4 newColor;
    newColor.x = alpha * rgb.x + oneMinusAlpha * existingColor.x;
    newColor.y = alpha * rgb.y + oneMinusAlpha * existingColor.y;
    newColor.z = alpha * rgb.z + oneMinusAlpha * existingColor.z;
    newColor.w = alpha + existingColor.w;

    // global memory write
    *imagePtr = newColor;

    // END SHOULD-BE-ATOMIC REGION
}

// kernelRenderCircles -- (CUDA device code)
//
// Each thread renders a circle.  Since there is no protection to
// ensure order of update or mutual exclusion on the output image, the
// resulting image will be incorrect.
__global__ void kernelRenderCircles() {

    int index = blockIdx.x * blockDim.x + threadIdx.x;

    if (index >= cuConstRendererParams.numCircles)
        return;

    int index3 = 3 * index;

    // read position and radius
    float3 p = *(float3*)(&cuConstRendererParams.position[index3]);
    float  rad = cuConstRendererParams.radius[index];

    // compute the bounding box of the circle. The bound is in integer
    // screen coordinates, so it's clamped to the edges of the screen.
    short imageWidth = cuConstRendererParams.imageWidth;
    short imageHeight = cuConstRendererParams.imageHeight;
    short minX = static_cast<short>(imageWidth * (p.x - rad));
    short maxX = static_cast<short>(imageWidth * (p.x + rad)) + 1;
    short minY = static_cast<short>(imageHeight * (p.y - rad));
    short maxY = static_cast<short>(imageHeight * (p.y + rad)) + 1;

    // a bunch of clamps.  Is there a CUDA built-in for this?
    short screenMinX = (minX > 0) ? ((minX < imageWidth) ? minX : imageWidth) : 0;
    short screenMaxX = (maxX > 0) ? ((maxX < imageWidth) ? maxX : imageWidth) : 0;
    short screenMinY = (minY > 0) ? ((minY < imageHeight) ? minY : imageHeight) : 0;
    short screenMaxY = (maxY > 0) ? ((maxY < imageHeight) ? maxY : imageHeight) : 0;

    float invWidth = 1.f / imageWidth;
    float invHeight = 1.f / imageHeight;

    // for all pixels in the bonding box
    for (int pixelY=screenMinY; pixelY<screenMaxY; pixelY++) {
        float4* imgPtr = (float4*)(&cuConstRendererParams.imageData[4 * (pixelY * imageWidth + screenMinX)]);
        for (int pixelX=screenMinX; pixelX<screenMaxX; pixelX++) {
            float2 pixelCenterNorm = make_float2(invWidth * (static_cast<float>(pixelX) + 0.5f),
                                                 invHeight * (static_cast<float>(pixelY) + 0.5f));
            shadePixel(index, pixelCenterNorm, p, imgPtr);
            imgPtr++;
        }
    }
}

// shadeSquare -- (CUDA device code)
//
// renders simple colour without checking circle bounds
__device__ __inline__ float4
shadeSquare(float4 existingColor, float3 rgb) {
    constexpr float alpha = .5f;
    constexpr float oneMinusAlpha = .5f;
    float4 newColor;
    newColor.x = alpha * rgb.x + oneMinusAlpha * existingColor.x;
    newColor.y = alpha * rgb.y + oneMinusAlpha * existingColor.y;
    newColor.z = alpha * rgb.z + oneMinusAlpha * existingColor.z;
    newColor.w = alpha + existingColor.w;
    return newColor;
}

// shadeSimple -- (CUDA device code)
//
// same as above, but takes different parameters
__device__ __inline__ float4
shadeSimple(float4 existingColor, float3 rgb, float2 pixelCenter, float3 circlePosRad) {
    float diffX = circlePosRad.x - pixelCenter.x;
    float diffY = circlePosRad.y - pixelCenter.y;
    float rad = circlePosRad.z;
    float pixelDist = diffX * diffX + diffY * diffY;
    float maxDist = rad * rad;
    if (pixelDist > maxDist)
    {
        return existingColor;
    }

    constexpr float alpha = .5f;
    constexpr float oneMinusAlpha = .5f;
    float4 newColor;
    newColor.x = alpha * rgb.x + oneMinusAlpha * existingColor.x;
    newColor.y = alpha * rgb.y + oneMinusAlpha * existingColor.y;
    newColor.z = alpha * rgb.z + oneMinusAlpha * existingColor.z;
    newColor.w = alpha + existingColor.w;
    return newColor;
}

// shadeSimple -- (CUDA device code)
//
// same as above, but takes different parameters
__device__ __inline__ void
shadeReverse(float4& colour, short& intersectionCount, float& multiplier, float3 rgb, float2 pixelCenter, float3 circlePosRad) {
    float diffX = circlePosRad.x - pixelCenter.x;
    float diffY = circlePosRad.y - pixelCenter.y;
    float rad = circlePosRad.z;
    float pixelDist = diffX * diffX + diffY * diffY;
    float maxDist = rad * rad;
    if (pixelDist > maxDist)
    {
        return;
    }

    multiplier *= 0.5f;
    intersectionCount++;

    colour.x += multiplier * rgb.x;
    colour.y += multiplier * rgb.y;
    colour.z += multiplier * rgb.z;
    colour.w += multiplier * colour.w;
}

// kernelBuildTouchCircles -- (CUDA device code)
//
// For each block of pixels, build a list of circles that might
// contribute to the pixels in that block.  The list is stored in
// global memory, and is used later by kernelShadeTouchCircles to
// do the actual shading.
__global__ void kernelBuildTouchCircles() {

    int index = blockDim.x * threadIdx.y + threadIdx.x;

    ushort* touchesCountPtr = &cuConstRendererParams.touchCirclesCount[index];
    TouchCircle* output = &cuConstRendererParams.touchCircles[index * (MAX_CIRCLES_PER_BLOCK)];

    short imageWidth = cuConstRendererParams.imageWidth;
    short imageHeight = cuConstRendererParams.imageHeight;
    float invWidth = 1.f / imageWidth;
    float invHeight = 1.f / imageHeight;
    
    float minX = (BLOCK_SIZE * threadIdx.x       + 0.5) * invWidth;
    float maxX = (BLOCK_SIZE * (threadIdx.x + 1) - 0.5) * invWidth;
    float minY = (BLOCK_SIZE * threadIdx.y       + 0.5) * invHeight;
    float maxY = (BLOCK_SIZE * (threadIdx.y + 1) - 0.5) * invHeight;

    //  potential optimization of same action:
    //      iter 1: set bit mask per batch of circles
    //      iter 2: join bit masks together to build list

    ushort touchesCount = 0;
    
    float* rad = cuConstRendererParams.radius;
    float3* pos = (float3*)cuConstRendererParams.position;
    float3* firstPos = (float3*)cuConstRendererParams.position;
    float3* lastPos = pos + cuConstRendererParams.numCircles;

    for (; pos < lastPos; pos++, rad++)
    {
        float circleRadius = *rad;
        float circleX = pos->x;
        float circleY = pos->y;
        if (circleInBoxConservative(circleX, circleY, circleRadius, minX, maxX, maxY, minY))
        {
            if (circleInBox(circleX, circleY, circleRadius, minX, maxX, maxY, minY))
            {
                if (touchesCount < MAX_CIRCLES_PER_BLOCK)
                {
                    int iCircle = (int)(pos - firstPos);
                    output->colour = ((float3*)cuConstRendererParams.color)[iCircle];
                    output->pos_radius = make_float3(circleX, circleY, circleRadius);
                    touchesCount++;
                    output++;
                }
            }
        }
    }
    *touchesCountPtr = touchesCount;
}

// kernelShadeTouchCircles -- (CUDA device code)
//
// Each thread shades a pixel, using the list of circles that
// potentially contribute to that pixel.
__global__ void kernelShadeTouchCircles() {

    int pixelX = blockIdx.x * blockDim.x + threadIdx.x;
    int pixelY = blockIdx.y * blockDim.y + threadIdx.y;
    int cell = blockIdx.x + blockIdx.y * gridDim.x;

    short imageWidth = cuConstRendererParams.imageWidth;
    short imageHeight = cuConstRendererParams.imageHeight;
    float invWidth = 1.f / imageWidth;
    float invHeight = 1.f / imageHeight;

    ushort touchesCount = cuConstRendererParams.touchCirclesCount[cell];
    TouchCircle* circlesPtr = &cuConstRendererParams.touchCircles[cell * MAX_CIRCLES_PER_BLOCK];
    TouchCircle* circlesEndPtr = circlesPtr + touchesCount;

    float2 pixelCenter = make_float2(invWidth * (static_cast<float>(pixelX) + 0.5f),
                                     invHeight * (static_cast<float>(pixelY) + 0.5f));

    if (circlesPtr < circlesEndPtr)
    {
        short imageWidth = cuConstRendererParams.imageWidth;

        float4* imgPtr = (float4*)(&cuConstRendererParams.imageData[4 * (pixelY * imageWidth + pixelX)]);
        float4 currentColor = *imgPtr;
        do
        {
            currentColor = shadeSimple(currentColor, circlesPtr->colour, pixelCenter, circlesPtr->pos_radius);
            circlesPtr++;
        } while (circlesPtr < circlesEndPtr);
        *imgPtr = currentColor;
    }
}

constexpr short MAX_INTERSECTION_COUNT = 10;

// kernelShadeTouchCirclesReverse -- (CUDA device code)
//
// Each thread shades a pixel, using the list of circles that
// potentially contribute to that pixel in reverse order.
// clearInShade: the image was not cleared; use a white background and write every pixel.
__global__ void kernelShadeTouchCirclesReverse(bool clearInShade) {

    int pixelX = blockIdx.x * blockDim.x + threadIdx.x;
    int pixelY = blockIdx.y * blockDim.y + threadIdx.y;
    int cell = blockIdx.x + blockIdx.y * gridDim.x;

    short imageWidth = cuConstRendererParams.imageWidth;
    short imageHeight = cuConstRendererParams.imageHeight;
    float invWidth = 1.f / imageWidth;
    float invHeight = 1.f / imageHeight;

    ushort touchesCount = cuConstRendererParams.touchCirclesCount[cell];
    TouchCircle* circlesEndPtr = &cuConstRendererParams.touchCircles[cell * MAX_CIRCLES_PER_BLOCK];
    TouchCircle* circlesPtr = circlesEndPtr + touchesCount;
    circlesPtr--;
    circlesEndPtr--;

    float2 pixelCenter = make_float2(invWidth * (static_cast<float>(pixelX) + 0.5f),
        invHeight * (static_cast<float>(pixelY) + 0.5f));

    float4* imgPtr = (float4*)(&cuConstRendererParams.imageData[4 * (pixelY * imageWidth + pixelX)]);

    if (circlesPtr > circlesEndPtr)
    {
        float4 currentColor = { 0, 0, 0, 0 };

        short intersectionCount = 0;
        float multiplier = 1.0f;

        do
        {
            shadeReverse(currentColor, intersectionCount, multiplier, circlesPtr->colour, pixelCenter, circlesPtr->pos_radius);
            if (intersectionCount >= MAX_INTERSECTION_COUNT)
            {
                break;
            }
            circlesPtr--;
        } while (circlesPtr > circlesEndPtr);

        if (intersectionCount < MAX_INTERSECTION_COUNT)
        {
            float4 background = clearInShade ? make_float4(1.f, 1.f, 1.f, 1.f) : *imgPtr;
            currentColor.x += multiplier * background.x;
            currentColor.y += multiplier * background.y;
            currentColor.z += multiplier * background.z;
            currentColor.w += multiplier * background.w;
        }
        *imgPtr = currentColor;
    }
    else if (clearInShade)
    {
        // No circles touch this pixel: it is just the background.
        *imgPtr = make_float4(1.f, 1.f, 1.f, 1.f);
    }
}

////////////////////////////////////////////////////////////////////////////////////////


CudaRenderer::CudaRenderer() {
    image = nullptr;

    numCircles = 0;
    position = nullptr;
    velocity = nullptr;
    color = nullptr;
    radius = nullptr;

    cudaDevicePosition = nullptr;
    cudaDeviceVelocity = nullptr;
    cudaDeviceColor = nullptr;
    cudaDeviceRadius = nullptr;
    cudaDeviceImageData = nullptr;
    touchCircles = nullptr;
    touchCirclesCount = nullptr;
}

CudaRenderer::~CudaRenderer() {

    if (image) {
        delete image;
    }

    if (position) {
        delete [] position;
        delete [] velocity;
        delete [] color;
        delete [] radius;
    }

    if (cudaDevicePosition) {
        cudaFree(cudaDevicePosition);
        cudaFree(cudaDeviceVelocity);
        cudaFree(cudaDeviceColor);
        cudaFree(cudaDeviceRadius);
        cudaFree(cudaDeviceImageData);
        cudaFree(touchCircles);
        cudaFree(touchCirclesCount);
    }
}

const Image*
CudaRenderer::getImage() {

    // need to copy contents of the rendered image from device memory
    // before we expose the Image object to the caller

    printf("Copying image data from device\n");

    cudaMemcpy(image->data,
               cudaDeviceImageData,
               sizeof(float) * 4 * image->width * image->height,
               cudaMemcpyDeviceToHost);

    return image;
}

void
CudaRenderer::loadScene(SceneName scene) {
    sceneName = scene;
    loadCircleScene(sceneName, numCircles, position, velocity, color, radius);
}

void CudaRenderer::orderCirclesByDepth()
{
    /*
    thrust::device_vector<int> indices(numCircles);
    thrust::sequence(indices.begin(), indices.end());
    thrust::stable_sort(
        indices.begin(), indices.end(),
            [position=cudaDevicePosition] __device__(int i, int j) -> bool {
                return position[i*3 + 2] > position[j*3 + 2];
            }
    );

    float* buffer = nullptr;
    cudaMalloc((void**)&buffer, numCircles * sizeof(float) * 3);

    auto scatter = [n=numCircles, &indices, &buffer]<typename T>(T* values)
    {
        thrust::scatter(thrust::device,
            values, values + n,
            indices.begin(),
            (T*)buffer);
        cudaMemcpy(values, buffer, n * sizeof(T), cudaMemcpyDeviceToDevice);
    };
    scatter((float3*)cudaDevicePosition);
    scatter((float3*)cudaDeviceVelocity);
    scatter((float3*)cudaDeviceColor);
    scatter(cudaDeviceRadius);

    cudaFree(buffer);
    */
}

void
CudaRenderer::setup() {

    int deviceCount = 0;
    std::string name;
    cudaError_t err = cudaGetDeviceCount(&deviceCount);

    printf("---------------------------------------------------------\n");
    printf("Initializing CUDA for CudaRenderer\n");
    printf("Found %d CUDA devices\n", deviceCount);

    for (int i=0; i<deviceCount; i++) {
        cudaDeviceProp deviceProps;
        cudaGetDeviceProperties(&deviceProps, i);
        name = deviceProps.name;

        printf("Device %d: %s\n", i, deviceProps.name);
        printf("   SMs:        %d\n", deviceProps.multiProcessorCount);
        printf("   Global mem: %.0f MB\n", static_cast<float>(deviceProps.totalGlobalMem) / (1024 * 1024));
        printf("   CUDA Cap:   %d.%d\n", deviceProps.major, deviceProps.minor);
    }
    printf("---------------------------------------------------------\n");
    
    // By this time the scene should be loaded.  Now copy all the key
    // data structures into device memory so they are accessible to
    // CUDA kernels
    //
    // See the CUDA Programmer's Guide for descriptions of
    // cudaMalloc and cudaMemcpy

    cudaMalloc(&cudaDevicePosition, sizeof(float) * 3 * numCircles);
    cudaMalloc(&cudaDeviceVelocity, sizeof(float) * 3 * numCircles);
    cudaMalloc(&cudaDeviceColor, sizeof(float) * 3 * numCircles);
    cudaMalloc(&cudaDeviceRadius, sizeof(float) * numCircles);
    cudaMalloc(&cudaDeviceImageData, sizeof(float) * 4 * image->width * image->height);

    cudaMemcpy(cudaDevicePosition, position, sizeof(float) * 3 * numCircles, cudaMemcpyHostToDevice);
    cudaMemcpy(cudaDeviceVelocity, velocity, sizeof(float) * 3 * numCircles, cudaMemcpyHostToDevice);
    cudaMemcpy(cudaDeviceColor, color, sizeof(float) * 3 * numCircles, cudaMemcpyHostToDevice);
    cudaMemcpy(cudaDeviceRadius, radius, sizeof(float) * numCircles, cudaMemcpyHostToDevice);

    orderCirclesByDepth();

    myAssert(image->width <= MAX_SIZE);
    myAssert(image->height <= MAX_SIZE);
    cudaMalloc(&touchCircles, N_BLOCKS * MAX_CIRCLES_PER_BLOCK * sizeof(TouchCircle));
    cudaMalloc(&touchCirclesCount, N_BLOCKS * sizeof(decltype(*touchCirclesCount)));

    // Initialize parameters in constant memory.  We didn't talk about
    // constant memory in class, but the use of read-only constant
    // memory here is an optimization over just sticking these values
    // in device global memory.  NVIDIA GPUs have a few special tricks
    // for optimizing access to constant memory.  Using global memory
    // here would have worked just as well.  See the Programmer's
    // Guide for more information about constant memory.

    GlobalConstants params;
    params.sceneName = sceneName;
    params.numCircles = numCircles;
    params.imageWidth = image->width;
    params.imageHeight = image->height;
    params.position = cudaDevicePosition;
    params.velocity = cudaDeviceVelocity;
    params.color = cudaDeviceColor;
    params.radius = cudaDeviceRadius;
    params.imageData = cudaDeviceImageData;
    params.touchCircles = (TouchCircle*)touchCircles;
    params.touchCirclesCount = touchCirclesCount;

    cudaMemcpyToSymbol(cuConstRendererParams, &params, sizeof(GlobalConstants));

    // also need to copy over the noise lookup tables, so we can
    // implement noise on the GPU
    int* permX;
    int* permY;
    float* value1D;
    getNoiseTables(&permX, &permY, &value1D);
    cudaMemcpyToSymbol(cuConstNoiseXPermutationTable, permX, sizeof(int) * 256);
    cudaMemcpyToSymbol(cuConstNoiseYPermutationTable, permY, sizeof(int) * 256);
    cudaMemcpyToSymbol(cuConstNoise1DValueTable, value1D, sizeof(float) * 256);

    // last, copy over the color table that's used by the shading
    // function for circles in the snowflake demo

    float lookupTable[COLOR_MAP_SIZE][3] = {
        {1.f, 1.f, 1.f},
        {1.f, 1.f, 1.f},
        {.8f, .9f, 1.f},
        {.8f, .9f, 1.f},
        {.8f, 0.8f, 1.f},
    };

    cudaMemcpyToSymbol(cuConstColorRamp, lookupTable, sizeof(float) * 3 * COLOR_MAP_SIZE);

}

// allocOutputImage --
//
// Allocate buffer the renderer will render into.  Check status of
// image first to avoid memory leak.
void
CudaRenderer::allocOutputImage(int width, int height) {

    if (image)
        delete image;
    image = new Image(width, height);
}

// clearImage --
//
// Clear's the renderer's target image.  The state of the image after
// the clear depends on the scene being rendered.
void
CudaRenderer::clearImage() {

    // 256 threads per block is a healthy number
    dim3 blockDim(16, 16, 1);
    dim3 gridDim(
        (image->width + blockDim.x - 1) / blockDim.x,
        (image->height + blockDim.y - 1) / blockDim.y);

    if (sceneName == SNOWFLAKES || sceneName == SNOWFLAKES_SINGLE_FRAME) {
        // Gradient background: clear it here, the shade kernel reads it back.
        clearInShade = false;
        kernelClearImageSnowflake<<<gridDim, blockDim>>>();
        cudaDeviceSynchronize();
    } else {
        // Constant white background: skip the clear, kernelShadeTouchCirclesReverse
        // writes the background into every pixel itself.
        clearInShade = true;
    }
}

// Run the deferred white clear, for renderers that expect a cleared image.
static void clearImageWhite(int width, int height) {
    dim3 blockDim(16, 16, 1);
    dim3 gridDim((width + blockDim.x - 1) / blockDim.x, (height + blockDim.y - 1) / blockDim.y);
    kernelClearImage<<<gridDim, blockDim>>>(1.f, 1.f, 1.f, 1.f);
    cudaDeviceSynchronize();
}

// advanceAnimation --
//
// Advance the simulation one time step.  Updates all circle positions
// and velocities
void
CudaRenderer::advanceAnimation() {
     // 256 threads per block is a healthy number
    dim3 blockDim(256, 1);
    dim3 gridDim((numCircles + blockDim.x - 1) / blockDim.x);

    // only the snowflake scene has animation
    if (sceneName == SNOWFLAKES) {
        kernelAdvanceSnowflake<<<gridDim, blockDim>>>();
    } else if (sceneName == BOUNCING_BALLS) {
        kernelAdvanceBouncingBalls<<<gridDim, blockDim>>>();
    } else if (sceneName == HYPNOSIS) {
        kernelAdvanceHypnosis<<<gridDim, blockDim>>>();
    } else if (sceneName == FIREWORKS) { 
        kernelAdvanceFireWorks<<<gridDim, blockDim>>>(); 
    }
    cudaDeviceSynchronize();
}

void
CudaRenderer::render() {
    renderReverse();
}

void
CudaRenderer::renderBlunt() {
    // kernelShadeTouchCircles blends onto an already-cleared image.
    if (clearInShade) {
        clearImageWhite(image->width, image->height);
        clearInShade = false;
    }
    {
        cudaMemset(touchCirclesCount, 0, N_BLOCKS * sizeof(decltype(*touchCirclesCount)));

        // 256 threads per block is a healthy number
        size_t yBlocks = (image->height + BLOCK_SIZE - 1) / BLOCK_SIZE;
        size_t xBlocks = (image->width + BLOCK_SIZE - 1) / BLOCK_SIZE;

        dim3 blockDim(xBlocks, yBlocks);
        dim3 gridDim(1, 1);

        kernelBuildTouchCircles <<< gridDim, blockDim >>> ();
        cudaDeviceSynchronize();
    }

    {
        // 256 threads per block is a healthy number
        size_t yBlocks = (image->height + BLOCK_SIZE - 1) / BLOCK_SIZE;
        size_t xBlocks = (image->width + BLOCK_SIZE - 1) / BLOCK_SIZE;

        dim3 blockDim(BLOCK_SIZE, BLOCK_SIZE);
        dim3 gridDim(xBlocks, yBlocks);

        kernelShadeTouchCircles <<< gridDim, blockDim >>> ();
        cudaDeviceSynchronize();
    }
}

void
CudaRenderer::renderReverse() {
    {
        cudaMemset(touchCirclesCount, 0, N_BLOCKS * sizeof(decltype(*touchCirclesCount)));

        // 256 threads per block is a healthy number
        size_t yBlocks = (image->height + BLOCK_SIZE - 1) / BLOCK_SIZE;
        size_t xBlocks = (image->width + BLOCK_SIZE - 1) / BLOCK_SIZE;

        dim3 blockDim(xBlocks, yBlocks);
        dim3 gridDim(1, 1);

        kernelBuildTouchCircles <<<gridDim, blockDim>>> ();
        cudaDeviceSynchronize();
    }

    {
        // 256 threads per block is a healthy number
        size_t yBlocks = (image->height + BLOCK_SIZE - 1) / BLOCK_SIZE;
        size_t xBlocks = (image->width + BLOCK_SIZE - 1) / BLOCK_SIZE;

        dim3 blockDim(BLOCK_SIZE, BLOCK_SIZE);
        dim3 gridDim(xBlocks, yBlocks);

        kernelShadeTouchCirclesReverse <<<gridDim, blockDim>>> (clearInShade);
        cudaDeviceSynchronize();
    }
}

void CudaRenderer::renderAdvanced()
{
    //  STAGE 1. Build regions with very limited number of circles per region

    //  Step 1a.
    //      Decide on segment size, allocate memory
    //  Step 1b.
    //      We have 1 region, all circles and executors
    //      Spread all circles in sequential blocks to all executors
    //      Executor divides region in 4 quadrants sub regions
    //      Sub regions borders should align with pixel blocks
    //      Sub region should be at least 1 pixel block in size
    //      (If region is of size of 1 pixel block then its fully overlaping check should be different)
    //      For each sub region we define:
    //          - list of circles that definitely touch it
    //                  this list consists of segments
    //                  when segment is full we allocate new segment
    //                  using atomic operations
    //                  each segment has counter, size, number of the next segment
    //                  also let's store number of fully overlapping circles inside segment
    //          - number of circles that fully overlap it
    //          - this number may stop iteration earlier
    //  Step 1c.
    //      For 4 quandrants sub regions we need to concatenate
    //      their lists and cut using overlap number
    //      this is done via iteration over segments sequentially.
    //  Step 1d.
    //      Repeat this step to continue to subdivide regions
    //      Normally we expect that we should not increase total number of circles (significantly at least from some point)
    //      There is no point to subdivide region further if region is already small
    //          Note that this condition should be happening automatically by the previous condition
    //          This is the stopping condition!
    //      There is no point to subdivide region further if number of circles is already small
    //          In this case we just point to the same list for all sub regions
    //      Actually! - we just need to save region pointer for each pixel
    //                  we can subdivide region as much as we want
    //                  so subdivision should stop when region has small number of circles and not less than 1 pixel
    //                  but we need to check overhead of this region splitting also!

    //  STAGE 2. Final shading
    //      We need to shade each pixel
    //      Pixel will refer to region
    //      If there is full overlap in region - we may want to use more advanced logic, but let's skip for now
    //      It also looks like neigbour pixels may be grouped as may have same colour, again let's skip for now
}
