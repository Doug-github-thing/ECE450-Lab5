// Vectorized SAXPY kernel using wide memory accesses
__kernel void saxpy_bw(float a,
                       __global const float4 *x,
                       __global float4 *y)
{
    int gid = get_global_id(0);

    // Load 4 floats at once (widened bus)
    float4 xv = x[gid];
    float4 yv = y[gid];

    // Perform SAXPY on 4 elements in parallel
    yv = a * xv + yv;

    // Store 4 floats at once
    y[gid] = yv;
}
