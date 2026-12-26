threadgroup float scratch[4];
uint lane=thread_position_in_threadgroup.x;
// Apple Metal SIMD groups have 32 threads; a 128-thread block needs only one barrier.
float subtotal=simd_sum(contribution);
if(lane%32==0)scratch[lane/32]=subtotal;
threadgroup_barrier(mem_flags::mem_threadgroup);
float total=simd_sum(lane<4?scratch[lane]:0.0f);
if(lane==0)partial[threadgroup_position_in_grid.x]=total;
