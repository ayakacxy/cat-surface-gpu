uint patch=threadgroup_position_in_grid.x, lane=thread_position_in_threadgroup.x;
uint W=uint(ids_shape[1]), D=uint(rings_shape[2]), O=uint(owned_shape[1]);
uint C=uint(offsets_shape[1])-1;
threadgroup packed_float3 positions[WIDTH];
for(uint i=lane;i<W;i+=96){
    int id=ids[patch*W+i];
    positions[i]=id>=0?packed_float3(points[id*3],points[id*3+1],points[id*3+2]):packed_float3(0.0f);
}
threadgroup_barrier(mem_flags::mem_threadgroup);
for(uint color=0;color<C;++color){
    uint begin=uint(offsets[patch*(C+1)+color]),end=uint(offsets[patch*(C+1)+color+1]);
    for(uint i=begin+lane;i<end;i+=96){
        uint row=patch*W+i;
        if(!selected[ids[row]])continue;
        float3 old=float3(positions[i]),weighted=0.0f;float total=0.0f;
        uint cnt=uint(counts[row]);
        for(uint k=0;k<cnt;++k){
            float3 other=float3(positions[rings[row*D+k]]),delta=metal::abs(other-old);
            float distance=(delta.x+delta.y)+delta.z;
            total+=distance;weighted+=distance*other;
        }
        if(total>0.0f)positions[i]=packed_float3(old*(1.0f-strength[0])+(weighted/total)*strength[0]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}
for(uint o=lane;o<O;o+=96){
    int i=owned[patch*O+o];if(i<0)continue;
    uint v=uint(ids[patch*W+uint(i)]);float3 p=float3(positions[i]);
    output[v*3]=p.x;output[v*3+1]=p.y;output[v*3+2]=p.z;
}
