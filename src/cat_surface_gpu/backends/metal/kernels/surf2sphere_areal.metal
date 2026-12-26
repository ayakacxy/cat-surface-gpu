uint patch=threadgroup_position_in_grid.x, lane=thread_position_in_threadgroup.x;
uint W=uint(ids_shape[1]), D=uint(triangles_shape[2]), O=uint(owned_shape[1]);
uint C=uint(offsets_shape[1])-1;
threadgroup packed_float3 positions[WIDTH];
for(uint i=lane;i<W;i+=96){
    int id=ids[patch*W+i];
    positions[i]=id>=0?packed_float3(points[id*3],points[id*3+1],points[id*3+2]):packed_float3(0.0f);
}
threadgroup_barrier(mem_flags::mem_threadgroup);
for(uint color=0;color<C;++color){
    uint begin=uint(offsets[patch*(C+1)+color]);
    uint end=uint(offsets[patch*(C+1)+color+1]);
    for(uint i=begin+lane;i<end;i+=96){
        uint row=patch*W+i;
        float total=0.0f; float3 weighted=0.0f;
        uint cnt=uint(counts[row]);
        for(uint k=0;k<cnt;++k){
            uint packed=triangles[row*D+k];
            float3 a=float3(positions[packed&1023u]);
            float3 b=float3(positions[(packed>>10)&1023u]);
            float3 c=float3(positions[packed>>20]);
            float area=0.5f*metal::length(metal::cross(b-a,c-a));
            area=metal::isfinite(area)?metal::clamp(area,0.0f,1.0f):0.0f;
            total+=area;
            weighted+=area*(a+b+c);
        }
        if(total>0.0f)positions[i]=packed_float3(weighted/(3.0f*total));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}
for(uint o=lane;o<O;o+=96){
    int i=owned[patch*O+o];
    if(i<0)continue;
    uint v=uint(ids[patch*W+uint(i)]);
    float3 p=float3(positions[i]);
    output[v*3]=p.x;output[v*3+1]=p.y;output[v*3+2]=p.z;
}
