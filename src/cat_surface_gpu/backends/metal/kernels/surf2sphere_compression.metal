uint v=thread_position_in_grid.x;if(v>=uint(points_shape[0]))return;
uint D=uint(neighbours_shape[1]);float maximum=0.0f;
float3 p=float3(points[v*3],points[v*3+1],points[v*3+2]);
float3 r=float3(reference[v*3],reference[v*3+1],reference[v*3+2]);
for(uint k=0;k<uint(degree[v]);++k){
    uint u=uint(neighbours[v*D+k]);
    float3 p2=float3(points[u*3],points[u*3+1],points[u*3+2]);
    float3 r2=float3(reference[u*3],reference[u*3+1],reference[u*3+2]);
    float original=metal::length(r2-r);
    if(original>0.0f)maximum=metal::max(maximum,metal::length(p2-p)/original);
}
float ratio=areas[v]>0.0f?reference_areas[v]/areas[v]:(reference_areas[v]!=0.0f?10000.0f:1.0f);
output[v]=(maximum*metal::max(ratio,1e-8f))*area_ratio[0];
