uint f=thread_position_in_grid.x;if(f>=uint(faces_shape[0]))return;
uint a=uint(faces[f*3]),b=uint(faces[f*3+1]),c=uint(faces[f*3+2]);
float3 pa=float3(points[a*3],points[a*3+1],points[a*3+2]);
float3 pb=float3(points[b*3],points[b*3+1],points[b*3+2]);
float3 pc=float3(points[c*3],points[c*3+1],points[c*3+2]);
float area=0.5f*metal::length(metal::cross(pb-pa,pc-pa));
output[f]=metal::isfinite(area)?area:0.0f;
