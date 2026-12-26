uint total_points=uint(points_shape[0]);
uint groups=(total_points+127u)/128u;
uint tg=threadgroup_position_in_grid.x;
uint lane=thread_position_in_threadgroup.x;
uint angle=tg/groups;
uint point=(tg%groups)*128u+lane;
float contribution=0.0f;
if(point<total_points) {
    int grid=settings[0],packed_count=int(candidates_shape[0]);float scale=scale_value[0];
    float p0=points[point*3],p1=points[point*3+1],p2=points[point*3+2];
    float q[3];for(int axis=0;axis<3;++axis)q[axis]=(p0*matrices[angle*9+axis*3]+p1*matrices[angle*9+axis*3+1])+p2*matrices[angle*9+axis*3+2];
    int ix=metal::min(grid-1,metal::max(0,(int)metal::floor((q[0]/scale+1.0f)*(grid*0.5f))));
    int iy=metal::min(grid-1,metal::max(0,(int)metal::floor((q[1]/scale+1.0f)*(grid*0.5f))));
    int iz=metal::min(grid-1,metal::max(0,(int)metal::floor((q[2]/scale+1.0f)*(grid*0.5f))));
    int cell=ix+grid*(iy+grid*iz),begin=offsets[cell],end=offsets[cell+1];
    // Preserve the array implementation's argmin tie-breaking (first element) for empty cells.
    if(end==begin)end=begin+1;
    float best_distance=INFINITY,best_point[3]={};int best_face=-1;
    for(int pos=begin;pos<end;++pos) {
        int face=candidates[metal::min(pos,packed_count-1)];
        device const float* tri=triangles+face*9;
        device const float* normal=normals+face*3;
        device const float* ea=edge_a+face*3;device const float* eb=edge_b+face*3;
        float numerator=(((tri[0]-q[0])*normal[0]+(tri[1]-q[1])*normal[1])+
                          (tri[2]-q[2])*normal[2]);
        float plane_t=normal_sq[face]>0.0f?numerator/normal_sq[face]:0.0f;
        float p[3]={q[0]+plane_t*normal[0],q[1]+plane_t*normal[1],q[2]+plane_t*normal[2]};
        float ox=p[0]-tri[0],oy=p[1]-tri[1],oz=p[2]-tri[2];
        float xv=(ea[0]*ox+ea[1]*oy)+ea[2]*oz;
        float yv=(eb[0]*ox+eb[1]*oy)+eb[2]*oz;
        float denominator=xx[face]*yy[face]-xy[face]*xy[face];
        float x=denominator!=0.0f?(xv*yy[face]-yv*xy[face])/denominator:0.0f;
        float y=denominator!=0.0f?(yv*xx[face]-xv*xy[face])/denominator:0.0f;
        bool inside=denominator!=0.0f && x>=-1e-3f && x<=1.0f+1e-3f &&
            y>=-1e-3f && y<=1.0f+1e-3f && x+y>=-1e-3f && x+y<=1.0f+1e-3f;
        float distance;
        if(inside)distance=plane_t*plane_t*normal_sq[face];
        else {
            float vd[3];
            for(int v=0;v<3;++v) {
                float dx=q[0]-tri[v*3],dy=q[1]-tri[v*3+1],dz=q[2]-tri[v*3+2];
                vd[v]=(dx*dx+dy*dy)+dz*dz;
            }
            int closest=0;
            if(vd[1]<vd[closest])closest=1;
            if(vd[2]<vd[closest])closest=2;
            float first[3],second[3];
            float d1=segment(q,tri+((closest+2)%3)*3,tri+closest*3,first);
            float d2=segment(q,tri+closest*3,tri+((closest+1)%3)*3,second);
            distance=d1<d2?d1:d2;
            for(int a=0;a<3;++a)p[a]=d1<d2?first[a]:second[a];
        }
        if(distance<best_distance) {
            best_distance=distance;best_face=face;
            for(int a=0;a<3;++a)best_point[a]=p[a];
        }
    }
    if(best_face<0) {
        contribution=NAN;
    } else {
        int f=best_face;device const float* a=triangles+f*9;
        device const float* ea=edge_a+f*3;device const float* eb=edge_b+f*3;
        float ox=best_point[0]-a[0],oy=best_point[1]-a[1],oz=best_point[2]-a[2];
        float d20=(ox*ea[0]+oy*ea[1])+oz*ea[2];
        float d21=(ox*eb[0]+oy*eb[1])+oz*eb[2];
        float denominator=xx[f]*yy[f]-xy[f]*xy[f];
        float w1=denominator!=0.0f?(yy[f]*d20-xy[f]*d21)/denominator:0.0f;
        float w2=denominator!=0.0f?(xx[f]*d21-xy[f]*d20)/denominator:0.0f;
        float w0=(1.0f-w1)-w2;
        float sampled=(values[f*3]*w0+values[f*3+1]*w1)+values[f*3+2]*w2;
        float delta=source[point]-sampled;
        contribution=delta*delta;
    }
}
threadgroup float scratch[4];
float subtotal=simd_sum(contribution);
if(lane%32u==0u)scratch[lane/32u]=subtotal;
threadgroup_barrier(mem_flags::mem_threadgroup);
float total=simd_sum(lane<4u?scratch[lane]:0.0f);
if(lane==0u)partial[tg]=total;
