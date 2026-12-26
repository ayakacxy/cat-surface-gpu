inline float segment(thread const float* q,device const float* a,device const float* b,thread float* p) {
    float dx=b[0]-a[0],dy=b[1]-a[1],dz=b[2]-a[2];
    float denominator=(dx*dx+dy*dy)+dz*dz;
    float fraction=denominator!=0.0f?
        (((q[0]-a[0])*dx+(q[1]-a[1])*dy)+(q[2]-a[2])*dz)/denominator:0.0;
    fraction=metal::min(1.0,metal::max(0.0,fraction));
    p[0]=a[0]+fraction*dx;p[1]=a[1]+fraction*dy;p[2]=a[2]+fraction*dz;
    float x=q[0]-p[0],y=q[1]-p[1],z=q[2]-p[2];
    return (x*x+y*y)+z*z;
}
