inline int wrap(int x,int w){int z=x%w;return z<0?z+w:z;}
inline int reflect(int y,int h){int z=wrap(y,2*h);return z>=h?2*h-z-1:z;}
struct Stencil {int a,b,c,d,x0,x1,y0,y1;float fx,fy;};
inline Stencil stencil(device const float* displacement,int i,int n,int w,int h){
 float dx=displacement[i],dy=displacement[n+i];
 int ix=int(floor(dx)),iy=int(floor(dy));
 Stencil s;s.fx=dx-float(ix);s.fy=dy-float(iy);
 s.x0=wrap(i%w+ix,w);s.x1=wrap(i%w+ix+1,w);
 s.y0=reflect(i/w+iy,h);s.y1=reflect(i/w+iy+1,h);
 s.a=s.y0*w+s.x0;s.b=s.y0*w+s.x1;s.c=s.y1*w+s.x0;s.d=s.y1*w+s.x1;return s;
}
inline float sample(device const float* f,Stencil s){
 return (f[s.a]*(1-s.fx)+f[s.b]*s.fx)*(1-s.fy)+(f[s.c]*(1-s.fx)+f[s.d]*s.fx)*s.fy;
}
inline float map_sample(device const float* f,Stencil s,int i,int w,int h,int axis){
 // Interpolate offsets relative to anchor points to prevent large grid coordinates from swallowing sub-pixel displacements.
 float base=axis==0?float(s.x0-i%w):float(s.y0-i/w);
 float b=axis==0?float(s.x1-s.x0):0.0f;
 float c=axis==0?0.0f:float(s.y1-s.y0);
 float d=b+c,p=axis==0?float(w):float(h);
 b+=f[s.b]-f[s.a];c+=f[s.c]-f[s.a];d+=f[s.d]-f[s.a];
 b-=floor(b/p+0.5f)*p;c-=floor(c/p+0.5f)*p;d-=floor(d/p+0.5f)*p;
 float value=base+f[s.a]+(b*s.fx)*(1-s.fy)+(c*(1-s.fx)+d*s.fx)*s.fy;
 if(axis==0)value-=floor(value/p+0.5f)*p;
 return value;
}
inline void compose_at(device const float* displacement,device const float* jacobian,
 device float* out_displacement,device float* out_jacobian,Stencil s,int i,int n,int w,int h){
 out_displacement[i]=map_sample(displacement,s,i,w,h,0);
 out_displacement[n+i]=map_sample(displacement+n,s,i,w,h,1);
 float b00=sample(jacobian,s),b01=sample(jacobian+n,s),b10=sample(jacobian+2*n,s),b11=sample(jacobian+3*n,s);
 float a00=jacobian[i],a01=jacobian[n+i],a10=jacobian[2*n+i],a11=jacobian[3*n+i];
 out_jacobian[i]=a00*b00+a01*b10;out_jacobian[n+i]=a00*b01+a01*b11;
 out_jacobian[2*n+i]=a10*b00+a11*b10;out_jacobian[3*n+i]=a10*b01+a11*b11;
}
